#!/usr/bin/env bash
# Restore full-v1 on a GPU session without a long-lived client: start prepare_full.py in the background on the
# VM, then poll it once a minute with short execs (a lost connection only costs one poll).
#
# Usage: training/colab/prepare_bg.sh SESSION [MAX_MINUTES] [DRIVE_MINUTES]      (defaults 90 and 20)
#   DRIVE_MINUTES: how long to wait for the Drive sign-in (colab drivemount) before giving up. A GPU session bills
#   while it waits: on 23 Dec one waited 4.7 h for a sign-in that never came (about 13 units).
#   HG_TRAIN_SHARDS / HG_DRIVE_DIR in the environment are passed on (probe restore, another build folder).
# Exit 0 when the VM prints "PREPARED in Ns"; 1 when the restore failed or could not start (log tail printed,
# and the session is stopped: it would only bill); 2 on timeout (the session is left running, still billing);
# 3 when Drive was not mounted within DRIVE_MINUTES (the session is stopped).
# Run training/colab/sync_code.sh SESSION first, and mount Drive (colab drivemount -s SESSION).
set -uo pipefail
[ -d "$HOME/bin" ] && PATH="$HOME/bin:$PATH"  # the server keeps colab there
SESSION="$1"
MAX_MINUTES="${2:-90}"
DRIVE_MINUTES="${3:-20}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CELL="$REPO/training/colab/prepare_bg.py"
ENV=(--env HG_PREP=start)
for key in HG_TRAIN_SHARDS HG_DRIVE_DIR; do
  [ -n "${!key:-}" ] && ENV+=(--env "$key=${!key}")
done

stop_session() {  # a failed restore leaves a GPU session that is useless and still billing
  echo "stopping $SESSION so it does not bill while idle"
  timeout 120 colab stop -s "$SESSION" </dev/null 2>&1 | tail -1
}

# The restore itself would wait up to 2 h for Drive; check the mount first, with a short limit.
drive_end=$(( $(date +%s) + DRIVE_MINUTES * 60 ))
until timeout 120 colab exec -s "$SESSION" -f "$CELL" --timeout 90 --env HG_PREP=drive </dev/null 2>&1 | grep -q "DRIVE=yes"; do
  if [ "$(date +%s)" -ge "$drive_end" ]; then
    echo "$(date -u +%H:%M) Drive not mounted on $SESSION after $DRIVE_MINUTES min (run: colab drivemount -s $SESSION)"
    stop_session; exit 3
  fi
  sleep 30
done
echo "$(date -u +%H:%M) Drive mounted on $SESSION"

started=""
for _ in 1 2 3 4 5; do
  out="$(timeout 120 colab exec -s "$SESSION" -f "$CELL" --timeout 90 "${ENV[@]}" </dev/null 2>&1)"
  if grep -q "PREP_STATE=running" <<<"$out"; then started=1; break; fi
  sleep 20
done
[ -n "$started" ] || { echo "could not start the restore on $SESSION:"; tail -5 <<<"$out"; stop_session; exit 1; }
echo "$(date -u +%H:%M) restore running on $SESSION"

end=$(( $(date +%s) + MAX_MINUTES * 60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  sleep 60
  out="$(timeout 120 colab exec -s "$SESSION" -f "$CELL" --timeout 90 --env HG_PREP=poll </dev/null 2>&1)"
  state="$(sed -n 's/^PREP_STATE=\([a-z]*\).*/\1/p' <<<"$out" | head -1)"
  disk="$(grep -m1 '^overlay\|^/dev' <<<"$out" | awk '{print $3 " used"}')"
  case "$state" in
    prepared) echo "$(date -u +%H:%M) $(grep -m1 'PREPARED in' <<<"$out")"; exit 0 ;;
    failed) echo "$(date -u +%H:%M) restore failed:"; grep -v '^\[colab\]' <<<"$out" | tail -20; stop_session; exit 1 ;;
    running) echo "$(date -u +%H:%M) running, $disk" ;;
    *) echo "$(date -u +%H:%M) poll failed (connection), retrying" ;;
  esac
done
echo "restore not finished after $MAX_MINUTES min; SESSION $SESSION IS STILL BILLING: check it, or colab stop -s $SESSION"; exit 2
