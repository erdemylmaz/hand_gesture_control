#!/usr/bin/env bash
# Resume (or start) one full training run on a GPU session that already exists, unattended: code sync, restore
# with a Drive check (prepare_bg.sh), dry-run check, launch, then a watcher for this session. Run it on the
# always-on server right after `colab new -s SESSION --gpu L4`; the Drive sign-in (colab drivemount -s SESSION)
# must follow within DRIVE_MINUTES, or the session is stopped so it does not bill while idle.
#
# Usage: training/colab/resume_full.sh SESSION RUN UNITS_PER_HOUR [FLOOR] [BATCH] [DRIVE_MINUTES]
#   e.g. setsid nohup training/colab/resume_full.sh hgfull-s2 joints-yolo26s-full 2.73 44.5 64 20 \
#          > training/colab/logs/resume-hgfull-s2.log 2>&1 < /dev/null &
# Ends with RESUME_STARTED (training and watcher running, watcher log training/colab/logs/watch-SESSION.log)
# or RESUME_FAILED (the session was stopped by prepare_bg.sh, or the check failed: see the lines above).
set -uo pipefail
[ -d "$HOME/bin" ] && PATH="$HOME/bin:$PATH"
SESSION="$1"; RUN="$2"; UPH="$3"; FLOOR="${4:-44.5}"; BATCH="${5:-64}"; DRIVE_MINUTES="${6:-20}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
say() { echo "$(date -u +%H:%M) $*"; }

training/colab/sync_code.sh "$SESSION" || { say "code sync failed"; echo RESUME_FAILED; exit 1; }
training/colab/prepare_bg.sh "$SESSION" 90 "$DRIVE_MINUTES" || { say "restore did not finish"; echo RESUME_FAILED; exit 1; }
X="--run $RUN --units-per-hour $UPH --batch $BATCH"
check="$(timeout 1200 colab exec -s "$SESSION" -f training/colab/module_cell.py --timeout 0 \
  --env HG_CMD="training.full_train check $X" </dev/null 2>&1 | grep -v '^\[colab\]')"
echo "$check" | tail -15
if ! grep -q '^exit 0' <<<"$check"; then
  say "check failed: not launching; stopping $SESSION"
  timeout 120 colab stop -s "$SESSION" </dev/null 2>&1 | tail -1
  echo RESUME_FAILED; exit 1
fi
HG_RUNNER=training.full_train HG_EXTRA="$X" training/colab/launch.sh "$SESSION" "$FLOOR" 2 "$UPH"
setsid nohup python3 training/colab/watch.py --sessions "$SESSION" --floor "$FLOOR" --max-relaunches 60 \
  > "training/colab/logs/watch-$SESSION.log" 2>&1 < /dev/null &
say "watcher pid $! (training/colab/logs/watch-$SESSION.log)"
echo RESUME_STARTED
