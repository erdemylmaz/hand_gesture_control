#!/usr/bin/env bash
# Launch (or re-attach) the pilot runner on one Colab session, with deadlines derived from the balance.
#
# Usage: training/colab/launch.sh SESSION FLOOR [MARGIN_UNITS] [BURN_PER_HOUR]
#   FLOOR          balance at which everything must have stopped (e.g. 185.9)
#   MARGIN_UNITS   kept back for stop latency and estimate errors (default 1.5)
#   BURN_PER_HOUR  units/hour of ALL running assignments while the runner works; default: the
#                  "Usage rate" that `colab usage` reports now (includes other agents' sessions)
# hard deadline = now + (balance - FLOOR - MARGIN) / BURN; soft deadline = hard - 15 min.
# The keep-alive client runs detached under caffeinate; its log is training/colab/logs/SESSION.keepalive.log.
# Run training/colab/sync_code.sh SESSION first so the VM has the current code and config.
# Other runners (see run_cell.py): set HG_RUNNER, HG_COMMAND, HG_EXTRA in the environment, e.g.
#   HG_RUNNER=training.full HG_COMMAND=build training/colab/launch.sh hgdata 44.5
#   HG_RUNNER=training.full_train HG_EXTRA="--run joints-yolo26n-full --units-per-hour 1.76 --batch 64" \
#     training/colab/launch.sh hgfull-n 44.5 2 1.76
# With two training sessions under one floor, pass the session's own units/hour as BURN_PER_HOUR: the
# combined rate would cut the longer run short; each full run is held to its own unit share instead.
set -euo pipefail
[ -d "$HOME/bin" ] && PATH="$HOME/bin:$PATH"  # the server keeps colab and a caffeinate shim there
SESSION="$1"
FLOOR="$2"
MARGIN="${3:-1.5}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
USAGE="$(colab usage </dev/null 2>&1 | grep -v '^\[colab\]')"
BALANCE="$(printf '%s\n' "$USAGE" | sed -n 's/.*Current balance: *\([0-9.]*\).*/\1/p')"
RATE="${4:-$(printf '%s\n' "$USAGE" | sed -n 's/.*Usage rate: *\([0-9.]*\).*/\1/p')}"
read -r HARD SOFT HOURS < <(python3 - "$BALANCE" "$FLOOR" "$MARGIN" "$RATE" <<'PY'
import datetime as dt, sys
balance, floor, margin, rate = map(float, sys.argv[1:])
hours = (balance - floor - margin) / rate
if hours <= 0.5:
    sys.exit("not enough budget left: %.2f h" % hours)
now = dt.datetime.now(dt.timezone.utc)
fmt = "%Y-%m-%dT%H:%M:%SZ"
print((now + dt.timedelta(hours=hours)).strftime(fmt), (now + dt.timedelta(hours=hours, minutes=-15)).strftime(fmt), round(hours, 2))
PY
)
echo "balance $BALANCE, floor $FLOOR, margin $MARGIN, burn $RATE/h -> $HOURS h: soft deadline $SOFT, hard deadline $HARD"
mkdir -p "$REPO/training/colab/logs"
EXTRA_ENV=()
for key in HG_RUNNER HG_COMMAND HG_EXTRA HG_RUNS HG_STOP_GRACE_MIN; do
  [ -n "${!key:-}" ] && EXTRA_ENV+=(--env "$key=${!key}")
done
echo "runner: ${HG_RUNNER:-training.pilot} ${HG_COMMAND:-run} ${HG_EXTRA:-}"
nohup caffeinate -is colab exec -s "$SESSION" -f "$REPO/training/colab/run_cell.py" --timeout 0 \
  --env "HG_SESSION=$SESSION" --env "HG_DEADLINE=$SOFT" --env "HG_HARD_DEADLINE=$HARD" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
  </dev/null >"$REPO/training/colab/logs/$SESSION.keepalive.log" 2>&1 &
disown
echo "keep-alive client pid $! (log training/colab/logs/$SESSION.keepalive.log)"
