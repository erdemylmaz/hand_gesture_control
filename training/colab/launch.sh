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
set -euo pipefail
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
nohup caffeinate -is colab exec -s "$SESSION" -f "$REPO/training/colab/run_cell.py" --timeout 0 \
  --env "HG_SESSION=$SESSION" --env "HG_DEADLINE=$SOFT" --env "HG_HARD_DEADLINE=$HARD" \
  </dev/null >"$REPO/training/colab/logs/$SESSION.keepalive.log" 2>&1 &
disown
echo "keep-alive client pid $! (log training/colab/logs/$SESSION.keepalive.log)"
