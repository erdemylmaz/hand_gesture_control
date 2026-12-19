#!/usr/bin/env bash
# Short-output helpers for a Colab session. Long jobs run detached with their log on the VM, so
# little crosses the Mac's connection and a dropped connection never kills a job.
#
#   remote.sh SESSION code                    upload only src/, benchmarks/, training/ *.py and *.sh (~200 KB)
#   remote.sh SESSION bg NAME 'command'       start detached in /content/hgc/repo; log /content/hgc/logs/NAME.log
#   remote.sh SESSION tail NAME [BYTES]       last BYTES (default 400) of that log
#   remote.sh SESSION sh 'command' [CHARS]    run a short command in /content/hgc/repo, print its last CHARS (2000)
#
# Run `sync.sh` once per fresh session first (it also uploads the manifest and the MediaPipe model).
set -euo pipefail
SESSION="$1"
ACTION="$2"
shift 2
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
quiet() { grep -v -e '^\[colab\]' -e '^$' || true; }
json_str() { python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$1"; }

case "$ACTION" in
  code)
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    (cd "$REPO" && COPYFILE_DISABLE=1 tar czf "$TMP/py.tgz" --no-xattrs --no-mac-metadata \
      $(find src benchmarks training \( -name '*.py' -o -name '*.sh' \) -not -path '*/__pycache__/*'))
    colab upload -s "$SESSION" "$TMP/py.tgz" /content/hgc/py.tgz </dev/null 2>&1 | quiet
    OUT=$(printf '%s\n' 'import subprocess' \
      'r = subprocess.run(["tar", "xzf", "/content/hgc/py.tgz", "-C", "/content/hgc/repo"], capture_output=True, text=True)' \
      'print("code synced" if r.returncode == 0 else "tar failed: " + r.stderr[-500:])' \
      | colab exec -s "$SESSION" --timeout 120 2>&1 | quiet)
    echo "$OUT"
    [[ "$OUT" == *"code synced"* ]]
    ;;
  bg)
    NAME="$1"; CMD="$(json_str "$2")"
    printf '%s\n' 'import os, subprocess' 'os.makedirs("/content/hgc/logs", exist_ok=True)' \
      "log = open('/content/hgc/logs/$NAME.log', 'ab')" \
      "p = subprocess.Popen(['bash', '-lc', $CMD], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd='/content/hgc/repo')" \
      'print("started pid", p.pid)' | colab exec -s "$SESSION" --timeout 120 2>&1 | quiet
    ;;
  tail)
    NAME="$1"; BYTES="${2:-400}"
    printf '%s\n' "import os" "p = '/content/hgc/logs/$NAME.log'" \
      "print(open(p, 'rb').read()[-$BYTES:].decode('utf-8', 'replace') if os.path.exists(p) else 'no log ' + p)" \
      | colab exec -s "$SESSION" --timeout 120 2>&1 | quiet
    ;;
  sh)
    CMD="$(json_str "$1")"; CHARS="${2:-2000}"
    printf '%s\n' 'import subprocess' \
      "r = subprocess.run(['bash', '-lc', $CMD], capture_output=True, text=True, cwd='/content/hgc/repo')" \
      "print((r.stdout + r.stderr)[-$CHARS:])" | colab exec -s "$SESSION" --timeout 600 2>&1 | quiet
    ;;
  *)
    echo "unknown action $ACTION" >&2; exit 2 ;;
esac
