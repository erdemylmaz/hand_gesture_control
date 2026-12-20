#!/usr/bin/env bash
# Copy the training package (Python, JSON and YAML) to the Colab VM at /content/code/training.
# Usage: training/colab/sync_code.sh [SESSION]   (default session: hgc)
# Uses `colab upload` plus one short `colab exec` (run it while the kernel is idle), or `colab ssh`
# when HG_SSH_KEY names a private key accepted by `colab ssh -i` (works while the kernel is busy).
set -euo pipefail
[ -d "$HOME/bin" ] && PATH="$HOME/bin:$PATH"  # the server keeps colab there; non-login ssh shells lack it
SESSION="${1:-hgc}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
(cd "$REPO" && COPYFILE_DISABLE=1 tar --no-xattrs -czf "$TMP/code.tgz" --exclude '__pycache__' --exclude 'manifests' \
  --exclude 'results' --exclude 'logs' training)
BYTES="$(wc -c < "$TMP/code.tgz" | tr -d ' ')"
upload() {  # a failed upload stops the script (the VM would otherwise extract an old tarball)
  local out
  if ! out="$(colab upload -s "$SESSION" "$1" "$2" </dev/null 2>&1)"; then
    printf '%s\n' "$out" | grep -v '^\[colab\]' >&2 || true
    echo "upload of $1 failed" >&2
    exit 1
  fi
  printf '%s\n' "$out" | grep -v '^\[colab\]' || true
}
upload "$TMP/code.tgz" /content/code.tgz
cat > "$TMP/extract.py" <<PY
import os, shutil, subprocess
size = os.path.getsize("/content/code.tgz")
if size != $BYTES:
    raise SystemExit(f"/content/code.tgz has {size} bytes, expected $BYTES: upload incomplete, not extracting")
shutil.rmtree("/content/code/training", ignore_errors=True)
os.makedirs("/content/code", exist_ok=True)
subprocess.run(["tar", "xzf", "/content/code.tgz", "-C", "/content/code"], check=True)
print("synced", sorted(os.listdir("/content/code/training")))
PY
if [ -n "${HG_SSH_KEY:-}" ]; then
  upload "$TMP/extract.py" /content/extract_code.py
  colab ssh -s "$SESSION" -i "$HG_SSH_KEY" -- python3 /content/extract_code.py </dev/null 2>&1 | grep -v '^\[colab\]'
else
  colab exec -s "$SESSION" -f "$TMP/extract.py" --timeout 300 </dev/null 2>&1 | grep -v '^\[colab\]'
fi
