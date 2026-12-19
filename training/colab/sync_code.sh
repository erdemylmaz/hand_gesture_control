#!/usr/bin/env bash
# Copy the training package (Python, JSON and YAML) to the Colab VM at /content/code/training.
# Usage: training/colab/sync_code.sh [SESSION]   (default session: hgc)
# Uses `colab upload` plus one short `colab exec` (run it while the kernel is idle), or `colab ssh`
# when HG_SSH_KEY names a private key accepted by `colab ssh -i` (works while the kernel is busy).
set -euo pipefail
SESSION="${1:-hgc}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
(cd "$REPO" && COPYFILE_DISABLE=1 tar --no-xattrs -czf "$TMP/code.tgz" --exclude '__pycache__' --exclude 'manifests' \
  --exclude 'results' --exclude 'logs' training)
colab upload -s "$SESSION" "$TMP/code.tgz" /content/code.tgz </dev/null 2>&1 | grep -v '^\[colab\]' || true
cat > "$TMP/extract.py" <<'PY'
import os, shutil, subprocess
shutil.rmtree("/content/code/training", ignore_errors=True)
os.makedirs("/content/code", exist_ok=True)
subprocess.run(["tar", "xzf", "/content/code.tgz", "-C", "/content/code"], check=True)
print("synced", sorted(os.listdir("/content/code/training")))
PY
if [ -n "${HG_SSH_KEY:-}" ]; then
  colab upload -s "$SESSION" "$TMP/extract.py" /content/extract_code.py </dev/null 2>&1 | grep -v '^\[colab\]' || true
  colab ssh -s "$SESSION" -i "$HG_SSH_KEY" -- python3 /content/extract_code.py </dev/null 2>&1 | grep -v '^\[colab\]'
else
  colab exec -s "$SESSION" -f "$TMP/extract.py" --timeout 300 </dev/null 2>&1 | grep -v '^\[colab\]'
fi
