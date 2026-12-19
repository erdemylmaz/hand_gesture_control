#!/usr/bin/env bash
# First upload to a fresh Colab session: src/, benchmarks/images, training/ (with the subset manifest),
# models/hand_landmarker.task, plus any files given as extra arguments (ONNX models, the classifier
# .npz), unpacked at /content/hgc/repo. About 8 MB plus the extras (17 MB with one 9.4 MB ONNX and the
# classifier): on a slow link use it once per session and `remote.sh SESSION code` for code changes.
# Usage: benchmarks/images/colab/sync.sh [SESSION] [FILE ...]   (default session: hgc-eval)
set -euo pipefail
SESSION="${1:-hgc-eval}"
shift || true
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
(cd "$REPO" && COPYFILE_DISABLE=1 tar czf "$TMP/code.tgz" --no-xattrs --no-mac-metadata --exclude '__pycache__' \
  --exclude '*.pyc' src benchmarks/__init__.py benchmarks/images training models/hand_landmarker.task "$@")
printf '%s\n' 'import os' 'os.makedirs("/content/hgc/repo", exist_ok=True)' 'os.makedirs("/content/hgc/logs", exist_ok=True)' \
  | colab exec -s "$SESSION" --timeout 120 2>&1 | grep -v -e '^\[colab\]' -e '^$' || true
colab upload -s "$SESSION" "$TMP/code.tgz" /content/hgc/code.tgz </dev/null 2>&1 | grep -v -e '^\[colab\]' -e '^$' || true
OUT=$(printf '%s\n' 'import os, subprocess' \
  'os.makedirs("/content/hgc/repo", exist_ok=True)' \
  'r = subprocess.run(["tar", "xzf", "/content/hgc/code.tgz", "-C", "/content/hgc/repo"], capture_output=True, text=True)' \
  'print("synced" if r.returncode == 0 else "tar failed: " + r.stderr[-500:])' \
  | colab exec -s "$SESSION" --timeout 300 2>&1 | grep -v -e '^\[colab\]' -e '^$' || true)
echo "$OUT"
[[ "$OUT" == *"synced"* && "$OUT" != *"tar failed"* ]]
