# Colab cell for a GPU VM of the full training: install the pinned stack, then restore full-v1 from Drive.
#
#   training/colab/prepare_bg.sh SESSION                     # full restore, in the background on the VM (use this)
#   HG_TRAIN_SHARDS=1 training/colab/prepare_bg.sh SESSION   # probe only
# A blocking `colab exec ... -f training/colab/prepare_full.py --timeout 0` works too, but can hang for good when
# the client loses its connection.
#
# Needs the code at /content/code (training/colab/sync_code.sh) and Drive mounted (it waits for the
# mount). The restore streams each shard listed in Drive hand-gesture/full-v1/marker.json through
# sha256 into tar, checks the image and label counts, writes /content/hg/full-v1/joints.yaml, and puts
# back the Ultralytics label caches an earlier VM saved. Running it again skips the shards already
# extracted, so a full restore after a probe restore only adds the missing shards.
# HG_DRIVE_DIR restores another build folder than Drive hand-gesture/full-v1.
import os
import subprocess
import sys
import time

start = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.249", "onnx", "onnxruntime", "onnxslim"],
               check=True)
command = [sys.executable, "-m", "training.full", "restore"]
if os.environ.get("HG_TRAIN_SHARDS"):
    command += ["--train-shards", os.environ["HG_TRAIN_SHARDS"]]
if os.environ.get("HG_DRIVE_DIR"):  # a second build, e.g. hand-gesture/full-v1-s512 made with --max-side 512
    command += ["--drive-dir", os.environ["HG_DRIVE_DIR"]]
print("+", " ".join(command), flush=True)
subprocess.run(command, cwd="/content/code", check=True)
print(f"PREPARED in {time.time() - start:.0f}s", flush=True)
