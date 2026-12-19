# Prepare a fresh Colab VM for the pilot runs: install the pinned stack and put the subset on local disk.
#
# Run on the VM:  python3 /content/code/training/colab/prepare_session.py  (or as a `colab exec -f` cell).
# With Drive mounted it restores /content/drive/MyDrive/hand-gesture/subset-v1-data.tar (written by
# hgc, verified against its marker). Without Drive it rebuilds the same subset from the manifest
# (/content/hg/subset-v1.json.gz, upload it first): annotations download, range fetch, labels.
import json
import os
import subprocess
import sys
import time

DRIVE = "/content/drive/MyDrive/hand-gesture"
HG = "/content/hg"
ANNOTATIONS_URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"


def run(command, **kwargs):
    print("+", command if isinstance(command, str) else " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


start = time.time()
os.makedirs(HG, exist_ok=True)
run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.249", "onnx", "onnxruntime", "onnxslim"])

marker_path = f"{DRIVE}/subset-v1-data.marker.json"
if os.path.isdir("/content/drive/MyDrive"):
    while not os.path.exists(marker_path):  # Drive sync can lag behind the writer
        print("waiting for the subset marker on Drive", flush=True)
        time.sleep(30)
    with open(marker_path) as handle:
        marker = json.load(handle)
    local_tar = f"{HG}/subset-v1-data.tar"
    if not (os.path.exists(local_tar) and os.path.getsize(local_tar) == marker["bytes"]):
        run(["cp", f"{DRIVE}/subset-v1-data.tar", local_tar + ".part"])
        os.replace(local_tar + ".part", local_tar)
    if os.path.getsize(local_tar) != marker["bytes"]:
        raise SystemExit(f"tar size {os.path.getsize(local_tar)} != marker {marker['bytes']}")
    run(["tar", "xf", local_tar, "-C", HG])
    os.remove(local_tar)
    run(["cp", f"{DRIVE}/subset-v1.json.gz", f"{HG}/subset-v1.json.gz"])
    expected = marker["files"]
    source = "drive"
else:
    print("Drive is not mounted: rebuilding the subset from the manifest and the dataset server", flush=True)
    if not os.path.exists(f"{HG}/subset-v1.json.gz"):
        raise SystemExit("upload training/manifests/subset-v1.json.gz to /content/hg/subset-v1.json.gz first")
    os.makedirs(f"{HG}/raw", exist_ok=True)
    if not os.path.isdir(f"{HG}/raw/annotations"):
        run(["curl", "-sS", "-L", "-o", f"{HG}/raw/annotations.zip", ANNOTATIONS_URL])
        run(["unzip", "-q", "-o", f"{HG}/raw/annotations.zip", "-d", f"{HG}/raw"])
        os.remove(f"{HG}/raw/annotations.zip")
    run([sys.executable, "-m", "training.subset", "fetch", "--manifest", f"{HG}/subset-v1.json.gz"], cwd="/content/code")
    run([sys.executable, "-m", "training.subset", "labels", "--manifest", f"{HG}/subset-v1.json.gz"], cwd="/content/code",
        stdout=subprocess.DEVNULL)
    expected = 360000
    source = "dataset server"

count = 0
for task in ("joints", "gestures", "hands"):
    for kind in ("images", "labels"):
        for split in ("train", "val", "test"):
            count += len(os.listdir(f"{HG}/data/{task}/{kind}/{split}"))
if count != expected:
    raise SystemExit(f"subset has {count} files, expected {expected}")
print(f"PREPARED from {source}: {count} files in {time.time() - start:.0f}s", flush=True)
