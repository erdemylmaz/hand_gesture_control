# Colab cell: install the training stack and start the raw downloads in the background.
# Idempotent: safe to run again on the same VM or on a fresh one.
import os
import subprocess
import sys

ROOT = "/content/hg"
RAW = f"{ROOT}/raw"
BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2"
os.makedirs(RAW, exist_ok=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.249", "onnx", "onnxruntime", "onnxslim"],
    check=True,
)

downloads = {
    f"{RAW}/annotations.zip": f"{BASE}/annotations_with_landmarks/annotations.zip",
    f"{RAW}/YOLOv10n_hands.pt": f"{BASE}/models/YOLOv10n_hands.pt",
    f"{RAW}/YOLOv10n_gestures.pt": f"{BASE}/models/YOLOv10n_gestures.pt",
}
for dest, url in downloads.items():
    if os.path.exists(dest) and not os.path.exists(dest + ".part"):
        continue
    # curl -C - resumes a partial file; the .part marker is removed only on success.
    cmd = f"touch {dest}.part && curl -sS -L -C - -o {dest} {url} && rm -f {dest}.part"
    subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=open(f"{dest}.log", "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

import ultralytics  # noqa: E402

print("ultralytics", ultralytics.__version__)
