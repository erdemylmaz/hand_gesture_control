# Colab cell (CPU session): install the evaluation stack and get the HaGRID annotations.
# Idempotent: safe to run again on the same VM or on a fresh one. Run with
#   colab exec -s hgc-eval --timeout 900 -f benchmarks/images/colab/setup_env.py
import os
import subprocess
import sys
import zipfile

DATA = "/content/data"
ANNOTATIONS_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/"
    "annotations_with_landmarks/annotations.zip"
)
# Same MediaPipe as the Mac's requirements.txt, so the baseline is the app's MediaPipe.
PACKAGES = ["mediapipe==1.2.0", "onnxruntime", "requests"]

os.makedirs(DATA, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)

archive = f"{DATA}/annotations.zip"
if not os.path.exists(f"{DATA}/annotations/test"):
    if not os.path.exists(archive) or not zipfile.is_zipfile(archive):
        subprocess.run(["curl", "-sS", "-L", "-C", "-", "-o", archive, ANNOTATIONS_URL], check=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(DATA, [n for n in z.namelist() if ".ipynb_checkpoints" not in n])

import mediapipe  # noqa: E402
import numpy  # noqa: E402
import onnxruntime  # noqa: E402

print("python", sys.version.split()[0], "mediapipe", mediapipe.__version__, "numpy", numpy.__version__,
      "onnxruntime", onnxruntime.__version__)
print("annotations", sorted(os.listdir(f"{DATA}/annotations")))
