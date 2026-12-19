# Colab cell: export the layout fixtures and the HaGRID authors' models to ONNX.
# Writes /content/hg/export/fixtures/{dev,weights}/*.onnx and fixtures.json (descriptions).
import json
import os
import sys
import traceback

sys.path.insert(0, "/content/code")
import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from training.export import describe_onnx, export_args, has_one2one_head  # noqa: E402

OUT = "/content/hg/export/fixtures"
os.makedirs(f"{OUT}/dev", exist_ok=True)
os.makedirs(f"{OUT}/weights", exist_ok=True)
os.makedirs("/content/hg/pretrained", exist_ok=True)
os.chdir("/content/hg/pretrained")

# Inspect the authors' checkpoints first (untrusted pickles: opened here on Colab only).
for path in ("/content/hg/raw/YOLOv10n_gestures.pt", "/content/hg/raw/YOLOv10n_hands.pt"):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        keys = list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt).__name__
        print("CKPT", os.path.basename(path), "keys:", keys)
        if isinstance(ckpt, dict):
            print("  version:", ckpt.get("version"), "date:", ckpt.get("date"))
            print("  train_args:", {k: ckpt.get("train_args", {}).get(k) for k in ("imgsz", "epochs", "data", "model", "batch")})
            model = ckpt.get("model") or ckpt.get("ema")
            print("  model:", type(model).__module__, type(model).__name__, "names:", getattr(model, "names", None))
    except Exception:
        print("CKPT LOAD FAILED", path)
        traceback.print_exc()

jobs = [
    ("yolo26n-pose.pt", "dev/yolo26n-pose-coco.onnx"),
    ("yolo11n-pose.pt", "dev/yolo11n-pose-coco.onnx"),
    ("/content/hg/raw/YOLOv10n_gestures.pt", "weights/gestures-hagrid-yolov10n.onnx"),
    ("/content/hg/raw/YOLOv10n_hands.pt", "weights/hands-hagrid-yolov10n.onnx"),
]
results = {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "files": {}}
for weights, rel in jobs:
    out_path = f"{OUT}/{rel}"
    try:
        model = YOLO(weights)
        imgsz = int((model.ckpt or {}).get("train_args", {}).get("imgsz") or 640) if hasattr(model, "ckpt") else 640
        args = export_args(model, imgsz)
        print("EXPORT", weights, args, "one2one:", has_one2one_head(model), "task:", model.task)
        produced = model.export(**args)
        os.replace(str(produced), out_path)
        info = describe_onnx(out_path)
        info.update({"source": os.path.basename(weights), "export_args": args, "task": model.task})
        results["files"][rel] = info
        print("OK", rel, info["bytes"], info["outputs"], info["run_shapes"])
    except Exception:
        results["files"][rel] = {"error": traceback.format_exc()[-2000:]}
        print("FAILED", rel)
        traceback.print_exc()

with open(f"{OUT}/fixtures.json", "w") as handle:
    json.dump(results, handle, indent=1)
print("WROTE", f"{OUT}/fixtures.json")
