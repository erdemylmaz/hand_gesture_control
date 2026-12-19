"""ONNX export and inspection, shared by the fixtures and the pilot runner.

Runs on Colab (imports Ultralytics lazily). The Mac only receives the resulting `.onnx` files.

- `has_one2one_head(model)`: True for YOLO26 and YOLOv10 (an NMS-free one-to-one head exists).
- `export_args(model, imgsz)`: the exact keyword arguments passed to `YOLO.export`. NMS-free models
  are exported end to end (`nms=False`: output `(batch, max_det, 6)` for detect, `(batch, max_det,
  6 + 3 * K)` for pose); classic heads keep the raw output (`(batch, 4 + nc [+ 3 * K], anchors)`) that
  needs NMS. Ultralytics 8.4 exports the one-to-many head unless `nms=False` is passed explicitly.
- `export_onnx(weights, out_path, imgsz)`: exports with dynamic batch/height/width and moves the file.
- `describe_onnx(path, sizes)`: input/output names and shapes, metadata map as onnxruntime reports it,
  and the output shapes of a real run at every size in `sizes` (proves the dynamic axes work).
"""

from __future__ import annotations

import os
import shutil
from typing import Any


def has_one2one_head(model: Any) -> bool:
    head = model.model.model[-1] if hasattr(model, "model") and hasattr(model.model, "model") else None
    return head is not None and getattr(head, "one2one_cv2", None) is not None


def export_args(model: Any, imgsz: int) -> dict:
    args = {"format": "onnx", "imgsz": imgsz, "dynamic": True, "simplify": True, "batch": 1}
    if has_one2one_head(model):
        args["nms"] = False  # NMS-free end-to-end output
    return args


def export_onnx(weights: str, out_path: str, imgsz: int) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    args = export_args(model, imgsz)
    produced = model.export(**args)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    shutil.move(str(produced), out_path)
    return args


def describe_onnx(path: str, sizes: tuple[int, ...] = (320, 416, 512, 640)) -> dict:
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta()
    info: dict = {
        "file": os.path.basename(path),
        "bytes": os.path.getsize(path),
        "inputs": [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in session.get_inputs()],
        "outputs": [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in session.get_outputs()],
        "metadata": dict(meta.custom_metadata_map),
        "run_shapes": {},
    }
    name = session.get_inputs()[0].name
    for size in sizes:
        try:
            outputs = session.run(None, {name: np.zeros((1, 3, size, size), dtype=np.float32)})
            info["run_shapes"][str(size)] = [list(o.shape) for o in outputs]
        except Exception as error:  # a static export fails here; record it instead of crashing
            info["run_shapes"][str(size)] = f"error: {type(error).__name__}: {error}"[:300]
    return info
