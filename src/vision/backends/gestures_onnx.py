"""A YOLO gesture detector (hand box and gesture class, no joints) run with onnxruntime.

Class names come from the model's own metadata, never from a list of ours, because
models order the same HaGRID classes differently.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from src.vision.backends.onnx_session import CPU, OnnxModel
from src.vision.backends.yolo_decode import DEFAULT_IOU, InferenceModel, YoloModel
from src.vision.detector import DetectionResult, HandBox, MonotonicTimestamp


class GesturesOnnxBackend:
    """`HandBackend` whose results have `boxes`, labelled with the class name, and no hands.

    `class_labels=False` leaves every label None, for a hand detector trained with one
    class whose metadata still lists many (the HaGRID authors' hand model is one).
    """

    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.25,
        iou: float = DEFAULT_IOU,
        max_hands: int = 1,
        class_labels: bool = True,
        imgsz: int | None = None,
        provider: str = CPU,
        threads: int = 0,
        input_hw: Sequence[int] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        open_model: Callable[..., InferenceModel] = OnnxModel,
    ) -> None:
        if max_hands < 1:
            raise ValueError(f"max_hands must be at least 1, got {max_hands}")
        self.max_hands = max_hands
        self.class_labels = class_labels
        self._clock = clock
        self._timestamps = MonotonicTimestamp()
        pinned = None if input_hw is None else tuple(input_hw)
        model = open_model(model_path, provider=provider, threads=threads, input_hw=pinned)
        try:
            self._yolo: YoloModel | None = YoloModel(
                model, conf=conf, iou=iou, max_det=max_hands, imgsz=imgsz
            )
        except BaseException:
            model.close()
            raise
        self.names: tuple[str, ...] = self._yolo.info.names

    def detect(self, image_bgr: np.ndarray, timestamp_ms: int | None = None) -> DetectionResult:
        if self._yolo is None:
            raise RuntimeError("backend is closed")
        found = self._yolo.predict(image_bgr)
        if timestamp_ms is None:
            timestamp_ms = int(self._clock() * 1000)
        timestamp_ms = self._timestamps.next(timestamp_ms)
        height, width = image_bgr.shape[:2]
        detections = zip(found.boxes, found.scores, found.classes, strict=True)
        boxes = tuple(
            HandBox(
                float(x1),
                float(y1),
                float(x2 - x1),
                float(y2 - y1),
                float(score),
                self.names[label] if self.class_labels else None,
            )
            for (x1, y1, x2, y2), score, label in detections
        )
        return DetectionResult(timestamp_ms, width, height, (), boxes)

    def close(self) -> None:
        if self._yolo is not None:
            self._yolo.close()
            self._yolo = None

    def __enter__(self) -> GesturesOnnxBackend:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
