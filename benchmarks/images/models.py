"""The models the image benchmark runs, each turning one BGR image into a `Prediction`.

- `MediaPipeStill`: the MediaPipe Hand Landmarker (the app's "API" baseline) in IMAGE mode
  with `num_hands=2`. The app runs VIDEO mode, whose tracking would carry a hand from one
  unrelated still into the next; IMAGE mode runs the palm detector on every image. The
  Tasks API reports no box score, so this model has no AP: it is measured at several
  `min_hand_detection_confidence` values instead. Its box is built from its joints at
  scoring time (see `metrics.landmark_box`), so the cache stores the joints only.
- `OnnxGestures` / `OnnxJoints`: ONNX models through the app's own backends
  (`src.vision.backends`), so the benchmark measures the app's pre- and post-processing.
  They run at a very low score threshold (`LOW_CONF`), keeping up to `MAX_DET` boxes per
  image, so AP can be computed; every operating point is a threshold on the cached scores.

`open_model(path_or_name, ...)` picks the adapter from the file name: `gestures-*.onnx`
(box + gesture class), `hands-*.onnx` (box only, class ignored), `joints-*.onnx` (box +
21 keypoints), or `mediapipe`.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from benchmarks.images.cache import Prediction
from benchmarks.images.metrics import landmark_box

LOW_CONF = 0.001  # As Ultralytics' validator uses for mAP.
MAX_DET = 100  # As COCO's evaluation keeps per image.
MEDIAPIPE_PRESENCE = 0.5  # The app's min_hand_presence_confidence; held fixed in the sweep.
MEDIAPIPE_NUM_HANDS = 2


class MediaPipeStill:
    kind = "api"

    def __init__(
        self,
        model_path: str | Path,
        min_detection_confidence: float,
        min_presence_confidence: float = MEDIAPIPE_PRESENCE,
        num_hands: int = MEDIAPIPE_NUM_HANDS,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

        self._mp = mp
        self.settings = {
            "running_mode": "IMAGE",
            "num_hands": num_hands,
            "min_hand_detection_confidence": min_detection_confidence,
            "min_hand_presence_confidence": min_presence_confidence,
            "delegate": "CPU",
            "model_file": os.path.basename(str(model_path)),
        }
        self.names: list[str] = []
        self._landmarker = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path), delegate=BaseOptions.Delegate.CPU),
                running_mode=RunningMode.IMAGE,
                num_hands=num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
            )
        )

    def predict(self, image_bgr: np.ndarray) -> Prediction:
        import cv2

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        raw = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        keypoints = np.array([[(p.x, p.y) for p in hand] for hand in raw.hand_landmarks], np.float32).reshape(-1, 21, 2)
        world = np.array([[(p.x, p.y, p.z) for p in hand] for hand in raw.hand_world_landmarks], np.float32)
        handedness = tuple(c[0].category_name for c in raw.handedness)
        return Prediction(
            boxes=landmark_box(keypoints) if len(keypoints) else np.zeros((0, 4)),
            keypoints=keypoints,
            world=world.reshape(-1, 21, 3),
            handedness=handedness,
        )

    def close(self) -> None:
        self._landmarker.close()


class OnnxGestures:
    """A gesture detector (`class_labels=True`) or a hand detector (False) via the app backend."""

    def __init__(self, model_path: str | Path, class_labels: bool, conf: float = LOW_CONF,
                 max_det: int = MAX_DET, threads: int = 0) -> None:
        from src.vision.backends.gestures_onnx import GesturesOnnxBackend

        self.kind = "gestures" if class_labels else "hands"
        self.backend = GesturesOnnxBackend(model_path, conf=conf, max_hands=max_det, class_labels=class_labels,
                                           threads=threads)
        self.names = list(self.backend.names) if class_labels else ["hand"]
        self._index = {name: i for i, name in enumerate(self.names)}
        self.settings = {"conf": conf, "max_det": max_det, "class_labels": class_labels,
                         "nms": "class-agnostic, IoU 0.7 (app backend)", "model_file": os.path.basename(str(model_path))}

    def predict(self, image_bgr: np.ndarray) -> Prediction:
        result = self.backend.detect(image_bgr)
        boxes = np.array([[b.x, b.y, b.x + b.width, b.y + b.height] for b in result.boxes], np.float32)
        return Prediction(
            boxes=boxes.reshape(-1, 4),
            scores=np.array([b.score for b in result.boxes], np.float32),
            classes=np.array([self._index[b.label] if b.label is not None else 0 for b in result.boxes], np.int64),
        )

    def close(self) -> None:
        self.backend.close()


class OnnxJoints:
    """Our joint extractor (box + 21 keypoints) via the app backend; its hands carry flat world joints."""

    kind = "joints"

    def __init__(self, model_path: str | Path, conf: float = LOW_CONF, max_det: int = MAX_DET, threads: int = 0) -> None:
        from src.vision.backends.joints_onnx import JointsOnnxBackend

        self.backend = JointsOnnxBackend(model_path, conf=conf, max_hands=max_det, threads=threads)
        self.names = ["hand"]
        self.settings = {"conf": conf, "max_det": max_det, "keypoint_policy": "keep (app default)",
                         "model_file": os.path.basename(str(model_path))}

    def predict(self, image_bgr: np.ndarray) -> Prediction:
        result = self.backend.detect(image_bgr)
        boxes = np.array([[b.x, b.y, b.x + b.width, b.y + b.height] for b in result.boxes], np.float32)
        return Prediction(
            boxes=boxes.reshape(-1, 4),
            scores=np.array([b.score for b in result.boxes], np.float32),
            keypoints=np.array([[(p.x, p.y) for p in h.landmarks] for h in result.hands], np.float32).reshape(-1, 21, 2),
            world=np.array([[tuple(p) for p in h.world_landmarks] for h in result.hands], np.float32).reshape(-1, 21, 3),
            handedness=tuple(h.handedness for h in result.hands),
        )

    def close(self) -> None:
        self.backend.close()


def model_name(path: str) -> str:
    return "mediapipe" if path == "mediapipe" else Path(path).stem


def open_model(path: str, mediapipe_task: str | None = None, min_detection_confidence: float = 0.5,
               threads: int = 0):
    """The adapter for `path` (an ONNX file named by role) or the string "mediapipe"."""
    if path == "mediapipe":
        if mediapipe_task is None:
            raise ValueError("mediapipe needs the hand_landmarker.task path")
        return MediaPipeStill(mediapipe_task, min_detection_confidence)
    stem = Path(path).stem
    if stem.startswith("gestures-"):
        return OnnxGestures(path, class_labels=True, threads=threads)
    if stem.startswith("hands-"):
        return OnnxGestures(path, class_labels=False, threads=threads)
    if stem.startswith("joints-"):
        return OnnxJoints(path, threads=threads)
    raise ValueError(f"cannot tell the model's role from {path!r}: name it gestures-*, hands-* or joints-*")
