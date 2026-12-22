"""Our joint extractor: a YOLO pose model (hand box and 21 keypoints) run with onnxruntime.

The model is 2D, so each hand's `world_landmarks` are a flat estimate built from the
image joints (`world_estimated=True`): distance ratios and in-plane angles hold, depth
does not. It predicts no handedness either. The label is chosen so that
`geometry.palm_normal` points at the camera, which assumes the palm faces the camera;
a hand showing its back gets the other hand's label, and anything that checks which
way the palm faces cannot tell the two apart.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path

import numpy as np

from src.vision.backends.onnx_session import CPU, OnnxModel
from src.vision.backends.yolo_decode import DEFAULT_IOU, InferenceModel, YoloModel
from src.vision.detector import (
    NUM_LANDMARKS,
    DetectionResult,
    Hand,
    HandBox,
    HandLandmark,
    Landmark,
    MonotonicTimestamp,
)
from src.vision.geometry import palm_normal

PALM_WIDTH_M = 0.08  # Index MCP to pinky MCP of the flat estimate.
# Longer side of a hand box, about 2.5 palm widths; sets the scale when the palm width
# cannot, i.e. when it is below MIN_PALM_FRACTION of that side (palm edge-on, joints collapsed).
HAND_BOX_SIDE_M = 0.2
MIN_PALM_FRACTION = 0.05


class KeypointPolicy(Enum):
    """What a hand's keypoint confidences decide. A model without them counts as fully confident."""

    KEEP = "keep"  # Every detected hand is kept, like MediaPipe, which always gives 21 joints.
    MEAN = "mean"  # A hand whose mean keypoint confidence is below the minimum is dropped.
    ALL = "all"  # A hand with any keypoint below the minimum is dropped.


def flat_world_landmarks(
    points: np.ndarray, aspect_ratio: float, box: HandBox | None = None
) -> tuple[Landmark, ...]:
    """Metric-looking landmarks from 21 image joints normalized to width and height.

    x is multiplied by `aspect_ratio` so both axes share a scale, the joints' centroid
    becomes the origin, z is 0, and the hand is scaled to a PALM_WIDTH_M palm, or to a
    HAND_BOX_SIDE_M box when the palm is degenerate. Axes stay MediaPipe's: +x right, +y down.
    """
    xy = np.asarray(points, dtype=np.float64)[:, :2].copy()
    xy[:, 0] *= aspect_ratio
    xy -= xy.mean(axis=0)
    palm = math.dist(xy[HandLandmark.INDEX_FINGER_MCP], xy[HandLandmark.PINKY_MCP])
    box_side = 0.0 if box is None else max(box.width * aspect_ratio, box.height)
    if palm > 0 and palm >= MIN_PALM_FRACTION * box_side:
        scale = PALM_WIDTH_M / palm
    elif box_side > 0:
        scale = HAND_BOX_SIDE_M / box_side
    else:
        scale = 0.0
    xy *= scale
    return tuple(Landmark(float(x), float(y), 0.0) for x, y in xy)


def palm_facing_handedness(world_landmarks: tuple[Landmark, ...]) -> str:
    """The label for which `palm_normal` points at the camera; "Left" if there is no normal.

    "Left" is the user's right hand in the app's mirrored stream, the common case.
    """
    return "Right" if palm_normal(world_landmarks, "Right").z < 0 else "Left"


class JointsOnnxBackend:
    """`HandBackend` for a pose model with 21 keypoints. Hands and `boxes` are best score first."""

    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.25,
        iou: float = DEFAULT_IOU,
        max_hands: int = 1,
        keypoint_policy: str = KeypointPolicy.KEEP.value,
        min_keypoint_confidence: float = 0.5,
        min_tip_confidence: float | None = None,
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
        self.keypoint_policy = KeypointPolicy(keypoint_policy)
        self.min_keypoint_confidence = min_keypoint_confidence
        # Joints below this confidence are passed on as `Hand.uncertain_landmarks`; None: none.
        self.min_tip_confidence = min_tip_confidence
        self._clock = clock
        self._timestamps = MonotonicTimestamp()
        pinned = None if input_hw is None else tuple(input_hw)
        model = open_model(model_path, provider=provider, threads=threads, input_hw=pinned)
        try:
            self._yolo: YoloModel | None = YoloModel(model, conf=conf, iou=iou, imgsz=imgsz)
            kpt_shape = self._yolo.info.kpt_shape
            if kpt_shape is None or kpt_shape[0] != NUM_LANDMARKS:
                raise ValueError(
                    f"{model_path}: expected a pose model with {NUM_LANDMARKS} keypoints, "
                    f"got keypoint shape {kpt_shape}"
                )
        except BaseException:
            model.close()
            raise

    def detect(self, image_bgr: np.ndarray, timestamp_ms: int | None = None) -> DetectionResult:
        if self._yolo is None:
            raise RuntimeError("backend is closed")
        found = self._yolo.predict(image_bgr)
        if timestamp_ms is None:
            timestamp_ms = int(self._clock() * 1000)
        timestamp_ms = self._timestamps.next(timestamp_ms)
        height, width = image_bgr.shape[:2]
        aspect_ratio = width / height
        hands: list[Hand] = []
        boxes: list[HandBox] = []
        detections = zip(found.boxes, found.scores, found.keypoints, strict=True)
        for (x1, y1, x2, y2), score, keypoints in detections:
            if len(hands) == self.max_hands:
                break
            if not self._confident(keypoints):
                continue
            box = HandBox(float(x1), float(y1), float(x2 - x1), float(y2 - y1), float(score))
            world = flat_world_landmarks(keypoints, aspect_ratio, box)
            image = tuple(Landmark(float(x), float(y), 0.0) for x, y in keypoints[:, :2])
            handedness = palm_facing_handedness(world)
            hands.append(Hand(image, world, handedness, 0.0, world_estimated=True,
                              uncertain_landmarks=self._uncertain(keypoints)))
            boxes.append(box)
        return DetectionResult(timestamp_ms, width, height, tuple(hands), tuple(boxes))

    def close(self) -> None:
        if self._yolo is not None:
            self._yolo.close()
            self._yolo = None

    def __enter__(self) -> JointsOnnxBackend:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _uncertain(self, keypoints: np.ndarray) -> frozenset[int]:
        if self.min_tip_confidence is None or keypoints.shape[1] < 3:
            return frozenset()
        return frozenset(int(i) for i in np.flatnonzero(keypoints[:, 2] < self.min_tip_confidence))

    def _confident(self, keypoints: np.ndarray) -> bool:
        if self.keypoint_policy is KeypointPolicy.KEEP or keypoints.shape[1] < 3:
            return True
        confidence = keypoints[:, 2]
        if self.keypoint_policy is KeypointPolicy.MEAN:
            return float(confidence.mean()) >= self.min_keypoint_confidence
        return bool((confidence >= self.min_keypoint_confidence).all())
