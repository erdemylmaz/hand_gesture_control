"""Pre- and post-processing for Ultralytics YOLO models exported to ONNX.

Numpy and OpenCV only. The model is anything with the small `InferenceModel`
interface, which `onnx_session.OnnxModel` implements. Two output layouts exist,
and the layout is read from the output's shape, never assumed from the model name:

- end-to-end (YOLO26, YOLOv10, or any export with NMS built in): `(1, N, 6 + K*D)`,
  one row per object: x1, y1, x2, y2, score, class, then K keypoints of D values;
- classic (YOLO11, YOLOv8): `(1, 4 + C + K*D, A)`, one column per anchor: cx, cy, w,
  h, C class scores, then the keypoints. These need the class maximum and NMS.

Both give input-image pixels. A keypoint is x, y and, when D is 3, a visibility
score in 0..1. Ultralytics writes what decoding needs (class names, keypoint shape,
image size, stride) into the ONNX metadata as Python literals.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import cv2
import numpy as np

PAD_VALUE = 114  # Ultralytics' letterbox grey.
DEFAULT_IMGSZ = 640
DEFAULT_STRIDE = 32
DEFAULT_IOU = 0.7  # Ultralytics' NMS default.
DEFAULT_MAX_DET = 300
HEAD_STRIDES = (8, 16, 32)  # Detection heads of a classic model; they set its anchor count.


class InferenceModel(Protocol):
    """One loaded network: an NCHW float input and its outputs."""

    input_shape: tuple[int | None, ...]  # None where a dimension is dynamic.
    metadata: Mapping[str, str]

    def run(self, blob: np.ndarray) -> list[np.ndarray]: ...

    def close(self) -> None: ...


class OutputLayout(Enum):
    END_TO_END = "end-to-end"
    CLASSIC = "classic"


@dataclass(frozen=True)
class YoloInfo:
    """What the exporter wrote into the model's metadata, as decoding needs it."""

    names: tuple[str, ...]  # Class names by class index.
    kpt_shape: tuple[int, int] | None  # (keypoints, values per keypoint) of a pose model.
    imgsz: tuple[int, int] | None  # (height, width) the model was exported at.
    stride: int = DEFAULT_STRIDE
    task: str | None = None
    end2end: bool | None = None  # Written by newer exporters only.

    @property
    def num_classes(self) -> int:
        return len(self.names)

    @property
    def keypoint_values(self) -> int:
        return 0 if self.kpt_shape is None else self.kpt_shape[0] * self.kpt_shape[1]


def parse_metadata(metadata: Mapping[str, str]) -> YoloInfo:
    """Read an Ultralytics export's metadata. Raises ValueError if it cannot be decoded with."""
    names = _literal(metadata, "names")
    if isinstance(names, dict):
        if sorted(names) != list(range(len(names))):
            raise ValueError(f"metadata names must be indexed 0..n-1, got keys {sorted(names)}")
        names = [names[index] for index in range(len(names))]
    if not (isinstance(names, (list, tuple)) and names and all(isinstance(n, str) for n in names)):
        raise ValueError(f"metadata has no usable class names: {metadata.get('names')!r}")

    kpt_shape = _literal(metadata, "kpt_shape")
    if kpt_shape is not None:
        if not _ints(kpt_shape, 2) or kpt_shape[0] < 1 or kpt_shape[1] not in (2, 3):
            raise ValueError(f"metadata kpt_shape must be [keypoints, 2 or 3], got {kpt_shape!r}")
        kpt_shape = (kpt_shape[0], kpt_shape[1])

    imgsz = _literal(metadata, "imgsz")
    if isinstance(imgsz, int):
        imgsz = [imgsz, imgsz]
    if imgsz is not None:
        if not _ints(imgsz, 2) or min(imgsz) < 1:
            raise ValueError(f"metadata imgsz must be [height, width], got {imgsz!r}")
        imgsz = (imgsz[0], imgsz[1])

    stride = _literal(metadata, "stride")
    if stride is None:
        stride = DEFAULT_STRIDE
    elif not isinstance(stride, int) or stride < 1:
        raise ValueError(f"metadata stride must be a positive integer, got {stride!r}")

    end2end = _literal(metadata, "end2end")
    if end2end is not None and not isinstance(end2end, bool):
        raise ValueError(f"metadata end2end must be True or False, got {end2end!r}")
    return YoloInfo(tuple(names), kpt_shape, imgsz, stride, metadata.get("task"), end2end)


def _literal(metadata: Mapping[str, str], key: str) -> object:
    raw = metadata.get(key)
    if raw is None:
        return None
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError) as error:
        raise ValueError(f"metadata {key!r} is not a Python literal: {raw!r}") from error


def _ints(value: object, length: int) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == length
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    )


def classic_anchor_count(input_height: int, input_width: int) -> int:
    return sum((input_height // s) * (input_width // s) for s in HEAD_STRIDES)


def detect_layout(
    shape: tuple[int, ...], info: YoloInfo, input_hw: tuple[int, int]
) -> OutputLayout:
    """Tell the layouts apart by which axis carries the per-object values."""
    if len(shape) != 3 or shape[0] != 1:
        raise ValueError(f"expected a (1, rows, columns) output, got shape {tuple(shape)}")
    end_to_end = shape[2] == 6 + info.keypoint_values
    classic = shape[1] == 4 + info.num_classes + info.keypoint_values
    if end_to_end and classic:  # Only when the row count happens to equal the channel count.
        if info.end2end is not None:
            return OutputLayout.END_TO_END if info.end2end else OutputLayout.CLASSIC
        classic = shape[2] == classic_anchor_count(*input_hw)
        end_to_end = not classic
    if end_to_end:
        return OutputLayout.END_TO_END
    if classic:
        return OutputLayout.CLASSIC
    raise ValueError(
        f"output shape {tuple(shape)} fits neither YOLO layout for {info.num_classes} classes "
        f"and keypoints {info.kpt_shape}"
    )


@dataclass(frozen=True)
class Detections:
    """Objects, best score first: boxes as x1, y1, x2, y2 and keypoints as (K, D) each.

    `decode` returns input-image pixels; `YoloModel.predict` returns coordinates
    normalized to the original frame. Keypoint visibility (D = 3) is never rescaled.
    """

    boxes: np.ndarray  # (N, 4) float32
    scores: np.ndarray  # (N,) float32
    classes: np.ndarray  # (N,) int64
    keypoints: np.ndarray  # (N, K, D) float32; K is 0 for a detection model.

    def __len__(self) -> int:
        return len(self.scores)


def decode(
    output: np.ndarray,
    layout: OutputLayout,
    info: YoloInfo,
    conf: float,
    iou: float = DEFAULT_IOU,
    max_det: int = DEFAULT_MAX_DET,
) -> Detections:
    """Filter by score and remove overlapping boxes, whatever their class.

    NMS is class-agnostic because every box is one hand: a gesture detector must not
    report the same hand twice under two labels. End-to-end rows get the same pass,
    which only removes such second-class rows (their top-k may repeat an anchor).
    """
    rows = np.asarray(output, dtype=np.float32)[0]
    num_classes, kpt_values = info.num_classes, info.keypoint_values
    if layout is OutputLayout.CLASSIC:
        rows = rows.T
        class_scores = rows[:, 4 : 4 + num_classes]
        classes = class_scores.argmax(axis=1)
        scores = class_scores[np.arange(len(rows)), classes]
        keep = scores >= conf
        rows, classes, scores = rows[keep], classes[keep], scores[keep]
        boxes = _xywh_to_xyxy(rows[:, :4])
        keypoints = rows[:, 4 + num_classes : 4 + num_classes + kpt_values]
    else:
        scores = rows[:, 4]
        classes = np.rint(rows[:, 5]).astype(np.int64, copy=False)
        keep = (scores >= conf) & (classes >= 0) & (classes < num_classes)
        rows, classes, scores = rows[keep], classes[keep], scores[keep]
        boxes = rows[:, :4]
        keypoints = rows[:, 6 : 6 + kpt_values]
    order = nms(boxes, scores, iou, max_det)
    kpt_shape = info.kpt_shape or (0, 3)
    return Detections(
        np.ascontiguousarray(boxes[order], dtype=np.float32),
        np.ascontiguousarray(scores[order], dtype=np.float32),
        classes[order].astype(np.int64, copy=False),
        np.ascontiguousarray(keypoints[order], dtype=np.float32).reshape(len(order), *kpt_shape),
    )


def _xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    half = xywh[:, 2:4] / 2
    return np.concatenate((xywh[:, :2] - half, xywh[:, :2] + half), axis=1)


def nms(
    boxes: np.ndarray, scores: np.ndarray, iou: float, max_det: int = DEFAULT_MAX_DET
) -> np.ndarray:
    """Greedy non-maximum suppression; returns kept indices, best score first."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = (boxes[:, i] for i in range(4))
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep: list[int] = []
    while order.size and len(keep) < max_det:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        width = np.clip(np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest]), 0, None)
        height = np.clip(np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest]), 0, None)
        overlap = width * height
        union = areas[best] + areas[rest] - overlap
        ratio = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
        order = rest[ratio <= iou]
    return np.asarray(keep, dtype=np.intp)


@dataclass(frozen=True)
class Letterbox:
    """How a frame was fitted into the model input: resized, then padded around."""

    image_width: int
    image_height: int
    resized_width: int
    resized_height: int
    pad_x: int  # Left padding, input pixels.
    pad_y: int  # Top padding.

    def to_normalized(self, xy: np.ndarray) -> np.ndarray:
        """Input-pixel points, shape (..., 2), to coordinates normalized to the frame."""
        xy = np.asarray(xy, dtype=np.float64)
        out = np.empty(xy.shape, dtype=np.float32)
        out[..., 0] = (xy[..., 0] - self.pad_x) / self.resized_width
        out[..., 1] = (xy[..., 1] - self.pad_y) / self.resized_height
        return out

    def to_input(self, xy: np.ndarray) -> np.ndarray:
        """The inverse of `to_normalized`."""
        xy = np.asarray(xy, dtype=np.float64)
        out = np.empty(xy.shape, dtype=np.float32)
        out[..., 0] = xy[..., 0] * self.resized_width + self.pad_x
        out[..., 1] = xy[..., 1] * self.resized_height + self.pad_y
        return out


def letterbox(image_bgr: np.ndarray, input_hw: tuple[int, int]) -> tuple[np.ndarray, Letterbox]:
    """Fit a BGR uint8 frame into `input_hw` keeping its shape; return the 1x3xHxW RGB blob in 0..1.

    The scale per axis is the resized size over the frame size, so mapping back is
    exact even where rounding made the two axes differ by a fraction of a pixel.
    """
    height, width = image_bgr.shape[:2]
    input_height, input_width = input_hw
    ratio = min(input_height / height, input_width / width)
    resized_width = min(input_width, max(1, round(width * ratio)))
    resized_height = min(input_height, max(1, round(height * ratio)))
    if (resized_width, resized_height) != (width, height):
        image_bgr = cv2.resize(
            image_bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
    pad_x = (input_width - resized_width) // 2
    pad_y = (input_height - resized_height) // 2
    canvas = np.full((input_height, input_width, 3), PAD_VALUE, dtype=np.uint8)
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = image_bgr
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    blob *= 1 / 255
    return blob, Letterbox(width, height, resized_width, resized_height, pad_x, pad_y)


class YoloModel:
    """One YOLO model end to end: letterbox, inference, decode, map back to the frame.

    A static input size comes from the model. A dynamic one fits the frame's longer
    side to `imgsz` (default: the exported size) and pads the other side only up to
    a stride multiple, as Ultralytics' own predictor does. One warm-up run at load
    reads the output layout, so a model that cannot be decoded fails here and never
    on a frame.
    """

    def __init__(
        self,
        model: InferenceModel,
        conf: float = 0.25,
        iou: float = DEFAULT_IOU,
        max_det: int = DEFAULT_MAX_DET,
        imgsz: int | None = None,
    ) -> None:
        if not 0 <= conf <= 1 or not 0 <= iou <= 1:
            raise ValueError(f"conf and iou must be in [0, 1], got {conf} and {iou}")
        if max_det < 1:
            raise ValueError(f"max_det must be at least 1, got {max_det}")
        self._model = model
        self.info = parse_metadata(model.metadata)
        self.conf, self.iou, self.max_det = conf, iou, max_det
        shape = tuple(model.input_shape)
        if len(shape) != 4 or shape[1] not in (3, None):
            raise ValueError(f"expected an NCHW input with 3 channels, got {shape}")
        stride = self.info.stride
        if shape[2] is not None and shape[3] is not None:
            self._static_hw: tuple[int, int] | None = (shape[2], shape[3])
            if imgsz is not None and (imgsz, imgsz) != self._static_hw:
                raise ValueError(
                    f"the model's input is fixed at {self._static_hw}; imgsz {imgsz} cannot apply"
                )
            target = self._static_hw
        else:
            self._static_hw = None
            sides = (imgsz, imgsz) if imgsz is not None else self.info.imgsz or (DEFAULT_IMGSZ,) * 2
            target = tuple(math.ceil(side / stride) * stride for side in sides)
        self._target_hw: tuple[int, int] = (target[0], target[1])
        warm_up, _ = letterbox(np.full((*self._target_hw, 3), PAD_VALUE, np.uint8), self._target_hw)
        self.layout = detect_layout(self._first_output(warm_up).shape, self.info, self._target_hw)

    def input_size(self, image_height: int, image_width: int) -> tuple[int, int]:
        """The (height, width) a frame of this size is fed at."""
        if self._static_hw is not None:
            return self._static_hw
        target_height, target_width = self._target_hw
        ratio = min(target_height / image_height, target_width / image_width)
        stride = self.info.stride
        return (
            min(target_height, math.ceil(round(image_height * ratio) / stride) * stride),
            min(target_width, math.ceil(round(image_width * ratio) / stride) * stride),
        )

    def predict(self, image_bgr: np.ndarray) -> Detections:
        """Detections normalized to the frame: boxes clipped to it, keypoints not."""
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
            raise ValueError(
                f"expected an HxWx3 uint8 BGR image, got {image_bgr.shape} {image_bgr.dtype}"
            )
        blob, fit = letterbox(image_bgr, self.input_size(*image_bgr.shape[:2]))
        output = self._first_output(blob)
        found = decode(output, self.layout, self.info, self.conf, self.iou, self.max_det)
        boxes = np.clip(fit.to_normalized(found.boxes.reshape(-1, 2, 2)).reshape(-1, 4), 0.0, 1.0)
        keypoints = found.keypoints.copy()
        keypoints[..., :2] = fit.to_normalized(found.keypoints[..., :2])
        return Detections(boxes, found.scores, found.classes, keypoints)

    def close(self) -> None:
        self._model.close()

    def _first_output(self, blob: np.ndarray) -> np.ndarray:
        outputs = self._model.run(blob)
        if not outputs:
            raise ValueError("the model returned no outputs")
        return outputs[0]
