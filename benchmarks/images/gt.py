"""Ground truth of the image benchmark: HaGRID hands of the subset's images, as arrays.

Annotation parsing is `training.hagrid` (shared with the label writers). This module turns
one image's annotation into boxes, labels and joints, and repairs one defect of the source:
in about 1% of two-hand images the `hand_landmarks` list is in the other order than `bboxes`
(the joints of hand 0 lie in the box of hand 1). `realign_landmarks` puts each joint set on
the box that contains it, only when that is clearly better than the given order.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from benchmarks.images.metrics import xywh_to_xyxy

NUM_JOINTS = 21
# A different order is used only if it puts this many more joints (as a fraction of one
# hand's 21) inside their boxes, summed over the hands, than the given order does.
REALIGN_MARGIN = 0.5


@dataclass(frozen=True)
class ImageGT:
    id: str
    gesture: str  # The image's gesture folder; hands carry their own labels.
    user_id: str
    boxes: np.ndarray  # (N, 4) x1, y1, x2, y2 normalized, clipped to the image
    labels: tuple[str, ...]  # (N,) HaGRID class of each hand, "no_gesture" included
    landmarks: np.ndarray  # (N, 21, 2) normalized; NaN for a hand MediaPipe did not annotate
    width: int  # Image size in pixels (as decoded); 0 if unknown
    height: int
    realigned: bool = False  # True if `realign_landmarks` changed the joint order
    # HaGRID's `united_bbox` / `united_label`: one box around both hands of a two-handed gesture.
    united_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    united_labels: tuple[str, ...] = ()

    @property
    def has_landmarks(self) -> np.ndarray:
        return ~np.isnan(self.landmarks).any(axis=(1, 2))


def containment(points: np.ndarray, box_xywh: Sequence[float]) -> float:
    """Fraction of the joints inside a normalized [x, y, w, h] box."""
    x, y, w, h = box_xywh
    p = np.asarray(points, dtype=np.float64)
    inside = (p[:, 0] >= x) & (p[:, 0] <= x + w) & (p[:, 1] >= y) & (p[:, 1] <= y + h)
    return float(inside.mean())


def realign_landmarks(
    boxes_xywh: Sequence[Sequence[float]], landmarks: Sequence[Sequence | None]
) -> tuple[list[np.ndarray | None], bool]:
    """Assign each joint set to a box so that the most joints fall inside their boxes.

    `landmarks[i]` is the joint set listed for box i, or None. The given order is kept
    unless another one-to-one assignment beats it by `REALIGN_MARGIN`. Returns the joint
    sets in box order and whether the order changed.
    """
    sets = [None if lm is None or len(lm) != NUM_JOINTS else np.asarray(lm, np.float64) for lm in landmarks]
    present = [i for i, s in enumerate(sets) if s is not None]
    n = len(boxes_xywh)
    if n < 2 or not present:
        return sets, False
    score = {(i, j): containment(sets[i], boxes_xywh[j]) for i in present for j in range(n)}
    identity = sum(score[i, i] for i in present)
    best, best_total = None, identity
    for targets in itertools.permutations(range(n), len(present)):
        total = sum(score[i, j] for i, j in zip(present, targets, strict=True))
        if total > best_total + 1e-12:
            best, best_total = targets, total
    if best is None or best_total < identity + REALIGN_MARGIN:
        return sets, False
    out: list[np.ndarray | None] = [None] * n
    for i, j in zip(present, best, strict=True):
        out[j] = sets[i]
    return out, True


def image_gt(
    image_id: str,
    gesture: str,
    annotation: Mapping,
    width: int = 0,
    height: int = 0,
) -> ImageGT:
    """One image's ground truth from its HaGRID annotation dict."""
    boxes = annotation["bboxes"]
    labels = tuple(annotation["labels"])
    raw = annotation.get("hand_landmarks") or [[] for _ in boxes]
    if not len(boxes) == len(labels) == len(raw):
        raise ValueError(f"{image_id}: bboxes, labels and hand_landmarks differ in length")
    sets, realigned = realign_landmarks(boxes, raw)
    landmarks = np.full((len(boxes), NUM_JOINTS, 2), np.nan)
    for i, s in enumerate(sets):
        if s is not None:
            landmarks[i] = s
    xyxy = np.clip(xywh_to_xyxy(np.asarray(boxes, np.float64).reshape(-1, 4)), 0.0, 1.0)
    united = annotation.get("united_bbox") or []
    united_labels = tuple(annotation.get("united_label") or [])
    if len(united) != len(united_labels):
        raise ValueError(f"{image_id}: united_bbox and united_label differ in length")
    return ImageGT(
        id=image_id,
        gesture=gesture,
        user_id=str(annotation.get("user_id", "")),
        boxes=xyxy,
        labels=labels,
        landmarks=landmarks,
        width=int(width),
        height=int(height),
        realigned=realigned,
        united_boxes=np.clip(xywh_to_xyxy(np.asarray(united, np.float64).reshape(-1, 4)), 0.0, 1.0),
        united_labels=united_labels,
    )


def united_view(g: ImageGT) -> ImageGT:
    """The HaGRID authors' gesture-detection ground truth for one image.

    Their gesture detector was trained with one box around both hands of a two-handed gesture
    (`united_bbox`), so it predicts that box and no per-hand boxes for those classes. Here the
    hands carrying the united label are replaced by the united box; other hands (no_gesture)
    stay. The united box has no joints.
    """
    if not g.united_labels:
        return g
    keep = [i for i, label in enumerate(g.labels) if label not in g.united_labels]
    return replace(
        g,
        boxes=np.concatenate([g.boxes[keep], g.united_boxes]),
        labels=tuple(g.labels[i] for i in keep) + g.united_labels,
        landmarks=np.concatenate([g.landmarks[keep], np.full((len(g.united_labels), NUM_JOINTS, 2), np.nan)]),
        united_boxes=np.zeros((0, 4)),
        united_labels=(),
    )


def build(
    records: Sequence[Mapping],
    annotations: Mapping[str, Mapping],
    sizes: Mapping[str, tuple[int, int]] | None = None,
) -> list[ImageGT]:
    """Ground truth for manifest `records` (dicts with `id`, `gesture`), in their order."""
    out = []
    for record in records:
        image_id = record["id"]
        if image_id not in annotations:
            raise KeyError(f"no annotation for image {image_id}")
        width, height = (sizes or {}).get(image_id, (0, 0))
        out.append(image_gt(image_id, record["gesture"], annotations[image_id], width, height))
    return out


def summary(images: Sequence[ImageGT]) -> dict:
    """Counts for the result metadata."""
    hands = sum(len(g.labels) for g in images)
    with_landmarks = sum(int(g.has_landmarks.sum()) for g in images)
    return {
        "images": len(images),
        "hands": hands,
        "hands_with_landmarks": with_landmarks,
        "no_gesture_hands": sum(g.labels.count("no_gesture") for g in images),
        "users": len({g.user_id for g in images}),
        "images_with_realigned_landmarks": sum(g.realigned for g in images),
    }
