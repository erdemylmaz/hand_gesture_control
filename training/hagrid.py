"""HaGRIDv2 annotation parsing and YOLO label lines.

Annotation layout (checked against the real `annotations_with_landmarks/annotations.zip`):
`annotations/{train,val,test}/{gesture}.json`, one file per official split and gesture, each a dict
`image_id -> {bboxes, labels, united_bbox, united_label, user_id, hand_landmarks, meta}`.
`bboxes` are normalized `[x, y, w, h]` with a top-left origin, one per hand; `labels[i]` is that
hand's class (the performing hand carries the gesture, another visible hand is `no_gesture`);
`hand_landmarks[i]` is either 21 normalized `[x, y]` points (made by MediaPipe) or `[]`.
The zip also holds `.ipynb_checkpoints/*-checkpoint.json` copies, which are ignored here.
Images live in the image zip as `HaGRIDv2_dataset_512/{gesture}/{image_id}.jpg`.

Functions:
- `annotation_files(root)`: `(split, gesture, path)` for every real annotation file.
- `load_index(root)`: light index, one dict per image: `id`, `gesture`, `split`, `user_id`.
- `load_annotations(root, wanted)`: full annotations for the image ids in `wanted`.
- `hands(annotation)`: the hands of one image as `Hand(label, box, landmarks)`.
- `yolo_box(box)`: HaGRID `[x, y, w, h]` to YOLO `(cx, cy, w, h)`, clipped to the image.
- `joints_line(hand)`, `gesture_line(hand)`, `hand_line(hand)`: one YOLO label line per task.
- `zip_name(gesture, image_id)`: the member name in the image zip.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

# Same order as src/vision/gesture_map.HAGRID_CLASSES (a test keeps them equal); the class index of
# the gestures label set is the position in this tuple.
HAGRID_CLASSES: tuple[str, ...] = (
    "call", "dislike", "fist", "four", "like", "mute", "ok", "one", "palm", "peace",
    "peace_inverted", "rock", "stop", "stop_inverted", "three", "three2", "two_up",
    "two_up_inverted", "grabbing", "grip", "hand_heart", "hand_heart2", "holy",
    "little_finger", "middle_finger", "point", "take_picture", "three3", "three_gun",
    "thumb_index", "thumb_index2", "timeout", "xsign", "no_gesture",
)  # fmt: skip
CLASS_INDEX = {name: index for index, name in enumerate(HAGRID_CLASSES)}
SPLITS = ("train", "val", "test")
NUM_JOINTS = 21
ZIP_PREFIX = "HaGRIDv2_dataset_512"


@dataclass(frozen=True)
class Hand:
    label: str
    box: tuple[float, float, float, float]  # normalized x, y, w, h (top-left origin)
    landmarks: tuple[tuple[float, float], ...] | None  # 21 normalized points, or None


def annotation_files(root: str) -> Iterator[tuple[str, str, str]]:
    for split in SPLITS:
        folder = os.path.join(root, split)
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if name.endswith(".json") and os.path.isfile(path):
                yield split, name[: -len(".json")], path


def load_index(root: str) -> list[dict]:
    index = []
    for split, gesture, path in annotation_files(root):
        with open(path) as handle:
            data = json.load(handle)
        for image_id, annotation in data.items():
            index.append({"id": image_id, "gesture": gesture, "split": split, "user_id": annotation["user_id"]})
    return index


def load_annotations(root: str, wanted: Iterable[str]) -> dict[str, dict]:
    wanted = set(wanted)
    found = {}
    for _, _, path in annotation_files(root):
        with open(path) as handle:
            data = json.load(handle)
        for image_id in wanted.intersection(data):
            found[image_id] = data[image_id]
    return found


def hands(annotation: dict) -> list[Hand]:
    boxes = annotation["bboxes"]
    labels = annotation["labels"]
    landmarks = annotation.get("hand_landmarks") or [[] for _ in boxes]
    if not (len(boxes) == len(labels) == len(landmarks)):
        raise ValueError("bboxes, labels and hand_landmarks differ in length")
    result = []
    for box, label, points in zip(boxes, labels, landmarks):
        joints = None
        if points and len(points) == NUM_JOINTS:
            joints = tuple((float(x), float(y)) for x, y in points)
        result.append(Hand(label=label, box=tuple(float(v) for v in box), landmarks=joints))
    return result


def _clip(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def yolo_box(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, w, h = box
    x1, y1, x2, y2 = _clip(x), _clip(y), _clip(x + w), _clip(y + h)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def _fmt(values: Iterable[float]) -> str:
    return " ".join(f"{v:.6f}" for v in values)


def gesture_line(hand: Hand) -> str:
    return f"{CLASS_INDEX[hand.label]} {_fmt(yolo_box(hand.box))}"


def hand_line(hand: Hand) -> str:
    return f"0 {_fmt(yolo_box(hand.box))}"


def joints_line(hand: Hand) -> str:
    """Class 0, box, then 21 x (x, y, v). v=2 for a labelled joint inside the image; a joint outside
    the image and every joint of a hand without landmarks is written as `0 0 0` (not labelled), so
    the hand still trains the box while the keypoint loss ignores it."""
    values = []
    for index in range(NUM_JOINTS):
        if hand.landmarks is None:
            values += [0.0, 0.0, 0.0]
            continue
        x, y = hand.landmarks[index]
        values += [x, y, 2.0] if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 else [0.0, 0.0, 0.0]
    return f"0 {_fmt(yolo_box(hand.box))} " + " ".join(
        f"{v:.6f}" if i % 3 != 2 else str(int(v)) for i, v in enumerate(values)
    )


def zip_name(gesture: str, image_id: str) -> str:
    return f"{ZIP_PREFIX}/{gesture}/{image_id}.jpg"
