"""Human joint labels: which frames to label, the label file, and the state of one frame.

Coordinates are continuous pixels in the frame exactly as the live app's detector gets it
(mirrored): x to the right, y down, pixel i spans [i, i + 1). A backend's normalized
landmark (x, y) is the pixel point (x * width, y * height). An occluded joint is null.

    {"type": "header", "version": "joints-v1", "mode": "full", "joints": [...], "seed": 0,
     "n": 200, "kinds": ["pose"], "samples": [{"id": "clip:frame", ...}, ...]}
    {"type": "label", "id": "clip:frame", "status": "labelled", "joints": {"WRIST": [x, y], ...}}

A later record for the same id replaces an earlier one, so going back and relabelling
only appends.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from benchmarks.clips.labels import Clip
from benchmarks.clips.metrics import scored_frames
from benchmarks.clips.protocol import POSE

LABEL_VERSION = "joints-v1"
# `HandLandmark` names in index order (src/vision/detector.py); a test keeps them in sync.
JOINT_NAMES = (
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_FINGER_MCP",
    "INDEX_FINGER_PIP",
    "INDEX_FINGER_DIP",
    "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP",
    "MIDDLE_FINGER_PIP",
    "MIDDLE_FINGER_DIP",
    "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP",
    "RING_FINGER_PIP",
    "RING_FINGER_DIP",
    "RING_FINGER_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
)
FULL_JOINTS = tuple(range(len(JOINT_NAMES)))
QUICK_JOINTS = (0, 4, 8, 12, 16, 20)  # Wrist and the five fingertips.
DEFAULT_KINDS = (POSE,)  # Held poses: sharp frames with one clear hand.
SETTLE_S = 1.0


@dataclass(frozen=True)
class Sample:
    id: str
    clip: str
    frame: int
    kind: str
    target: str
    condition: str


def plan_samples(
    clips: Sequence[Clip],
    n: int,
    seed: int,
    kinds: Sequence[str] = DEFAULT_KINDS,
    settle_s: float = SETTLE_S,
) -> list[Sample]:
    """Pick `n` frames spread evenly over clips, then over segments, then within a segment.

    Segments are taken round-robin across clips (each clip's in a seeded order), so every
    clip and every segment gets its share before any gets a second frame. Several frames
    from one segment come from equal consecutive slices of its scored window.
    """
    rng = random.Random(seed)
    per_clip = []
    for clip in sorted(clips, key=lambda c: c.clip_id):
        entries = []
        for segment in clip.segments:
            if segment.kind in kinds:
                frames = scored_frames(segment, clip.timestamps, settle_s)
                if frames:
                    entries.append((clip, segment, frames))
        rng.shuffle(entries)
        per_clip.append(entries)
    order = [
        entries[depth]
        for depth in range(max((len(entries) for entries in per_clip), default=0))
        for entries in per_clip
        if depth < len(entries)
    ]
    if not order:
        return []
    capacity = [len(frames) for _, _, frames in order]
    allocation = [0] * len(order)
    remaining = min(n, sum(capacity))
    position = 0
    while remaining:
        slot = position % len(order)
        if allocation[slot] < capacity[slot]:
            allocation[slot] += 1
            remaining -= 1
        position += 1
    samples = [
        Sample(f"{clip.clip_id}:{frame}", clip.clip_id, frame, segment.kind, segment.target, clip.condition)
        for (clip, segment, frames), count in zip(order, allocation)
        for frame in _stratified(rng, frames, count)
    ]
    rng.shuffle(samples)  # So a labeller never sees one segment's frames back to back.
    return samples


def _stratified(rng: random.Random, frames: Sequence[int], count: int) -> list[int]:
    bounds = [index * len(frames) // count for index in range(count + 1)] if count else []
    return [frames[rng.randrange(bounds[i], bounds[i + 1])] for i in range(count)]


class LabelFile:
    """An append-only JSONL label file. Every record is flushed to disk before returning."""

    def __init__(self, path: Path, header: Mapping[str, object], records: Mapping[str, dict]) -> None:
        self.path = Path(path)
        self.header = dict(header)
        self.records = dict(records)

    @property
    def samples(self) -> list[Sample]:
        return [Sample(**sample) for sample in self.header["samples"]]

    @property
    def joints(self) -> tuple[int, ...]:
        return tuple(JOINT_NAMES.index(name) for name in self.header["joints"])

    @classmethod
    def create(cls, path: Path, header: Mapping[str, object]) -> LabelFile:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        with path.open("w", encoding="utf-8") as file:
            file.write(json.dumps({"type": "header", **header}) + "\n")
        return cls(path, header, {})

    @classmethod
    def load(cls, path: Path) -> LabelFile:
        header = None
        records: dict[str, dict] = {}
        with Path(path).open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A line cut short by a crash; the frame is labelled again.
                if record.get("type") == "header":
                    header = record
                elif record.get("type") == "label":
                    records[record["id"]] = record
        if header is None or header.get("version") != LABEL_VERSION:
            raise ValueError(f"{path} is not a {LABEL_VERSION} joint label file")
        header.pop("type")
        return cls(Path(path), header, records)

    def append(self, record: Mapping[str, object]) -> None:
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"type": "label", **record}) + "\n")
            file.flush()
            os.fsync(file.fileno())
        self.records[str(record["id"])] = dict(record)

    def pending(self) -> list[Sample]:
        return [sample for sample in self.samples if sample.id not in self.records]


def make_header(
    samples: Sequence[Sample], mode: str, seed: int, n: int, kinds: Iterable[str], clips_dir: str
) -> dict[str, object]:
    joints = QUICK_JOINTS if mode == "quick" else FULL_JOINTS
    return {
        "version": LABEL_VERSION,
        "mode": mode,
        "joints": [JOINT_NAMES[index] for index in joints],
        "seed": seed,
        "n": n,
        "kinds": sorted(kinds),
        "settle_s": SETTLE_S,
        "clips_dir": clips_dir,
        "coordinates": "pixels of the mirrored frame the app's detector gets; x right, y down; null = occluded",
        "samples": [asdict(sample) for sample in samples],
    }


class JointClicks:
    """The joints placed so far on one frame, in the order they are asked for."""

    def __init__(self, joints: Sequence[int]) -> None:
        self.joints = tuple(joints)
        self.values: list[tuple[float, float] | None] = []

    @property
    def current(self) -> int | None:
        return self.joints[len(self.values)] if not self.complete else None

    @property
    def complete(self) -> bool:
        return len(self.values) == len(self.joints)

    def place(self, x: float, y: float) -> None:
        if not self.complete:
            self.values.append((x, y))

    def occlude(self) -> None:
        if not self.complete:
            self.values.append(None)

    def undo(self) -> None:
        if self.values:
            self.values.pop()

    def as_dict(self) -> dict[str, list[float] | None]:
        if not self.complete:
            raise ValueError("not every joint has been placed")
        return {
            JOINT_NAMES[joint]: None if value is None else [round(value[0], 2), round(value[1], 2)]
            for joint, value in zip(self.joints, self.values)
        }


class ZoomView:
    """Shows a rectangle of the frame scaled into a fixed view, and maps clicks back.

    The view keeps the frame's pixel aspect, so a click lands where it looks.
    """

    MIN_SIDE = 16.0  # Smallest rectangle side in frame pixels.

    def __init__(self, image_size: tuple[int, int], view_size: tuple[int, int]) -> None:
        self.image_size = image_size
        self.view_size = view_size
        self.reset()

    def reset(self) -> None:
        self.rect = (0.0, 0.0, float(self.image_size[0]), float(self.image_size[1]))

    @property
    def scale(self) -> float:
        x0, y0, x1, y1 = self.rect
        return min(self.view_size[0] / (x1 - x0), self.view_size[1] / (y1 - y0))

    @property
    def offset(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.rect
        return (
            (self.view_size[0] - (x1 - x0) * self.scale) / 2,
            (self.view_size[1] - (y1 - y0) * self.scale) / 2,
        )

    def zoom_to(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Show the frame rectangle with these corners (any order), padded to a minimum size."""
        left, right = _span(x0, x1, self.MIN_SIDE, self.image_size[0])
        top, bottom = _span(y0, y1, self.MIN_SIDE, self.image_size[1])
        self.rect = (left, top, right, bottom)

    def zoom(self, factor: float, center: tuple[float, float]) -> None:
        x0, y0, x1, y1 = self.rect
        half_w, half_h = (x1 - x0) / 2 / factor, (y1 - y0) / 2 / factor
        if half_w * 2 >= self.image_size[0] and half_h * 2 >= self.image_size[1]:
            self.reset()
            return
        self.zoom_to(center[0] - half_w, center[1] - half_h, center[0] + half_w, center[1] + half_h)

    def to_image(self, view_x: float, view_y: float) -> tuple[float, float]:
        """Frame point under the centre of view pixel (view_x, view_y)."""
        ox, oy = self.offset
        return (
            (view_x + 0.5 - ox) / self.scale + self.rect[0],
            (view_y + 0.5 - oy) / self.scale + self.rect[1],
        )

    def to_view(self, x: float, y: float) -> tuple[float, float]:
        ox, oy = self.offset
        return ((x - self.rect[0]) * self.scale + ox - 0.5, (y - self.rect[1]) * self.scale + oy - 0.5)

    def contains(self, view_x: float, view_y: float) -> bool:
        x, y = self.to_image(view_x, view_y)
        return 0 <= x < self.image_size[0] and 0 <= y < self.image_size[1]

    def render(self, image: np.ndarray) -> np.ndarray:
        scale, (ox, oy) = self.scale, self.offset
        x0, y0 = self.rect[0], self.rect[1]
        # OpenCV puts pixel centres on integers; the +-0.5 terms convert from continuous pixels.
        matrix = np.array(
            [[scale, 0.0, scale * (0.5 - x0) + ox - 0.5], [0.0, scale, scale * (0.5 - y0) + oy - 0.5]]
        )
        interpolation = cv2.INTER_NEAREST if scale >= 4 else cv2.INTER_LINEAR
        return cv2.warpAffine(image, matrix, self.view_size, flags=interpolation, borderValue=(40, 40, 40))


def _span(a: float, b: float, minimum: float, limit: int) -> tuple[float, float]:
    """The interval from a to b, widened to `minimum` and moved (not cut) to fit [0, limit]."""
    low, high = sorted((a, b))
    length = min(max(high - low, minimum), float(limit))
    start = min(max((low + high - length) / 2, 0.0), limit - length)
    return start, start + length
