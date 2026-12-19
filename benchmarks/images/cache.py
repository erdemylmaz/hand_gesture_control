"""Raw predictions of one model on one image set, saved once and scored many times.

Inference is the slow part (Colab), scoring is cheap; keeping them apart lets the padding
sweep, the confidence sweep and new classifiers reuse one inference pass. A cache holds,
per image, the model's boxes and whatever else it outputs (scores, class indices, joints,
MediaPipe's 3D world joints and handedness), flattened with per-image offsets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

NUM_JOINTS = 21


@dataclass
class Prediction:
    """One image's output. Boxes are x1, y1, x2, y2 normalized to the image."""

    boxes: np.ndarray  # (M, 4)
    scores: np.ndarray | None = None  # (M,); None for a model without box scores
    classes: np.ndarray | None = None  # (M,) index into the cache's `names`
    keypoints: np.ndarray | None = None  # (M, 21, 2) normalized image joints
    world: np.ndarray | None = None  # (M, 21, 3) world joints (MediaPipe metres, or a flat estimate)
    handedness: tuple[str, ...] | None = None  # (M,)

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4)
        m = len(self.boxes)
        for name, shape in (("scores", (m,)), ("classes", (m,)), ("keypoints", (m, NUM_JOINTS, 2)),
                            ("world", (m, NUM_JOINTS, 3))):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value).reshape(shape)
                setattr(self, name, value)
        if self.handedness is not None and len(self.handedness) != m:
            raise ValueError(f"{m} boxes but {len(self.handedness)} handedness labels")


@dataclass
class PredictionCache:
    ids: list[str]
    widths: np.ndarray  # (I,) decoded image size
    heights: np.ndarray
    seconds: np.ndarray  # (I,) inference time per image (Colab CPU; not the speed benchmark)
    predictions: list[Prediction]
    meta: dict = field(default_factory=dict)  # model name, kind, settings, class names, versions

    @property
    def names(self) -> list[str]:
        return list(self.meta.get("names", []))

    def save(self, path: str) -> None:
        preds = self.predictions
        counts = np.array([len(p.boxes) for p in preds], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)])
        total = int(offsets[-1])
        arrays: dict[str, np.ndarray] = {
            "ids": np.array(self.ids, dtype=np.str_),
            "widths": np.asarray(self.widths, np.int32),
            "heights": np.asarray(self.heights, np.int32),
            "seconds": np.asarray(self.seconds, np.float32),
            "offsets": offsets,
            "boxes": np.concatenate([p.boxes for p in preds]) if total else np.zeros((0, 4), np.float32),
            "meta": np.array(json.dumps(self.meta)),
        }
        for name, width in (("scores", ()), ("classes", ()), ("keypoints", (NUM_JOINTS, 2)), ("world", (NUM_JOINTS, 3))):
            present = [getattr(p, name) is not None for p in preds]
            if any(present):
                if not all(present):
                    raise ValueError(f"some images have {name} and some do not")
                arrays[name] = np.concatenate([getattr(p, name) for p in preds]) if total else np.zeros((0, *width))
        if any(p.handedness is not None for p in preds):
            arrays["handedness"] = np.array([h for p in preds for h in (p.handedness or ())], dtype=np.str_)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str) -> PredictionCache:
        with np.load(path, allow_pickle=False) as data:
            a = {k: data[k] for k in data.files}
        offsets = a["offsets"]
        preds = []
        for i in range(len(a["ids"])):
            s = slice(int(offsets[i]), int(offsets[i + 1]))
            preds.append(
                Prediction(
                    boxes=a["boxes"][s],
                    scores=a["scores"][s] if "scores" in a else None,
                    classes=a["classes"][s] if "classes" in a else None,
                    keypoints=a["keypoints"][s] if "keypoints" in a else None,
                    world=a["world"][s] if "world" in a else None,
                    handedness=tuple(a["handedness"][s].tolist()) if "handedness" in a else None,
                )
            )
        return cls(
            ids=a["ids"].tolist(),
            widths=a["widths"],
            heights=a["heights"],
            seconds=a["seconds"],
            predictions=preds,
            meta=json.loads(str(a["meta"])),
        )
