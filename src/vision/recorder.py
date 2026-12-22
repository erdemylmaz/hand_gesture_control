"""Records detector output to JSONL for deterministic, camera-free replay.

Format: a header line followed by one line per frame.

    {"type": "header", "version": 1, "metadata": {...}}
    {"type": "frame", "timestamp_ms": 12, "image_size": [640, 480], "hands": [
        {"handedness": "Right", "score": 0.98,
         "landmarks": [[x, y, z], ...], "world_landmarks": [[x, y, z], ...]}]}

(Each record is on a single line.) Floats use JSON's shortest round-trip form,
so replayed values are bit-identical to the recorded ones.

Results from other backends add two optional fields, written only when they carry
something: a hand's `"world_estimated": true`, and a frame's boxes,

    "boxes": [{"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4, "score": 0.9, "label": "palm"}]

So the version stays 1: a MediaPipe recording is byte-identical to before, every
existing file still loads, and an older replayer still reads new files, minus the
fields it does not know.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.vision.detector import DetectionResult, Hand, HandBox

FORMAT_VERSION = 1


class LandmarkRecorder:
    """Appends `DetectionResult`s to a new JSONL file.

    Line-buffered, so a crash loses at most the line being written. Refuses to
    replace an existing recording unless `overwrite=True`.
    """

    def __init__(
        self,
        path: str | Path,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frame_count = 0
        self._file = open(self.path, "w" if overwrite else "x", encoding="utf-8", buffering=1)
        self._write(
            {"type": "header", "version": FORMAT_VERSION, "metadata": dict(metadata or {})}
        )

    def record(self, result: DetectionResult) -> None:
        if self._file.closed:
            raise RuntimeError("recorder is closed")
        frame: dict[str, Any] = {
            "type": "frame",
            "timestamp_ms": result.timestamp_ms,
            "image_size": [result.image_width, result.image_height],
            "hands": [_hand_record(hand) for hand in result.hands],
        }
        if result.boxes:
            frame["boxes"] = [_box_record(box) for box in result.boxes]
        self._write(frame)
        self.frame_count += 1

    def close(self) -> None:
        """Close the file. Safe to call repeatedly."""
        self._file.close()

    def __enter__(self) -> LandmarkRecorder:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _write(self, record: dict[str, Any]) -> None:
        self._file.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def _hand_record(hand: Hand) -> dict[str, Any]:
    record: dict[str, Any] = {
        "handedness": hand.handedness,
        "score": hand.handedness_score,
        "landmarks": hand.landmarks,
        "world_landmarks": hand.world_landmarks,
    }
    if hand.world_estimated:
        record["world_estimated"] = True
    if hand.uncertain_landmarks:
        record["uncertain_landmarks"] = sorted(hand.uncertain_landmarks)
    return record


def _box_record(box: HandBox) -> dict[str, Any]:
    return {
        "x": box.x,
        "y": box.y,
        "width": box.width,
        "height": box.height,
        "score": box.score,
        "label": box.label,
    }
