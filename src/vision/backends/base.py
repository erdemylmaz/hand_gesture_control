"""The interface every hand backend implements, and how one is described to the app."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

import numpy as np

from src.vision.detector import DetectionResult


class BackendKind(Enum):
    API = "api"  # A ready-made library model: MediaPipe.
    JOINTS = "joints"  # Our model: hand box and 21 joints.
    GESTURES = "gestures"  # Hand box and gesture class, no joints.


class HandBackend(Protocol):
    """Turns one BGR frame into a `DetectionResult`. Used from a single thread."""

    def detect(self, image_bgr: np.ndarray, timestamp_ms: int | None = None) -> DetectionResult:
        """`timestamp_ms` must not decrease between calls; None means "now"."""

    def close(self) -> None:
        """Release the model. Safe to call repeatedly."""


@dataclass(frozen=True)
class BackendSpec:
    name: str  # Registry key and `--backend` value, e.g. "mediapipe".
    label: str  # Short text for the HUD.
    kind: BackendKind
    factory: Callable[[], HandBackend]
    model_path: Path | None = None  # None if the backend needs no file of ours.

    @property
    def provides_landmarks(self) -> bool:
        """False for a gesture detector, whose results carry boxes but no hands."""
        return self.kind is not BackendKind.GESTURES

    @property
    def available(self) -> bool:
        return self.model_path is None or self.model_path.is_file()
