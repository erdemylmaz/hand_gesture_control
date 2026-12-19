"""The list of backends the app offers. MediaPipe is always first and always available."""

from __future__ import annotations

from src.vision.backends.base import BackendKind, BackendSpec, HandBackend
from src.vision.detector import DEFAULT_MODEL_PATH, HandDetector

DEFAULT_BACKEND = "mediapipe"


def _mediapipe_spec() -> BackendSpec:
    return BackendSpec(
        name=DEFAULT_BACKEND,
        label="MediaPipe (API)",
        kind=BackendKind.API,
        factory=HandDetector,
        model_path=DEFAULT_MODEL_PATH,
    )


def available_backends() -> list[BackendSpec]:
    """Every known backend, in menu order. Check `spec.available` before creating one."""
    return [_mediapipe_spec()]


def create_backend(name: str) -> HandBackend:
    for spec in available_backends():
        if spec.name == name:
            if not spec.available:
                raise FileNotFoundError(f"model file for backend {name!r} not found: {spec.model_path}")
            return spec.factory()
    raise KeyError(f"unknown backend {name!r}")
