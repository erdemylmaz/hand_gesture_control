"""The list of backends the app offers. MediaPipe is always first and always available.

The ONNX models come from `models/backends.json`:

    {"backends": [{"name": "joints-yolo26n", "label": "YOLO26n joints", "kind": "joints",
                   "file": "weights/joints-yolo26n.onnx", "options": {"conf": 0.25}}]}

`file` is relative to the config's folder and `options` are keyword arguments of the
backend class. An entry whose file is missing is still listed, unavailable. A broken
config or entry is logged and skipped, so it can never take MediaPipe away.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from collections.abc import Mapping
from pathlib import Path

from src.vision.backends.base import BackendKind, BackendSpec, HandBackend
from src.vision.backends.gestures_onnx import GesturesOnnxBackend
from src.vision.backends.joints_onnx import JointsOnnxBackend
from src.vision.detector import DEFAULT_MODEL_PATH, HandDetector

logger = logging.getLogger(__name__)

DEFAULT_BACKEND = "mediapipe"
MODELS_DIR = DEFAULT_MODEL_PATH.parent
CONFIG_PATH = MODELS_DIR / "backends.json"
BACKEND_CLASSES: dict[BackendKind, type] = {
    BackendKind.JOINTS: JointsOnnxBackend,
    BackendKind.GESTURES: GesturesOnnxBackend,
}
_REQUIRED_KEYS = {"name", "label", "kind", "file"}


def _mediapipe_spec() -> BackendSpec:
    return BackendSpec(
        name=DEFAULT_BACKEND,
        label="MediaPipe (API)",
        kind=BackendKind.API,
        factory=HandDetector,
        model_path=DEFAULT_MODEL_PATH,
    )


def available_backends(config_path: Path = CONFIG_PATH) -> list[BackendSpec]:
    """Every known backend, in menu order. Check `spec.available` before creating one."""
    return [_mediapipe_spec(), *load_config(config_path)]


def create_backend(name: str) -> HandBackend:
    for spec in available_backends():
        if spec.name == name:
            if not spec.available:
                raise FileNotFoundError(f"model file for backend {name!r} not found: {spec.model_path}")
            return spec.factory()
    raise KeyError(f"unknown backend {name!r}")


def load_config(path: Path) -> list[BackendSpec]:
    """The config's backends, in file order; problems are logged, never raised."""
    try:
        entries = json.loads(Path(path).read_text(encoding="utf-8"))["backends"]
        if not isinstance(entries, list):
            raise TypeError(f"'backends' must be a list, got {type(entries).__name__}")
    except FileNotFoundError:
        logger.warning("backend config %s not found; only MediaPipe is offered", path)
        return []
    except (OSError, ValueError, KeyError, TypeError) as error:
        logger.error("backend config %s is unusable, only MediaPipe is offered: %s", path, error)
        return []
    specs: list[BackendSpec] = []
    names = {DEFAULT_BACKEND}
    for position, entry in enumerate(entries):
        try:
            spec = _spec(entry, Path(path).parent)
            if spec.name in names:
                raise ValueError(f"name {spec.name!r} is already taken")
        except (KeyError, TypeError, ValueError) as error:
            logger.error("backend config %s: entry %d skipped: %s", path, position, error)
            continue
        names.add(spec.name)
        specs.append(spec)
    return specs


def _spec(entry: object, models_dir: Path) -> BackendSpec:
    if not isinstance(entry, Mapping):
        raise TypeError(f"an entry must be an object, got {entry!r}")
    missing, unknown = _REQUIRED_KEYS - set(entry), set(entry) - _REQUIRED_KEYS - {"options"}
    if missing or unknown:
        raise ValueError(f"missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    name, label, file = entry["name"], entry["label"], entry["file"]
    options = entry.get("options", {})
    if not all(isinstance(value, str) and value for value in (name, label, file)):
        raise TypeError("name, label and file must be non-empty strings")
    if not isinstance(options, Mapping):
        raise TypeError(f"options must be an object, got {options!r}")
    kind = BackendKind(entry["kind"])
    if kind not in BACKEND_CLASSES:
        raise ValueError(f"kind {kind.value!r} is not an ONNX model kind")
    if Path(file).is_absolute():
        raise ValueError(f"file must be relative to {models_dir}, got {file!r}")
    model_path = models_dir / file
    backend_class = BACKEND_CLASSES[kind]
    inspect.signature(backend_class).bind(model_path, **options)  # Unknown options fail here.
    return BackendSpec(
        name=name,
        label=label,
        kind=kind,
        factory=functools.partial(backend_class, model_path, **options),
        model_path=model_path,
    )
