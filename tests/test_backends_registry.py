import functools
import json
import logging

import pytest

from src.vision.backends.base import BackendKind, BackendSpec
from src.vision.backends.gestures_onnx import GesturesOnnxBackend
from src.vision.backends.joints_onnx import JointsOnnxBackend
from src.vision.backends.manager import BackendManager
from src.vision.backends.registry import (
    CONFIG_PATH,
    DEFAULT_BACKEND,
    MODELS_DIR,
    available_backends,
    create_backend,
    load_config,
)
from src.vision.detector import DetectionResult

COMMITTED = [
    "joints-yolo26n-full",
    "joints-yolo26s-full",
    "joints-yolo26n",
    "joints-yolo26s",
    "joints-yolo11n",
    "gestures-yolo26n",
    "gestures-yolo26s",
    "gestures-yolo11n",
    "gestures-yolov10n",
    "gestures-hagrid-yolov10n",
]


def entry(name="j", kind="joints", file="weights/j.onnx", **extra):
    return {"name": name, "label": name.upper(), "kind": kind, "file": file, **extra}


def write(tmp_path, content):
    path = tmp_path / "backends.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


def test_committed_config_lists_every_model_after_mediapipe():
    specs = available_backends()
    assert CONFIG_PATH == MODELS_DIR / "backends.json" and CONFIG_PATH.is_file()
    assert [spec.name for spec in specs] == [DEFAULT_BACKEND, *COMMITTED]
    assert specs[0].kind is BackendKind.API and specs[0].available
    for spec in specs[1:]:
        kind = BackendKind.JOINTS if spec.name.startswith("joints") else BackendKind.GESTURES
        assert spec.kind is kind and spec.model_path == MODELS_DIR / "weights" / f"{spec.name}.onnx"
        assert spec.available == spec.model_path.is_file()
        expected_class = JointsOnnxBackend if kind is BackendKind.JOINTS else GesturesOnnxBackend
        assert spec.factory.func is expected_class and spec.factory.args == (spec.model_path,)
    assert "HaGRID" in specs[-1].label


def test_entry_options_become_keyword_arguments(tmp_path):
    options = {"conf": 0.4, "max_hands": 2, "provider": "coreml"}
    config = write(tmp_path, {"backends": [entry(options=options)]})
    (spec,) = load_config(config)
    assert isinstance(spec.factory, functools.partial)
    assert spec.factory.keywords == {"conf": 0.4, "max_hands": 2, "provider": "coreml"}
    assert spec.model_path == tmp_path / "weights" / "j.onnx" and not spec.available


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps({"models": []}),
        json.dumps({"backends": {"name": "j"}}),
        json.dumps([1, 2]),
    ],
)
def test_broken_config_leaves_mediapipe_and_logs(tmp_path, caplog, content):
    with caplog.at_level(logging.ERROR):
        specs = available_backends(write(tmp_path, content))
    assert [spec.name for spec in specs] == [DEFAULT_BACKEND]
    assert "only MediaPipe" in caplog.text


def test_missing_config_leaves_mediapipe(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        specs = available_backends(tmp_path / "none.json")
    assert [spec.name for spec in specs] == [DEFAULT_BACKEND]
    assert "not found" in caplog.text


def test_bad_entries_are_skipped_and_the_rest_kept(tmp_path, caplog):
    entries = [
        entry("ok-1"),
        "not an object",
        {"name": "no-file", "label": "x", "kind": "joints"},
        entry("bad-kind", kind="segments"),
        entry("api", kind="api"),
        entry("absolute", file="/tmp/a.onnx"),
        entry("bad-option", options={"confidence": 0.5}),
        entry("bad-options", options=[1]),
        entry("typo", option={"conf": 0.5}),
        entry("", file="x.onnx"),
        entry("ok-1"),
        entry(DEFAULT_BACKEND),
        entry("ok-2", kind="gestures"),
    ]
    with caplog.at_level(logging.ERROR):
        specs = load_config(write(tmp_path, {"backends": entries}))
    assert [spec.name for spec in specs] == ["ok-1", "ok-2"]
    assert len(caplog.records) == len(entries) - 2
    assert all(": entry " in record.getMessage() for record in caplog.records)


def test_missing_model_file_keeps_the_app_on_the_fallback(tmp_path):
    class Fake:
        def detect(self, image_bgr, timestamp_ms=None):
            return DetectionResult(0, 64, 48, ())

        def close(self):
            pass

    fallback = BackendSpec("api", "API", BackendKind.API, Fake)
    specs = [fallback, *load_config(write(tmp_path, {"backends": [entry()]}))]
    manager = BackendManager(specs, fallback="api")
    assert not manager.select("j") and manager.active == "api" and "j.onnx" in manager.error


def test_create_backend():
    with pytest.raises(KeyError):
        create_backend("nope")
    missing = [spec for spec in available_backends()[1:] if not spec.available]
    if not missing:
        pytest.skip("every model file is present on this machine")
    with pytest.raises(FileNotFoundError):
        create_backend(missing[0].name)
