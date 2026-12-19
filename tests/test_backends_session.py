import importlib.util
import json
import logging
import subprocess
import sys
from dataclasses import astuple
from pathlib import Path

import numpy as np
import pytest

from src.vision.backends.gestures_onnx import GesturesOnnxBackend
from src.vision.backends.joints_onnx import JointsOnnxBackend
from src.vision.backends.onnx_session import (
    COREML_OPTIONS,
    COREML_PROVIDER,
    CPU_PROVIDER,
    OnnxModel,
    execution_providers,
    import_onnxruntime,
)
from src.vision.backends.registry import load_config

ROOT = Path(__file__).resolve().parents[1]
requires_onnxruntime = pytest.mark.skipif(
    importlib.util.find_spec("onnxruntime") is None, reason="onnxruntime is not installed"
)
FLOAT, FLOAT16 = 1, 10  # ONNX element types.


# A minimal ONNX writer: protobuf wire format with the field numbers of onnx.proto, enough
# for a graph whose output is a constant. The `onnx` package is not a dependency.
def _varint(value):
    out = bytearray()
    while True:
        low, value = value & 0x7F, value >> 7
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _bytes(field, data):
    data = data.encode() if isinstance(data, str) else data
    return _varint(field << 3 | 2) + _varint(len(data)) + data


def _int(field, value):
    return _varint(field << 3) + _varint(value)


def _value_info(name, dims, element_type=FLOAT):
    shape = b"".join(_bytes(1, _int(1, d) if isinstance(d, int) else _bytes(2, d)) for d in dims)
    return _bytes(1, name) + _bytes(2, _bytes(1, _int(1, element_type) + _bytes(2, shape)))


def onnx_model(output, input_dims, metadata, input_type=FLOAT):
    """Bytes of a model with one image input whose single output is always `output`."""
    output = np.ascontiguousarray(output, np.float32)
    constant = b"".join(_int(1, d) for d in output.shape) + _int(2, FLOAT)
    constant += _bytes(8, "constant") + _bytes(9, output.tobytes())
    graph = (
        _bytes(1, _bytes(1, "constant") + _bytes(2, "output0") + _bytes(4, "Identity"))
        + _bytes(2, "graph")
        + _bytes(5, constant)
        + _bytes(11, _value_info("images", input_dims, input_type))
        + _bytes(12, _value_info("output0", list(output.shape)))
    )
    properties = b"".join(_bytes(14, _bytes(1, k) + _bytes(2, v)) for k, v in metadata.items())
    opset = _bytes(8, _bytes(1, "") + _int(2, 13))
    return _int(1, 8) + _bytes(2, "test") + _bytes(7, graph) + opset + properties


def write_model(path, output, input_dims=(1, 3, "height", "width"), input_type=FLOAT, **metadata):
    metadata = {key: str(value) for key, value in metadata.items()}
    path.write_bytes(onnx_model(output, input_dims, metadata, input_type))
    return path


def hand_output(rows=1):
    """End-to-end rows of 21-joint hands side by side in a 64x64 input."""
    output = np.zeros((1, 10, 69), np.float32)
    for i in range(rows):
        shift = 30 * i
        x, y = np.linspace(6, 28, 21) + shift, np.linspace(40, 20, 21)
        joints = np.column_stack([x, y, np.ones(21)])
        output[0, i, :6] = [4 + shift, 16, 30 + shift, 44, 0.9 - 0.1 * i, 0]
        output[0, i, 6:] = joints.ravel()
    return output


def test_providers():
    assert execution_providers("cpu", [COREML_PROVIDER, CPU_PROVIDER]) == [CPU_PROVIDER]
    assert execution_providers("coreml", [COREML_PROVIDER, CPU_PROVIDER]) == [
        (COREML_PROVIDER, COREML_OPTIONS),
        CPU_PROVIDER,
    ]
    with pytest.raises(ValueError):
        execution_providers("cuda", [CPU_PROVIDER])


def test_coreml_falls_back_to_the_cpu_when_missing(caplog):
    with caplog.at_level(logging.WARNING):
        assert execution_providers("coreml", [CPU_PROVIDER]) == [CPU_PROVIDER]
    assert "CoreML is not available" in caplog.text


def test_missing_onnxruntime_fails_only_when_a_model_is_opened(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # What `import` sees when it is absent.
    model = tmp_path / "hand.onnx"
    model.write_bytes(b"not read")
    with pytest.raises(ImportError, match="requirements-models.txt"):
        import_onnxruntime()
    with pytest.raises(ImportError, match="requirements-models.txt"):
        JointsOnnxBackend(model)
    with pytest.raises(ImportError):
        GesturesOnnxBackend(model)
    config = tmp_path / "backends.json"
    entry = {"name": "j", "label": "J", "kind": "joints", "file": "hand.onnx"}
    config.write_text(json.dumps({"backends": [entry]}))
    (spec,) = load_config(config)
    assert spec.available
    with pytest.raises(ImportError):
        spec.factory()


def test_backends_import_without_onnxruntime_and_never_load_it():
    blocked = (
        "import sys; sys.modules['onnxruntime'] = None\n"
        "import src.vision.backends, src.vision.joint_classifier\n"
        "from src.vision.backends.registry import available_backends\n"
        "specs = available_backends()\n"
        "assert specs[0].name == 'mediapipe' and specs[0].available, specs\n"
        "print(len(specs))\n"
    )
    lazy = (
        "import sys\n"
        "import src.vision.backends, src.vision.joint_classifier\n"
        "from src.vision.backends.registry import available_backends\n"
        "available_backends()\n"
        "assert 'onnxruntime' not in sys.modules\n"
    )
    for code in (blocked, lazy):
        command = [sys.executable, "-c", code]
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr


def test_negative_thread_count_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        OnnxModel(tmp_path / "x.onnx", threads=-1)


@requires_onnxruntime
def test_model_reads_input_shape_metadata_and_runs(tmp_path):
    output = np.arange(12, dtype=np.float32).reshape(1, 2, 6)
    path = write_model(tmp_path / "m.onnx", output, names={0: "hand"}, imgsz=[640, 640])
    model = OnnxModel(path, threads=2)
    assert model.input_shape == (1, 3, None, None) and model.output_names == ["output0"]
    assert model.metadata == {"names": "{0: 'hand'}", "imgsz": "[640, 640]"}
    assert model.providers == (CPU_PROVIDER,)
    assert model._session.get_session_options().intra_op_num_threads == 2
    (result,) = model.run(np.zeros((1, 3, 32, 32), np.float32))
    assert np.array_equal(result, output)
    model.close()
    with pytest.raises(RuntimeError):
        model.run(np.zeros((1, 3, 32, 32), np.float32))


@requires_onnxruntime
def test_pinning_makes_a_dynamic_input_static(tmp_path):
    dims = ("batch", 3, "height", "width")
    path = write_model(tmp_path / "m.onnx", np.ones((1, 1, 6)), dims, names={0: "a"})
    model = OnnxModel(path, input_hw=(48, 64))
    assert model.input_shape == (1, 3, 48, 64)
    assert model.run(np.zeros((1, 3, 48, 64), np.float32))[0].shape == (1, 1, 6)
    static = write_model(tmp_path / "s.onnx", np.ones((1, 1, 6)), (1, 3, 64, 64), names={0: "a"})
    assert OnnxModel(static, input_hw=(64, 64)).input_shape == (1, 3, 64, 64)
    with pytest.raises(ValueError, match="cannot be set"):
        OnnxModel(static, input_hw=(48, 64))
    for bad in ((48,), (48, 0), (48.0, 64)):
        with pytest.raises(ValueError):
            OnnxModel(path, input_hw=bad)


@requires_onnxruntime
def test_model_with_a_static_half_precision_input(tmp_path):
    output = np.ones((1, 1, 6))
    path = write_model(tmp_path / "m.onnx", output, (1, 3, 64, 64), FLOAT16, names={0: "a"})
    model = OnnxModel(path)
    assert model.input_shape == (1, 3, 64, 64)
    (result,) = model.run(np.zeros((1, 3, 64, 64), np.float32))  # Cast to float16 on the way in.
    assert result.shape == (1, 1, 6)


@requires_onnxruntime
def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        OnnxModel(tmp_path / "missing.onnx")


@requires_onnxruntime
def test_coreml_session_keeps_the_cpu_for_the_rest(tmp_path):
    ort = import_onnxruntime()
    if COREML_PROVIDER not in ort.get_available_providers():
        pytest.skip("this onnxruntime has no CoreML provider")
    path = write_model(tmp_path / "m.onnx", np.ones((1, 1, 6)), (1, 3, 64, 64), names={0: "a"})
    assert OnnxModel(path, provider="coreml").providers == (COREML_PROVIDER, CPU_PROVIDER)


@requires_onnxruntime
def test_joints_backend_end_to_end_through_onnxruntime(tmp_path):
    metadata = {"names": {0: "hand"}, "kpt_shape": [21, 3]}
    path = write_model(tmp_path / "j.onnx", hand_output(2), (1, 3, 64, 64), **metadata)
    with JointsOnnxBackend(path, max_hands=2) as backend:
        result = backend.detect(np.zeros((48, 64, 3), np.uint8), 7)  # 8 rows of padding on top.
    assert len(result.hands) == len(result.boxes) == 2
    box = result.boxes[0]
    assert np.allclose(astuple(box)[:5], [4 / 64, 8 / 48, 26 / 64, 28 / 48, 0.9])
    assert result.hands[0].landmarks[0][:2] == pytest.approx((6 / 64, 32 / 48))
    assert result.boxes[1].x == pytest.approx(34 / 64)


@requires_onnxruntime
def test_classic_and_gesture_models_through_onnxruntime(tmp_path):
    classic = np.zeros((1, 4 + 1 + 63, 84), np.float32)  # 84 anchors for a 64x64 input.
    classic[0, :5, 3] = [32, 32, 20, 20, 0.8]
    metadata = {"names": {0: "hand"}, "kpt_shape": [21, 3]}
    path = write_model(tmp_path / "c.onnx", classic, (1, 3, 64, 64), **metadata)
    (box,) = JointsOnnxBackend(path).detect(np.zeros((64, 64, 3), np.uint8), 0).boxes
    assert box.score == pytest.approx(0.8)
    gesture = np.zeros((1, 10, 6), np.float32)
    gesture[0, 0] = [8, 8, 24, 24, 0.7, 1]
    path = write_model(tmp_path / "g.onnx", gesture, (1, 3, 64, 64), names={0: "palm", 1: "fist"})
    (box,) = GesturesOnnxBackend(path).detect(np.zeros((64, 64, 3), np.uint8), 0).boxes
    assert box.label == "fist" and box.score == pytest.approx(0.7)


@requires_onnxruntime
@pytest.mark.parametrize("kind", ["joints", "gestures"])
def test_a_config_entry_can_pin_the_input_and_ask_for_coreml(tmp_path, kind):
    # As JSON has no tuples, `input_hw` arrives as a list.
    dims = ("batch", 3, "height", "width")
    if kind == "joints":
        output, metadata = hand_output(1), {"names": {0: "hand"}, "kpt_shape": [21, 3]}
    else:
        output, metadata = np.zeros((1, 10, 6), np.float32), {"names": {0: "palm"}}
    (tmp_path / "weights").mkdir()
    write_model(tmp_path / "weights" / "m.onnx", output, dims, **metadata)
    options = {"provider": "coreml", "input_hw": [480, 640]}
    entry = {"name": "m", "label": "M", "kind": kind, "file": "weights/m.onnx", "options": options}
    config = tmp_path / "backends.json"
    config.write_text(json.dumps({"backends": [entry]}))
    (spec,) = load_config(config)
    available = import_onnxruntime().get_available_providers()
    expected = (COREML_PROVIDER, CPU_PROVIDER) if COREML_PROVIDER in available else (CPU_PROVIDER,)
    backend = spec.factory()
    try:
        session = backend._yolo._model
        assert session.input_shape == (1, 3, 480, 640) and session.providers == expected
        assert backend.detect(np.zeros((480, 640, 3), np.uint8), 0).image_width == 640
    finally:
        backend.close()
