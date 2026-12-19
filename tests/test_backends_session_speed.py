import argparse
import json

import numpy as np
import pytest

from src.vision.backends.session_speed import load_frame, main, measure, parse_hw
from test_backends_session import hand_output, requires_onnxruntime, write_model

METADATA = {"names": {0: "hand"}, "kpt_shape": [21, 3]}


def test_parse_hw_reads_height_by_width():
    assert parse_hw("480x640") == (480, 640) and parse_hw("48X64") == (48, 64)
    for bad in ("480", "0x640", "ax640"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_hw(bad)


def test_default_frame_is_the_same_noise_every_time(tmp_path):
    frame = load_frame(None)
    assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
    assert np.array_equal(frame, load_frame(None))
    with pytest.raises(FileNotFoundError):
        load_frame(tmp_path / "none.jpg")


@requires_onnxruntime
def test_measure_reports_every_setup_and_one_that_cannot_be_pinned(tmp_path):
    dynamic = write_model(tmp_path / "d.onnx", hand_output(1), ("batch", 3, "h", "w"), **METADATA)
    static = write_model(tmp_path / "s.onnx", hand_output(1), (1, 3, 64, 64), **METADATA)
    rows = measure([dynamic, static], ["cpu"], (48, 64), load_frame(None), 1, 2, 1)
    assert [(row["model"], row["setup"]) for row in rows] == [
        ("d.onnx", "cpu dynamic"),
        ("d.onnx", "cpu pinned"),
        ("s.onnx", "cpu pinned"),  # Errors come first, as they are known before measuring.
        ("s.onnx", "cpu dynamic"),
    ]
    assert rows[1]["input"] == [48, 64] and rows[0]["input"] == [480, 640]
    assert "cannot be set" in rows[2]["error"] and rows[3]["input"] == [64, 64]
    assert all(row["run_p50"] <= row["run_p95"] for row in rows if "error" not in row)


@requires_onnxruntime
def test_main_prints_json_lines_with_the_load_around_them(tmp_path, capsys):
    path = write_model(tmp_path / "d.onnx", hand_output(1), ("batch", 3, "h", "w"), **METADATA)
    argv = [str(path), "--providers", "cpu", "--rounds", "1", "--per-round", "2", "--warmup", "1"]
    assert main(argv) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert "load_before" in lines[0] and "load_after" in lines[-1]
    assert [line["setup"] for line in lines[1:-1]] == ["cpu dynamic", "cpu pinned"]
