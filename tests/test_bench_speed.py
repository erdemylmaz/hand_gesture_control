"""Speed benchmark: frame selection, cold start and latency with a fake backend and clock."""

import functools
import json

import numpy as np
import pytest

from benchmarks import speed
from benchmarks.clips.labels import Segment, read_labels, write_labels
from benchmarks.clips.protocol import PROTOCOL_VERSION
from benchmarks.clips.video import ClipWriter
from src.vision.backends.base import BackendKind, BackendSpec
from src.vision.detector import DetectionResult, HandBox


class FakeBackend:
    def __init__(self):
        self.seen = []
        self.closed = 0

    def detect(self, image, timestamp_ms=None):
        self.seen.append((image.shape, timestamp_ms))
        return DetectionResult(timestamp_ms, image.shape[1], image.shape[0], ())

    def close(self):
        self.closed += 1


class StepClock:
    """Every read is `step` seconds after the previous one."""

    def __init__(self, step):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


def test_measure_times_cold_start_and_leaves_warmup_out():
    frames = speed.synthetic_frames(12, size=(32, 24))
    backend = FakeBackend()
    result = speed.measure(lambda: backend, frames, warmup=3, clock=StepClock(0.002))
    assert result["load_ms"] == pytest.approx(2.0)
    assert result["first_inference_ms"] == pytest.approx(2.0)
    assert result["cold_start_ms"] == pytest.approx(4.0)
    assert result["frames_measured"] == 12 - 1 - 3
    assert result["latency_ms"]["p50"] == pytest.approx(2.0) and result["latency_ms"]["p99"] == pytest.approx(2.0)
    assert result["fps_from_mean"] == pytest.approx(500.0)
    assert result["hand_found_rate"] == 0.0
    assert len(backend.seen) == 12 and backend.closed == 1
    assert [stamp for _, stamp in backend.seen] == sorted({stamp for _, stamp in backend.seen})


def test_measure_resizes_before_timing():
    backend = FakeBackend()
    result = speed.measure(lambda: backend, speed.synthetic_frames(6, size=(32, 24)), warmup=1, size=(16, 12))
    assert result["size"] == [16, 12]
    assert {shape for shape, _ in backend.seen} == {(12, 16, 3)}


def test_synthetic_frames_say_there_is_no_hand():
    frames = speed.synthetic_frames(3, size=(32, 24))
    assert frames.info["hand_in_frame"] is False and frames.info["source"] == "synthetic"
    assert not np.array_equal(frames.images[0], frames.images[1])  # Fresh noise per frame.


def bars(index):
    """The frame index as 8 black or white columns of 4 pixels, which H.264 keeps intact."""
    image = np.zeros((24, 32, 3), np.uint8)
    for bit in range(8):
        if index >> bit & 1:
            image[:, bit * 4 : bit * 4 + 4] = 255
    return image


def read_bars(image):
    return sum(1 << bit for bit in range(8) if image[:, bit * 4 + 1 : bit * 4 + 3].mean() > 128)


@pytest.fixture
def clip(tmp_path):
    """96 frames at 32 fps: a rest, then a pose with GO at 40 and the hold until 88."""
    writer = ClipWriter(tmp_path / "c.mp4", (32, 24), 30.0)
    for index in range(96):
        writer.write(bars(index))
    writer.release()
    header = {"protocol": PROTOCOL_VERSION, "clip_id": "c", "condition": "normal", "video": "c.mp4", "mirrored": True}
    times = [3.0 + index / 32 for index in range(96)]
    segments = [Segment(0, "rest", "hands_out_of_view", 1, 0, 8, 30, 32), Segment(1, "pose", "FIST", 1, 32, 40, 88, 96)]
    write_labels(tmp_path / "c.jsonl", header, times, list(range(96)), segments, [], {})
    return read_labels(tmp_path / "c.jsonl")


def test_clip_frames_are_contiguous_runs_after_the_settle(clip):
    frames = speed.clip_frames([clip], 10, seed=0, run_length=10)
    assert frames.info["source"] == "clips" and frames.info["hand_in_frame"] is True
    assert frames.info["runs"] == 1 and frames.info["clips"] == ["c"]
    first = read_bars(frames.images[0])
    # Settled from GO + 32 frames (1 s at 32 fps); the run must end by frame 88.
    assert 72 <= first <= 78
    assert [read_bars(image) for image in frames.images] == list(range(first, first + 10))
    steps = np.diff(frames.timestamps_ms)
    assert set(steps) <= {31, 32}  # Recorded 1/32 s steps in whole milliseconds.


def test_clip_frames_without_long_enough_windows_are_empty(clip):
    assert speed.clip_frames([clip], 10, run_length=40).images == []


class OptionsBackend(FakeBackend):
    def __init__(self, model_path=None, conf=0.25, provider="cpu", threads=0, clock=None):
        super().__init__()


def test_cli_falls_back_to_synthetic_frames_and_writes_json(tmp_path, monkeypatch, capsys):
    factory = functools.partial(OptionsBackend, "m.onnx", provider="coreml", threads=4)
    spec = BackendSpec("fake", "Fake", BackendKind.JOINTS, factory=factory)
    monkeypatch.setattr(speed, "load_registry", lambda: (lambda: [spec], lambda name: factory()))
    out = tmp_path / "results"
    argv = ["--backend", "fake", "--clips", str(tmp_path / "none"), "--frames", "5", "--warmup", "2", "--out", str(out)]
    assert speed.main([*argv, "--size", "64x48", "--size", "32x24"]) == 0
    [path] = out.glob("speed__fake__*.json")
    result = json.loads(path.read_text())
    assert result["frames"]["hand_in_frame"] is False
    assert result["frames"]["warmup"] == 2 and result["frames"]["measured"] == 5
    assert [entry["size"] for entry in result["sizes"]] == [[64, 48], [32, 24]]
    assert [entry["first_in_process"] for entry in result["sizes"]] == [True, False]
    assert result["sizes"][0]["frames_measured"] == 5
    assert (result["provider"], result["threads"]) == ("coreml", 4)
    assert result["options"] == {"conf": 0.25, "provider": "coreml", "threads": 4, "clock": None}
    assert result["meta"]["backend"] == "fake" and result["machine"]["cpu_count"]
    out_text = capsys.readouterr().out
    assert "no (synthetic)" in out_text and "| coreml / 4 |" in out_text
    assert " cold (" in out_text and " warm (" in out_text


class BoxOnlyBackend(FakeBackend):
    def detect(self, image, timestamp_ms=None):
        box = HandBox(0.1, 0.1, 0.2, 0.2, label="palm")
        return DetectionResult(timestamp_ms, image.shape[1], image.shape[0], (), (box,))


def test_boxes_count_as_found_hands():
    result = speed.measure(BoxOnlyBackend, speed.synthetic_frames(6, size=(32, 24)), warmup=1)
    assert result["hand_found_rate"] == 1.0


def test_cli_rejects_an_unknown_backend(monkeypatch, capsys):
    monkeypatch.setattr(speed, "load_registry", lambda: (lambda: [], lambda name: None))
    assert speed.main(["--backend", "nope"]) == 2


def test_size_parsing():
    assert speed.parse_size("1280x720") == (1280, 720)
    with pytest.raises(Exception):
        speed.parse_size("12x")
