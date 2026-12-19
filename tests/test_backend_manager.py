import numpy as np
import pytest

from src.vision.backends.base import BackendKind, BackendSpec
from src.vision.backends.manager import BackendManager
from src.vision.detector import DetectionResult, HandBox

FRAME = np.zeros((48, 64, 3), np.uint8)


class FakeBackend:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.calls: list[int | None] = []
        self.closed = False

    def detect(self, image_bgr, timestamp_ms=None):
        self.calls.append(timestamp_ms)
        return DetectionResult(timestamp_ms or 0, 64, 48, (), (HandBox(0, 0, 1, 1, label=self.tag),))

    def close(self) -> None:
        self.closed = True


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.005
        return self.now


def make(tmp_path, **kwargs):
    created: dict[str, FakeBackend] = {}

    def factory(tag):
        def build():
            created[tag] = FakeBackend(tag)
            return created[tag]

        return build

    def broken():
        raise RuntimeError("cannot load")

    specs = [
        BackendSpec("api", "API", BackendKind.API, factory("api")),
        BackendSpec("joints", "Joints", BackendKind.JOINTS, factory("joints")),
        BackendSpec("gestures", "Gestures", BackendKind.GESTURES, factory("gestures")),
        BackendSpec("missing", "Missing", BackendKind.JOINTS, factory("missing"), tmp_path / "no.onnx"),
        BackendSpec("broken", "Broken", BackendKind.JOINTS, broken),
    ]
    return BackendManager(specs, fallback="api", clock=Clock(), **kwargs), created


def label(result: DetectionResult) -> str:
    return result.boxes[0].label


def test_starts_on_the_fallback_and_creates_others_lazily(tmp_path):
    manager, created = make(tmp_path)
    assert manager.active == "api" and set(created) == {"api"}
    assert label(manager.detect(FRAME, 1)) == "api"
    assert manager.select("joints") and set(created) == {"api", "joints"}
    assert label(manager.detect(FRAME, 2)) == "joints"
    assert manager.primary.name == "joints" and manager.secondary is None


def test_unusable_backend_keeps_the_selection_and_reports_why(tmp_path):
    manager, _ = make(tmp_path, active="missing")
    assert manager.active == "api" and "no.onnx" in manager.error
    assert not manager.select("broken") and "cannot load" in manager.error
    assert not manager.select("nope") and manager.active == "api"
    assert manager.select("joints") and manager.error is None


def test_unknown_fallback_is_an_error(tmp_path):
    with pytest.raises(KeyError):
        BackendManager([], fallback="api")


def test_landmark_need_routes_a_gesture_backend_to_the_fallback(tmp_path):
    manager, created = make(tmp_path, active="gestures")
    assert label(manager.detect(FRAME, 1)) == "gestures"
    manager.need_landmarks = True
    assert manager.effective == "api" and label(manager.detect(FRAME, 2)) == "api"
    assert created["gestures"].calls == [1]
    manager.select("joints")
    assert manager.effective == "joints"


def test_compare_runs_a_second_backend_on_the_same_frame(tmp_path):
    manager, created = make(tmp_path)
    assert manager.set_compare("joints")
    assert label(manager.detect(FRAME, 7)) == "api"
    assert manager.secondary.name == "joints" and created["joints"].calls == [7]
    assert manager.latency("joints") == pytest.approx((5.0, 5.0))
    assert not manager.set_compare("broken") and manager.compare == "joints"
    manager.select("joints")  # Comparing a backend with itself makes no sense.
    assert manager.compare is None
    assert manager.set_compare(None) and manager.latency("gestures") is None


def test_cycle_skips_backends_that_do_not_load(tmp_path):
    manager, _ = make(tmp_path)
    assert [manager.cycle() for _ in range(4)] == ["joints", "gestures", "api", "joints"]


def test_close_releases_every_backend(tmp_path):
    manager, created = make(tmp_path)
    manager.select("joints")
    manager.close()
    assert all(backend.closed for backend in created.values())


def test_load_creates_a_backend_without_selecting_it_and_says_why_one_cannot(tmp_path):
    manager, created = make(tmp_path, active="api")
    assert manager.load("joints") is None and "joints" in created
    assert manager.active == "api" and label(manager.detect(FRAME, 1)) == "api"
    assert manager.load("broken") == "broken: cannot load"
    assert "no.onnx" in manager.load("missing") and "unknown backend" in manager.load("nope")
    assert manager.error is None and manager.active == "api"
    assert manager.select("joints") and set(created) == {"api", "joints"}


def test_a_later_success_clears_only_an_error_of_the_same_request(tmp_path):
    manager, _ = make(tmp_path)
    assert not manager.select("broken")
    assert manager.set_compare("joints") and manager.load("gestures") is None
    assert manager.error == "broken: cannot load"
    assert not manager.set_compare("missing") and "no.onnx" in manager.error
    assert manager.select("gestures") and "no.onnx" in manager.error
    assert manager.set_compare(None) and manager.error is None
