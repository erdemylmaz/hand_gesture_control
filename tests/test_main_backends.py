"""The app with a backend manager: flags, mode awareness, switching, the menu and compare view."""

import logging
import sys
import types

import cv2
import numpy as np
import pytest

from hand_factory import POSES, make_hand
from src.camera.stream import CameraError, Frame
from src.controller.base import MockMouseController, MouseButton, MouseEventType, Point
from src.controller.media import MediaKey, MockMediaController
from src.controller.swap import SwapController
from src.fantasy.engine import EffectKind, FantasyPhase
from src.main import (
    KEY_NONE,
    MEDIAPIPE,
    AppMode,
    AppSnapshot,
    GestureControlApp,
    LiveSource,
    OpenCvWindow,
    ReplaySource,
    Tick,
    apply_model_options,
    build_app,
    build_parser,
    main,
)
from src.tracking.state_machine import GestureState
from src.ui.hud import COLOR_COMPARE, model_menu_layout
from src.vision.backends.base import BackendKind, BackendSpec
from src.vision.backends.manager import BackendManager
from src.vision.backends.registry import DEFAULT_BACKEND
from src.vision.classifier import Pose, PoseObservation
from src.vision.detector import DetectionResult, HandBox
from src.vision.pose_source import LEARNED, RULES, ClassifierUnavailable, SwitchableClassifier
from src.vision.recorder import LandmarkRecorder
from src.vision.replayer import LandmarkReplayer

WIDTH, HEIGHT = 640, 480
IMAGE = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
DT_MS = 33
NAMES = ("mediapipe", "joints", "gestures", "missing", "broken")


def hands(t_ms, pose, x=0.3, y=0.5, size=(WIDTH, HEIGHT)):
    return DetectionResult(t_ms, *size, (make_hand(POSES[pose], x=x, y=y),))


def boxes(t_ms, label, x=0.3, y=0.5, size=0.2, count=1):
    box = HandBox(x - size / 2, y - size / 2, size, size, 0.9, label)
    return DetectionResult(t_ms, WIDTH, HEIGHT, (), (box,) * count)


def nothing(t_ms):
    return DetectionResult(t_ms, WIDTH, HEIGHT, ())


class Scripted:
    """A backend that answers each frame with what the rig's plan says for it."""

    def __init__(self, respond):
        self.respond = respond
        self.calls = []
        self.closed = False

    def detect(self, image, timestamp_ms=None):
        self.calls.append(timestamp_ms)
        return self.respond(timestamp_ms)

    def close(self):
        self.closed = True


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.005
        return self.now


class FakeWindow:
    """Returns one queued key per frame and hands out queued clicks like `OpenCvWindow`."""

    def __init__(self):
        self.keys = []
        self.pending = []
        self.shown = []

    def press(self, *keys):
        self.keys.extend(ord(key) for key in keys)

    def click(self, point):
        self.pending.append(point)

    def show(self, image):
        self.shown.append(image)
        return self.keys.pop(0) if self.keys else KEY_NONE

    def poll(self):
        return self.keys.pop(0) if self.keys else KEY_NONE

    def take_clicks(self):
        clicks, self.pending = self.pending, []
        return clicks

    def close(self):
        pass


class NoSource:
    def open(self):
        pass

    def frames(self, profiler):
        return iter(())

    def close(self):
        pass


def make_specs(tmp_path, build):
    def broken():
        raise RuntimeError("cannot load")

    return [
        BackendSpec("mediapipe", "MediaPipe (API)", BackendKind.API, build("mediapipe")),
        BackendSpec("joints", "Joints", BackendKind.JOINTS, build("joints")),
        BackendSpec("gestures", "Gestures", BackendKind.GESTURES, build("gestures")),
        BackendSpec("missing", "Missing", BackendKind.JOINTS, build("missing"), tmp_path / "no.onnx"),
        BackendSpec("broken", "Broken", BackendKind.JOINTS, broken),
    ]


class Rig:
    """An app on a real `BackendManager` whose backends follow `plan`, stepped frame by frame."""

    def __init__(self, tmp_path, mode=AppMode.MOUSE, window=None, classifier=None, source=None, record_path=None):
        self.plan = {name: nothing for name in NAMES}
        self.created = {}
        self.held_at_load = {}
        self.app = None
        self.manager = BackendManager(make_specs(tmp_path, self._build), fallback="mediapipe", clock=Clock())
        self.posted = []
        self.window = window
        self.app = GestureControlApp(
            source(self.manager) if source is not None else NoSource(),
            MockMouseController(start=Point(960, 540)),
            MockMediaController(),
            SwapController(post_event=self.posted.append),
            mode=mode,
            window=window,
            record_path=record_path,
            backends=self.manager,
            classifier=classifier,
        )
        self.t_ms = 1000

    def _build(self, name):
        def build():
            # The moment a model loads is the moment a switch can stall the loop.
            self.held_at_load[name] = self.app.mouse.held_buttons if self.app else None
            self.created[name] = Scripted(lambda t_ms: self.plan[name](t_ms))
            return self.created[name]

        return build

    def frames(self, count=1, **plan):
        self.plan.update(plan)
        for _ in range(count):
            result = self.manager.detect(IMAGE, self.t_ms)
            image = IMAGE.copy() if self.window is not None else None
            self.app._step(Tick(self.t_ms / 1000, result, image))
            self.t_ms += DT_MS
        return self

    def move(self, name, make, start, stop, count=8):
        for i in range(count):
            x = start + (stop - start) * i / (count - 1)
            self.frames(**{name: lambda t_ms, x=x: make(t_ms, x)})
        return self

    def status(self):
        return self.app._hud_status(self.t_ms / 1000)

    def drag(self):
        self.frames(3, mediapipe=lambda t: hands(t, "POINTING")).frames(10, mediapipe=lambda t: hands(t, "PINCH"))
        assert MouseButton.LEFT in self.app.mouse.held_buttons
        return self


def spy(rig, method):
    """Record the held buttons at each call of a manager method."""
    seen = []
    original = getattr(rig.manager, method)

    def wrapper(*args):
        seen.append(rig.app.mouse.held_buttons)
        return original(*args)

    setattr(rig.manager, method, wrapper)
    return seen


def center(rect):
    return rect.x + rect.width // 2, rect.y + rect.height // 2


def assert_silent(rig):
    assert rig.app.summary.actions == {}
    assert rig.app.mouse.events == [] and rig.app.mouse.scroll_events == []
    assert rig.app.media.events == [] and rig.posted == []


# Command line


def test_parser_defaults_for_models():
    args = build_parser().parse_args([])
    assert (args.backend, args.compare, args.list_backends, args.classifier) == ("mediapipe", None, False, "rules")


def test_parser_takes_any_backend_name_and_only_known_classifiers():
    args = build_parser().parse_args(["--backend", "not-a-model", "--compare", "joints", "--classifier", "learned"])
    assert (args.backend, args.compare, args.classifier) == ("not-a-model", "joints", "learned")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--classifier", "neural"])


def test_parser_default_is_the_registry_default():
    assert MEDIAPIPE == DEFAULT_BACKEND


def test_list_backends_prints_each_backend_and_exits_without_building_an_app(monkeypatch, tmp_path, capsys):
    specs = make_specs(tmp_path, lambda name: lambda: None)
    monkeypatch.setattr("src.vision.backends.registry.available_backends", lambda: specs)
    monkeypatch.setattr("src.main.build_app", lambda args: pytest.fail("an app was built"))
    assert main(["--list-backends"]) == 0
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert lines[0] == ["NAME", "LABEL", "KIND", "AVAILABLE"]
    assert lines[1] == ["mediapipe", "MediaPipe", "(API)", "api", "yes"]
    assert lines[3] == ["gestures", "Gestures", "gestures", "yes"]
    assert lines[4] == ["missing", "Missing", "joints", "no"]
    assert len(lines) == 1 + len(specs)


def test_list_backends_with_the_real_registry_shows_mediapipe_available(capsys):
    assert main(["--list-backends"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[1:]]
    assert ["mediapipe", "yes"] == [rows[0][0], rows[0][-1]]


class FakeCameraStream:
    def __init__(self, camera_id, width, height):
        self.args = (camera_id, width, height)


@pytest.fixture
def live_build(monkeypatch, tmp_path):
    """`build_app` for a live session, with every device and model replaced by a fake."""
    created = {}

    def build(name):
        def factory():
            created[name] = Scripted(nothing)
            return created[name]

        return factory

    monkeypatch.setattr("src.main.CameraStream", FakeCameraStream)
    monkeypatch.setattr("src.controller.quartz_mouse.check_accessibility_permission", lambda prompt=False: True)
    monkeypatch.setattr("src.controller.quartz_mouse.QuartzMouseController", lambda: MockMouseController())
    monkeypatch.setattr("src.main.QuartzMediaController", MockMediaController)
    monkeypatch.setattr("src.main.SwapController", lambda: SwapController(post_event=lambda event: None))
    monkeypatch.setattr("src.vision.backends.manager.available_backends", lambda: make_specs(tmp_path, build))
    return lambda *argv: build_app(build_parser().parse_args(["--headless", *argv]))


def test_live_session_detects_through_a_backend_manager(live_build):
    app = live_build("--backend", "joints", "--compare", "gestures")
    assert isinstance(app.source, LiveSource) and app.source._detector is app.backends
    assert (app.backends.active, app.backends.compare) == ("joints", "gestures")
    assert app._hud_status(1.0).notices == ()


@pytest.mark.parametrize(
    "name, reason",
    [("nope", "unknown model 'nope'"), ("missing", "missing: no model file"), ("broken", "broken: cannot load")],
)
def test_a_model_that_cannot_start_leaves_mediapipe_and_says_why(live_build, caplog, name, reason):
    with caplog.at_level(logging.WARNING):
        app = live_build("--backend", name, "--compare", "joints")
    assert app.backends.active == "mediapipe"
    # A later success, here the compare backend, must not hide the reason.
    assert app.backends.compare == "joints"
    assert app._hud_status(1.0).notices == (reason,)
    assert reason in caplog.text


def test_replay_ignores_model_options_and_still_runs(tmp_path, caplog):
    path = tmp_path / "session.jsonl"
    with LandmarkRecorder(path) as recorder:
        for i in range(5):
            recorder.record(hands(1000 + i * DT_MS, "POINTING"))
    with caplog.at_level(logging.WARNING):
        code = main(["--replay", str(path), "--headless", "--backend", "gestures", "--compare", "joints"])
    assert code == 0 and "ignored in replay" in caplog.text


def test_learned_flag_without_a_model_still_runs_on_rules(tmp_path, monkeypatch, caplog):
    module = types.ModuleType("src.vision.joint_classifier")
    module.JointPoseClassifier = lambda path: pytest.fail("built without a model file")
    monkeypatch.setitem(sys.modules, "src.vision.joint_classifier", module)
    monkeypatch.setattr("src.vision.pose_source.LEARNED_CLASSIFIER_PATH", tmp_path / "absent.npz")
    path = tmp_path / "session.jsonl"
    with LandmarkRecorder(path) as recorder:
        recorder.record(hands(1000, "POINTING"))
    assert main(["--replay", str(path), "--headless", "--classifier", "learned"]) == 0
    assert "learned classifier: no model file absent.npz" in caplog.text


# Mode awareness: the cursor needs joints


@pytest.mark.parametrize("mode", list(AppMode))
def test_landmark_need_is_set_from_the_starting_mode(tmp_path, mode):
    assert Rig(tmp_path, mode).manager.need_landmarks is (mode is AppMode.MOUSE)


def test_landmark_need_follows_every_mode_change(tmp_path):
    rig = Rig(tmp_path)
    seen = []
    for mode in [AppMode.SWAP, AppMode.MEDIA, AppMode.FANTASY, AppMode.MOUSE]:
        rig.app.set_mode(mode)
        seen.append(rig.manager.need_landmarks)
    assert seen == [False, False, False, True]


def test_gesture_backend_hands_mouse_mode_to_mediapipe_and_the_hud_says_so(tmp_path):
    rig = Rig(tmp_path)
    assert rig.app.select_backend("gestures")
    rig.frames()
    assert rig.manager.primary.name == "mediapipe"
    model = rig.status().model
    assert (model.label, model.note) == ("Gestures", "-> MediaPipe (API) in MOUSE")
    assert rig.app.snapshot().backend == "mediapipe"

    rig.app.set_mode(AppMode.SWAP)
    rig.frames()
    assert rig.manager.primary.name == "gestures" and rig.status().model.note is None
    assert rig.app.snapshot().backend == "gestures"


def test_a_joints_backend_drives_the_cursor_itself(tmp_path):
    rig = Rig(tmp_path)
    rig.app.select_backend("joints")
    rig.frames(15, joints=lambda t: hands(t, "POINTING", x=0.3 + (t - 1000) / 33 * 0.01))
    assert rig.manager.primary.name == "joints" and rig.status().model.note is None
    assert MouseEventType.MOVED in [event.type for event in rig.app.mouse.events]


def test_three_finger_switch_out_of_mouse_hands_frames_back_to_the_gesture_backend(tmp_path):
    rig = Rig(tmp_path)
    rig.app.select_backend("gestures")
    rig.frames(25, mediapipe=lambda t: hands(t, "THREE_FINGER"))
    assert rig.app.mode is AppMode.SWAP
    calls = len(rig.created["gestures"].calls)
    rig.frames(2)
    assert len(rig.created["gestures"].calls) == calls + 2


def test_a_boxes_only_tick_that_lands_in_mouse_mode_is_no_hand(tmp_path):
    # FANTASY's next mode is MOUSE. The tick that completes the hold was detected by the
    # gesture backend, and it still goes to the cursor's state machine after the switch.
    rig = Rig(tmp_path, AppMode.FANTASY)
    rig.app.select_backend("gestures")
    rig.frames(25, gestures=lambda t: boxes(t, "three"))
    assert rig.app.mode is AppMode.MOUSE
    assert rig.app.mouse.events == [] and rig.app.fsm.state is GestureState.IDLE


@pytest.mark.parametrize("label", ["ok", "palm", "one", "fist", "peace"])
def test_mouse_mode_treats_boxes_as_no_hand(tmp_path, label):
    rig = Rig(tmp_path)
    for i in range(30):
        result = boxes(1000 + i * DT_MS, label, x=0.3 + i * 0.01)
        rig.app._apply_gestures(Tick(result.timestamp_ms / 1000, result))
    assert rig.app.mouse.events == [] and rig.app.fsm.state is GestureState.IDLE


# Switching at runtime: release first


def test_backend_switch_mid_drag_loads_then_releases_before_the_backend_changes(tmp_path):
    rig = Rig(tmp_path).drag()
    at_select = spy(rig, "select")
    assert rig.app.select_backend("joints")
    # Loaded while the drag still holds, so a model that fails could change nothing.
    assert rig.held_at_load["joints"] == frozenset({MouseButton.LEFT})
    assert at_select == [frozenset()]
    assert rig.app.mouse.events[-1].type is MouseEventType.LEFT_UP
    assert rig.app.fsm.state is GestureState.IDLE


def test_b_key_mid_drag_releases_first(tmp_path):
    window = FakeWindow()
    rig = Rig(tmp_path, window=window).drag()
    at_select = spy(rig, "select")
    window.press("b")
    rig.frames()
    assert rig.manager.active == "joints"
    assert at_select and all(held == frozenset() for held in at_select)


def test_compare_switch_mid_drag_loads_then_releases_first(tmp_path):
    rig = Rig(tmp_path).drag()
    at_compare = spy(rig, "set_compare")
    assert rig.app.set_compare("joints")
    assert rig.held_at_load["joints"] == frozenset({MouseButton.LEFT})
    assert at_compare == [frozenset()]


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("missing", "missing: no model file"),
        ("nope", "unknown model 'nope'"),
        ("broken", "broken: cannot load"),
    ],
)
def test_a_model_that_is_not_there_or_fails_to_load_releases_nothing(tmp_path, name, reason):
    rig = Rig(tmp_path).drag()
    events = len(rig.app.mouse.events)
    assert not rig.app.select_backend(name)
    assert rig.manager.active == "mediapipe" and rig.status().notices == (reason,)
    assert not rig.app.set_compare(name)
    assert rig.manager.compare is None and rig.status().notices == (reason, reason)
    assert MouseButton.LEFT in rig.app.mouse.held_buttons
    assert len(rig.app.mouse.events) == events and rig.app.fsm.state is GestureState.PINCH_ACTIVE


def test_b_key_mid_drag_passes_over_a_failing_model_without_releasing(tmp_path):
    window = FakeWindow()
    rig = Rig(tmp_path, window=window)
    assert rig.app.select_backend("gestures")  # Next in menu order: missing, broken, mediapipe.
    rig.drag()
    at_load = spy(rig, "load")
    at_select = spy(rig, "select")
    window.press("b")
    rig.frames(mediapipe=lambda t: hands(t, "PINCH"))
    # broken, then mediapipe while still held; select loads mediapipe again, after the release.
    assert at_load == [frozenset({MouseButton.LEFT})] * 2 + [frozenset()]
    assert at_select == [frozenset()] and rig.manager.active == "mediapipe"


def test_a_model_that_fails_to_load_is_reported_and_a_good_switch_clears_it(tmp_path):
    rig = Rig(tmp_path)
    assert not rig.app.select_backend("broken")
    assert rig.manager.active == "mediapipe" and rig.status().notices == ("broken: cannot load",)
    assert rig.app.select_backend("joints") and rig.status().notices == ()


def test_b_key_cycles_through_the_models_that_load(tmp_path):
    window = FakeWindow()
    rig = Rig(tmp_path, window=window)
    active = []
    for _ in range(4):
        window.press("b")
        rig.frames()
        active.append(rig.manager.active)
    # "missing" has no file and "broken" fails to load, so both are passed over.
    assert active == ["joints", "gestures", "mediapipe", "joints"]


def test_v_key_cycles_compare_through_off_and_each_other_model(tmp_path):
    window = FakeWindow()
    rig = Rig(tmp_path, window=window)
    compare = []
    for _ in range(4):
        window.press("v")
        rig.frames()
        compare.append(rig.manager.compare)
    assert compare == ["joints", "gestures", None, "joints"]


def test_only_one_model_means_nothing_to_cycle(tmp_path):
    manager = BackendManager(
        [BackendSpec("mediapipe", "MediaPipe (API)", BackendKind.API, lambda: Scripted(nothing))]
    )
    app = GestureControlApp(
        NoSource(), MockMouseController(), MockMediaController(), SwapController(post_event=[].append), backends=manager
    )
    app.cycle_backend()
    app.cycle_compare()
    assert manager.active == "mediapipe" and manager.compare is None
    assert app._hud_status(1.0).notices == ("no other model available", "no other model to compare")


# The HUD menu, through clicks


def test_header_click_opens_the_menu_and_a_row_click_selects_and_closes_it(tmp_path):
    window = FakeWindow()
    rig = Rig(tmp_path, window=window)
    layout = model_menu_layout(len(NAMES))
    window.click(center(layout.header))
    rig.frames()
    menu = rig.status().model
    assert menu.is_open and [item.name for item in menu.items] == list(NAMES)
    assert [item.active for item in menu.items] == [True, False, False, False, False]
    assert [item.available for item in menu.items] == [True, True, True, False, True]
    window.click(center(layout.rows[1]))
    rig.frames()
    assert rig.manager.active == "joints" and not rig.status().model.is_open


def test_versus_click_toggles_compare_and_keeps_the_menu_open(tmp_path):
    window = FakeWindow()
    rig = Rig(tmp_path, window=window)
    layout = model_menu_layout(len(NAMES))
    window.click(center(layout.header))
    window.click(center(layout.versus[2]))
    rig.frames()
    assert rig.manager.compare == "gestures" and rig.status().model.is_open
    assert [item.compare for item in rig.status().model.items] == [False, False, True, False, False]
    window.click(center(layout.versus[2]))
    rig.frames()
    assert rig.manager.compare is None


def test_versus_on_the_active_or_a_missing_model_says_why(tmp_path):
    rig = Rig(tmp_path)
    assert not rig.app.toggle_compare("mediapipe")
    assert rig.status().notices == ("mediapipe is already the active model",)
    assert not rig.app.toggle_compare("missing")
    assert rig.status().notices == ("missing: no model file",)


def test_unavailable_row_click_says_no_model_file(tmp_path):
    rig = Rig(tmp_path)
    layout = model_menu_layout(len(NAMES))
    rig.app.handle_click(*center(layout.header))
    rig.app.handle_click(*center(layout.rows[3]))
    assert rig.manager.active == "mediapipe" and rig.status().notices == ("missing: no model file",)


def test_a_click_elsewhere_closes_the_menu(tmp_path):
    rig = Rig(tmp_path)
    rig.app.handle_click(*center(model_menu_layout(len(NAMES)).header))
    assert rig.status().model.is_open
    rig.app.handle_click(600, 400)
    assert not rig.status().model.is_open and rig.manager.active == "mediapipe"


def test_a_pinch_over_the_window_cannot_open_the_menu_or_pick_a_model(tmp_path):
    # Over the app's own window the pinch's real button press comes back as a click.
    window = FakeWindow()
    rig = Rig(tmp_path, window=window).drag()
    layout = model_menu_layout(len(NAMES))
    at_select = spy(rig, "select")
    for point in (layout.header, layout.rows[2]):
        window.click(center(point))
        rig.frames(mediapipe=lambda t: hands(t, "PINCH"))
        assert not rig.status().model.is_open
    assert rig.manager.active == "mediapipe" and at_select == []
    assert MouseButton.LEFT in rig.app.mouse.held_buttons


@pytest.mark.parametrize("letting_go", ["POINTING", None])  # Opening the hand, or losing it.
def test_clicks_count_again_from_the_second_frame_after_the_pinch_lets_go(tmp_path, letting_go):
    window = FakeWindow()
    rig = Rig(tmp_path, window=window).drag()
    header = center(model_menu_layout(len(NAMES)).header)
    after = (lambda t: hands(t, letting_go)) if letting_go else nothing
    while rig.app.mouse.held_buttons:
        window.click(header)
        rig.frames(mediapipe=after)
        assert not rig.status().model.is_open
    window.click(header)
    rig.frames(mediapipe=after)
    assert rig.status().model.is_open


def test_a_click_read_after_a_key_released_the_pinch_is_still_ignored(tmp_path):
    # The key is handled before the clicks are read, so the button is already up by then.
    window = FakeWindow()
    rig = Rig(tmp_path, window=window).drag()
    header = center(model_menu_layout(len(NAMES)).header)
    window.press("m")
    window.click(header)
    rig.frames(mediapipe=lambda t: hands(t, "PINCH"))
    assert rig.app.mode is AppMode.SWAP and not rig.app.mouse.held_buttons
    assert not rig.status().model.is_open
    opened = []
    for _ in range(2):
        window.click(header)
        rig.frames(mediapipe=lambda t: hands(t, "PINCH"))
        opened.append(rig.status().model.is_open)
    assert opened == [False, True]


def test_rows_cannot_be_clicked_while_the_menu_is_closed(tmp_path):
    rig = Rig(tmp_path)
    rig.app.handle_click(*center(model_menu_layout(len(NAMES)).rows[1]))
    assert rig.manager.active == "mediapipe"


def test_without_a_manager_there_is_no_menu_and_no_switching(tmp_path):
    # Replay: the source plays recorded results, so there is no manager to switch.
    window = FakeWindow()
    ticks = [Tick(1 + i * 0.033, hands(1000 + i * DT_MS, "POINTING"), IMAGE.copy()) for i in range(4)]

    class Ticks(NoSource):
        def frames(self, profiler):
            return iter(ticks)

    app = GestureControlApp(
        Ticks(), MockMouseController(), MockMediaController(), SwapController(post_event=[].append), window=window
    )
    window.press("b", "v")
    window.click(center(model_menu_layout(5).header))
    app.run()
    status = app._hud_status(2.0)
    assert status.model is None and status.compare == () and status.notices == ()
    assert app.snapshot().backend == ""
    assert len(window.shown) == 4


def test_opencv_window_registers_its_click_callback_after_the_first_frame(monkeypatch):
    calls = []
    monkeypatch.setattr(cv2, "imshow", lambda title, image: calls.append("imshow"))
    monkeypatch.setattr(cv2, "setMouseCallback", lambda title, callback: calls.append(callback))
    monkeypatch.setattr(cv2, "waitKey", lambda delay: KEY_NONE)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda title, prop: 1.0)
    window = OpenCvWindow()
    assert window.take_clicks() == []
    window.show(IMAGE)
    window.show(IMAGE)
    assert calls[0] == "imshow" and calls.count("imshow") == 2 and len(calls) == 3
    callback = calls[1]
    callback(cv2.EVENT_LBUTTONDOWN, 30, 50, 0, None)
    callback(cv2.EVENT_MOUSEMOVE, 31, 51, 0, None)
    callback(cv2.EVENT_LBUTTONUP, 30, 50, 0, None)
    callback(cv2.EVENT_RBUTTONDOWN, 30, 50, 0, None)
    callback(cv2.EVENT_LBUTTONDOWN, 40, 60, 0, None)
    assert window.take_clicks() == [(30, 50), (40, 60)]
    assert window.take_clicks() == []


def test_opencv_window_closed_with_its_button_means_quit_even_when_opencv_raises(monkeypatch):
    # OpenCV 5 raises for a window that is gone; 4 returned 0 for it.
    def gone(title, prop):
        raise cv2.error("window not found")

    monkeypatch.setattr(cv2, "imshow", lambda title, image: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda title, callback: None)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: KEY_NONE)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda title, prop: 1.0)
    window = OpenCvWindow()
    assert window.show(IMAGE) == KEY_NONE
    monkeypatch.setattr(cv2, "getWindowProperty", gone)
    assert window.poll() == ord("q") and window.show(IMAGE) == ord("q")


# Results without joints drive the other modes


def palm_box(t_ms, x):
    return boxes(t_ms, "palm", x=x)


def test_swap_swipes_from_boxes_change_spaces(tmp_path):
    rig = Rig(tmp_path, AppMode.SWAP)
    rig.app.select_backend("gestures")
    rig.frames(12, gestures=lambda t: palm_box(t, 0.3)).move("gestures", palm_box, 0.3, 0.7)
    rig.frames(30, gestures=lambda t: palm_box(t, 0.7)).move("gestures", palm_box, 0.7, 0.3)
    assert rig.app.summary.actions == {"next_space": 1, "previous_space": 1}
    assert {"DISARMED", "ARMED", "COOLDOWN"} <= rig.app.summary.states_seen
    assert rig.app.summary.hand_frames == rig.app.summary.frames


def test_media_actions_from_boxes(tmp_path):
    rig = Rig(tmp_path, AppMode.MEDIA)
    rig.app.select_backend("gestures")
    rig.frames(10, gestures=lambda t: boxes(t, "like"))
    rig.frames(12, gestures=lambda t: boxes(t, "palm", 0.5, 0.7))
    for i in range(8):
        y = 0.7 - 0.4 * i / 7
        rig.frames(gestures=lambda t, y=y: boxes(t, "palm", 0.5, y))
    assert rig.app.summary.actions == {"play_pause": 1, "volume_up": 1}
    assert [event.key for event in rig.app.media.events] == [MediaKey.PLAY_PAUSE] * 2 + [MediaKey.VOLUME_UP] * 2


def test_three_finger_boxes_switch_the_mode(tmp_path):
    rig = Rig(tmp_path, AppMode.SWAP)
    rig.app.select_backend("gestures")
    rig.frames(25, gestures=lambda t: boxes(t, "three"))
    assert rig.app.mode is AppMode.MEDIA
    assert_silent(rig)


@pytest.mark.parametrize("label, effect", [("fist", EffectKind.CHIDORI), ("palm", EffectKind.RASENGAN)])
def test_fantasy_effects_from_boxes_are_drawn_on_the_box(tmp_path, label, effect):
    rig = Rig(tmp_path, AppMode.FANTASY)
    rig.app.select_backend("gestures")
    rig.frames(15, gestures=lambda t: boxes(t, label, 0.5, 0.5, size=0.3))
    fantasy = rig.app._swipe_modes[AppMode.FANTASY]
    assert (fantasy.engine.phase, fantasy.engine.effect) == (FantasyPhase.ACTIVE, effect)
    image = IMAGE.copy()
    fantasy.render(image, rig.t_ms / 1000)
    rows, columns = np.nonzero(image.any(axis=2))
    assert abs((rows.min() + rows.max()) / 2 - HEIGHT / 2) < 30
    assert abs((columns.min() + columns.max()) / 2 - WIDTH / 2) < 30
    assert rig.app.summary.actions == {effect.value: 1}  # An effect is FANTASY's only "action".
    assert rig.app.mouse.events == [] and rig.app.media.events == [] and rig.posted == []


def test_fantasy_effect_grows_with_the_box(tmp_path):
    def drawn_area(size):
        rig = Rig(tmp_path, AppMode.FANTASY)
        rig.app.select_backend("gestures")
        rig.frames(15, gestures=lambda t: boxes(t, "palm", 0.5, 0.5, size=size))
        image = IMAGE.copy()
        rig.app._swipe_modes[AppMode.FANTASY].render(image, rig.t_ms / 1000)
        return np.count_nonzero(image.any(axis=2))

    assert drawn_area(0.2) < drawn_area(0.4)


# Compare view: display only


@pytest.mark.parametrize("mode", list(AppMode))
def test_the_compared_backend_never_fires_anything(tmp_path, mode):
    rig = Rig(tmp_path, mode)
    assert rig.app.set_compare("gestures")
    rig.frames(25, gestures=lambda t: boxes(t, "three"))  # Would switch modes.
    rig.frames(10, gestures=lambda t: boxes(t, "like"))  # Would play or pause.
    rig.frames(12, gestures=lambda t: palm_box(t, 0.3)).move("gestures", palm_box, 0.3, 0.7)
    rig.app.set_compare("joints")
    rig.frames(3, joints=lambda t: hands(t, "POINTING", x=0.3))
    rig.move("joints", lambda t, x: hands(t, "POINTING", x=x), 0.3, 0.6, count=10)
    rig.frames(10, joints=lambda t: hands(t, "PINCH"))  # Would click.
    rig.frames(15, joints=lambda t: hands(t, "FIST"))  # Would light Chidori.
    assert rig.manager.secondary is not None and rig.app.mode is mode
    assert_silent(rig)
    assert rig.app._swipe_modes.get(AppMode.FANTASY).state_name == "IDLE"
    assert rig.app.fsm.state is GestureState.IDLE


def test_compare_table_shows_label_latency_hands_and_pose_per_backend(tmp_path):
    rig = Rig(tmp_path)
    rig.app.set_compare("gestures")
    rig.frames(3, mediapipe=lambda t: hands(t, "POINTING"), gestures=lambda t: boxes(t, "palm", count=2))
    first, second = rig.status().compare
    assert (first.label, first.hands, first.pose) == ("MediaPipe (API)", 1, "POINTING")
    assert (second.label, second.hands, second.pose) == ("Gestures", 2, "OPEN_PALM")
    assert (first.p50_ms, first.p95_ms) == rig.manager.latency("mediapipe") == pytest.approx((5.0, 5.0))
    assert (second.p50_ms, second.p95_ms) == rig.manager.latency("gestures")


def test_compare_with_nothing_found_shows_a_dash(tmp_path):
    rig = Rig(tmp_path)
    rig.app.set_compare("joints")
    rig.frames()
    assert [(row.hands, row.pose) for row in rig.status().compare] == [(0, "-"), (0, "-")]


def test_compared_result_is_drawn_in_its_own_color(tmp_path):
    window = FakeWindow()
    rig = Rig(tmp_path, window=window)
    rig.frames(mediapipe=lambda t: hands(t, "POINTING", x=0.6, y=0.7))
    assert not np.any(np.all(window.shown[-1] == np.array(COLOR_COMPARE, np.uint8), axis=2))
    rig.app.set_compare("joints")
    rig.frames(joints=lambda t: hands(t, "POINTING", x=0.4, y=0.7))
    assert np.any(np.all(window.shown[-1] == np.array(COLOR_COMPARE, np.uint8), axis=2))


def test_no_compare_view_while_the_compared_model_is_the_fallback(tmp_path):
    rig = Rig(tmp_path)
    rig.app.select_backend("gestures")
    rig.app.set_compare("mediapipe")
    rig.frames()
    assert rig.manager.secondary is None and rig.status().compare == ()
    assert [item.compare for item in rig.status().model.items][0]


# The learned classifier


class FakeLearned:
    def __init__(self, pose):
        self.pose = pose
        self.aspect_ratio = None
        self.seen_aspects = []

    def classify(self, hand):
        self.seen_aspects.append(self.aspect_ratio)
        return PoseObservation(self.pose, 1.0, 1.0)


def learned_rig(tmp_path, pose, mode=AppMode.MOUSE, window=None):
    learned = FakeLearned(pose)
    rig = Rig(tmp_path, mode, window=window, classifier=SwitchableClassifier(load_learned=lambda: learned))
    return rig, learned


def test_learned_classifier_drives_the_cursor_and_gets_each_frames_aspect_ratio(tmp_path):
    rig, learned = learned_rig(tmp_path, Pose.FIST)
    assert rig.app.set_classifier(LEARNED)
    rig.frames(5, mediapipe=lambda t: hands(t, "POINTING"))
    rig.frames(3, mediapipe=lambda t: hands(t, "POINTING", size=(480, 480)))
    assert rig.app.fsm.state is GestureState.CLUTCH_ACTIVE  # The rules would say POINTING.
    assert set(learned.seen_aspects[:5]) == {WIDTH / HEIGHT} and set(learned.seen_aspects[-3:]) == {1.0}
    assert rig.status().classifier == "learned"


def test_learned_classifier_reaches_the_mode_switch_and_the_swipes(tmp_path):
    rig, _ = learned_rig(tmp_path, Pose.OPEN_PALM, AppMode.SWAP)
    rig.app.set_classifier(LEARNED)
    rig.frames(12, mediapipe=lambda t: hands(t, "FIST", 0.3))
    rig.move("mediapipe", lambda t, x: hands(t, "FIST", x), 0.3, 0.7)
    assert rig.app.summary.actions == {"next_space": 1}


def test_a_learned_classifier_that_is_missing_stays_on_rules_and_says_so(tmp_path):
    def missing():
        raise ClassifierUnavailable("module missing")

    rig = Rig(tmp_path, classifier=SwitchableClassifier(load_learned=missing)).drag()
    assert not rig.app.set_classifier(LEARNED)
    assert rig.app.classifier.name == RULES
    assert rig.status().notices == ("learned classifier: module missing",)
    assert MouseButton.LEFT in rig.app.mouse.held_buttons  # Nothing switched, nothing released.


def test_c_key_toggles_the_classifier_and_releases_first(tmp_path):
    window = FakeWindow()
    rig, _ = learned_rig(tmp_path, Pose.POINTING, window=window)
    rig.drag()
    seen = []
    original = rig.app.classifier.use

    def use(name):
        seen.append(rig.app.mouse.held_buttons)
        return original(name)

    rig.app.classifier.use = use
    window.press("c")
    rig.frames()
    assert rig.app.classifier.name == LEARNED and seen == [frozenset()]
    window.press("c")
    rig.frames()
    assert rig.app.classifier.name == RULES


def test_classifier_flag_is_applied_at_start(tmp_path):
    rig, _ = learned_rig(tmp_path, Pose.POINTING)
    apply_model_options(rig.app, build_parser().parse_args(["--classifier", "learned"]))
    assert rig.app.classifier.name == LEARNED and rig.manager.active == "mediapipe"


# Snapshot, recording and the whole live loop


def test_snapshot_keeps_its_fields_and_appends_the_backend(tmp_path):
    assert AppSnapshot._fields == ("mode", "state", "pose", "last_action", "backend")
    assert AppSnapshot("mouse", "IDLE", "UNKNOWN", None).backend == ""
    rig = Rig(tmp_path, AppMode.SWAP)
    assert rig.app.snapshot().backend == "mediapipe"
    rig.frames(8, mediapipe=lambda t: hands(t, "OPEN_PALM"))
    assert rig.app.snapshot()[:4] == ("swap", "ARMED", "OPEN_PALM", None)


class FakeCamera:
    def __init__(self, timestamps):
        self.frames = [Frame(IMAGE.copy(), i + 1, t) for i, t in enumerate(timestamps)]
        self.stopped = False

    def start(self):
        pass

    def read(self, timeout=None):
        if not self.frames:
            raise CameraError("capture ended")
        return self.frames.pop(0)

    def stop(self):
        self.stopped = True


def test_live_recording_keeps_boxes_and_replays_the_same_actions(tmp_path):
    timestamps = [1.0 + i * DT_MS / 1000 for i in range(30)]
    swipe = {int(t * 1000): 0.3 if i < 12 else min(0.3 + (i - 12) * 0.4 / 7, 0.7) for i, t in enumerate(timestamps)}
    path = tmp_path / "live.jsonl"
    camera = FakeCamera(timestamps)
    rig = Rig(tmp_path, AppMode.SWAP, source=lambda manager: LiveSource(camera, manager), record_path=path)
    rig.app.select_backend("gestures")
    rig.plan["gestures"] = lambda t_ms: palm_box(t_ms, swipe[t_ms])
    with pytest.raises(CameraError):
        rig.app.run()
    assert rig.app.summary.actions == {"next_space": 1}
    assert camera.stopped and all(backend.closed for backend in rig.created.values())

    replayer = LandmarkReplayer(path)
    assert replayer.metadata == {"mode": "swap", "backend": "gestures"}
    assert all(result.boxes and not result.hands for result in replayer)
    replay = GestureControlApp(
        ReplaySource(path), MockMouseController(), MockMediaController(), SwapController(post_event=[].append), mode=AppMode.SWAP
    )
    assert replay.run().actions == {"next_space": 1}
