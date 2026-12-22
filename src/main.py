"""Application entry point: wires capture, detection, gestures, drivers and the HUD together.

Capture runs on `CameraStream`'s thread and hands over only the newest frame. All
other work stays on the main thread, because macOS requires it for OpenCV windows.

    .venv/bin/python -m src.main --mode swap
    .venv/bin/python -m src.main --mode fantasy
    .venv/bin/python -m src.main --backend mediapipe --compare NAME
    .venv/bin/python -m src.main --list-backends
    .venv/bin/python -m src.main --replay records/session.jsonl --headless

Replay drives mock controllers, so a recording can never move the real cursor.
Modes are mutually exclusive, and switching one releases everything first. So does
switching the hand model or the pose classifier: nothing held survives a switch.
A live session runs its models through a `BackendManager`; replay has none, so it
plays the recorded results and offers no model switching.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol, TextIO

import cv2
import numpy as np

from src.camera.stream import CameraError, CameraStream
from src.controller.base import BaseMouseController, MockMouseController
from src.controller.media import BaseMediaController, MockMediaController, QuartzMediaController
from src.controller.scroll import ScrollController
from src.controller.swap import SwapController
from src.fantasy.mode import FantasyMode
from src.fantasy.sound import AfplayAudioPlayer, BaseSoundPlayer, MockSoundPlayer
from src.tracking.cursor_controller import CursorController
from src.tracking.state_machine import GestureState, GestureStateMachine
from src.ui.hud import CompareRow, HudStatus, HUDVisualizer, PinchFeedback, model_menu_layout
from src.ui.model_menu import HitKind, MenuItem, ModelMenu, hit_test
from src.utils.profiler import LatencyProfiler, Trace
from src.vision.classifier import Pose, TemporalVotingFilter
from src.vision.detector import DetectionResult
from src.vision.dynamic_gestures import SwipeDetector, SwipeDirection
from src.vision.pose_source import (
    CLASSIFIERS,
    LEARNED,
    RULES,
    HandClassifier,
    SwitchableClassifier,
    observe,
)
from src.vision.recorder import LandmarkRecorder
from src.vision.replayer import LandmarkReplayer, ReplayFormatError

if TYPE_CHECKING:
    # The backends are imported where they are used, so replay never loads model code.
    from src.vision.backends.base import HandBackend
    from src.vision.backends.manager import BackendManager, BackendRun

logger = logging.getLogger(__name__)

WINDOW_TITLE = "Hand Gesture Control"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
# Short enough that hand-loss timeouts and stop requests are served while the camera stalls.
CAMERA_READ_TIMEOUT = 0.05
HAND_LOSS_TIMEOUT = 0.2
POSE_ACTION_COOLDOWN = 1.0  # A held pose that tracking drops and regains must not fire twice.
MODE_SWITCH_HOLD = 0.5
KEY_ESC = 27
KEY_NONE = 255
# Frames after the app last held a mouse button in which a click on its window is ignored.
HELD_CLICK_GRACE_FRAMES = 1
LEGACY_SWAP_MODE = "presentation"
# The registry's DEFAULT_BACKEND, spelled out so that parsing arguments loads no model code.
MEDIAPIPE = "mediapipe"


class AppMode(Enum):
    MOUSE = "mouse"
    SWAP = "swap"
    MEDIA = "media"
    FANTASY = "fantasy"

    @classmethod
    def _missing_(cls, value: object) -> AppMode | None:
        # SWAP replaced this mode, and existing launch commands still name it.
        return cls.SWAP if value == LEGACY_SWAP_MODE else None


class Action(NamedTuple):
    name: str
    run: Callable[[], None]


class AppSnapshot(NamedTuple):
    """What the app made of the latest frame. The benchmark reads this after each tick."""

    mode: str  # `AppMode` value.
    state: str
    pose: str  # `Pose` name, after temporal voting.
    last_action: str | None
    backend: str = ""  # The backend whose result the app acted on; "" without a manager.


@dataclass(frozen=True)
class Tick:
    """One pass of the loop. `result` is None if the camera produced nothing in time."""

    timestamp: float  # Seconds, on the same clock as `result.timestamp_ms`.
    result: DetectionResult | None = None
    image: np.ndarray | None = None  # BGR canvas for the HUD, if the source has one.
    trace: Trace | None = None


class FrameSource(Protocol):
    def open(self) -> None: ...

    def frames(self, profiler: LatencyProfiler) -> Iterator[Tick]: ...

    def close(self) -> None: ...


class Window(Protocol):
    def show(self, image: np.ndarray) -> int:
        """Display a frame and return the pressed key, or `KEY_NONE`."""

    def poll(self) -> int:
        """Return the pressed key, or `KEY_NONE`, while there is no new frame."""

    def close(self) -> None: ...


class ClickableWindow(Window, Protocol):
    """A window that also reports clicks. The app asks only windows that have `take_clicks`."""

    def take_clicks(self) -> list[tuple[int, int]]:
        """Left clicks since the last call, oldest first, in image pixels."""


class OpenCvWindow:
    def __init__(self, title: str = WINDOW_TITLE) -> None:
        self._title = title
        self._shown = False
        self._clicks: list[tuple[int, int]] = []

    def show(self, image: np.ndarray) -> int:
        cv2.imshow(self._title, image)
        if not self._shown:
            # Only a window that exists can take a callback, so this waits for the first frame.
            cv2.setMouseCallback(self._title, self._on_mouse)
        self._shown = True
        return self.poll()

    def take_clicks(self) -> list[tuple[int, int]]:
        clicks, self._clicks = self._clicks, []
        return clicks

    def poll(self) -> int:
        key = cv2.waitKey(1) & 0xFF
        # Closing the window with its button means quit; imshow would just reopen it.
        if self._shown and not self._is_visible():
            return ord("q")
        return key

    def _is_visible(self) -> bool:
        try:
            return cv2.getWindowProperty(self._title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:  # OpenCV 5 raises once the window is gone, where 4 returned 0.
            return False

    def close(self) -> None:
        if self._shown:
            cv2.destroyWindow(self._title)
            cv2.waitKey(1)  # Windows only disappear once the event loop has run.
            self._shown = False

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        # Runs inside waitKey. Queued, so the app acts on clicks between frames like on keys.
        if event == cv2.EVENT_LBUTTONDOWN:
            self._clicks.append((x, y))


class LiveSource:
    """Runs the detector, normally a `BackendManager`, on the newest camera frame."""

    def __init__(
        self,
        camera: CameraStream,
        detector: HandBackend,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._camera = camera
        self._detector = detector
        self._clock = clock

    def open(self) -> None:
        self._camera.start()

    def frames(self, profiler: LatencyProfiler) -> Iterator[Tick]:
        while True:
            frame = self._camera.read(timeout=CAMERA_READ_TIMEOUT)
            if frame is None:
                yield Tick(self._clock())
                continue
            trace = profiler.begin(frame.timestamp)
            result = self._detector.detect(frame.image, int(frame.timestamp * 1000))
            trace.mark("detection")
            yield Tick(result.timestamp_ms / 1000, result, frame.image, trace)

    def close(self) -> None:
        try:
            self._camera.stop()
        finally:
            self._detector.close()


class ReplaySource:
    """Plays a recording. As fast as possible, or at recorded speed with `realtime`."""

    def __init__(self, path: str | Path, realtime: bool = False) -> None:
        self._replayer = LandmarkReplayer(path)
        self._realtime = realtime
        self.now = 0.0  # Recorded time, so that replay is a pure function of the file.

    def open(self) -> None:
        pass

    def frames(self, profiler: LatencyProfiler) -> Iterator[Tick]:
        previous = None
        for result in self._replayer:
            self.now = result.timestamp_ms / 1000
            image = None
            if self._realtime:
                if previous is not None:
                    time.sleep(self.now - previous)
                image = np.zeros((result.image_height, result.image_width, 3), np.uint8)
            previous = self.now
            trace = profiler.begin()
            trace.mark("detection")
            yield Tick(self.now, result, image, trace)

    def close(self) -> None:
        pass


class SwipeActionMode:
    """Fires actions from swipes and held poses, for the modes that do not use the cursor."""

    def __init__(
        self,
        classifier: HandClassifier,
        swipes: Mapping[SwipeDirection, Action],
        poses: Mapping[Pose, Action] | None = None,
    ) -> None:
        self._classifier = classifier
        self._swipes = swipes
        self._poses = poses or {}
        self._voting = TemporalVotingFilter()
        self._detector = SwipeDetector()
        self._last_hand_time: float | None = None
        self._last_pose = Pose.UNKNOWN
        self._last_pose_action = -POSE_ACTION_COOLDOWN

    @property
    def pose(self) -> Pose:
        return self._voting.pose

    @property
    def state_name(self) -> str:
        return self._detector.phase.name

    def reset(self) -> None:
        self._voting.reset()
        self._detector.reset()
        self._last_hand_time = None
        self._last_pose = Pose.UNKNOWN

    def update(self, result: DetectionResult | None, timestamp: float) -> str | None:
        """Advance one tick and return the name of the action it fired, if any."""
        # Checked on hand frames too: a stalled camera shows up as a long gap between them.
        if self._last_hand_time is not None and timestamp - self._last_hand_time >= HAND_LOSS_TIMEOUT:
            self.reset()
        sample = observe(result, self._classifier)
        if sample is None:
            return None

        self._last_hand_time = timestamp
        pose = self._voting.update(sample.pose)
        swipe = self._detector.update_point(pose, sample.anchor, timestamp, result.aspect_ratio)
        action = self._swipes.get(swipe) if swipe is not None else None
        # Fires when the pose starts, not for as long as it is held.
        if (
            action is None
            and pose is not self._last_pose
            and pose in self._poses
            and timestamp - self._last_pose_action >= POSE_ACTION_COOLDOWN
        ):
            action = self._poses[pose]
            self._last_pose_action = timestamp
        self._last_pose = pose
        if action is None:
            return None
        action.run()
        return action.name


class ModeSwitchGesture:
    """Reports one mode switch each time THREE_FINGER is held for `MODE_SWITCH_HOLD`.

    Votes on its own, because switching resets the active mode's filter and the
    UNKNOWN that follows would read as the hand having left the pose.
    """

    def __init__(self, classifier: HandClassifier) -> None:
        self._classifier = classifier
        self._voting = TemporalVotingFilter()
        self._last_hand_time: float | None = None
        self._held: float | None = None  # Seconds in the pose; None while not in it.
        self._latched = False

    @property
    def progress(self) -> float:
        """How far the current hold is toward a switch, from 0 to 1."""
        return 0.0 if self._held is None else min(self._held / MODE_SWITCH_HOLD, 1.0)

    def restart(self) -> None:
        """Drop the hold's progress. The latch stays, so the same hold cannot fire again."""
        self._held = None

    def update(self, result: DetectionResult | None, timestamp: float) -> bool:
        """Advance one tick and return whether the hold just completed."""
        elapsed = 0.0 if self._last_hand_time is None else timestamp - self._last_hand_time
        if elapsed >= HAND_LOSS_TIMEOUT:
            self._held = None
        # The latch outlives a tracking dropout, but a hand gone this long has really left.
        if elapsed >= POSE_ACTION_COOLDOWN:
            self._voting.reset()
            self._last_hand_time = None
            self._latched = False
        sample = observe(result, self._classifier)
        if sample is None:
            return False

        self._last_hand_time = timestamp
        pose = self._voting.update(sample.pose)
        if pose is not Pose.THREE_FINGER:
            self._held = None
            self._latched = False
            return False
        if self._latched:
            return False
        self._held = 0.0 if self._held is None else self._held + elapsed
        if self._held < MODE_SWITCH_HOLD:
            return False
        self._held = None
        self._latched = True
        return True


@dataclass
class SessionSummary:
    frames: int = 0
    hand_frames: int = 0
    states_seen: set[str] = field(default_factory=set)
    actions: Counter[str] = field(default_factory=Counter)


class GestureControlApp:
    """Owns the main loop. `run` always releases everything, however the loop ends."""

    def __init__(
        self,
        source: FrameSource,
        mouse: BaseMouseController,
        media: BaseMediaController,
        swap: SwapController,
        mode: AppMode = AppMode.MOUSE,
        window: Window | None = None,
        record_path: str | Path | None = None,
        sound_player: BaseSoundPlayer | None = None,
        backends: BackendManager | None = None,
        classifier: SwitchableClassifier | None = None,
    ) -> None:
        """`backends` is the manager inside a live source; without one there is no switching."""
        self.source = source
        self.mouse = mouse
        self.media = media
        self.swap = swap
        self.mode = mode
        self.window = window
        self.backends = backends
        # Shared by every gesture consumer, so switching it reaches all of them at once.
        self.classifier = classifier if classifier is not None else SwitchableClassifier()
        self.summary = SessionSummary()
        self.profiler = LatencyProfiler()
        self.hud = HUDVisualizer()
        self.fsm = GestureStateMachine(
            mouse,
            CursorController(mouse.screen_bounds(), mouse.position),
            classifier=self.classifier,
            scroll=ScrollController(mouse),
        )
        self._fantasy = FantasyMode(self.classifier, sound_player=sound_player)
        self._swipe_modes = {
            AppMode.SWAP: SwipeActionMode(
                self.classifier,
                {
                    SwipeDirection.RIGHT: Action("next_space", swap.next_space),
                    SwipeDirection.LEFT: Action("previous_space", swap.previous_space),
                    SwipeDirection.UP: Action("mission_control", swap.mission_control),
                },
            ),
            AppMode.MEDIA: SwipeActionMode(
                self.classifier,
                {
                    SwipeDirection.RIGHT: Action("next_track", media.next_track),
                    SwipeDirection.LEFT: Action("prev_track", media.prev_track),
                    SwipeDirection.UP: Action("volume_up", media.volume_up),
                    SwipeDirection.DOWN: Action("volume_down", media.volume_down),
                },
                {Pose.THUMBS_UP: Action("play_pause", media.play_pause)},
            ),
            AppMode.FANTASY: self._fantasy,
        }
        self._mode_switch = ModeSwitchGesture(self.classifier)
        self._record_path = record_path
        self._recorder: LandmarkRecorder | None = None
        self._stop = threading.Event()
        self._last_action: str | None = None
        self._is_shut_down = False
        self._menu_open = False
        self._frames_since_held = HELD_CLICK_GRACE_FRAMES + 1  # See `_window_clicks`.
        # Why the last backend, compare or classifier request failed, until one succeeds.
        self._notices: dict[str, str] = {}
        self._sync_landmark_need()

    def request_stop(self) -> None:
        """Ask the loop to finish. Safe from signal handlers and other threads."""
        self._stop.set()

    def snapshot(self) -> AppSnapshot:
        swipe_mode = self._swipe_modes.get(self.mode)
        pose = swipe_mode.pose if swipe_mode is not None else self.fsm.voting.pose
        backend = ""
        if self.backends is not None:
            run = self.backends.primary
            backend = run.name if run is not None else self.backends.effective
        return AppSnapshot(
            self.mode.value, self._state_name(), pose.name, self._last_action, backend
        )

    def set_mode(self, mode: AppMode) -> None:
        """Switch modes. Nothing held or half-recognized survives the change."""
        if mode is self.mode:
            return
        self._release_for_switch()
        self.mode = mode
        self._sync_landmark_need()
        logger.info("mode: %s", mode.value)

    def select_backend(self, name: str) -> bool:
        """Act on `name`'s results from the next frame.

        On failure the app stays on the current backend, and the HUD and the log say why.
        """
        backends = self.backends
        if backends is None:
            return False
        if name == backends.active:
            return True
        reason = self._unusable_reason(name) or backends.load(name)
        if reason is None:
            # Released only once the model has loaded, so one that fails changes nothing.
            # A held button stays down through the load, which can stall the loop a second.
            self._release_for_switch()
            if backends.select(name):
                self._notices.pop("backend", None)
                logger.info("backend: %s", name)
                return True
            reason = backends.error or f"{name}: failed to load"
        self._notify("backend", reason)
        return False

    def cycle_backend(self) -> None:
        """Select the next usable backend in menu order."""
        if self.backends is None:
            return
        candidates = [
            name
            for name in self._names_after(self.backends.active)
            if self.backends.spec(name).available
        ]
        if not candidates:
            self._notify("backend", "no other model available")
        for name in candidates:
            if self.select_backend(name):
                return

    def set_compare(self, name: str | None) -> bool:
        """Also run `name` on every frame, for display only; None stops comparing."""
        backends = self.backends
        if backends is None:
            return False
        if name == backends.compare:
            return True
        reason = None
        if name == backends.active:
            reason = f"{name} is already the active model"
        elif name is not None:
            reason = self._unusable_reason(name) or backends.load(name)
        if reason is None:
            self._release_for_switch()  # After the load, as in `select_backend`.
            if backends.set_compare(name):
                self._notices.pop("compare", None)
                logger.info("compare: %s", name or "off")
                return True
            reason = backends.error or f"{name}: failed to load"
        self._notify("compare", reason)
        return False

    def cycle_compare(self) -> None:
        """Step the compare backend through off and every other usable backend."""
        backends = self.backends
        if backends is None:
            return
        options: list[str | None] = [None]
        options += [
            spec.name for spec in backends.specs if spec.available and spec.name != backends.active
        ]
        if len(options) == 1:
            self._notify("compare", "no other model to compare")
            return
        start = options.index(backends.compare) if backends.compare in options else 0
        for offset in range(1, len(options) + 1):
            if self.set_compare(options[(start + offset) % len(options)]):
                return

    def toggle_compare(self, name: str) -> bool:
        compare = self.backends.compare if self.backends is not None else None
        return self.set_compare(None if compare == name else name)

    def set_classifier(self, name: str) -> bool:
        """Classify joints with "rules" or "learned". On failure the current one stays."""
        if name == self.classifier.name:
            return True
        # Loaded before anything is released, so a missing model changes nothing.
        error = self.classifier.prepare(name)
        if error is not None:
            self._notify("classifier", error)
            return False
        self._release_for_switch()
        self.classifier.use(name)
        self._notices.pop("classifier", None)
        logger.info("classifier: %s", name)
        return True

    def toggle_classifier(self) -> bool:
        return self.set_classifier(LEARNED if self.classifier.name == RULES else RULES)

    def handle_click(self, x: int, y: int) -> None:
        """A left click at image pixel (x, y): the model menu is the only thing that takes one."""
        backends = self.backends
        if backends is None:
            return
        specs = backends.specs
        hit = hit_test(model_menu_layout(len(specs)), x, y, self._menu_open)
        if hit is None:
            self._menu_open = False
        elif hit.kind is HitKind.HEADER:
            self._menu_open = not self._menu_open
        elif hit.kind is HitKind.ROW:
            self._menu_open = False
            self.select_backend(specs[hit.index].name)
        else:
            self.toggle_compare(specs[hit.index].name)

    def run(self) -> SessionSummary:
        """Run until the source ends or a stop is requested, then shut down."""
        restore_signals = self._install_signal_handlers()
        try:
            self.source.open()
            # Opened after the camera, so a failed start leaves no empty recording behind.
            if self._record_path is not None:
                metadata = {"mode": self.mode.value}
                if self.backends is not None:
                    metadata["backend"] = self.backends.effective
                self._recorder = LandmarkRecorder(self._record_path, metadata=metadata)
            for tick in self.source.frames(self.profiler):
                self._step(tick)
                if self._stop.is_set():
                    break
        finally:
            # Handlers stay in place until the end, so Ctrl+C cannot interrupt the release.
            try:
                self.shutdown()
            finally:
                restore_signals()
        return self.summary

    def shutdown(self) -> None:
        """Release buttons and close every resource. Each step runs even if another fails."""
        if self._is_shut_down:
            return
        self._is_shut_down = True
        steps: list[Callable[[], None]] = [
            self._reset_gestures,
            self.mouse.ensure_all_released,
            self._fantasy.sound_player.stop,
        ]
        if self._recorder is not None:
            steps.append(self._recorder.close)
        steps.append(self.source.close)
        if self.window is not None:
            steps.append(self.window.close)

        first_error: Exception | None = None
        for step in steps:
            try:
                step()
            except Exception as error:
                logger.exception("shutdown step failed")
                first_error = first_error or error
        if first_error is not None:
            raise first_error

    def _install_signal_handlers(self) -> Callable[[], None]:
        # A flag rather than KeyboardInterrupt, so the signal cannot land mid-event
        # and the loop always gets to release in order.
        if threading.current_thread() is not threading.main_thread():
            return lambda: None

        def handle(signum: int, _frame: object) -> None:
            logger.info("received %s, shutting down", signal.Signals(signum).name)
            self.request_stop()

        previous = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)}

        def restore() -> None:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

        return restore

    def _step(self, tick: Tick) -> None:
        if tick.result is not None:
            self.summary.frames += 1
            self.summary.hand_frames += bool(tick.result.hands or tick.result.boxes)
            # Written first, so the frame that crashes the pipeline can be replayed.
            if self._recorder is not None:
                self._recorder.record(tick.result)

        self._apply_gestures(tick)
        if self.mouse.held_buttons:
            self._frames_since_held = 0
        if tick.trace is not None:
            tick.trace.mark("action")
            tick.trace.finish()

        self.summary.states_seen.add(self._state_name())
        if self.window is not None:
            self._handle_key(self._render(tick))
            for x, y in self._window_clicks():
                self.handle_click(x, y)

    def _apply_gestures(self, tick: Tick) -> None:
        # Only the result the app acts on comes through here; a compared one never does.
        if tick.result is not None:
            self.classifier.set_aspect_ratio(tick.result.aspect_ratio)
        if self._mode_switch.update(tick.result, tick.timestamp):
            self.set_mode(self._next_mode())
        swipe_mode = self._swipe_modes.get(self.mode)
        if swipe_mode is not None:
            action = swipe_mode.update(tick.result, tick.timestamp)
            if action is not None:
                self._last_action = action
                self.summary.actions[action] += 1
                logger.info("action: %s", action)
        elif tick.result is not None:
            self.fsm.process(tick.result)
        else:
            self.fsm.update(None, tick.timestamp)

    def _window_clicks(self) -> list[tuple[int, int]]:
        """The window's clicks since the last frame, minus those a pinch may have made."""
        take_clicks = getattr(self.window, "take_clicks", None)
        clicks = take_clicks() if take_clicks is not None else []
        # A pinch presses a real mouse button; over this window the press comes back as a
        # click and could pick a model. The press reaches the window asynchronously, and a
        # key can release the button before the clicks are read, so the frame after a held
        # one is ignored too.
        held_recently = self._frames_since_held <= HELD_CLICK_GRACE_FRAMES
        self._frames_since_held += 1
        return [] if held_recently else clicks

    def _render(self, tick: Tick) -> int:
        if tick.image is None:
            return self.window.poll()
        effects = None
        if self.mode is AppMode.FANTASY:
            effects = lambda image: self._fantasy.render(image, tick.timestamp)
        status = self._hud_status(tick.timestamp)
        return self.window.show(
            self.hud.draw(tick.image, tick.result, status, effects, self._compare_result(tick))
        )

    def _handle_key(self, key: int) -> None:
        if key in (ord("q"), KEY_ESC):
            self.request_stop()
        elif key == ord("m"):
            self.set_mode(self._next_mode())
        elif key == ord("b"):
            self.cycle_backend()
        elif key == ord("v"):
            self.cycle_compare()
        elif key == ord("c"):
            self.toggle_classifier()

    def _next_mode(self) -> AppMode:
        modes = list(AppMode)
        return modes[(modes.index(self.mode) + 1) % len(modes)]

    def _reset_gestures(self) -> None:
        for swipe_mode in self._swipe_modes.values():
            swipe_mode.reset()
        self.fsm.reset()

    def _release_for_switch(self) -> None:
        """What every switch does first: buttons released, no half-recognized gesture kept."""
        self._reset_gestures()
        self._mode_switch.restart()

    def _sync_landmark_need(self) -> None:
        # The cursor needs joints, so a gesture-only backend hands MOUSE to the fallback.
        if self.backends is not None:
            self.backends.need_landmarks = self.mode is AppMode.MOUSE

    def _names_after(self, name: str) -> list[str]:
        """Every other backend, in menu order, starting after `name`."""
        names = [spec.name for spec in self.backends.specs]
        start = names.index(name)
        return [names[(start + offset) % len(names)] for offset in range(1, len(names))]

    def _unusable_reason(self, name: str) -> str | None:
        if name not in {spec.name for spec in self.backends.specs}:
            return f"unknown model {name!r}"
        if not self.backends.spec(name).available:
            return f"{name}: no model file"
        return None

    def _notify(self, topic: str, message: str) -> None:
        self._notices[topic] = message
        logger.warning("%s: %s", topic, message)

    def _compare_result(self, tick: Tick) -> DetectionResult | None:
        backends = self.backends
        if backends is None or backends.primary is None or backends.secondary is None:
            return None
        # Only when both runs belong to the frame being drawn.
        if backends.primary.result is not tick.result:
            return None
        return backends.secondary.result

    def _state_name(self) -> str:
        swipe_mode = self._swipe_modes.get(self.mode)
        return swipe_mode.state_name if swipe_mode is not None else self.fsm.state.name

    def _hud_status(self, timestamp: float) -> HudStatus:
        latency = self.profiler.stats().get(LatencyProfiler.END_TO_END)
        swipe_mode = self._swipe_modes.get(self.mode)
        if swipe_mode is not None:
            mode_label, pose = self.mode.name, swipe_mode.pose
            clutch = frozen = False
            pinch = PinchFeedback.NONE
        else:
            is_scrolling = self.fsm.state is GestureState.SCROLL_ACTIVE
            mode_label, pose = "SCROLL" if is_scrolling else "MOUSE", self.fsm.voting.pose
            clutch = self.fsm.cursor.clutch
            frozen = not clutch and self.fsm.cursor.is_frozen(timestamp)
            pinch = self._pinch_feedback()
        return HudStatus(
            mode=mode_label,
            state=self._state_name(),
            pose=pose.name,
            fps=self.profiler.fps(),
            p50_ms=latency.p50_ms if latency is not None else None,
            p95_ms=latency.p95_ms if latency is not None else None,
            clutch=clutch,
            frozen=frozen,
            pinch=pinch,
            last_action=self._last_action,
            mode_progress=self._mode_switch.progress,
            next_mode=self._next_mode().name,
            model=self._model_menu(),
            notices=tuple(self._notices.values()),
            classifier=self.classifier.name,
            compare=self._compare_rows(),
        )

    def _model_menu(self) -> ModelMenu | None:
        backends = self.backends
        if backends is None:
            return None
        note = None
        if backends.effective != backends.active:
            note = f"-> {backends.spec(backends.effective).label} in {self.mode.name}"
        items = tuple(
            MenuItem(
                spec.name,
                spec.label,
                spec.kind.value,
                spec.available,
                active=spec.name == backends.active,
                compare=spec.name == backends.compare,
            )
            for spec in backends.specs
        )
        return ModelMenu(backends.spec(backends.active).label, items, self._menu_open, note)

    def _compare_rows(self) -> tuple[CompareRow, ...]:
        backends = self.backends
        if backends is None or backends.primary is None or backends.secondary is None:
            return ()
        return tuple(self._compare_row(run) for run in (backends.primary, backends.secondary))

    def _compare_row(self, run: BackendRun) -> CompareRow:
        latency = self.backends.latency(run.name)
        # Display only: this sample never reaches a mode, so it cannot fire or move anything.
        sample = observe(run.result, self.classifier)
        return CompareRow(
            label=self.backends.spec(run.name).label,
            p50_ms=latency[0] if latency is not None else None,
            p95_ms=latency[1] if latency is not None else None,
            hands=max(len(run.result.hands), len(run.result.boxes)),
            pose=sample.pose.name if sample is not None else "-",
        )

    def _pinch_feedback(self) -> PinchFeedback:
        if self.fsm.state is GestureState.RIGHT_CLICK_ACTIVE:
            return PinchFeedback.RIGHT_CLICK
        if self.fsm.state is GestureState.PINCH_ACTIVE:
            return PinchFeedback.DRAG if self.fsm.is_dragging else PinchFeedback.LEFT_CLICK
        return PinchFeedback.NONE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="src.main",
        description=(
            "Control the Mac with hand gestures. In the window: q/ESC quits, m switches mode, "
            "b switches the hand model, v picks a model to compare, c switches the pose "
            "classifier; click MODEL for the model menu."
        ),
    )
    parser.add_argument("--headless", action="store_true", help="run without an OpenCV window")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--record", metavar="FILE.jsonl", help="save the session's landmarks")
    source.add_argument(
        "--replay",
        metavar="FILE.jsonl",
        help="play a recording without a camera, against mock controllers",
    )
    parser.add_argument(
        "--mode",
        choices=[*(mode.value for mode in AppMode), LEGACY_SWAP_MODE],
        default=AppMode.MOUSE.value,
    )
    parser.add_argument("--camera-id", type=int, default=0, metavar="INT", help="camera index")
    parser.add_argument(
        "--camera",
        default=None,
        metavar="NAME",
        help='"builtin" (the MacBook camera, never an iPhone) or part of a camera name; overrides --camera-id',
    )
    parser.add_argument("--no-sound", action="store_true", help="mute the FANTASY mode effects")
    # No `choices`: a model that is unknown or missing falls back to MediaPipe, not an exit.
    parser.add_argument(
        "--backend",
        default=MEDIAPIPE,
        metavar="NAME",
        help="hand model to start on (see --list-backends); MediaPipe if it cannot load",
    )
    parser.add_argument(
        "--compare", metavar="NAME", help="also run this model on every frame and show both"
    )
    parser.add_argument(
        "--list-backends", action="store_true", help="list the hand models and exit"
    )
    parser.add_argument(
        "--classifier",
        choices=CLASSIFIERS,
        default=RULES,
        help="how joints become poses: the hand-written rules or the learned classifier",
    )
    return parser


def list_backends(out: TextIO | None = None) -> None:
    """Print every backend: name, label, kind and whether its model file is there."""
    from src.vision.backends.registry import available_backends

    rows = [("NAME", "LABEL", "KIND", "AVAILABLE")]
    rows += [
        (spec.name, spec.label, spec.kind.value, "yes" if spec.available else "no")
        for spec in available_backends()
    ]
    widths = [max(len(row[column]) for row in rows) for column in range(3)]
    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row, widths)] + [row[3]]
        print("  ".join(cells), file=out or sys.stdout)


def build_sound_player(args: argparse.Namespace) -> BaseSoundPlayer:
    """Only a live session with a window may make a sound; a replay never does."""
    if args.no_sound or args.headless or args.replay is not None:
        return MockSoundPlayer()
    return AfplayAudioPlayer()


def build_app(args: argparse.Namespace) -> GestureControlApp:
    source: FrameSource
    backends = None
    if args.replay is not None:
        if args.backend != MEDIAPIPE or args.compare is not None:
            logger.warning("--backend and --compare are ignored in replay, which plays results")
        source = replay = ReplaySource(args.replay, realtime=not args.headless)
        mouse: BaseMouseController = MockMouseController(clock=lambda: replay.now)
        media: BaseMediaController = MockMediaController()
        swap = SwapController(post_event=lambda _event: None)
    else:
        # Imported only here, because Quartz loads AppKit and replay must not need either.
        from src.controller.quartz_mouse import QuartzMouseController, check_accessibility_permission
        from src.vision.backends.manager import BackendManager

        if not check_accessibility_permission(prompt=True):
            logger.warning("no Accessibility permission: macOS will drop all input events")
        # Starts on MediaPipe, and raises only if MediaPipe itself cannot load.
        backends = BackendManager()
        camera_id = args.camera_id
        if args.camera is not None:
            from src.camera.devices import resolve_camera

            try:
                camera_id, camera_name = resolve_camera(args.camera)
            except ValueError as error:  # no camera matches the name: a message, not a traceback
                backends.close()
                raise CameraError(str(error)) from error
            logger.info("camera: %s", camera_name)
        source = LiveSource(CameraStream(camera_id, width=CAMERA_WIDTH, height=CAMERA_HEIGHT), backends)
        mouse = QuartzMouseController()
        media = QuartzMediaController()
        swap = SwapController()
    app = GestureControlApp(
        source,
        mouse,
        media,
        swap,
        mode=AppMode(args.mode),
        window=None if args.headless else OpenCvWindow(),
        record_path=args.record,
        sound_player=build_sound_player(args),
        backends=backends,
    )
    apply_model_options(app, args)
    return app


def apply_model_options(app: GestureControlApp, args: argparse.Namespace) -> None:
    """Start on the requested models. Each one that cannot load is logged and shown on the HUD."""
    if app.backends is not None:
        app.select_backend(args.backend)
        if args.compare is not None:
            app.set_compare(args.compare)
    app.set_classifier(args.classifier)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_backends:
        list_backends()
        return 0
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        summary = build_app(args).run()
    except (CameraError, ReplayFormatError, OSError) as error:
        logger.error("%s", error)
        return 1
    logger.info(
        "session finished: %d frames, %d with a hand, states %s, actions %s",
        summary.frames,
        summary.hand_frames,
        sorted(summary.states_seen),
        dict(summary.actions),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
