"""Prompted webcam recorder for the clip benchmark. It runs no model and sends no OS events.

    .venv/bin/python -m benchmarks.clips.record --condition normal --subject s01 --seed 1
    .venv/bin/python -m benchmarks.clips.record --condition dim --dry-run

Walks a seeded script of prompts (see `protocol`) with a countdown and a progress bar,
and saves the raw frames as H.264 plus a JSONL label file (see `labels`) into
records/clips/. Frames are stored exactly as `CameraStream(mirror=True)` hands them to
the live app's detector, so every model sees the same orientation as in the app.

Keys: p or space pauses (the current segment restarts on resume); r redoes the current
segment, or the previous one while the next is still counting down; q or Esc twice
discards the whole take. Clips show faces: they stay in records/, which git ignores.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum, auto
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from benchmarks.clips.labels import ClipFormatError, Segment, write_labels
from benchmarks.clips.protocol import (
    PROTOCOL_VERSION,
    SWIPE,
    TIMINGS,
    PlannedSegment,
    build_script,
    script_seconds,
)
from benchmarks.clips.video import CODEC_DESCRIPTION, EXTENSION, ClipWriter, count_frames
from src.camera.stream import CameraError, CameraStream, Frame

DEFAULT_OUT = Path("records/clips")
# What the live app asks the camera for (src/main.py, CAMERA_WIDTH and CAMERA_HEIGHT).
CAMERA_SIZE = (640, 480)
NOMINAL_FPS = 30.0  # Container rate only; the label file has the real capture times.
MIN_FREE_TO_START = 2 * 1024**3
MIN_FREE_WHILE_RECORDING = 1 * 1024**3
BUDGET_MB_PER_MIN = 8.0  # 40 MB for a 5-minute take. H.264 at a fixed CRF has no size cap.
DISK_CHECK_SECONDS = 10.0
# A longer pause between two frames inside an attempt is a camera stall: the attempt is voided.
MAX_FRAME_GAP_S = 0.5
FIRST_FRAME_TIMEOUT_S = 5.0
STALE_PARTIAL_SECONDS = 600
KEY_NONE = 255
KEY_ESC = 27
KEY_CLOSED = -2  # The window was closed with its button.
SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class TakeAborted(Exception):
    """The person discarded the take."""


class DiskSpaceError(OSError):
    """Too little free disk space to start or to go on recording."""


class Phase(Enum):
    CUE = auto()
    ACTIVE = auto()
    RELEASE = auto()
    PAUSED = auto()
    CONFIRM_ABORT = auto()
    DONE = auto()


@dataclass(frozen=True)
class View:
    """What the prompt panel shows for one frame."""

    phase: Phase
    segment: PlannedSegment | None
    number: int  # 1-based position of the segment in the script.
    total: int
    phase_left_s: float
    progress: float  # Fraction of the active phase done.
    redo_title: str | None  # What r would redo.


@dataclass(frozen=True)
class _Attempt:
    start_t: float
    cue_frame: int
    start_frame: int | None = None
    end_frame: int | None = None


class TakeController:
    """Decides, frame by frame, which segment is running and which frames are kept.

    Pure logic: it sees only capture timestamps and keys, so tests drive it directly.
    Segments advance on capture time, which keeps the label frame indices consistent
    with the timestamps whatever the camera's real frame rate.
    """

    def __init__(self, script: Sequence[PlannedSegment]) -> None:
        if not script:
            raise ValueError("the script is empty")
        self.script = list(script)
        self.segments: list[Segment] = []
        self.voids: list[dict[str, object]] = []
        self.done = False
        self.aborted = False
        self.written = 0  # Frames kept so far; the next kept frame gets this index.
        self._current = 0
        self._attempt: _Attempt | None = None
        self._paused = False
        self._confirm_abort = False
        self._last_t: float | None = None

    def accept(self, t: float) -> bool:
        """Advance to the frame captured at `t` and return whether to keep it."""
        if self.done or self.aborted or self._paused or self._confirm_abort:
            return False
        index = self.written
        if self._attempt is not None and self._last_t is not None and t - self._last_t > MAX_FRAME_GAP_S:
            self._void_attempt("camera_gap")
        if self._attempt is None:
            self._attempt = _Attempt(t, index)
        timing = self.script[self._current].timing
        if t - self._attempt.start_t >= timing.total:
            self._complete(index)
            if self.done:
                return False
            self._attempt = _Attempt(t, index)
            timing = self.script[self._current].timing
        elapsed = t - self._attempt.start_t
        if elapsed >= timing.cue and self._attempt.start_frame is None:
            self._attempt = replace(self._attempt, start_frame=index)
        if elapsed >= timing.cue + timing.active and self._attempt.end_frame is None:
            self._attempt = replace(self._attempt, end_frame=index)
        self.written += 1
        self._last_t = t
        return True

    def toggle_pause(self) -> None:
        if self.done or self.aborted:
            return
        if self._confirm_abort:
            self._confirm_abort = False
            return
        if self._paused:
            self._paused = False
            return
        self._void_attempt("pause")
        self._paused = True

    def redo(self) -> None:
        if self.done or self.aborted or self._paused or self._confirm_abort:
            return
        if self._in_cue() and self.segments:
            # A mistake is noticed after the segment ends, so r in the next cue means that one.
            previous = self.segments.pop()
            self._attempt = None
            self._void(previous.cue_frame, self.written, "redo")
            self._current = previous.index
        else:
            self._void_attempt("redo")

    def request_abort(self) -> None:
        """First call asks for confirmation (and stops the segment); the second aborts."""
        if self.done:
            return
        if self._confirm_abort:
            self.aborted = True
            return
        self._void_attempt("abort_prompt")
        self._confirm_abort = True

    def cancel_abort(self) -> None:
        self._confirm_abort = False

    @property
    def confirming_abort(self) -> bool:
        return self._confirm_abort

    def view(self, t: float) -> View:
        total = len(self.script)
        if self.done:
            return View(Phase.DONE, None, total, total, 0.0, 1.0, None)
        segment = self.script[self._current]
        timing = segment.timing
        redo = self.segments[-1] if self._in_cue() and self.segments else None
        redo_title = self.script[redo.index].title if redo is not None else segment.title
        base = View(Phase.CUE, segment, self._current + 1, total, timing.cue, 0.0, redo_title)
        if self._confirm_abort:
            return replace(base, phase=Phase.CONFIRM_ABORT)
        if self._paused:
            return replace(base, phase=Phase.PAUSED)
        if self._attempt is None:
            return base
        elapsed = t - self._attempt.start_t
        if elapsed < timing.cue:
            return replace(base, phase_left_s=timing.cue - elapsed)
        if elapsed < timing.cue + timing.active:
            done = (elapsed - timing.cue) / timing.active
            return replace(base, phase=Phase.ACTIVE, phase_left_s=timing.cue + timing.active - elapsed, progress=done)
        return replace(base, phase=Phase.RELEASE, phase_left_s=max(timing.total - elapsed, 0.0), progress=1.0)

    def _in_cue(self) -> bool:
        if self._attempt is None or self._last_t is None:
            return True
        return self._last_t - self._attempt.start_t < self.script[self._current].timing.cue

    def _complete(self, index: int) -> None:
        attempt = self._attempt
        planned = self.script[self._current]
        start = attempt.start_frame if attempt.start_frame is not None else index
        end = attempt.end_frame if attempt.end_frame is not None else index
        self.segments.append(
            Segment(self._current, planned.kind, planned.target, planned.repeat, attempt.cue_frame, start, end, index)
        )
        self._attempt = None
        self._current += 1
        self.done = self._current == len(self.script)

    def _void_attempt(self, reason: str) -> None:
        if self._attempt is not None:
            self._void(self._attempt.cue_frame, self.written, reason)
        self._attempt = None

    def _void(self, start: int, stop: int, reason: str) -> None:
        if stop > start:
            self.voids.append({"from_frame": start, "to_frame": stop, "reason": reason})


class Camera(Protocol):
    def start(self) -> object: ...

    def read(self, timeout: float | None = None) -> Frame | None: ...

    def stop(self) -> None: ...

    @property
    def dropped_frames(self) -> int: ...


class Window(Protocol):
    def show(self, image: np.ndarray) -> int:
        """Display a frame; return the key pressed, `KEY_NONE`, or `KEY_CLOSED`."""

    def poll(self) -> int: ...

    def close(self) -> None: ...


def window_visible(title: str) -> bool:
    """False once the window is gone: OpenCV on macOS raises for a closed window, not 0."""
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


class PromptWindow:
    def __init__(self, title: str = "Clip recorder (p pause, r redo, q abort)") -> None:
        self._title = title
        self._shown = False

    def show(self, image: np.ndarray) -> int:
        cv2.imshow(self._title, image)
        self._shown = True
        return self.poll()

    def poll(self) -> int:
        key = cv2.waitKey(1) & 0xFF
        if self._shown and not window_visible(self._title):
            return KEY_CLOSED
        return key

    def close(self) -> None:
        if self._shown:
            if window_visible(self._title):
                cv2.destroyWindow(self._title)
            cv2.waitKey(1)
            self._shown = False


@dataclass(frozen=True)
class TakeResult:
    video: Path
    labels: Path
    frames: int
    duration_s: float
    video_bytes: int
    label_bytes: int
    camera_dropped: int
    voided_frames: int
    segments: int


class Recorder:
    """Films one take. Either both final files exist afterwards, or neither does."""

    def __init__(
        self,
        camera: Camera,
        window: Window,
        out_dir: Path,
        clip_id: str,
        header: Mapping[str, object],
        script: Sequence[PlannedSegment],
        writer_factory: Callable[[Path, tuple[int, int], float], ClipWriter] = ClipWriter,
        free_bytes: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera = camera
        self.window = window
        self.out_dir = Path(out_dir)
        self.clip_id = clip_id
        self.header = dict(header)
        self.controller = TakeController(script)
        self._writer_factory = writer_factory
        self._free_bytes = free_bytes
        self._clock = clock
        self.video_path = self.out_dir / f"{clip_id}{EXTENSION}"
        self.label_path = self.out_dir / f"{clip_id}.jsonl"
        self._partial_video = self.out_dir / f"{clip_id}.partial{EXTENSION}"
        self._partial_labels = self.out_dir / f"{clip_id}.partial.jsonl"

    def run(self) -> TakeResult:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        free = self._free_bytes(self.out_dir)
        if free < MIN_FREE_TO_START:
            raise DiskSpaceError(f"only {free / 2**30:.1f} GB free in {self.out_dir}; at least 2 GB is needed")
        if self.video_path.exists() or self.label_path.exists():
            raise FileExistsError(f"clip {self.clip_id} already exists in {self.out_dir}")
        saved = False
        self.camera.start()
        try:
            result = self._record()
            saved = True
            return result
        finally:
            try:
                self.camera.stop()
            finally:
                self.window.close()
                if not saved:
                    for path in (self._partial_video, self._partial_labels):
                        path.unlink(missing_ok=True)

    def _record(self) -> TakeResult:
        controller = self.controller
        frame = self._first_frame()
        height, width = frame.image.shape[:2]
        timestamps: list[float] = []
        seqs: list[int] = []
        # Sized from the first delivered frame: drivers may grant another size than asked.
        writer = self._writer_factory(self._partial_video, (width, height), NOMINAL_FPS)
        try:
            next_check = self._clock() + DISK_CHECK_SECONDS
            while True:
                if frame is not None:
                    if controller.accept(frame.timestamp):
                        writer.write(frame.image)  # The clean frame; prompts go on a copy.
                        timestamps.append(frame.timestamp)
                        seqs.append(frame.seq)
                    if controller.done:
                        break
                    info = f"{self.header.get('condition')}  {self.header.get('subject')}  {len(timestamps)} frames"
                    key = self.window.show(render(frame.image, controller.view(frame.timestamp), info))
                else:
                    key = self.window.poll()
                self._handle_key(key)
                if controller.aborted:
                    raise TakeAborted("take discarded")
                if self._clock() >= next_check:
                    next_check = self._clock() + DISK_CHECK_SECONDS
                    free = self._free_bytes(self.out_dir)
                    if free < MIN_FREE_WHILE_RECORDING:
                        raise DiskSpaceError(f"free disk space fell to {free / 2**30:.2f} GB; take discarded")
                frame = self.camera.read(timeout=0.1)
        finally:
            writer.release()

        decoded = count_frames(self._partial_video)
        if decoded != len(timestamps):
            raise ClipFormatError(f"the video decodes to {decoded} frames, but {len(timestamps)} were written")
        duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0
        voided = len(timestamps) - sum(s.span_end_frame - s.cue_frame for s in controller.segments)
        video_bytes = self._partial_video.stat().st_size
        header = {**self.header, "width": width, "height": height, "video": self.video_path.name}
        footer = {
            "frames": len(timestamps),
            "duration_s": round(duration, 3),
            "measured_fps": round((len(timestamps) - 1) / duration, 2) if duration > 0 else None,
            "camera_dropped_frames": self.camera.dropped_frames,
            "seq_gaps": sum(b - a - 1 for a, b in zip(seqs, seqs[1:])),
            "segments": len(controller.segments),
            "voided_frames": voided,
            "video_bytes": video_bytes,
            "completed": True,
        }
        write_labels(self._partial_labels, header, timestamps, seqs, controller.segments, controller.voids, footer)
        # Labels last: a clip is listed only once its label file exists.
        os.replace(self._partial_video, self.video_path)
        os.replace(self._partial_labels, self.label_path)
        return TakeResult(
            self.video_path,
            self.label_path,
            len(timestamps),
            duration,
            video_bytes,
            self.label_path.stat().st_size,
            self.camera.dropped_frames,
            voided,
            len(controller.segments),
        )

    def _first_frame(self) -> Frame:
        deadline = self._clock() + FIRST_FRAME_TIMEOUT_S
        while self._clock() < deadline:
            frame = self.camera.read(timeout=0.2)
            if frame is not None:
                return frame
            if self.window.poll() in (KEY_CLOSED, KEY_ESC, ord("q")):
                raise TakeAborted("take discarded before the first frame")
        raise OSError(f"the camera sent no frame within {FIRST_FRAME_TIMEOUT_S:.0f} s")

    def _handle_key(self, key: int) -> None:
        controller = self.controller
        if key == KEY_CLOSED:
            controller.request_abort()
            controller.request_abort()
        elif key in (ord("q"), KEY_ESC):
            controller.request_abort()
        elif key == KEY_NONE:
            return
        elif controller.confirming_abort:
            controller.cancel_abort()
        elif key in (ord("p"), ord(" ")):
            controller.toggle_pause()
        elif key == ord("r"):
            controller.redo()


PANEL_HEIGHT = 230
PHASE_COLORS = {  # BGR
    Phase.CUE: (0, 190, 255),
    Phase.ACTIVE: (60, 200, 60),
    Phase.RELEASE: (150, 150, 150),
    Phase.PAUSED: (230, 160, 60),
    Phase.CONFIRM_ABORT: (60, 60, 230),
    Phase.DONE: (200, 200, 200),
}
ARROWS = {"LEFT": (-1, 0), "RIGHT": (1, 0), "UP": (0, -1), "DOWN": (0, 1)}


def render(image: np.ndarray, view: View, info: str = "") -> np.ndarray:
    """The preview with a status border and the prompt panel below it, on a new canvas."""
    height, width = image.shape[:2]
    canvas = np.zeros((height + PANEL_HEIGHT, width, 3), np.uint8)
    canvas[:height] = image
    color = PHASE_COLORS[view.phase]
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), color, 6)
    panel_top = height
    _text(canvas, f"{view.number}/{view.total}   {info}", (12, panel_top + 22), 0.5, (180, 180, 180), 1)
    segment = view.segment
    if view.phase is Phase.DONE:
        _text(canvas, "DONE - saving", (12, panel_top + 80), 1.4, color, 3)
        return canvas
    if view.phase is Phase.CONFIRM_ABORT:
        _text(canvas, "DISCARD THIS TAKE?", (12, panel_top + 75), 1.2, color, 3)
        _wrapped(canvas, "q or Esc again: discard everything. Any other key: go on (this segment restarts).", panel_top + 110, width, color)
        return canvas
    if view.phase is Phase.PAUSED:
        _text(canvas, "PAUSED", (12, panel_top + 75), 1.4, color, 3)
        _wrapped(canvas, f"p or space to continue. Next: {segment.title} (it starts over).", panel_top + 110, width, color)
        return canvas

    title = {Phase.CUE: f"NEXT: {segment.title}", Phase.ACTIVE: segment.title, Phase.RELEASE: "RELAX"}[view.phase]
    _text(canvas, title, (12, panel_top + 70), _fit_scale(title, width - 110, 1.3, 3), color, 3)
    instruction = "Lower your hand." if view.phase is Phase.RELEASE else segment.instruction
    if view.phase is Phase.CUE:
        instruction = f"Hand down until GO. {instruction}"
        _text(canvas, str(max(math.ceil(view.phase_left_s), 1)), (width - 70, panel_top + 75), 2.0, color, 4)
    bottom = _wrapped(canvas, instruction, panel_top + 105, width - 20, (235, 235, 235))
    if segment.kind == SWIPE and view.phase is not Phase.RELEASE:
        dx, dy = ARROWS[segment.target]
        center = (width // 2, height // 2)
        tip = (center[0] + dx * width // 4, center[1] + dy * height // 4)
        cv2.arrowedLine(canvas, center, tip, color, 8, tipLength=0.25)
    bar_top = max(bottom + 8, panel_top + PANEL_HEIGHT - 60)
    cv2.rectangle(canvas, (12, bar_top), (width - 12, bar_top + 18), (70, 70, 70), -1)
    filled = int((width - 24) * min(max(view.progress, 0.0), 1.0))
    if filled > 0:
        cv2.rectangle(canvas, (12, bar_top), (12 + filled, bar_top + 18), color, -1)
    _text(canvas, f"p pause    r redo {view.redo_title}    q abort", (12, panel_top + PANEL_HEIGHT - 14), 0.5, (180, 180, 180), 1)
    return canvas


def _text(canvas: np.ndarray, text: str, origin: tuple[int, int], scale: float, color: tuple[int, int, int], thickness: int) -> None:
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _fit_scale(text: str, max_width: int, scale: float, thickness: int) -> float:
    while scale > 0.5 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > max_width:
        scale -= 0.1
    return scale


def _wrapped(canvas: np.ndarray, text: str, top: int, width: int, color: tuple[int, int, int], scale: float = 0.6) -> int:
    """Draw `text` word-wrapped to `width` pixels; return the y below the last line."""
    lines: list[str] = []
    for word in text.split():
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] <= width - 24:
            lines[-1] = candidate
        else:
            lines.append(word)
    y = top
    for line in lines:
        _text(canvas, line, (12, y), scale, color, 1)
        y += 24
    return y


def clean_stale_partials(out_dir: Path, now: float | None = None) -> list[Path]:
    """Delete partial files a crashed take left behind; recent ones may be a running take."""
    now = time.time() if now is None else now
    removed = []
    for path in Path(out_dir).glob("*.partial.*"):
        if now - path.stat().st_mtime > STALE_PARTIAL_SECONDS:
            path.unlink()
            removed.append(path)
    return removed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchmarks.clips.record", description=__doc__.split("\n\n")[0])
    parser.add_argument("--condition", required=True, help="normal, dim, far, ... (letters, digits, _ and -)")
    parser.add_argument("--subject", default="s01", help="who is filmed, as an id (default s01)")
    parser.add_argument("--seed", type=int, default=1, help="script order (default 1)")
    parser.add_argument("--hand", choices=("right", "left"), default="right", help="hand used for the gestures")
    parser.add_argument(
        "--camera",
        default="builtin",
        help='"builtin" (the MacBook camera, never an iPhone), an OpenCV index, or part of a camera name',
    )
    parser.add_argument("--list-cameras", action="store_true", help="print the cameras and exit")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pose-reps", type=int, default=3)
    parser.add_argument("--swipe-reps", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help="print the script and exit without the camera")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("condition", "subject"):
        if not SLUG.match(getattr(args, name)):
            print(f"--{name} must be letters, digits, _ or -", file=sys.stderr)
            return 2
    script = build_script(args.seed, pose_reps=args.pose_reps, swipe_reps=args.swipe_reps)
    planned = script_seconds(script)
    if args.list_cameras:
        from src.camera.devices import describe, list_cameras

        print(describe(list_cameras()))
        return 0
    if args.dry_run:
        for number, segment in enumerate(script, 1):
            print(f"{number:3d}  {segment.timing.total:4.1f} s  {segment.kind:10s} {segment.title}")
        print(f"{len(script)} segments, {planned / 60:.1f} min without pauses")
        return 0

    from src.camera.devices import resolve_camera

    try:
        camera_index, camera_name = resolve_camera(args.camera)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"camera: {camera_name}")
    for path in clean_stale_partials(args.out) if args.out.is_dir() else []:
        print(f"removed a partial file left by an interrupted take: {path}")
    created = time.localtime()
    clip_id = f"{time.strftime('%Y%m%d-%H%M%S', created)}_{args.condition}_{args.subject}"
    header = {
        "protocol": PROTOCOL_VERSION,
        "clip_id": clip_id,
        "condition": args.condition,
        "subject": args.subject,
        "seed": args.seed,
        "hand": args.hand,
        "camera_id": camera_index,
        "camera_name": camera_name,
        "requested_size": list(CAMERA_SIZE),
        "nominal_fps": NOMINAL_FPS,
        "mirrored": True,
        "orientation": "as src.camera.stream.CameraStream(mirror=True) delivers frames to the detector",
        "codec": CODEC_DESCRIPTION,
        "clock": "time.perf_counter seconds at capture, as CameraStream stamps frames",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z", created),
        "script": {
            "segments": len(script),
            "pose_reps": args.pose_reps,
            "swipe_reps": args.swipe_reps,
            "planned_seconds": round(planned, 1),
        },
        "timings": {kind: [t.cue, t.active, t.release] for kind, t in TIMINGS.items()},
        "tool": "benchmarks.clips.record",
    }
    print(f"{len(script)} segments, about {planned / 60:.1f} min. The window has the prompts; keys p, r, q.")
    camera = CameraStream(camera_index, width=CAMERA_SIZE[0], height=CAMERA_SIZE[1], mirror=True)
    recorder = Recorder(camera, PromptWindow(), args.out, clip_id, header, script)
    try:
        result = recorder.run()
    except (TakeAborted, KeyboardInterrupt):
        print("take discarded; no files were kept")
        return 1
    except (OSError, ClipFormatError, CameraError) as error:
        print(f"error: {error}; no files were kept", file=sys.stderr)
        return 1
    minutes = result.duration_s / 60
    print(
        f"saved {result.video} ({result.video_bytes / 1e6:.1f} MB"
        f"{f', {result.video_bytes / 1e6 / minutes:.1f} MB/min' if minutes > 0 else ''}) "
        f"and {result.labels} ({result.label_bytes / 1e6:.2f} MB)"
    )
    print(
        f"{result.frames} frames in {result.duration_s:.0f} s "
        f"({(result.frames - 1) / result.duration_s if result.duration_s else 0:.1f} fps), "
        f"{result.segments} segments, {result.voided_frames} frames voided, "
        f"{result.camera_dropped} frames dropped by the camera buffer"
    )
    if minutes > 0 and result.video_bytes / 1e6 / minutes > BUDGET_MB_PER_MIN:
        print(
            f"note: above the {BUDGET_MB_PER_MIN:.0f} MB/min budget (40 MB per 5 min). The take is valid; "
            "check free space before the next one, or film shorter takes (--pose-reps 2 --swipe-reps 2)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
