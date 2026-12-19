"""Prompted webcam recorder for the clip benchmark. It runs no model and sends no OS events.

    .venv/bin/python -m benchmarks.clips.record --condition normal --subject s01 --seed 1
    .venv/bin/python -m benchmarks.clips.record --condition dim --dry-run

Walks a seeded script of prompts (see `protocol`) with a countdown and a progress bar,
and saves the raw frames as H.264 plus a JSONL label file (see `labels`) into
records/clips/. Frames are stored exactly as `CameraStream(mirror=True)` hands them to
the live app's detector, so every model sees the same orientation as in the app.

Each segment is followed by a review screen that loops a replay of the attempt and waits
for a key: space or Enter keeps the segment and starts the next one, r retries it, b goes
back and redoes the previous one too, s skips it (it is left out of the labels). Nothing is
recorded while the review is on screen. During a segment r restarts it, b goes back, s
skips it, and p or space pauses (the segment restarts on resume). q or Esc twice discards
the whole take. Clips show faces: they stay in records/, which git ignores.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from benchmarks.clips.labels import ClipFormatError, Segment, write_labels
from benchmarks.clips.protocol import (
    DISTRACTOR,
    PROTOCOL_VERSION,
    REVIEW_SECONDS,
    TIMINGS,
    TYPING_DISTRACTOR,
    PlannedSegment,
    build_script,
    script_seconds,
)
from benchmarks.clips.screen import Phase, View, render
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
TYPING_REVIEW_LOCK_S = 1.0  # Keys typed in the last moment of the typing distractor must not act.
REPLAY_WIDTH = 320  # Replay copies are small: a 4.5 s attempt is about 30 MB at this size.
KEY_NONE = 255
KEY_ESC = 27
KEY_CLOSED = -2  # The window was closed with its button.
SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class TakeAborted(Exception):
    """The person discarded the take."""


class DiskSpaceError(OSError):
    """Too little free disk space to start or to go on recording."""


@dataclass(frozen=True)
class _Attempt:
    start_t: float
    cue_frame: int
    start_frame: int | None = None
    end_frame: int | None = None


@dataclass(frozen=True)
class _Review:
    start_t: float | None = None  # None until the first frame of the (resumed) review.
    first_frame: int | None = None


class TakeController:
    """Decides, frame by frame, which segment is running and which frames are kept.

    Pure logic: it sees only capture timestamps and keys, so tests drive it directly.
    Segments advance on capture time, which keeps the label frame indices consistent
    with the timestamps whatever the camera's real frame rate. After each segment a review
    screen waits until the person keeps (space or Enter), retries, goes back or skips; its
    frames are not recorded. Every kept frame ends up in exactly one segment or one void.
    """

    def __init__(self, script: Sequence[PlannedSegment], review_s: float = REVIEW_SECONDS) -> None:
        if not script:
            raise ValueError("the script is empty")
        self.script = list(script)
        self.review_s = review_s
        self.segments: list[Segment] = []
        self.voids: list[dict[str, object]] = []
        self.skipped: set[int] = set()  # Script indices skipped; never in the labels.
        self.done = False
        self.aborted = False
        self.written = 0  # Frames kept so far; the next kept frame gets this index.
        self._current = 0
        self._attempt: _Attempt | None = None
        self._review: _Review | None = None
        self._paused = False
        self._confirm_abort = False
        self._last_t: float | None = None

    def accept(self, t: float) -> bool:
        """Advance to the frame captured at `t` and return whether to keep it."""
        if self.done or self.aborted or self._paused or self._confirm_abort:
            return False
        index = self.written
        if self._review is not None:
            # The review waits for the person; its frames are not recorded.
            if self._review.start_t is None:
                self._review = _Review(t)
            self._last_t = t
            return False
        if self._attempt is not None and self._last_t is not None and t - self._last_t > MAX_FRAME_GAP_S:
            self._void_attempt("camera_gap")
        if self._attempt is None:
            self._attempt = _Attempt(t, index)
        timing = self.script[self._current].timing
        elapsed = t - self._attempt.start_t
        if elapsed >= timing.total:
            self._complete(index)
            self._review = _Review(t)
            self._last_t = t
            return False
        if elapsed >= timing.cue and self._attempt.start_frame is None:
            self._attempt = replace(self._attempt, start_frame=index)
        if elapsed >= timing.cue + timing.active and self._attempt.end_frame is None:
            self._attempt = replace(self._attempt, end_frame=index)
        return self._keep(t)

    # Keys.

    def toggle_pause(self) -> None:
        if self.done or self.aborted:
            return
        if self._confirm_abort:
            self._confirm_abort = False
            return
        if self._paused:
            self._paused = False
            return
        self._interrupt("pause")
        self._paused = True

    def redo(self) -> None:
        """r: run the current segment again (also from its review screen)."""
        if self._can_navigate():
            self._restart_at(self._current, "redo")

    def back(self) -> None:
        """b: go back to the previous segment and run it and this one again."""
        if self._can_navigate():
            self._restart_at(max(self._current - 1, 0), "back")

    def skip(self) -> None:
        """s: drop the current segment (finished or not) from the labels and go on."""
        if not self._can_navigate():
            return
        if self._review is not None:
            finished = self.segments.pop()
            self._void(finished.cue_frame, self.written, "skip")
            self._review = None
        else:
            self._void_attempt("skip")
        self.skipped.add(self._current)
        self._advance()

    def proceed(self) -> None:
        """space or Enter on the review screen: keep the segment and start the next one."""
        if self._can_navigate() and self._review is not None:
            self._end_review(self.written)

    def request_abort(self) -> None:
        """First call asks for confirmation (and stops the segment); the second aborts."""
        if self.done:
            return
        if self._confirm_abort:
            self.aborted = True
            return
        self._interrupt("abort_prompt")
        self._confirm_abort = True

    def cancel_abort(self) -> None:
        self._confirm_abort = False

    @property
    def confirming_abort(self) -> bool:
        return self._confirm_abort

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def reviewing(self) -> bool:
        return self._review is not None

    @property
    def keys_locked(self) -> bool:
        """During the typing distractor (and the first second of its review) keys but Esc are ignored."""
        if self.done or self._paused or self._confirm_abort or self._last_t is None:
            return False
        segment = self.script[self._current]
        if (segment.kind, segment.target) != (DISTRACTOR, TYPING_DISTRACTOR):
            return False
        if self._review is not None:
            start = self._review.start_t
            return start is not None and self._last_t - start < TYPING_REVIEW_LOCK_S
        if self._attempt is None:
            return False
        return self._last_t - self._attempt.start_t >= segment.timing.cue

    def view(self, t: float) -> View:
        total = len(self.script)
        if self.done:
            return View(Phase.DONE, None, total, total, 0.0, 1.0)
        segment = self.script[self._current]
        timing = segment.timing
        upcoming = self.script[self._current + 1] if self._current + 1 < total else None
        base = View(
            Phase.CUE,
            segment,
            self._current + 1,
            total,
            timing.cue,
            0.0,
            upcoming,
            self._review is not None,
            self.keys_locked,
        )
        if self._confirm_abort:
            return replace(base, phase=Phase.CONFIRM_ABORT)
        if self._paused:
            return replace(base, phase=Phase.PAUSED)
        if self._review is not None:
            return replace(base, phase=Phase.REVIEW, phase_left_s=0.0, progress=0.0)
        if self._attempt is None:
            return base
        elapsed = t - self._attempt.start_t
        if elapsed < timing.cue:
            return replace(base, phase_left_s=timing.cue - elapsed, progress=elapsed / timing.cue)
        if elapsed < timing.cue + timing.active:
            done = (elapsed - timing.cue) / timing.active
            return replace(base, phase=Phase.ACTIVE, phase_left_s=timing.cue + timing.active - elapsed, progress=done)
        released = (elapsed - timing.cue - timing.active) / timing.release if timing.release else 1.0
        return replace(base, phase=Phase.RELEASE, phase_left_s=max(timing.total - elapsed, 0.0), progress=released)

    def _keep(self, t: float) -> bool:
        self.written += 1
        self._last_t = t
        return True

    def _can_navigate(self) -> bool:
        return not (self.done or self.aborted or self._paused or self._confirm_abort)

    def _complete(self, index: int) -> None:
        attempt = self._attempt
        planned = self.script[self._current]
        start = attempt.start_frame if attempt.start_frame is not None else index
        end = attempt.end_frame if attempt.end_frame is not None else index
        self.segments.append(
            Segment(self._current, planned.kind, planned.target, planned.repeat, attempt.cue_frame, start, end, index)
        )
        self._attempt = None

    def _end_review(self, index: int) -> None:
        if self._review.first_frame is not None:
            self._void(self._review.first_frame, index, "review")
        self._review = None
        self._advance()

    def _advance(self) -> None:
        self._current += 1
        self.done = self._current >= len(self.script)

    def _restart_at(self, target: int, reason: str) -> None:
        starts = [segment.cue_frame for segment in self.segments if segment.index >= target]
        if self._attempt is not None:
            starts.append(self._attempt.cue_frame)
        if self._review is not None and self._review.first_frame is not None:
            starts.append(self._review.first_frame)
        self.segments = [segment for segment in self.segments if segment.index < target]
        self.skipped = {index for index in self.skipped if index < target}
        if starts:
            self._void(min(starts), self.written, reason)
        self._attempt = None
        self._review = None
        self._current = target

    def _interrupt(self, reason: str) -> None:
        """Pause or the abort prompt: a running attempt is voided; a review keeps its segment
        and starts again afterwards."""
        if self._review is not None:
            if self._review.first_frame is not None:
                self._void(self._review.first_frame, self.written, "review")
            self._review = _Review()
        else:
            self._void_attempt(reason)

    def _void_attempt(self, reason: str) -> None:
        if self._attempt is not None:
            self._void(self._attempt.cue_frame, self.written, reason)
        self._attempt = None

    def _void(self, start: int, stop: int, reason: str) -> None:
        # Voids never overlap: a wider void replaces the ones it covers (a review's, on back).
        self.voids = [void for void in self.voids if int(void["from_frame"]) < start]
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
    def __init__(self, title: str = "Clip recorder - space/Enter keep, r retry, b back, s skip, p pause, q quit") -> None:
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
    skipped: int = 0
    measured_fps: float | None = None  # Over recorded time, as in the label footer.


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
        self._replay: list[np.ndarray] = []  # The last attempt's GO and release frames, small.
        self._replay_at = 0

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
        # Reviews and pauses are not recorded, so kept frames are not one run of camera reads.
        # Camera drops, recorded time and fps count only pairs of kept frames read one after
        # the other; a review's wait is neither a drop nor recorded time.
        previous: Frame | None = None
        previous_kept = False
        seq_gaps = 0
        recorded_s = 0.0
        recorded_pairs = 0
        # Sized from the first delivered frame: drivers may grant another size than asked.
        writer = self._writer_factory(self._partial_video, (width, height), NOMINAL_FPS)
        try:
            next_check = self._clock() + DISK_CHECK_SECONDS
            while True:
                if frame is not None:
                    kept = controller.accept(frame.timestamp)
                    if kept:
                        writer.write(frame.image)  # The clean frame; prompts go on a copy.
                        timestamps.append(frame.timestamp)
                        seqs.append(frame.seq)
                        if previous_kept:
                            seq_gaps += frame.seq - previous.seq - 1
                            recorded_s += frame.timestamp - previous.timestamp
                            recorded_pairs += 1
                    previous, previous_kept = frame, kept
                    if controller.done:
                        break
                    view = controller.view(frame.timestamp)
                    self._remember(frame.image, view.phase, kept)
                    info = f"{view.number}/{view.total}  {self.header.get('condition')}  {self.header.get('subject')}  {len(timestamps)} frames"
                    shown = self._replay_frame(frame.image) if view.phase is Phase.REVIEW else frame.image
                    key = self.window.show(render(shown, view, info))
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
        duration = recorded_s  # Recorded time: the waits on review screens and pauses are left out.
        measured_fps = round(recorded_pairs / duration, 2) if duration > 0 else None
        in_segments = sum(s.span_end_frame - s.cue_frame for s in controller.segments)
        review = sum(int(v["to_frame"]) - int(v["from_frame"]) for v in controller.voids if v["reason"] == "review")
        voided = len(timestamps) - in_segments - review
        video_bytes = self._partial_video.stat().st_size
        header = {**self.header, "width": width, "height": height, "video": self.video_path.name}
        footer = {
            "frames": len(timestamps),
            "duration_s": round(duration, 3),
            "measured_fps": measured_fps,
            "camera_dropped_frames": self.camera.dropped_frames,
            "seq_gaps": seq_gaps,
            "segments": len(controller.segments),
            "skipped_segments": sorted(controller.skipped),
            "review_frames": review,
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
            len(controller.skipped),
            measured_fps,
        )

    def _remember(self, image: np.ndarray, phase: Phase, kept: bool) -> None:
        """Keeps a small copy of what the person did, to replay it on the review screen."""
        if not kept:
            return
        if phase is Phase.CUE:
            self._replay, self._replay_at = [], 0
        elif phase in (Phase.ACTIVE, Phase.RELEASE):
            height, width = image.shape[:2]
            scale = REPLAY_WIDTH / width
            self._replay.append(cv2.resize(image, (REPLAY_WIDTH, round(height * scale)), interpolation=cv2.INTER_AREA))

    def _replay_frame(self, live: np.ndarray) -> np.ndarray:
        """The next frame of the looping replay, at the live frame's size; live if nothing was kept."""
        if not self._replay:
            return live
        small = self._replay[self._replay_at % len(self._replay)]
        self._replay_at += 1
        height, width = live.shape[:2]
        frame = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
        cv2.putText(frame, "REPLAY", (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        return frame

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
            return
        if key == KEY_NONE or (controller.keys_locked and key != KEY_ESC):
            return
        char = chr(key).lower() if 0 < key < 128 else ""  # Caps Lock must not disable the keys.
        if key == KEY_ESC or char == "q":
            controller.request_abort()
        elif controller.confirming_abort:
            controller.cancel_abort()
        elif controller.paused:
            if char in ("p", " "):
                controller.toggle_pause()
        elif controller.reviewing and (char == " " or key in (10, 13)):
            controller.proceed()
        elif char in ("p", " "):
            controller.toggle_pause()
        elif char == "r":
            controller.redo()
        elif char == "b":
            controller.back()
        elif char == "s":
            controller.skip()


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
            timing = segment.timing
            print(
                f"{number:3d}  {timing.cue:.1f}+{timing.active:.1f}+{timing.release:.1f} s  "
                f"{segment.kind:10s} {segment.title}  /  {segment.prompt.title_tr}"
            )
        print(f"{len(script)} segments: {planned / 60:.1f} min of prompts, plus your review after each segment")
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
        "review": "waits for a key; not recorded",
        "tool": "benchmarks.clips.record",
    }
    print(
        f"{len(script)} segments, {planned / 60:.1f} min of prompts plus your review after each. "
        "The window has the prompts; after each segment: space or Enter keep, r retry, b back, "
        "s skip; p pause, q quit."
    )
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
        f"{result.frames} frames in {result.duration_s:.0f} s of recording "
        f"({result.measured_fps or 0:.1f} fps), "
        f"{result.segments} segments, {result.skipped} skipped, {result.voided_frames} frames voided, "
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
