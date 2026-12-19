"""Replays recorded clips through each backend and the real app pipeline, headless.

    .venv/bin/python -m benchmarks.clips.run --clips records/clips --backend mediapipe

For every clip and backend: decode the frames (mirrored, as the live app's detector gets
them), run a fresh backend on each one with the frame's recorded capture time, and cache
the results. Then drive `GestureControlApp` from the cache with mock controllers, once in
MOUSE mode (pinches, scroll, clutch) and once in MEDIA mode (swipes, thumbs-up), so both
passes see identical detections and inference runs once. A gesture-only backend gets the
MEDIA pass alone: in MOUSE mode the live app sends its frames to the MediaPipe fallback.
The three-finger mode switch is recorded as an event and undone at once, so a pass never
leaves its mode. Writes `benchmarks/results/clips__<variant>__<clip>.json`, where the
variant is the backend name, plus `+learned` with the learned pose classifier, and prints
a Markdown summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.clips import report
from benchmarks.clips.labels import Clip, find_clips
from benchmarks.clips.metrics import MEDIA, MOUSE, Event, ScoreConfig, Track, hands_seen, score_clip, summarize
from benchmarks.clips.timing import (
    fps_from_mean,
    git_state,
    histogram,
    latency_stats,
    machine_info,
    now_iso,
    sha256_prefix,
)
from benchmarks.clips.video import iter_frames
from src.controller.base import MockMouseController, MouseEventType, Point
from src.controller.media import MockMediaController
from src.controller.swap import SwapController
from src.main import HAND_LOSS_TIMEOUT, AppMode, GestureControlApp, Tick
from src.vision.backends import BackendSpec, HandBackend, available_backends, create_backend
from src.vision.detector import DetectionResult
from src.vision.pose_source import CLASSIFIERS, RULES, SwitchableClassifier

logger = logging.getLogger(__name__)

RESULT_VERSION = 1
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"
LATENCY_WARMUP_FRAMES = 10  # First frames of a clip run on cold caches; left out of latency.
# `TemporalVotingFilter`'s default `min_votes`: after a reset the voted pose is UNKNOWN for
# this many hand frames. A test keeps it equal to the app's value.
VOTES_TO_SETTLE = 3
PASS_MODES = {MOUSE: AppMode.MOUSE, MEDIA: AppMode.MEDIA}
# The pass whose voted pose is scored: the one mode every backend drives itself live.
POSE_PASS = MEDIA
BOX_LABEL = "box_label"  # A gesture detector's pose comes from its box's class, not a classifier.
STATE_EVENTS = {
    (MOUSE, "SCROLL_ACTIVE"): "scroll",
    (MOUSE, "CLUTCH_ACTIVE"): "clutch",
    (MEDIA, "ARMED"): "swipe_armed",
}
MOUSE_PRESSES = {MouseEventType.LEFT_DOWN: "left_press", MouseEventType.RIGHT_DOWN: "right_press"}


class BackendError(RuntimeError):
    """A backend broke the `HandBackend` contract on a clip."""


class NoEventsSwap(SwapController):
    """Records swap actions instead of performing them.

    `SwapController._tap` also runs a System Events AppleScript that no injected
    `post_event` intercepts, so the three public actions must never reach it here.
    """

    def __init__(self) -> None:
        super().__init__(post_event=self._refuse)
        self.calls: list[str] = []

    def next_space(self) -> None:
        self.calls.append("next_space")

    def previous_space(self) -> None:
        self.calls.append("previous_space")

    def mission_control(self) -> None:
        self.calls.append("mission_control")

    @staticmethod
    def _refuse(_event: object) -> None:
        raise RuntimeError("the clip benchmark must never post an OS event")


@dataclass
class Detections:
    times: list[float]  # Tick time of each frame: the timestamp the backend returned, in s.
    results: list[DetectionResult]
    latencies_ms: list[float]
    load_ms: float


def detect_clip(
    clip: Clip,
    open_backend: Callable[[], HandBackend],
    clock: Callable[[], float] = time.perf_counter,
) -> Detections:
    """Run a fresh backend over every frame of `clip`, in order, timing each call."""
    start = clock()
    backend = open_backend()
    load_ms = (clock() - start) * 1000
    times: list[float] = []
    results: list[DetectionResult] = []
    latencies: list[float] = []
    try:
        for index, image in enumerate(iter_frames(clip)):
            # Whole milliseconds of the capture time, as `LiveSource` passes them.
            requested = int(clip.timestamps[index] * 1000)
            before = clock()
            result = backend.detect(image, requested)
            latencies.append((clock() - before) * 1000)
            if result.timestamp_ms != requested:
                # A bumped timestamp would shift every hold, timeout and swipe speed after it.
                raise BackendError(
                    f"{clip.clip_id} frame {index}: asked for {requested} ms, got {result.timestamp_ms} ms"
                )
            times.append(result.timestamp_ms / 1000)
            results.append(result)
    finally:
        backend.close()
    return Detections(times, results, latencies, load_ms)


class CachedSource:
    """A `FrameSource` that replays cached detections, timing the app's work on each tick.

    Code after `yield` runs once the app has finished that tick, which is where
    `after_tick` inspects the app.
    """

    def __init__(
        self,
        detections: Detections,
        after_tick: Callable[[int], None],
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._detections = detections
        self._after_tick = after_tick
        self._clock = clock
        self.now = detections.times[0] if detections.times else 0.0
        self.app_ms: list[float] = []

    def open(self) -> None:
        pass

    def frames(self, profiler: object) -> Iterator[Tick]:
        for index, (now, result) in enumerate(zip(self._detections.times, self._detections.results)):
            self.now = now
            start = self._clock()
            yield Tick(now, result)
            self.app_ms.append((self._clock() - start) * 1000)
            self._after_tick(index)

    def close(self) -> None:
        pass


@dataclass
class PassResult:
    events: list[Event] = field(default_factory=list)
    poses: list[str] = field(default_factory=list)  # Voted pose after each tick.
    masked: set[int] = field(default_factory=set)  # Ticks still settling after a mode-switch undo.
    app_ms: list[float] = field(default_factory=list)


class _Observer:
    """Turns what the app did on each tick into named events, and pins the app's mode."""

    def __init__(self, pass_name: str) -> None:
        self.pass_name = pass_name
        self.mode = PASS_MODES[pass_name]
        self.result = PassResult()
        self._app: GestureControlApp | None = None
        self._mouse: MockMouseController | None = None
        self._actions: Counter[str] = Counter()
        self._mouse_seen = 0
        self._state = ""
        self._mask_until = -1

    def attach(self, app: GestureControlApp, mouse: MockMouseController) -> None:
        self._app, self._mouse = app, mouse
        self._state = app.snapshot().state

    def after_tick(self, index: int) -> None:
        app, mouse, events = self._app, self._mouse, self.result.events
        snapshot = app.snapshot()
        # The counter, not `last_action`: two equal actions in a row must count twice.
        for name, total in app.summary.actions.items():
            events.extend(Event(index, name) for _ in range(total - self._actions[name]))
        self._actions = Counter(app.summary.actions)
        for mouse_event in mouse.events[self._mouse_seen :]:
            if mouse_event.type in MOUSE_PRESSES:
                events.append(Event(index, MOUSE_PRESSES[mouse_event.type]))
        self._mouse_seen = len(mouse.events)

        if snapshot.mode != self.mode.value:
            events.append(Event(index, "mode_switch"))
            # Same reset the live switch did; the pass then carries on in its own mode.
            app.set_mode(self.mode)
            self._state = app.snapshot().state
            self._mask_until = index + VOTES_TO_SETTLE - 1
        else:
            name = STATE_EVENTS.get((self.pass_name, snapshot.state))
            if name is not None and snapshot.state != self._state:
                events.append(Event(index, name))
            self._state = snapshot.state
        self.result.poses.append(snapshot.pose)
        if index <= self._mask_until:
            self.result.masked.add(index)


def passes_for(spec: BackendSpec) -> tuple[str, ...]:
    return (MOUSE, MEDIA) if spec.provides_landmarks else (MEDIA,)


def make_classifier(name: str) -> SwitchableClassifier:
    classifier = SwitchableClassifier()
    error = classifier.use(name)
    if error is not None:
        raise BackendError(f"pose classifier {name!r} is not usable: {error}")
    return classifier


def run_pass(
    detections: Detections,
    pass_name: str,
    clock: Callable[[], float] = time.perf_counter,
    classifier: str = RULES,
) -> PassResult:
    """Drive the real app over the cached detections in one mode."""
    observer = _Observer(pass_name)
    source = CachedSource(detections, observer.after_tick, clock)
    mouse = MockMouseController(start=Point(960, 540), clock=lambda: source.now)
    app = GestureControlApp(
        source,
        mouse,
        MockMediaController(),
        NoEventsSwap(),
        mode=observer.mode,
        window=None,
        classifier=make_classifier(classifier),
    )
    observer.attach(app, mouse)
    app.run()
    if len(observer.result.poses) != len(detections.results):
        raise RuntimeError(f"the app stopped after {len(observer.result.poses)} of {len(detections.results)} ticks")
    observer.result.app_ms = source.app_ms
    return observer.result


def benchmark_clip(
    clip: Clip,
    spec: BackendSpec,
    open_backend: Callable[[], HandBackend],
    config: ScoreConfig,
    clock: Callable[[], float] = time.perf_counter,
    classifier: str = RULES,
) -> dict:
    """Score one backend on one clip; returns the result document."""
    detections = detect_clip(clip, open_backend, clock)
    passes = {name: run_pass(detections, name, clock, classifier) for name in passes_for(spec)}
    track = Track(
        detections.times,
        [hands_seen(result) for result in detections.results],
        passes[POSE_PASS].poses,
        frozenset(passes[POSE_PASS].masked),
    )
    counts, outcomes = score_clip(
        clip.segments, track, {name: result.events for name, result in passes.items()}, config
    )
    return {
        "meta": _meta(clip, spec, config, classifier),
        "counts": counts,
        "summary": summarize(counts),
        "segments": outcomes,
        "timing": _timing(detections, passes),
    }


def variant(spec: BackendSpec, classifier: str) -> str:
    """The name results are filed under: the backend, marked when the learned classifier ran."""
    return f"{spec.name}+{classifier}" if spec.provides_landmarks and classifier != RULES else spec.name


def result_path(directory: Path, name: str, clip_id: str) -> Path:
    return directory / f"clips__{name}__{clip_id}.json"


def write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _meta(clip: Clip, spec: BackendSpec, config: ScoreConfig, classifier: str = RULES) -> dict:
    header = clip.header
    duration = clip.timestamps[-1] - clip.timestamps[0] if clip.frame_count > 1 else 0.0
    model = spec.model_path
    return {
        "benchmark": "clips",
        "result_version": RESULT_VERSION,
        "protocol": header["protocol"],
        "backend": spec.name,
        "backend_label": spec.label,
        "backend_kind": spec.kind.value,
        "variant": variant(spec, classifier),
        "classifier": classifier if spec.provides_landmarks else BOX_LABEL,
        "model_file": model.name if model is not None else None,
        "model_bytes": model.stat().st_size if model is not None and model.is_file() else None,
        "model_sha256": sha256_prefix(model) if model is not None and model.is_file() else None,
        "clip_id": clip.clip_id,
        "condition": clip.condition,
        "subject": header.get("subject"),
        "seed": header.get("seed"),
        "hand": header.get("hand"),
        "frames": clip.frame_count,
        "duration_s": round(duration, 3),
        "measured_fps": round((clip.frame_count - 1) / duration, 2) if duration > 0 else None,
        "width": header.get("width"),
        "height": header.get("height"),
        "mirrored": clip.mirrored,
        "labels_sha256": sha256_prefix(clip.label_path),
        "video_sha256": sha256_prefix(clip.video_path),
        "app": {"hand_loss_timeout_s": HAND_LOSS_TIMEOUT, **git_state()},
        "params": {
            "settle_s": config.settle_s,
            "pose_mask_frames_after_mode_switch": VOTES_TO_SETTLE,
            "latency_warmup_frames": LATENCY_WARMUP_FRAMES,
            "passes": {name: PASS_MODES[name].value for name in passes_for(spec)},
            "pose_pass": POSE_PASS,
        },
    }


def _timing(detections: Detections, passes: dict[str, PassResult]) -> dict:
    skip = LATENCY_WARMUP_FRAMES
    inference = detections.latencies_ms[skip:]
    inference_stats = latency_stats(inference)
    timing = {
        "note": "wall-clock times; they vary between runs and machines",
        "run_at": now_iso(),
        "machine": machine_info(),
        "load_ms": round(detections.load_ms, 3),
        "inference_ms": inference_stats,
        "inference_fps_from_mean": fps_from_mean(inference_stats),
        "inference_histogram_0.1ms": histogram(inference),
        "app_ms": {},
        "tick_ms": {},
        "tick_fps_from_mean": {},
        "tick_histogram_0.1ms": {},
    }
    for name, result in passes.items():
        ticks = [a + b for a, b in zip(detections.latencies_ms, result.app_ms)][skip:]
        tick_stats = latency_stats(ticks)
        timing["app_ms"][name] = latency_stats(result.app_ms[skip:])
        timing["tick_ms"][name] = tick_stats
        timing["tick_fps_from_mean"][name] = fps_from_mean(tick_stats)
        timing["tick_histogram_0.1ms"][name] = histogram(ticks)
    return timing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchmarks.clips.run", description=__doc__.split("\n\n")[0])
    parser.add_argument("--clips", type=Path, default=Path("records/clips"), help="folder of recorded clips")
    parser.add_argument(
        "--backend", action="append", metavar="NAME", help="backend to run; repeat for several (default mediapipe)"
    )
    parser.add_argument("--clip", action="append", metavar="ID", help="only these clip ids")
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS, help="folder for the result JSON files")
    parser.add_argument("--settle", type=float, default=ScoreConfig.settle_s, help="seconds after GO not scored")
    parser.add_argument(
        "--classifier", choices=CLASSIFIERS, default=RULES, help="pose classifier for joints (default rules)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log the app's actions")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    specs = {spec.name: spec for spec in available_backends()}
    names = args.backend or ["mediapipe"]
    selected: list[BackendSpec] = []
    for name in names:
        spec = specs.get(name)
        if spec is None:
            print(f"unknown backend {name!r}; known: {', '.join(specs)}", file=sys.stderr)
            return 2
        if not spec.available:
            print(f"backend {name!r} has no model file at {spec.model_path}", file=sys.stderr)
            return 2
        selected.append(spec)
    if args.classifier != RULES:
        try:
            make_classifier(args.classifier)
        except BackendError as error:
            print(error, file=sys.stderr)
            return 2
    clips = [clip for clip in find_clips(args.clips) if not args.clip or clip.clip_id in args.clip]
    if not clips:
        print(f"no clips in {args.clips}", file=sys.stderr)
        return 1
    config = ScoreConfig(settle_s=args.settle, hand_loss_timeout_s=HAND_LOSS_TIMEOUT)
    written = []
    for clip in clips:
        for spec in selected:
            started = time.perf_counter()
            result = benchmark_clip(
                clip, spec, lambda name=spec.name: create_backend(name), config, classifier=args.classifier
            )
            path = result_path(args.out, result["meta"]["variant"], clip.clip_id)
            write_result(path, result)
            written.append(result)
            summary = result["summary"]
            print(
                f"{clip.clip_id} {result['meta']['variant']}: hand {report.pct(summary['hand_found_rate'])}, "
                f"pose {report.pct(summary['pose_accuracy'])}, hits {summary['action_hits']}/"
                f"{summary['action_segments']}, {time.perf_counter() - started:.0f} s -> {path}"
            )
    print()
    print(report.render(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
