"""Speed of each backend on this machine: latency percentiles, FPS, cold start and model size.

    .venv/bin/python -m benchmarks.speed --backend mediapipe [--backend NAME ...] [--size 1280x720]

Frames come from recorded clips when there are any: contiguous one-second runs from
segments where a hand was prompted, fed in recorded order with their recorded time steps,
so a tracking model (MediaPipe in VIDEO mode) behaves as it does live. Without clips the
frames are synthetic and the result says there was no hand in frame: MediaPipe is cheaper
on a frame without a hand, so those numbers understate its cost.
Writes `benchmarks/results/speed__<backend>__<machine>.json`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from benchmarks.clips.labels import Clip, find_clips
from benchmarks.clips.metrics import hands_seen
from benchmarks.clips.protocol import HAND_PROMPTED
from benchmarks.clips.timing import (
    fps_from_mean,
    git_state,
    latency_stats,
    machine_info,
    now_iso,
    sha256_prefix,
)
from benchmarks.clips.video import iter_frames

RESULT_VERSION = 1
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"
RUN_LENGTH = 30  # Frames per contiguous run: about a second of video.
RUN_GAP_MS = 1000  # Time step between two runs, as if the hand had left and come back.
SYNTHETIC_STEP_MS = 33
SETTLE_S = 1.0


@dataclass
class FrameSet:
    images: list[np.ndarray] = field(default_factory=list)
    timestamps_ms: list[int] = field(default_factory=list)
    info: dict[str, object] = field(default_factory=dict)


def clip_frames(clips: Sequence[Clip], count: int, seed: int = 0, run_length: int = RUN_LENGTH) -> FrameSet:
    """`count` frames in contiguous runs from hand-prompted active phases, spread over clips."""
    rng = random.Random(seed)
    per_clip = []
    for clip in clips:
        windows = []
        for segment in clip.segments:
            if segment.kind not in HAND_PROMPTED or segment.start_frame >= clip.frame_count:
                continue
            # From one second after GO, when the hand is up, as in the scored windows.
            settled = clip.timestamps[segment.start_frame] + SETTLE_S
            first = next(
                (f for f in range(segment.start_frame, segment.end_frame) if clip.timestamps[f] >= settled),
                segment.end_frame,
            )
            if segment.end_frame - first >= run_length:
                windows.append((first, segment.end_frame))
        rng.shuffle(windows)
        per_clip.append((clip, windows))
    runs: list[tuple[Clip, int]] = []
    depth = 0
    while len(runs) * run_length < count and any(depth < len(windows) for _, windows in per_clip):
        for clip, windows in per_clip:
            if depth < len(windows) and len(runs) * run_length < count:
                first, end = windows[depth]
                runs.append((clip, rng.randrange(first, end - run_length + 1)))
        depth += 1
    frames = FrameSet(info={"source": "clips", "hand_in_frame": True, "run_length": run_length})
    if not runs:
        return frames
    wanted: dict[str, dict[int, int]] = {}  # clip id -> frame -> position in the set
    order = []
    for clip, start in runs:
        for offset in range(run_length):
            order.append((clip, start + offset))
    order = order[:count]
    for position, (clip, frame) in enumerate(order):
        wanted.setdefault(clip.clip_id, {})[frame] = position
    images: list[np.ndarray | None] = [None] * len(order)
    for clip, _ in per_clip:
        needed = wanted.get(clip.clip_id)
        if not needed:
            continue
        for index, image in enumerate(iter_frames(clip, stop=max(needed) + 1)):
            if index in needed:
                images[needed[index]] = image
    timestamps = []
    now = 1000
    for position, (clip, frame) in enumerate(order):
        if position > 0:
            previous_clip, previous_frame = order[position - 1]
            if previous_clip is clip and previous_frame == frame - 1:
                now += max(int(clip.timestamps[frame] * 1000) - int(clip.timestamps[frame - 1] * 1000), 1)
            else:
                now += RUN_GAP_MS
        timestamps.append(now)
    if any(image is None for image in images):
        raise RuntimeError("a sampled frame was not decoded")
    frames.images = images
    frames.timestamps_ms = timestamps
    frames.info |= {"clips": sorted({clip.clip_id for clip, _ in runs}), "runs": len(runs)}
    return frames


def synthetic_frames(count: int, size: tuple[int, int] = (640, 480), seed: int = 0) -> FrameSet:
    """Textured frames with fresh sensor-like noise, and no hand in them."""
    rng = np.random.default_rng(seed)
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.stack(
        [120 + 60 * np.sin(xx / 37) * np.cos(yy / 53), 110 + 50 * np.sin(xx / 23 + yy / 71), 100 + 40 * np.cos(xx / 61 - yy / 29)],
        axis=-1,
    )
    images = [np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8) for _ in range(count)]
    return FrameSet(
        images,
        [1000 + index * SYNTHETIC_STEP_MS for index in range(count)],
        {"source": "synthetic", "hand_in_frame": False, "note": "no hand in frame: a lower bound for hand trackers"},
    )


def measure(
    open_backend: Callable[[], object],
    frames: FrameSet,
    warmup: int,
    size: tuple[int, int] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, object]:
    """Cold start, then latency over the frames after `warmup`, on a fresh backend.

    Resizing happens before the clock starts, one frame at a time.
    """
    images, stamps = frames.images, frames.timestamps_ms
    if len(images) <= warmup + 1:
        raise ValueError(f"need more than {warmup + 1} frames, have {len(images)}")
    started = clock()
    backend = open_backend()
    load_ms = (clock() - started) * 1000
    try:
        first = _resized(images[0], size)
        started = clock()
        backend.detect(first, stamps[0])
        first_ms = (clock() - started) * 1000
        for image, timestamp in zip(images[1 : warmup + 1], stamps[1 : warmup + 1]):
            backend.detect(_resized(image, size), timestamp)
        latencies, found = [], 0
        for image, timestamp in zip(images[warmup + 1 :], stamps[warmup + 1 :]):
            image = _resized(image, size)
            started = clock()
            result = backend.detect(image, timestamp)
            latencies.append((clock() - started) * 1000)
            found += hands_seen(result) > 0
        describe = getattr(backend, "describe", None)
        backend_info = describe() if callable(describe) else None
    finally:
        backend.close()
    stats = latency_stats(latencies)
    height, width = first.shape[:2]
    return {
        "size": [width, height],
        "load_ms": round(load_ms, 3),
        "first_inference_ms": round(first_ms, 3),
        "cold_start_ms": round(load_ms + first_ms, 3),
        "latency_ms": stats,
        "fps_from_mean": fps_from_mean(stats),
        "fps_from_p50": round(1000 / stats["p50"], 2) if stats["p50"] else None,
        "frames_measured": len(latencies),
        "hand_found_rate": round(found / len(latencies), 4),
        "backend_info": backend_info,
    }


def backend_options(spec: object) -> dict[str, object]:
    """The constructor options the backend is created with: registry options over defaults."""
    try:
        parameters = inspect.signature(spec.factory).parameters
    except (TypeError, ValueError):
        return {}
    return {
        name: parameter.default
        for name, parameter in parameters.items()
        if parameter.default is None or isinstance(parameter.default, (str, int, float, bool))
    }


def machine_slug(info: dict[str, object]) -> str:
    text = str(info.get("cpu") or info.get("machine") or "unknown").lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "unknown"


def load_registry() -> tuple[Callable[[], list], Callable[[str], object]]:
    from src.vision.backends import available_backends, create_backend

    return available_backends, create_backend


def parse_size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)x(\d+)", text)
    if not match or int(match[1]) <= 0 or int(match[2]) <= 0:
        raise argparse.ArgumentTypeError(f"size must look like 640x480, got {text!r}")
    return int(match[1]), int(match[2])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchmarks.speed", description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", action="append", metavar="NAME", help="repeat for several (default mediapipe)")
    parser.add_argument("--clips", type=Path, default=Path("records/clips"), help="recorded clips to take frames from")
    parser.add_argument("--frames", type=int, default=300, help="frames measured per size (default 300)")
    parser.add_argument("--warmup", type=int, default=30, help="frames run before measuring (default 30)")
    parser.add_argument(
        "--size", type=parse_size, action="append", metavar="WxH", help="resize frames first; repeat for several"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cached = "src.vision.backends" in sys.modules
    started = time.perf_counter()
    available_backends, create_backend = load_registry()
    import_s = None if cached else round(time.perf_counter() - started, 3)
    specs = {spec.name: spec for spec in available_backends()}
    names = args.backend or ["mediapipe"]
    for name in names:
        if name not in specs:
            print(f"unknown backend {name!r}; known: {', '.join(specs)}", file=sys.stderr)
            return 2
        if not specs[name].available:
            print(f"backend {name!r} has no model file at {specs[name].model_path}", file=sys.stderr)
            return 2

    total = args.frames + args.warmup + 1
    clips = find_clips(args.clips) if args.clips.is_dir() else []
    frames = clip_frames(clips, total, args.seed) if clips else FrameSet()
    if len(frames.images) < total:
        if clips:
            print(f"the clips hold only {len(frames.images)} usable frames; using synthetic frames", file=sys.stderr)
        frames = synthetic_frames(total, seed=args.seed)
    frames.info |= {"warmup": args.warmup, "measured": args.frames}
    machine = machine_info()
    lines = [
        "| Backend | Provider / threads | Size | Frames | Hand in frame | Start ms (load + first) "
        "| p50 / p95 / p99 ms | FPS (mean) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    first_in_process = True
    for name in names:
        spec = specs[name]
        sizes = []
        for size in args.size or [None]:
            entry = measure(lambda: create_backend(name), frames, args.warmup, size)
            # Only the first backend created in this process starts cold; later loads find
            # the libraries initialised and the files in the OS cache.
            entry["first_in_process"] = first_in_process
            first_in_process = False
            sizes.append(entry)
        options = backend_options(spec)
        model = spec.model_path
        result = {
            "meta": {
                "benchmark": "speed",
                "result_version": RESULT_VERSION,
                "backend": name,
                "backend_label": spec.label,
                "backend_kind": spec.kind.value,
                "model_file": model.name if model is not None else None,
                "model_bytes": model.stat().st_size if model is not None and model.is_file() else None,
                "model_sha256": sha256_prefix(model) if model is not None and model.is_file() else None,
                "app": git_state(),
                "run_at": now_iso(),
            },
            "machine": machine,
            "frames": frames.info,
            "import_s": import_s,
            "import_note": "first import of src.vision.backends (and its model libraries) in this process; "
            "load_ms is create_backend() after that import",
            "options": options,
            "provider": options.get("provider"),
            "threads": options.get("threads"),
            "provider_note": "ONNX backends: onnxruntime provider and intra-op threads from models/backends.json "
            "(threads 0 lets onnxruntime decide); MediaPipe's HandDetector has no such option and runs "
            "its CPU delegate",
            "sizes": sizes,
        }
        path = args.out / f"speed__{name}__{machine_slug(machine)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {path}")
        for entry in sizes:
            stats = entry["latency_ms"]
            if "provider" in options:
                provider = f"{options['provider']} / {options.get('threads')}"
            else:
                provider = "CPU delegate" if spec.kind.value == "api" else "-"
            start = "cold" if entry["first_in_process"] else "warm"
            lines.append(
                f"| {name} | {provider} | {entry['size'][0]}x{entry['size'][1]} | {entry['frames_measured']} "
                f"| {'yes' if frames.info['hand_in_frame'] else 'no (synthetic)'} ({100 * entry['hand_found_rate']:.0f}% found) "
                f"| {entry['cold_start_ms']:.0f} {start} ({entry['load_ms']:.0f} + {entry['first_inference_ms']:.0f}) "
                f"| {stats['p50']:.2f} / {stats['p95']:.2f} / {stats['p99']:.2f} | {entry['fps_from_mean']} |"
            )
    print("\n".join(lines))
    return 0


def _resized(image: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    if size is None or (image.shape[1], image.shape[0]) == size:
        return image
    shrinking = size[0] < image.shape[1]
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)


if __name__ == "__main__":
    raise SystemExit(main())
