"""Compares each joint-providing backend with the human joint labels of `tools.label_joints`.

    .venv/bin/python -m benchmarks.joints_eval --labels records/joint_labels/labels-full.jsonl

Each backend runs over a clip in order, from its first frame up to the last labelled one,
with the recorded timestamps, and its output on the labelled frames is kept. MediaPipe
tracks a hand from frame to frame, so this is what the app gets from it; isolated frames
would measure something else.

Per labelled frame: the hand size is the longer side of the box around the joints the
human could see (labels only, never a model). A joint's error is its pixel distance to
the backend's matching joint, divided by that size. When a backend returns several
hands, the one closest to the labels counts. Frames where it returns none are counted
apart: left out of the mean error, and failures in `pck_all`. Writes
`benchmarks/results/joints__<backend>__<labels file>.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from benchmarks.clips.labels import Clip, find_clips
from benchmarks.clips.timing import git_state, now_iso, sha256_prefix
from benchmarks.clips.video import iter_frames
from benchmarks.tools.joint_labels import JOINT_NAMES, LabelFile

RESULT_VERSION = 1
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"
DEFAULT_THRESHOLDS = (0.05, 0.1)

Point = tuple[float, float]


def predict_frames(
    clip: Clip, frames: Iterable[int], open_backend: Callable[[], object]
) -> dict[int, list[list[Point]]]:
    """Run a fresh backend over `clip` up to the last wanted frame; hands in pixels."""
    wanted = set(frames)
    hands: dict[int, list[list[Point]]] = {}
    backend = open_backend()
    try:
        for index, image in enumerate(iter_frames(clip, stop=max(wanted) + 1)):
            result = backend.detect(image, int(clip.timestamps[index] * 1000))
            if index in wanted:
                width, height = result.image_width, result.image_height
                hands[index] = [[(p.x * width, p.y * height) for p in hand.landmarks] for hand in result.hands]
    finally:
        backend.close()
    return hands


def score_joints(
    records: Sequence[Mapping],
    predictions: Mapping[str, Sequence[Sequence[Point]]],
    joints: Sequence[str],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    groups: Mapping[str, str] | None = None,
) -> dict:
    """Errors of the predicted hands against the labelled frames.

    `predictions` maps a label id to the backend's hands (21 pixel points each);
    `groups` optionally maps a label id to a group name for a per-group breakdown.
    """
    frames = {"labelled": 0, "skipped": 0, "unusable": 0, "no_hand": 0, "evaluated": 0}
    per_joint = {name: _Errors() for name in joints}
    by_group: dict[str, _Errors] = {}
    for record in records:
        if record["status"] != "labelled":
            frames["skipped"] += 1
            continue
        frames["labelled"] += 1
        visible = {name: tuple(point) for name, point in record["joints"].items() if point is not None}
        size = _hand_size(visible.values())
        if size is None:
            frames["unusable"] += 1
            continue
        group = by_group.setdefault(groups.get(record["id"], "?"), _Errors()) if groups else None
        hands = predictions.get(record["id"], [])
        if not hands:
            frames["no_hand"] += 1
            for name in visible:
                per_joint[name].missed += 1
                if group is not None:
                    group.missed += 1
            continue
        frames["evaluated"] += 1
        best = min(hands, key=lambda hand: _mean_distance(hand, visible))
        for name, (x, y) in visible.items():
            px, py = best[JOINT_NAMES.index(name)]
            error = math.hypot(px - x, py - y)
            per_joint[name].add(error, error / size)
            if group is not None:
                group.add(error, error / size)
    overall = _Errors.merged(per_joint.values())
    result = {
        "frames": frames,
        "thresholds": list(thresholds),
        "overall": overall.summary(thresholds),
        "per_joint": {name: errors.summary(thresholds) for name, errors in per_joint.items()},
    }
    if groups:
        result["by_group"] = {name: errors.summary(thresholds) for name, errors in sorted(by_group.items())}
    return result


class _Errors:
    def __init__(self) -> None:
        self.pixels: list[float] = []
        self.normalized: list[float] = []
        self.missed = 0  # Visible labelled joints on frames where the backend found no hand.

    def add(self, pixels: float, normalized: float) -> None:
        self.pixels.append(pixels)
        self.normalized.append(normalized)

    @classmethod
    def merged(cls, items: Iterable[_Errors]) -> _Errors:
        merged = cls()
        for item in items:
            merged.pixels += item.pixels
            merged.normalized += item.normalized
            merged.missed += item.missed
        return merged

    def summary(self, thresholds: Sequence[float]) -> dict:
        n, total = len(self.normalized), len(self.normalized) + self.missed

        def share(hits: int, count: int) -> float | None:
            return None if count == 0 else round(hits / count, 4)

        return {
            "joints": n,
            "joints_no_hand": self.missed,
            "mean_error": round(statistics.fmean(self.normalized), 4) if n else None,
            "median_error": round(statistics.median(self.normalized), 4) if n else None,
            "mean_error_px": round(statistics.fmean(self.pixels), 2) if n else None,
            "pck": {str(t): share(sum(e <= t for e in self.normalized), n) for t in thresholds},
            "pck_all": {str(t): share(sum(e <= t for e in self.normalized), total) for t in thresholds},
        }


def _hand_size(points: Iterable[Point]) -> float | None:
    points = list(points)
    if len(points) < 2:
        return None
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    size = max(max(xs) - min(xs), max(ys) - min(ys))
    return size if size > 0 else None


def _mean_distance(hand: Sequence[Point], visible: Mapping[str, Point]) -> float:
    return statistics.fmean(
        math.hypot(hand[JOINT_NAMES.index(name)][0] - x, hand[JOINT_NAMES.index(name)][1] - y)
        for name, (x, y) in visible.items()
    )


def evaluate(
    file: LabelFile,
    clips: Mapping[str, Clip],
    open_backend: Callable[[], object],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict:
    records = [record for record in file.records.values()]
    labelled = [record for record in records if record["status"] == "labelled"]
    predictions: dict[str, list] = {}
    for clip_id in sorted({record["clip"] for record in labelled}):
        if clip_id not in clips:
            raise FileNotFoundError(f"clip {clip_id} is not in the clips folder")
        wanted = {record["frame"]: record["id"] for record in labelled if record["clip"] == clip_id}
        for frame, hands in predict_frames(clips[clip_id], wanted, open_backend).items():
            predictions[wanted[frame]] = hands
    samples = {sample.id: sample for sample in file.samples}
    conditions = {record["id"]: samples[record["id"]].condition for record in records if record["id"] in samples}
    targets = {record["id"]: samples[record["id"]].target for record in records if record["id"] in samples}
    result = score_joints(records, predictions, file.header["joints"], thresholds, conditions)
    result["by_condition"] = result.pop("by_group", {})
    result["by_target"] = score_joints(records, predictions, file.header["joints"], thresholds, targets)["by_group"]
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchmarks.joints_eval", description=__doc__.split("\n\n")[0])
    parser.add_argument("--labels", type=Path, default=Path("records/joint_labels/labels-full.jsonl"))
    parser.add_argument("--clips", type=Path, default=Path("records/clips"))
    parser.add_argument("--backend", action="append", metavar="NAME", help="default: every backend with joints")
    parser.add_argument("--pck", type=float, nargs=2, default=DEFAULT_THRESHOLDS, metavar=("T1", "T2"))
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from src.vision.backends import available_backends, create_backend

    file = LabelFile.load(args.labels)
    specs = {spec.name: spec for spec in available_backends()}
    names = args.backend or [name for name, spec in specs.items() if spec.provides_landmarks and spec.available]
    clips = {clip.clip_id: clip for clip in find_clips(args.clips)}
    labelled = sum(record["status"] == "labelled" for record in file.records.values())
    if not labelled:
        print(f"{args.labels} has no labelled frames yet", file=sys.stderr)
        return 1
    for name in names:
        spec = specs.get(name)
        if spec is None:
            print(f"unknown backend {name!r}; known: {', '.join(specs)}", file=sys.stderr)
            return 2
        if not spec.available:
            print(f"backend {name!r} has no model file at {spec.model_path}", file=sys.stderr)
            return 2
    lines = []
    for name in names:
        spec = specs[name]
        if not spec.provides_landmarks:
            print(f"skipping {name!r}: a gesture detector gives no joints", file=sys.stderr)
            continue
        started = time.perf_counter()
        result = evaluate(file, clips, lambda name=name: create_backend(name), args.pck)
        result["meta"] = {
            "benchmark": "joints",
            "result_version": RESULT_VERSION,
            "backend": name,
            "backend_label": spec.label,
            "labels_file": args.labels.name,
            "labels_sha256": sha256_prefix(args.labels),
            "label_mode": file.header["mode"],
            "label_version": file.header["version"],
            "labellers": sorted({str(r.get("labeller")) for r in file.records.values()}),
            "normalizer": "longer side of the box around the human-labelled visible joints, pixels",
            "hand_match": "the returned hand with the smallest mean distance to the labels",
            "context": "backend run over each clip in order up to the last labelled frame",
            "app": git_state(),
            "run_at": now_iso(),
        }
        path = args.out / f"joints__{name}__{args.labels.stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{name}: {time.perf_counter() - started:.0f} s -> {path}")
        lines += render(name, result)
    print("\n".join(lines))
    return 0


def render(name: str, result: Mapping) -> list[str]:
    t1, t2 = (str(t) for t in result["thresholds"])
    frames = result["frames"]
    lines = [
        "",
        f"### {name}: {frames['evaluated']} frames evaluated, {frames['no_hand']} without a hand found, "
        f"{frames['unusable']} unusable, {frames['skipped']} skipped by the labeller",
        "",
        f"| Joint | n | Mean error (hand size) | Mean error px | PCK@{t1} | PCK@{t2} | PCK@{t2} with misses |",
        "|---|---|---|---|---|---|---|",
    ]
    for joint, stats in [*result["per_joint"].items(), ("ALL", result["overall"])]:
        lines.append(
            f"| {joint} | {stats['joints']} | {_fmt(stats['mean_error'], 3)} | {_fmt(stats['mean_error_px'], 1)} "
            f"| {_pct(stats['pck'][t1])} | {_pct(stats['pck'][t2])} | {_pct(stats['pck_all'][t2])} |"
        )
    return lines


def _fmt(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


if __name__ == "__main__":
    raise SystemExit(main())
