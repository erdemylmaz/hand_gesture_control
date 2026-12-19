"""Prints clip results as Markdown tables, per backend, per condition and pooled.

    .venv/bin/python -m benchmarks.clips.report [--results benchmarks/results] [--confusion mediapipe]

Rows are per variant: the backend, marked `+learned` when the learned pose classifier ran.
Pooling sums the counts of the clips (frames, hits, segments, seconds), never averages
their rates. Pooled latency percentiles come from the merged 0.1 ms histograms. A pass
that did not run (MOUSE for a gesture-only backend) shows n/a.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from benchmarks.clips.metrics import MEDIA, MOUSE, NO_HAND, pool, summarize
from benchmarks.clips.protocol import POSE_TARGETS
from benchmarks.clips.timing import fps_from_mean, histogram_stats, merge_histograms

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"
ALL = "all"


def load_results(directory: str | Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(Path(directory).glob("clips__*.json"))]


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def variant_of(result: Mapping) -> str:
    meta = result["meta"]
    return meta.get("variant", meta["backend"])


def groups(results: Sequence[Mapping]) -> list[tuple[str, str, list[Mapping]]]:
    """(variant, condition or "all", results) in a stable order."""
    by_backend: dict[str, list[Mapping]] = {}
    for result in results:
        by_backend.setdefault(variant_of(result), []).append(result)
    rows = []
    for backend in sorted(by_backend):
        items = by_backend[backend]
        for condition in sorted({item["meta"]["condition"] for item in items}):
            rows.append((backend, condition, [item for item in items if item["meta"]["condition"] == condition]))
        rows.append((backend, ALL, items))
    return rows


def pooled(items: Sequence[Mapping]) -> tuple[dict, dict]:
    """(summary of the summed counts, pooled timing)."""
    counts = pool([item["counts"] for item in items])
    inference = histogram_stats(merge_histograms([item["timing"]["inference_histogram_0.1ms"] for item in items]))
    ticks = {
        name: histogram_stats(merge_histograms([item["timing"]["tick_histogram_0.1ms"][name] for item in items]))
        if all(name in item["timing"]["tick_histogram_0.1ms"] for item in items)
        else None
        for name in (MOUSE, MEDIA)
    }
    return summarize(counts) | {"frames": counts["frames"]}, {"inference": inference, "tick": ticks}


def render(results: Sequence[Mapping], confusion_backend: str | None = None) -> str:
    if not results:
        return "No clip results."
    rows = [(backend, condition, items, *pooled(items)) for backend, condition, items in groups(results)]
    lines = [
        "### Accuracy and activations",
        "",
        "| Backend | Condition | Clips | Hand found | Dropouts (/min) | Pose acc. | Pose acc. given hand "
        "| Action hits | Median s to action | Extra fires | Unintended idle /min (mouse, media) "
        "| Wrong in tasks (mouse, media) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for backend, condition, items, summary, _ in rows:
        mouse, media = (_unintended(summary[f"unintended_{name}"]) for name in (MOUSE, MEDIA))
        lines.append(
            f"| {backend} | {condition} | {len(items)} | {pct(summary['hand_found_rate'])} "
            f"| {summary['dropouts']} ({num(summary['dropouts_per_min'])}) "
            f"| {pct(summary['pose_accuracy'])} | {pct(summary['pose_accuracy_with_hand'])} "
            f"| {summary['action_hits']}/{summary['action_segments']} ({pct(summary['action_hit_rate'])}) "
            f"| {num(summary['median_latency_s'])} | {summary['action_extra']} "
            f"| {mouse['idle']} ({num(mouse['idle_per_min'])}), {media['idle']} ({num(media['idle_per_min'])}) "
            f"| {mouse['wrong_in_task']}, {media['wrong_in_task']} |"
        )
    lines += [
        "",
        "### Speed on the clips",
        "",
        "| Backend | Condition | Timed frames | Inference p50 / p95 / p99 ms | Inference FPS (mean) "
        "| Tick p95 ms (mouse, media) |",
        "|---|---|---|---|---|---|",
    ]
    for backend, condition, _, summary, timing in rows:
        inference = timing["inference"]
        lines.append(
            f"| {backend} | {condition} | {inference['count']} "
            f"| {num(inference['p50'])} / {num(inference['p95'])} / {num(inference['p99'])} "
            f"| {num(fps_from_mean(inference), 1)} "
            f"| {_tick_p95(timing['tick'][MOUSE])}, {_tick_p95(timing['tick'][MEDIA])} |"
        )
    pooled_rows = [row for row in rows if row[1] == ALL]
    lines += ["", "### Intended actions, all clips", "", "| Backend | Prompt | Event | Hits | Extra fires | Median s |", "|---|---|---|---|---|---|"]
    for backend, _, _, summary, _ in pooled_rows:
        for key, entry in summary["per_action"].items():
            lines.append(
                f"| {backend} | {key} | {entry['event']} | {entry['hits']}/{entry['segments']} "
                f"({pct(entry['hit_rate'])}) | {entry['extra']} | {num(entry['median_latency_s'])} |"
            )
    backends = [row[0] for row in pooled_rows]
    lines += [
        "",
        "### Pose accuracy per pose, all clips",
        "",
        "| Pose | " + " | ".join(backends) + " |",
        "|---|" + "---|" * len(backends),
    ]
    for pose in POSE_TARGETS:
        cells = [pct(row[3]["per_pose_accuracy"].get(pose)) for row in pooled_rows]
        lines.append(f"| {pose} | " + " | ".join(cells) + " |")
    if confusion_backend is not None:
        lines += ["", *render_confusion(results, confusion_backend)]
    return "\n".join(lines)


def _unintended(entry: Mapping | None) -> dict[str, object]:
    if entry is None:
        return {"idle": "n/a", "idle_per_min": None, "wrong_in_task": "n/a"}
    return dict(entry)


def _tick_p95(stats: Mapping | None) -> str:
    return "n/a" if stats is None else num(stats["p95"])


def render_confusion(results: Sequence[Mapping], backend: str) -> list[str]:
    items = [item for item in results if variant_of(item) == backend]
    if not items:
        return [f"No results for backend {backend!r}."]
    confusion = pool([item["counts"] for item in items])["pose"]["confusion"]
    known = ["UNKNOWN", *POSE_TARGETS]
    seen = sorted({column for row in confusion.values() for column in row} - {*known, NO_HAND})
    columns = [*known, *seen, NO_HAND]
    lines = [
        f"### Pose confusion, {backend}, all clips (rows: prompted, columns: app's voted pose; frames)",
        "",
        "| Prompted | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for pose in POSE_TARGETS:
        row = confusion.get(pose, {})
        lines.append(f"| {pose} | " + " | ".join(str(row.get(column, 0)) for column in columns) + " |")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks.clips.report", description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--confusion", metavar="VARIANT", help="also print this variant's pose confusion table")
    args = parser.parse_args(argv)
    print(render(load_results(args.results), args.confusion))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
