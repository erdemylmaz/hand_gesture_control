"""Markdown report: pooling by summed counts and merged latency histograms."""

from test_bench_clips_metrics import CONFIG, EVENTS, SEGMENTS, make_track

from benchmarks.clips import report
from benchmarks.clips.metrics import score_clip, summarize
from benchmarks.clips.timing import histogram


def document(backend, condition, latencies, passes=("mouse", "media"), variant=None):
    counts, outcomes = score_clip(SEGMENTS, make_track(), {name: EVENTS[name] for name in passes}, CONFIG)
    meta = {"backend": backend, "condition": condition, "clip_id": f"{backend}-{condition}"}
    if variant is not None:
        meta["variant"] = variant
    return {
        "meta": meta,
        "counts": counts,
        "summary": summarize(counts),
        "segments": outcomes,
        "timing": {
            "inference_histogram_0.1ms": histogram(latencies),
            "tick_histogram_0.1ms": {name: histogram(latencies) for name in passes},
        },
    }


RESULTS = [document("mp", "normal", [5.0] * 10), document("mp", "dim", [9.0] * 10), document("ours", "dim", [2.0] * 4)]


def test_rows_per_condition_and_pooled():
    text = report.render(RESULTS)
    # Each clip: 7 of 9 hand frames, 2 of 2 actions; pooled over two clips: 14 of 18.
    assert "| mp | dim | 1 | 77.8% |" in text
    assert "| mp | all | 2 | 77.8% |" in text
    assert "| 4/4 (100.0%) |" in text
    assert "| ours | all | 1 |" in text


def test_pooled_latency_comes_from_the_merged_histograms():
    text = report.render(RESULTS)
    # Half the samples near 5 ms, half near 9 ms: the median lies between the bins' centres.
    assert "| mp | all | 20 | 7.05 / 9.05 / 9.05 |" in text
    assert "| mp | normal | 10 | 5.05 / 5.05 / 5.05 |" in text


def test_per_action_and_per_pose_tables():
    text = report.render(RESULTS)
    assert "| mp | pose:PINCH | left_press | 2/2 (100.0%) | 2 | 0.12 |" in text
    assert "| PINCH | 25.0% | 25.0% |" in text


def test_confusion_table():
    text = report.render(RESULTS, confusion_backend="mp")
    assert "| PINCH | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |" in text


def test_no_results():
    assert report.render([]) == "No clip results."



def test_a_media_only_backend_and_a_classifier_variant_get_their_own_rows():
    results = [
        *RESULTS,
        document("boxes", "dim", [3.0] * 10, passes=("media",)),
        document("mp", "dim", [5.0] * 10, variant="mp+learned"),
    ]
    text = report.render(results, confusion_backend="mp+learned")
    # One of one media action hit; the mouse pass did not run, so its columns read n/a.
    assert "| boxes | all | 1 | 77.8% |" in text and "| 1/1 (100.0%) |" in text
    assert "| n/a (n/a), 1 (" in text
    assert "| boxes | all | 10 | 3.05 / 3.05 / 3.05 | 327.9 | n/a, 3.05 |" in text
    assert "| mp+learned | all | 1 |" in text
    assert "| mp | all | 2 |" in text  # The variant is not pooled with plain mp.
    assert "### Pose confusion, mp+learned" in text
