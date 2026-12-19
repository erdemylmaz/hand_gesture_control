"""Clip metrics on a hand-written clip, with every expected value counted by hand.

Frames are 0.125 s apart (exact in binary floating point), settle is 0.3 s, so the scored
part of an active phase starts at GO + 3 frames.

    frames   segment                  cue  GO  end  span end   scored frames
    0-9      rest                     0    2   8    10         5, 6, 7
    10-21    pose PINCH               10   12  20   22         15-19
    22-31    swipe RIGHT              22   24  30   32         27, 28, 29
    32-33    voided attempt           -
    34-39    pose POINTING            34   35  39   40         38
"""

import math

import pytest

from benchmarks.clips.labels import Segment
from benchmarks.clips.metrics import (
    NO_HAND,
    Event,
    ScoreConfig,
    Track,
    dropout_frames,
    frame_durations,
    hands_seen,
    pool,
    score_clip,
    summarize,
)

DT = 0.125
SEGMENTS = (
    Segment(0, "rest", "hands_out_of_view", 1, 0, 2, 8, 10),
    Segment(1, "pose", "PINCH", 1, 10, 12, 20, 22),
    Segment(2, "swipe", "RIGHT", 1, 22, 24, 30, 32),
    Segment(3, "pose", "POINTING", 1, 34, 35, 39, 40),
)
CONFIG = ScoreConfig(settle_s=0.3, hand_loss_timeout_s=0.2)


def make_track():
    times = [index * DT for index in range(40)]
    hands = [0] * 10 + [1] * 30
    hands[6] = 1  # A hand during rest.
    hands[16] = hands[17] = 0  # Lost for two frames while pinching.
    poses = ["UNKNOWN"] * 40
    poses[15], poses[16], poses[17], poses[18], poses[19] = "PINCH", "PINCH", "UNKNOWN", "UNKNOWN", "PINCH"
    poses[38] = "TWO_FINGER"
    return Track(times, hands, poses, frozenset({19}))


EVENTS = {
    "mouse": [
        Event(13, "left_press"),  # Hit, 1 frame after GO.
        Event(20, "left_press"),  # Second fire in the same segment.
        Event(6, "left_press"),  # During rest.
        Event(26, "clutch"),  # Internal state, never unintended.
        Event(28, "right_press"),  # Wrong action in the swipe segment.
        Event(33, "left_press"),  # Voided frames: not scored.
        Event(36, "mode_switch"),  # Wrong action while pointing.
    ],
    "media": [
        Event(14, "play_pause"),  # Wrong action while pinching.
        Event(25, "swipe_armed"),
        Event(29, "next_track"),  # Hit, 5 frames after GO.
        Event(31, "prev_track"),  # The return stroke, in the release phase.
        Event(3, "volume_up"),  # During rest.
    ],
}


def score():
    return score_clip(SEGMENTS, make_track(), EVENTS, CONFIG)


def test_hand_found_and_dropouts_inside_hand_prompted_windows():
    counts, _ = score()
    # PINCH 15-19 has hands on 15, 18, 19; the swipe and POINTING frames all have one.
    assert counts["hand"]["frames"] == 9
    assert counts["hand"]["found"] == 7
    assert counts["hand"]["seconds"] == pytest.approx(9 * DT)
    # Frame 17 is the first 0.25 s after the hand at 15; frame 8 (rest) is not scored.
    assert counts["hand"]["dropouts"] == 1
    assert counts["hand"]["by_kind"]["pose"] == {"frames": 6, "found": 4}
    assert counts["hand"]["by_kind"]["swipe"] == {"frames": 3, "found": 3}
    assert counts["rest"] == {"frames": 3, "with_hand": 1}


def test_pose_confusion_counts_missing_hands_and_skips_masked_frames():
    counts, _ = score()
    pose = counts["pose"]
    assert pose["confusion"] == {
        "PINCH": {"PINCH": 1, "UNKNOWN": 1, NO_HAND: 2},  # Frame 19 is masked.
        "POINTING": {"TWO_FINGER": 1},
    }
    assert (pose["frames"], pose["correct"], pose["frames_with_hand"], pose["masked"]) == (5, 1, 3, 1)


def test_intended_actions_hits_extra_fires_and_latency():
    counts, _ = score()
    assert counts["actions"] == {
        "pose:PINCH": {
            "event": "left_press",
            "pass": "mouse",
            "segments": 1,
            "hits": 1,
            "extra": 1,
            "latencies_s": [0.125],
        },
        "swipe:RIGHT": {
            "event": "next_track",
            "pass": "media",
            "segments": 1,
            "hits": 1,
            "extra": 0,
            "latencies_s": [0.625],
        },
    }


def test_unintended_activations_split_by_pass_and_segment_type():
    counts, _ = score()
    assert counts["unintended"]["mouse"] == {
        "idle": {"count": 1, "by_event": {"left_press": 1}, "by_segment": {"rest:hands_out_of_view": 1}},
        "task": {"count": 2, "by_event": {"mode_switch": 1, "right_press": 1}},
        "unscored": 1,
    }
    assert counts["unintended"]["media"] == {
        "idle": {"count": 1, "by_event": {"volume_up": 1}, "by_segment": {"rest:hands_out_of_view": 1}},
        "task": {"count": 2, "by_event": {"play_pause": 1, "prev_track": 1}},
        "unscored": 0,
    }
    # Rest spans 10 frames; PINCH 12, swipe 10 and POINTING 6; frames 32-33 are voided.
    assert counts["spans"] == {"idle_s": 1.25, "task_s": 3.5, "unscored_s": 0.25}


def test_summary_rates():
    counts, _ = score()
    summary = summarize(counts)
    assert summary["hand_found_rate"] == pytest.approx(7 / 9)
    assert summary["dropouts_per_min"] == pytest.approx(1 / (9 * DT / 60))
    assert summary["rest_false_hand_rate"] == pytest.approx(1 / 3)
    assert summary["pose_accuracy"] == pytest.approx(1 / 5)
    assert summary["pose_accuracy_with_hand"] == pytest.approx(1 / 3)
    assert summary["per_pose_accuracy"] == {"PINCH": pytest.approx(1 / 4), "POINTING": 0.0}
    assert (summary["action_hits"], summary["action_segments"], summary["action_extra"]) == (2, 2, 1)
    assert summary["median_latency_s"] == pytest.approx(0.375)
    assert summary["unintended_mouse"] == {
        "idle": 1,
        "idle_per_min": pytest.approx(48.0),
        "wrong_in_task": 2,
        "wrong_in_task_per_min": pytest.approx(2 / (3.5 / 60)),
        "total": 3,
        "total_per_min": pytest.approx(3 / (4.75 / 60)),
    }


def test_per_segment_outcomes():
    _, outcomes = score()
    rest, pinch, swipe, pointing = outcomes
    assert rest["hit"] is None and rest["unintended"] == {"mouse": ["left_press"], "media": ["volume_up"]}
    assert pinch["hit"] is True and pinch["latency_s"] == 0.125
    assert (pinch["scored_frames"], pinch["found"]) == (5, 3)
    assert pinch["unintended"] == {"mouse": [], "media": ["play_pause"]}
    assert swipe["hit"] is True and swipe["unintended"] == {"mouse": ["right_press"], "media": ["prev_track"]}
    assert pointing["intended"] is None and pointing["hit"] is None


def test_a_missed_action_and_the_other_pass_of_mode_switch():
    segments = (Segment(0, "pose", "THREE_FINGER", 1, 0, 1, 6, 8), Segment(1, "pose", "THUMBS_UP", 1, 8, 9, 14, 16))
    track = Track([index * DT for index in range(16)], [1] * 16, ["UNKNOWN"] * 16)
    events = {"mouse": [Event(4, "mode_switch")], "media": [Event(5, "mode_switch")]}
    counts, outcomes = score_clip(segments, track, events, CONFIG)
    assert counts["actions"]["pose:THREE_FINGER"]["hits"] == 1
    assert counts["actions"]["pose:THUMBS_UP"]["hits"] == 0
    # The media pass's mode switch in a THREE_FINGER segment is neither a hit nor an error.
    assert counts["unintended"]["media"]["task"]["count"] == 0
    assert [outcome["hit"] for outcome in outcomes] == [True, False]


def test_pooling_sums_counts_and_keeps_rates_exact():
    counts, _ = score()
    both = pool([counts, counts])
    assert both["hand"]["frames"] == 18 and both["hand"]["found"] == 14
    assert both["actions"]["pose:PINCH"]["latencies_s"] == [0.125, 0.125]
    assert both["unintended"]["media"]["task"]["by_event"] == {"play_pause": 2, "prev_track": 2}
    assert summarize(both)["hand_found_rate"] == pytest.approx(7 / 9)
    assert summarize(both)["unintended_mouse"]["idle_per_min"] == pytest.approx(48.0)


def test_rates_with_an_empty_denominator_are_none():
    segments = (Segment(0, "rest", "hands_out_of_view", 1, 0, 1, 4, 5),)
    track = Track([index * DT for index in range(5)], [0] * 5, ["UNKNOWN"] * 5)
    summary = summarize(score_clip(segments, track, {"mouse": [], "media": []}, CONFIG)[0])
    assert summary["hand_found_rate"] is None
    assert summary["pose_accuracy"] is None
    assert summary["action_hit_rate"] is None
    assert summary["unintended_mouse"]["wrong_in_task_per_min"] is None


def test_dropouts_follow_the_app_rule():
    times = [0.0, 0.1, 0.15, 0.35, 0.4, 1.0, 1.1]
    hands = [1, 0, 0, 0, 1, 1, 0]
    # 0.35 is the first tick 0.2 s or more after the hand at 0.0; the gap 0.4 -> 1.0 fires
    # on the hand frame at 1.0 itself, as the app checks hand frames too.
    assert dropout_frames(times, hands, 0.2) == {3, 5}


def test_frame_durations_give_the_last_frame_the_median_step():
    assert frame_durations([0.0, 0.1, 0.3, 0.4]) == pytest.approx([0.1, 0.2, 0.1, 0.1])
    assert frame_durations([5.0]) == [0.0]


def test_hand_found_by_kind_and_two_hands_rate():
    # GO at frame 1 (0.125 s); scored from 0.425 s on, so frames 4-8 (0.5 to 1.0 s).
    segments = (Segment(0, "two_hands", "both_open_palms", 1, 0, 1, 9, 10),)
    hands = [0, 0, 0, 0, 2, 1, 0, 2, 2, 0]
    track = Track([index * DT for index in range(10)], hands, ["OPEN_PALM"] * 10)
    summary = summarize(score_clip(segments, track, {"mouse": [], "media": []}, CONFIG)[0])
    assert summary["hand_found_rate"] == 0.8  # 4 of 5.
    assert summary["two_hands_rate"] == 0.6  # 3 of 5.
    assert summary["hand_found_rate_by_kind"] == {"pose": None, "swipe": None, "two_hands": 0.8}
    whole = summarize(score()[0])
    assert whole["hand_found_rate_by_kind"] == {"pose": pytest.approx(4 / 6, abs=1e-6), "swipe": 1.0, "two_hands": None}
    assert whole["two_hands_rate"] is None


def test_a_pass_that_did_not_run_scores_nothing():
    full, _ = score()
    media_only, outcomes = score_clip(SEGMENTS, make_track(), {"media": EVENTS["media"]}, CONFIG)
    # PINCH's left click is observed in the mouse pass, which did not run: not a miss.
    assert list(media_only["actions"]) == ["swipe:RIGHT"]
    assert media_only["actions"]["swipe:RIGHT"] == full["actions"]["swipe:RIGHT"]
    assert media_only["unintended"] == {"media": full["unintended"]["media"]}
    assert all(set(outcome["unintended"]) == {"media"} for outcome in outcomes)
    assert outcomes[1]["hit"] is None
    summary = summarize(media_only)
    assert summary["unintended_mouse"] is None
    assert summary["unintended_media"] == summarize(full)["unintended_media"]
    assert summary["action_segments"] == 1


class Box:
    def __init__(self, x, y=0.1, width=0.2, height=0.2):
        self.x, self.y, self.width, self.height = x, y, width, height


class Result:
    def __init__(self, hands=(), boxes=()):
        self.hands, self.boxes = hands, boxes


def test_hands_seen_follows_the_apps_observe_rule():
    assert hands_seen(Result(hands=("a", "b"), boxes=(Box(0.1),))) == 2
    assert hands_seen(Result(boxes=(Box(0.1), Box(0.5)))) == 2
    assert hands_seen(Result(boxes=(Box(math.nan), Box(0.5, height=math.inf)))) == 0
    assert hands_seen(Result()) == 0
