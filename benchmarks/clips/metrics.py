"""Scores one clip from what a backend found and what the app did with it.

Everything here is a pure function of the label segments, the per-frame track and the
events of the two app passes, and returns counts: numerators and denominators, never only
a ratio, so clips and conditions pool by summing. `summarize` turns counts into rates,
with None where a denominator is zero. The definitions are in benchmarks/README.md.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from benchmarks.clips.labels import Segment
from benchmarks.clips.protocol import HAND_PROMPTED, IDLE, POSE, REST, SWIPE, TWO_HANDS

MOUSE = "mouse"
MEDIA = "media"
PASSES = (MOUSE, MEDIA)
NO_HAND = "NO_HAND"

# What the app does for a prompt, and the pass (app mode) that observes it. POINTING moves
# the cursor and has no discrete event; rest, distractor and two-hand segments have none.
INTENDED: dict[tuple[str, str], tuple[str, str]] = {
    (POSE, "PINCH"): ("left_press", MOUSE),
    (POSE, "MIDDLE_PINCH"): ("right_press", MOUSE),
    (POSE, "TWO_FINGER"): ("scroll", MOUSE),
    (POSE, "FIST"): ("clutch", MOUSE),
    (POSE, "THREE_FINGER"): ("mode_switch", MOUSE),
    (POSE, "THUMBS_UP"): ("play_pause", MEDIA),
    (POSE, "OPEN_PALM"): ("swipe_armed", MEDIA),
    (SWIPE, "RIGHT"): ("next_track", MEDIA),
    (SWIPE, "LEFT"): ("prev_track", MEDIA),
    (SWIPE, "UP"): ("volume_up", MEDIA),
    (SWIPE, "DOWN"): ("volume_down", MEDIA),
}
# Events with an effect outside the app's own state. `clutch` and `swipe_armed` are internal
# states: scored as the intended outcome of FIST and OPEN_PALM, never as unintended.
ACTIVATIONS = frozenset(
    {
        "left_press",
        "right_press",
        "scroll",
        "mode_switch",
        "play_pause",
        "next_track",
        "prev_track",
        "volume_up",
        "volume_down",
    }
)


def hands_seen(result: object) -> int:
    """Hands the app can act on in a `DetectionResult`, by the rule of `pose_source.observe`:
    hands with joints, else (a gesture detector) boxes with finite coordinates."""
    if result.hands:
        return len(result.hands)
    return sum(
        all(math.isfinite(value) for value in (box.x, box.y, box.width, box.height))
        for box in getattr(result, "boxes", ())
    )


@dataclass(frozen=True)
class Event:
    frame: int  # The frame whose tick fired it.
    name: str


@dataclass(frozen=True)
class Track:
    times: Sequence[float]  # Tick time of each frame, seconds.
    hands: Sequence[int]  # Hands the app could act on, per frame (`hands_seen`).
    poses: Sequence[str]  # The app's voted pose after each frame (media pass).
    pose_masked: frozenset[int] = field(default_factory=frozenset)  # Excluded from pose accuracy.


@dataclass(frozen=True)
class ScoreConfig:
    # Seconds after GO before pose and hand-found frames count. clips-v2 poses are active
    # 2.0 s: about 0.3 s to react to GO, 0.4 s to raise and form the hand, and the app's
    # 3-of-5 vote (0.1 s at 30 fps) leave 1.2 s scored.
    settle_s: float = 0.8
    hand_loss_timeout_s: float = 0.2  # The app's HAND_LOSS_TIMEOUT.


def score_clip(
    segments: Sequence[Segment],
    track: Track,
    events: Mapping[str, Sequence[Event]],
    config: ScoreConfig = ScoreConfig(),
) -> tuple[dict, list[dict]]:
    """Return (counts, per-segment outcomes) for one clip and one backend.

    `events` has an entry for each app pass that ran. A pass that did not run (MOUSE for a
    gesture-only backend) scores nothing: its prompts are not counted as misses.
    """
    passes = [name for name in PASSES if name in events]
    count = len(track.times)
    if not (len(track.hands) == len(track.poses) == count):
        raise ValueError("times, hands and poses must have one entry per frame")
    durations = frame_durations(track.times)
    span_of = [-1] * count
    for position, segment in enumerate(segments):
        for frame in range(segment.cue_frame, segment.span_end_frame):
            span_of[frame] = position
    scored = [scored_frames(segment, track.times, config.settle_s) for segment in segments]
    dropouts = dropout_frames(track.times, track.hands, config.hand_loss_timeout_s)

    hand = {"frames": 0, "found": 0, "seconds": 0.0, "dropouts": 0}
    hand_by_kind = {kind: {"frames": 0, "found": 0} for kind in sorted(HAND_PROMPTED)}
    two_hands = {"frames": 0, "found_two": 0}
    rest = {"frames": 0, "with_hand": 0}
    confusion: dict[str, Counter[str]] = {}
    masked = 0
    for segment, frames in zip(segments, scored):
        if segment.kind in HAND_PROMPTED:
            for frame in frames:
                found = track.hands[frame] > 0
                hand["frames"] += 1
                hand["found"] += found
                hand["seconds"] += durations[frame]
                hand["dropouts"] += frame in dropouts
                hand_by_kind[segment.kind]["frames"] += 1
                hand_by_kind[segment.kind]["found"] += found
                if segment.kind == TWO_HANDS:
                    two_hands["frames"] += 1
                    two_hands["found_two"] += track.hands[frame] >= 2
        elif segment.kind == REST:
            rest["frames"] += len(frames)
            rest["with_hand"] += sum(track.hands[frame] > 0 for frame in frames)
        if segment.kind == POSE:
            row = confusion.setdefault(segment.target, Counter())
            for frame in frames:
                if frame in track.pose_masked:
                    masked += 1
                    continue
                row[NO_HAND if track.hands[frame] == 0 else track.poses[frame]] += 1

    pose_frames = sum(sum(row.values()) for row in confusion.values())
    pose_correct = sum(row[target] for target, row in confusion.items())
    pose_no_hand = sum(row[NO_HAND] for row in confusion.values())

    actions: dict[str, dict] = {}
    for segment in segments:
        intended = INTENDED.get((segment.kind, segment.target))
        if intended is not None and intended[1] in passes:
            key = f"{segment.kind}:{segment.target}"
            actions.setdefault(
                key,
                {"event": intended[0], "pass": intended[1], "segments": 0, "hits": 0, "extra": 0, "latencies_s": []},
            )["segments"] += 1

    spans = {"idle_s": 0.0, "task_s": 0.0}
    for segment in segments:
        seconds = sum(durations[segment.cue_frame : segment.span_end_frame])
        spans["idle_s" if segment.kind in IDLE else "task_s"] += seconds
    spans["unscored_s"] = sum(d for d, position in zip(durations, span_of) if position < 0)

    outcomes = [
        {
            "index": segment.index,
            "kind": segment.kind,
            "target": segment.target,
            "scored_frames": len(frames),
            "found": sum(track.hands[frame] > 0 for frame in frames),
            "intended": INTENDED.get((segment.kind, segment.target), (None,))[0],
            "hit": None,
            "latency_s": None,
            "unintended": {name: [] for name in passes},
        }
        for segment, frames in zip(segments, scored)
    ]
    unintended = {}
    for pass_name in passes:
        bucket = {
            "idle": {"count": 0, "by_event": Counter(), "by_segment": Counter()},
            "task": {"count": 0, "by_event": Counter()},
            "unscored": 0,
        }
        fired: dict[int, list[Event]] = {}
        for event in sorted(events.get(pass_name, ()), key=lambda e: e.frame):
            position = span_of[event.frame]
            if position < 0:
                bucket["unscored"] += event.name in ACTIVATIONS
                continue
            segment = segments[position]
            intended = INTENDED.get((segment.kind, segment.target))
            if intended is not None and event.name == intended[0]:
                # The same event in the other pass (mode_switch) is neither a hit nor an error.
                if intended[1] == pass_name:
                    fired.setdefault(position, []).append(event)
                continue
            if event.name not in ACTIVATIONS:
                continue
            outcomes[position]["unintended"][pass_name].append(event.name)
            if segment.kind in IDLE:
                bucket["idle"]["count"] += 1
                bucket["idle"]["by_event"][event.name] += 1
                bucket["idle"]["by_segment"][f"{segment.kind}:{segment.target}"] += 1
            else:
                bucket["task"]["count"] += 1
                bucket["task"]["by_event"][event.name] += 1
        for position, segment in enumerate(segments):
            intended = INTENDED.get((segment.kind, segment.target))
            if intended is None or intended[1] != pass_name:
                continue
            entry = actions[f"{segment.kind}:{segment.target}"]
            hits = fired.get(position, [])
            outcomes[position]["hit"] = bool(hits)
            if hits:
                latency = track.times[hits[0].frame] - time_at(track.times, durations, segment.start_frame)
                entry["hits"] += 1
                entry["extra"] += len(hits) - 1
                entry["latencies_s"].append(round(latency, 4))
                outcomes[position]["latency_s"] = round(latency, 4)
        unintended[pass_name] = bucket

    counts = {
        "frames": count,
        "hand": {**hand, "by_kind": hand_by_kind},
        "two_hands": two_hands,
        "rest": rest,
        "pose": {
            "frames": pose_frames,
            "correct": pose_correct,
            "frames_with_hand": pose_frames - pose_no_hand,
            "masked": masked,
            "confusion": {target: dict(sorted(row.items())) for target, row in sorted(confusion.items())},
        },
        "actions": dict(sorted(actions.items())),
        "unintended": _plain(unintended),
        "spans": spans,
    }
    return _rounded(counts), outcomes


def summarize(counts: Mapping) -> dict:
    """Rates from counts (one clip or pooled). None where the denominator is zero."""
    hand, pose, rest = counts["hand"], counts["pose"], counts["rest"]
    spans = counts["spans"]
    minutes_idle, minutes_task = spans["idle_s"] / 60, spans["task_s"] / 60
    latencies = [value for entry in counts["actions"].values() for value in entry["latencies_s"]]
    summary = {
        "hand_found_rate": ratio(hand["found"], hand["frames"]),
        "hand_found_rate_by_kind": {
            kind: ratio(entry["found"], entry["frames"]) for kind, entry in hand["by_kind"].items()
        },
        "two_hands_rate": ratio(counts["two_hands"]["found_two"], counts["two_hands"]["frames"]),
        "dropouts": hand["dropouts"],
        "dropouts_per_min": ratio(hand["dropouts"], hand["seconds"] / 60),
        "rest_false_hand_rate": ratio(rest["with_hand"], rest["frames"]),
        "pose_accuracy": ratio(pose["correct"], pose["frames"]),
        "pose_accuracy_with_hand": ratio(pose["correct"], pose["frames_with_hand"]),
        "per_pose_accuracy": {
            target: ratio(row.get(target, 0), sum(row.values())) for target, row in pose["confusion"].items()
        },
        "action_hits": sum(entry["hits"] for entry in counts["actions"].values()),
        "action_segments": sum(entry["segments"] for entry in counts["actions"].values()),
        "action_hit_rate": ratio(
            sum(entry["hits"] for entry in counts["actions"].values()),
            sum(entry["segments"] for entry in counts["actions"].values()),
        ),
        "action_extra": sum(entry["extra"] for entry in counts["actions"].values()),
        "median_latency_s": statistics.median(latencies) if latencies else None,
        "per_action": {
            key: {
                "event": entry["event"],
                "hit_rate": ratio(entry["hits"], entry["segments"]),
                "hits": entry["hits"],
                "segments": entry["segments"],
                "extra": entry["extra"],
                "median_latency_s": statistics.median(entry["latencies_s"]) if entry["latencies_s"] else None,
            }
            for key, entry in counts["actions"].items()
        },
    }
    for pass_name in PASSES:
        bucket = counts["unintended"].get(pass_name)
        if bucket is None:  # The pass did not run for this backend.
            summary[f"unintended_{pass_name}"] = None
            continue
        idle, task = bucket["idle"]["count"], bucket["task"]["count"]
        summary[f"unintended_{pass_name}"] = {
            "idle": idle,
            "idle_per_min": ratio(idle, minutes_idle),
            "wrong_in_task": task,
            "wrong_in_task_per_min": ratio(task, minutes_task),
            "total": idle + task,
            "total_per_min": ratio(idle + task, minutes_idle + minutes_task),
        }
    return _rounded(summary, 6)


def pool(items: Sequence[Mapping]) -> dict:
    """Sum counts from several clips: numbers add, mappings merge by key, lists concatenate."""
    if not items:
        raise ValueError("nothing to pool")
    return _rounded(_merge(items))


def ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else numerator / denominator


def frame_durations(times: Sequence[float]) -> list[float]:
    """Each frame stands for the time until the next one; the last gets the median step."""
    steps = [later - earlier for earlier, later in zip(times, times[1:])]
    return [*steps, statistics.median(steps) if steps else 0.0] if times else []


def time_at(times: Sequence[float], durations: Sequence[float], frame: int) -> float:
    """Time of `frame`, which may be one past the last frame (an end marker)."""
    if frame < len(times):
        return times[frame]
    return times[-1] + durations[-1]


def scored_frames(segment: Segment, times: Sequence[float], settle_s: float) -> list[int]:
    """Active-phase frames at least `settle_s` after GO."""
    if segment.start_frame >= len(times):
        return []
    go = times[segment.start_frame]
    return [
        frame for frame in range(segment.start_frame, min(segment.end_frame, len(times))) if times[frame] - go >= settle_s
    ]


def dropout_frames(times: Sequence[float], hands: Sequence[int], timeout_s: float) -> set[int]:
    """Frames on which the app's hand-loss timeout fires, by the app's own rule.

    `SwipeActionMode` and `GestureStateMachine` reset on the first tick, with or without a
    hand, at which `timeout_s` or more has passed since the last frame with a hand.
    """
    fired: set[int] = set()
    last_hand: float | None = None
    for frame, (time, count) in enumerate(zip(times, hands)):
        if last_hand is not None and time - last_hand >= timeout_s:
            fired.add(frame)
            last_hand = None
        if count > 0:
            last_hand = time
    return fired


def _merge(items: Sequence[object]) -> object:
    first = items[0]
    if isinstance(first, Mapping):
        keys = sorted({key for item in items for key in item})
        return {key: _merge([item[key] for item in items if key in item]) for key in keys}
    if isinstance(first, list):
        return [value for item in items for value in item]
    if isinstance(first, str):
        # Labels such as an action's event name must agree, or the clips are not comparable.
        if any(item != first for item in items):
            raise ValueError(f"cannot pool differing labels {sorted(set(items))}")
        return first
    if isinstance(first, bool) or not isinstance(first, (int, float)):
        raise TypeError(f"cannot pool {first!r}")
    return sum(items)


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in sorted(value.items())}
    return value


def _rounded(value: object, digits: int = 4) -> object:
    # Sums of float frame steps pick up noise in the last digits; it must not reach the files.
    if isinstance(value, Mapping):
        return {key: _rounded(item, digits) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item, digits) for item in value]
    if isinstance(value, float):
        return round(value, digits)
    return value
