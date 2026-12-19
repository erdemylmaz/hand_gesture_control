"""What a take asks of the person in front of the camera: segment kinds, timings and the script.

A segment is cue (the prompt and a countdown, hand down), active (do it) and release (lower
the hand). The three phases together are the segment's span; spans of completed segments
never overlap, and every event the app fires inside a span belongs to that segment.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

PROTOCOL_VERSION = "clips-v1"

POSE = "pose"
SWIPE = "swipe"
REST = "rest"
DISTRACTOR = "distractor"
TWO_HANDS = "two_hands"
KINDS = (POSE, SWIPE, REST, DISTRACTOR, TWO_HANDS)
HAND_PROMPTED = frozenset({POSE, SWIPE, TWO_HANDS})
IDLE = frozenset({REST, DISTRACTOR})  # Nothing should fire here.

# `Pose` member names from src/vision/classifier.py; a test keeps them in sync.
POSE_TARGETS = (
    "POINTING",
    "PINCH",
    "MIDDLE_PINCH",
    "FIST",
    "TWO_FINGER",
    "OPEN_PALM",
    "THUMBS_UP",
    "THREE_FINGER",
)
# `SwipeDirection` names, in the mirrored image the user sees: RIGHT is the user's right.
SWIPE_TARGETS = ("LEFT", "RIGHT", "UP", "DOWN")
REST_TARGET = "hands_out_of_view"
TWO_HANDS_TARGET = "both_open_palms"

POSE_INSTRUCTIONS = {
    "POINTING": "Index finger up, the other fingers curled",
    "PINCH": "Touch thumb tip and index fingertip",
    "MIDDLE_PINCH": "Touch thumb tip and middle fingertip",
    "FIST": "Close the hand into a fist",
    "TWO_FINGER": "Index and middle finger up, the others curled",
    "OPEN_PALM": "Open hand, palm to the camera, fingers apart",
    "THUMBS_UP": "Thumb up, the other fingers curled",
    "THREE_FINGER": "Index, middle and ring finger up; thumb and pinky curled",
}
DISTRACTOR_TITLES = {
    "scratch_head": "SCRATCH YOUR HEAD",
    "drink": "DRINK",
    "type": "TYPE ON THE KEYBOARD",
    "wave": "WAVE TO SOMEONE",
    "touch_face": "RUB EYES / GLASSES",
    "phone": "LOOK AT YOUR PHONE",
}
DISTRACTOR_INSTRUCTIONS = {
    "scratch_head": "Scratch your head",
    "drink": "Drink from a cup or bottle (or pretend to)",
    "type": "Type on the keyboard",
    "wave": "Wave to someone beside the screen",
    "touch_face": "Rub your eyes or adjust your glasses",
    "phone": "Pick up your phone and look at it",
}


@dataclass(frozen=True)
class Timing:
    cue: float  # Seconds of prompt and countdown, hand down.
    active: float
    release: float

    @property
    def total(self) -> float:
        return self.cue + self.active + self.release


TIMINGS = {
    POSE: Timing(cue=1.5, active=3.0, release=1.0),
    SWIPE: Timing(cue=1.5, active=3.0, release=1.0),
    REST: Timing(cue=1.5, active=5.0, release=0.5),
    DISTRACTOR: Timing(cue=1.5, active=6.0, release=0.5),
    TWO_HANDS: Timing(cue=1.5, active=4.0, release=1.0),
}


@dataclass(frozen=True)
class PlannedSegment:
    kind: str
    target: str
    repeat: int  # 1-based count of this (kind, target) in the script.

    @property
    def timing(self) -> Timing:
        return TIMINGS[self.kind]

    @property
    def title(self) -> str:
        if self.kind == SWIPE:
            return f"SWIPE {self.target}"
        if self.kind == POSE:
            return self.target.replace("_", " ")
        if self.kind == DISTRACTOR:
            return DISTRACTOR_TITLES[self.target]
        if self.kind == TWO_HANDS:
            return "BOTH HANDS"
        return "REST"

    @property
    def instruction(self) -> str:
        if self.kind == POSE:
            return f"Raise your hand: {POSE_INSTRUCTIONS[self.target]}. Hold until the bar is full."
        if self.kind == SWIPE:
            return (
                f"Raise an open palm, hold it still a moment, then swipe {self.target.lower()} "
                "once."
            )
        if self.kind == DISTRACTOR:
            return f"{DISTRACTOR_INSTRUCTIONS[self.target]}, as you naturally would."
        if self.kind == TWO_HANDS:
            return "Raise both hands, open palms to the camera, and hold them still."
        return "Hands down, out of the camera's view. Sit naturally."


def build_script(
    seed: int,
    pose_reps: int = 3,
    swipe_reps: int = 3,
    rests: int = 4,
    two_hands: int = 2,
) -> list[PlannedSegment]:
    """The take's segments in order; the same arguments always give the same script.

    Task segments come in rounds (each pose and swipe once per round, shuffled). The take
    opens with a rest, and the other rests, every distractor and the two-hand segments
    are spread evenly between the tasks. No target follows itself.
    """
    if min(pose_reps, swipe_reps, rests, two_hands) < 0 or rests < 1:
        raise ValueError("repetition counts must not be negative, and a take needs a rest")
    rng = random.Random(seed)
    tasks: list[PlannedSegment] = []
    for round_index in range(max(pose_reps, swipe_reps)):
        batch = [PlannedSegment(POSE, pose, round_index + 1) for pose in POSE_TARGETS if round_index < pose_reps]
        batch += [
            PlannedSegment(SWIPE, swipe, round_index + 1)
            for swipe in SWIPE_TARGETS
            if round_index < swipe_reps
        ]
        rng.shuffle(batch)
        tasks += batch
    tasks = _no_repeats(tasks)

    idle = [PlannedSegment(REST, REST_TARGET, index + 2) for index in range(rests - 1)]
    idle += [PlannedSegment(DISTRACTOR, name, 1) for name in DISTRACTOR_INSTRUCTIONS]
    rng.shuffle(idle)
    both = [PlannedSegment(TWO_HANDS, TWO_HANDS_TARGET, index + 1) for index in range(two_hands)]
    return [PlannedSegment(REST, REST_TARGET, 1), *_spread(_spread(tasks, idle), both)]


def script_seconds(script: Sequence[PlannedSegment]) -> float:
    return sum(segment.timing.total for segment in script)


def _no_repeats(items: list[PlannedSegment]) -> list[PlannedSegment]:
    # Shuffled rounds can meet at a boundary with the same target; swap such an item away.
    items = list(items)
    for index in range(1, len(items)):
        if not _same_target(items[index], items[index - 1]):
            continue
        for other in range(len(items)):
            candidate = list(items)
            candidate[index], candidate[other] = candidate[other], candidate[index]
            if _repeats(candidate) < _repeats(items):
                items = candidate
                break
    return items


def _repeats(items: Sequence[PlannedSegment]) -> int:
    return sum(_same_target(a, b) for a, b in zip(items, items[1:]))


def _same_target(a: PlannedSegment, b: PlannedSegment) -> bool:
    return (a.kind, a.target) == (b.kind, b.target)


def _spread(base: list[PlannedSegment], extras: list[PlannedSegment]) -> list[PlannedSegment]:
    """Insert `extras` at evenly spaced positions, never first."""
    result = list(base)
    count = len(extras)
    # Positions refer to `base`; inserting from the back keeps earlier positions valid.
    positions = [round(len(base) * (index + 1) / (count + 1)) for index in range(count)]
    for position, extra in sorted(zip(positions, extras), key=lambda pair: -pair[0]):
        result.insert(max(position, 1), extra)
    return result
