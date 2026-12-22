"""Per-frame static pose classification and N-of-M temporal voting over its output."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum, auto

from src.vision.detector import Hand, HandLandmark
from src.vision.geometry import (
    Finger,
    FingerState,
    direction,
    finger_reach,
    finger_states,
    middle_pinch_ratio,
    pinch_ratio,
)

PINCH_START_RATIO = 0.55
# Thumb direction's upward component (image y is down); 0.7 is about 45 degrees off vertical.
THUMBS_UP_MIN_COMPONENT = 0.7
# A flat 2D estimate (`Hand.world_estimated`) has no depth, so a pinching finger that bends
# toward the camera projects folded and its angles read CURLED. Where its tip lies against
# its MCP (`finger_reach`, palm widths) still tells, outside these limits. Set on synthetic
# hands tilted up to 45 degrees with keypoint noise: curled fingers reached at most 0.13,
# and fewer than 1 in 100 pinching ones tilted up to 30 degrees fell below -0.4.
FLAT_REACH_NOT_CURLED = 0.2
FLAT_REACH_CURLED = -0.4
_PINKY_SIDE_NEIGHBOUR = {Finger.INDEX: Finger.MIDDLE, Finger.MIDDLE: Finger.RING}
# Depth is lost too, so a thumb in front of a fingertip reads close to it. Lower than for
# 3D: on synthetic hands tilted up to 45 degrees it kept wrong clicks no more frequent than
# before this rule, at the cost of near pinches (3D ratio 0.4 to 0.5) that 0.55 catches.
# Not yet checked against real 2D model output.
FLAT_PINCH_START_RATIO = 0.45


class Pose(Enum):
    UNKNOWN = auto()
    POINTING = auto()
    PINCH = auto()
    MIDDLE_PINCH = auto()
    FIST = auto()  # Drives the clutch.
    TWO_FINGER = auto()
    OPEN_PALM = auto()
    THUMBS_UP = auto()
    THREE_FINGER = auto()  # Held to switch modes.


@dataclass(frozen=True)
class PoseObservation:
    """One frame's pose, plus the raw ratios the state machine needs for hysteresis."""

    pose: Pose
    pinch_ratio: float
    middle_pinch_ratio: float


class PoseClassifier:
    """Classifies a single frame from world landmarks, with no memory between frames."""

    def __init__(
        self,
        pinch_start_ratio: float = PINCH_START_RATIO,
        flat_pinch_start_ratio: float = FLAT_PINCH_START_RATIO,
    ) -> None:
        """`flat_pinch_start_ratio` applies to flat estimates, capped at `pinch_start_ratio`."""
        self.pinch_start_ratio = pinch_start_ratio
        self.flat_pinch_start_ratio = flat_pinch_start_ratio

    def classify(self, hand: Hand) -> PoseObservation:
        world = hand.world_landmarks
        index_ratio = pinch_ratio(world)
        middle_ratio = middle_pinch_ratio(world)
        return PoseObservation(
            self._pose(hand, index_ratio, middle_ratio), index_ratio, middle_ratio
        )

    def _pose(self, hand: Hand, index_ratio: float, middle_ratio: float) -> Pose:
        states = finger_states(hand.world_landmarks)
        extended = {finger for finger, state in states.items() if state is FingerState.EXTENDED}
        four_fingers = (Finger.INDEX, Finger.MIDDLE, Finger.RING, Finger.PINKY)
        all_four_curled = all(states[finger] is FingerState.CURLED for finger in four_fingers)

        # A fist has all four fingers curled into the palm.
        if all_four_curled and states[Finger.THUMB] is not FingerState.EXTENDED:
            return Pose.FIST

        # Pinch detection: when not a full fist, distance between tips defines the pinch.
        start = self.pinch_start_ratio
        if hand.world_estimated:
            start = min(start, self.flat_pinch_start_ratio)
        is_pinch = (
            index_ratio < start
            and not _too_curled_to_pinch(hand, states, Finger.INDEX)
            and not _tips_uncertain(hand, HandLandmark.INDEX_FINGER_TIP)
        )
        is_middle_pinch = (
            middle_ratio < start
            and not _too_curled_to_pinch(hand, states, Finger.MIDDLE)
            and not _tips_uncertain(hand, HandLandmark.MIDDLE_FINGER_TIP)
        )
        if is_pinch and is_middle_pinch:
            return Pose.PINCH if index_ratio <= middle_ratio else Pose.MIDDLE_PINCH
        if is_pinch:
            return Pose.PINCH
        if is_middle_pinch:
            return Pose.MIDDLE_PINCH

        if all_four_curled:
            thumb = direction(hand.world_landmarks, HandLandmark.THUMB_MCP, HandLandmark.THUMB_TIP)
            return Pose.THUMBS_UP if -thumb.y >= THUMBS_UP_MIN_COMPONENT else Pose.UNKNOWN

        if extended == set(Finger):
            return Pose.OPEN_PALM
        # The thumb is free in the next three, as a relaxed pointing hand often leaves it out.
        pointing_fingers = extended - {Finger.THUMB}
        if pointing_fingers == {Finger.INDEX}:
            return Pose.POINTING
        if pointing_fingers == {Finger.INDEX, Finger.MIDDLE}:
            return Pose.TWO_FINGER
        if pointing_fingers == {Finger.INDEX, Finger.MIDDLE, Finger.RING}:
            return Pose.THREE_FINGER
        return Pose.UNKNOWN


def _tips_uncertain(hand: Hand, finger_tip: HandLandmark) -> bool:
    """The backend could not place the thumb tip or this fingertip (hidden): no pinch is called."""
    return bool(hand.uncertain_landmarks) and (
        HandLandmark.THUMB_TIP in hand.uncertain_landmarks or finger_tip in hand.uncertain_landmarks
    )


def _too_curled_to_pinch(hand: Hand, states: dict[Finger, FingerState], finger: Finger) -> bool:
    """A thumb wrapped over curled fingers also lands near their tips, which is no pinch."""
    if not hand.world_estimated:
        return states[finger] is FingerState.CURLED
    reach = finger_reach(hand.world_landmarks, finger)
    if reach >= FLAT_REACH_NOT_CURLED:
        return False
    if reach <= FLAT_REACH_CURLED:
        return True
    # In between, a pinching finger at one tilt looks like a curled one at another. Folded
    # alone among straight fingers it is the one pinching; next to a curled one, it is not.
    neighbour = _PINKY_SIDE_NEIGHBOUR[finger]
    return states[finger] is FingerState.CURLED and states[neighbour] is FingerState.CURLED


class TemporalVotingFilter:
    """Reports a new pose only once it holds `min_votes` of the last `window` frames.

    Until then the previous winner stands, so a one-frame glitch changes nothing.
    A strict majority is required, which leaves at most one possible winner.
    """

    def __init__(self, window: int = 5, min_votes: int = 3) -> None:
        if not 0 < min_votes <= window or min_votes * 2 <= window:
            raise ValueError(f"{min_votes} of {window} votes is not a strict majority")
        self.min_votes = min_votes
        self._votes: deque[Pose] = deque(maxlen=window)
        self._pose = Pose.UNKNOWN

    @property
    def pose(self) -> Pose:
        return self._pose

    def update(self, pose: Pose) -> Pose:
        self._votes.append(pose)
        winner, votes = Counter(self._votes).most_common(1)[0]
        if votes >= self.min_votes:
            self._pose = winner
        return self._pose

    def reset(self) -> None:
        self._votes.clear()
        self._pose = Pose.UNKNOWN
