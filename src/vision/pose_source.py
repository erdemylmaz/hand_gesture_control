"""Turns a `DetectionResult` into the one hand observation the gesture modes act on.

A result with joints is classified from its first hand, exactly as the modes always did.
A gesture detector's result has boxes and no joints: the pose then comes from the box's
class label, and the box stands in for the hand's position and size.

Also holds the switch between the rule classifier and the learned one, which every
gesture consumer shares so that one switch reaches all of them.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.vision.classifier import Pose, PoseClassifier, PoseObservation
from src.vision.detector import DetectionResult, Hand, HandBox, HandLandmark, palm_width
from src.vision.gesture_map import pose_for_label

logger = logging.getLogger(__name__)

LEARNED_CLASSIFIER_PATH = Path(__file__).resolve().parents[2] / "models" / "joint_classifier.npz"
RULES = "rules"
LEARNED = "learned"
CLASSIFIERS = (RULES, LEARNED)
# Palm width over the box's shorter side. Around the joints of the tests' synthetic hands
# it is 0.92 for a fist and 0.50 for an open hand; a detector's box also covers the flesh,
# so real values are lower. Rough, since a box tells the hand's size but not its pose.
# Only the fantasy effects' size depends on it.
BOX_PALM_RATIO = 0.5


class HandClassifier(Protocol):
    def classify(self, hand: Hand) -> PoseObservation: ...


@dataclass(frozen=True)
class PoseSample:
    """One frame's hand, reduced to what the gesture modes use."""

    pose: Pose  # This frame's, before any voting.
    pinch_ratio: float  # inf without joints, which every consumer reads as "not pinching".
    middle_pinch_ratio: float
    anchor: tuple[float, float]  # Normalized image point: index MCP, or the box's center.
    extent: float  # Palm width in image heights; estimated from the box without joints.
    hand: Hand | None = None  # Set whenever the result had joints.
    box: HandBox | None = None


def observe(result: DetectionResult | None, classifier: HandClassifier) -> PoseSample | None:
    """The first hand, else the first usable box, else None for "no hand"."""
    if result is None:
        return None
    if result.hands:
        hand = result.hands[0]
        observation = classifier.classify(hand)
        anchor = hand.landmarks[HandLandmark.INDEX_FINGER_MCP]
        return PoseSample(
            pose=observation.pose,
            pinch_ratio=observation.pinch_ratio,
            middle_pinch_ratio=observation.middle_pinch_ratio,
            anchor=(anchor.x, anchor.y),
            extent=palm_width(hand.landmarks, result.aspect_ratio),
            hand=hand,
            box=result.boxes[0] if result.boxes else None,
        )
    for box in result.boxes:
        # A box that is not finite locates nothing, so it does not count as a hand.
        if all(math.isfinite(value) for value in (box.x, box.y, box.width, box.height)):
            return PoseSample(
                pose=pose_for_label(box.label),
                pinch_ratio=math.inf,
                middle_pinch_ratio=math.inf,
                anchor=box.center,
                extent=box_extent(box, result.aspect_ratio),
                box=box,
            )
    return None


def box_extent(box: HandBox, aspect_ratio: float = 1.0) -> float:
    """Estimated palm width of the hand in `box`, in image heights."""
    return BOX_PALM_RATIO * min(abs(box.width) * aspect_ratio, abs(box.height))


class ClassifierUnavailable(RuntimeError):
    """The learned classifier cannot be loaded; the message is short enough for the HUD."""


def load_learned_classifier(path: Path | None = None) -> HandClassifier:
    """Create the trained joint classifier. Imported here, because the module is optional."""
    # Read at call time, so the default can be pointed elsewhere.
    path = LEARNED_CLASSIFIER_PATH if path is None else path
    try:
        from src.vision.joint_classifier import JointPoseClassifier
    except ImportError as error:
        raise ClassifierUnavailable("module missing") from error
    if not path.is_file():
        raise ClassifierUnavailable(f"no model file {path.name}")
    return JointPoseClassifier(path)


class SwitchableClassifier:
    """The classifier every gesture consumer holds, delegating to the selected one.

    "learned" is loaded on first use, and again on the next attempt if that failed.
    It reads joints in image units, so `set_aspect_ratio` must run on every frame.
    """

    def __init__(
        self,
        rules: HandClassifier | None = None,
        load_learned: Callable[[], HandClassifier] = load_learned_classifier,
    ) -> None:
        self._classifiers: dict[str, HandClassifier] = {RULES: rules or PoseClassifier()}
        self._load_learned = load_learned
        self._name = RULES

    @property
    def name(self) -> str:
        return self._name

    @property
    def current(self) -> HandClassifier:
        return self._classifiers[self._name]

    def classify(self, hand: Hand) -> PoseObservation:
        return self._classifiers[self._name].classify(hand)

    def prepare(self, name: str) -> str | None:
        """Load `name` without switching to it. Returns why it cannot be used, or None."""
        if name not in CLASSIFIERS:
            return f"unknown classifier {name!r}"
        if name not in self._classifiers:
            try:
                self._classifiers[name] = self._load_learned()
            except Exception as error:  # A model that cannot load must not take the app down.
                logger.warning("learned classifier is not usable: %r", error)
                return f"learned classifier: {error}"
        return None

    def use(self, name: str) -> str | None:
        """Switch to `name`; on failure keep the current one and return the reason."""
        error = self.prepare(name)
        if error is None:
            self._name = name
        return error

    def set_aspect_ratio(self, aspect_ratio: float) -> None:
        learned = self._classifiers.get(LEARNED)
        if learned is not None:
            learned.aspect_ratio = aspect_ratio
