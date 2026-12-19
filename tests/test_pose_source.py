import math
import sys
import types

import pytest

from hand_factory import POSES, make_hand
from src.vision.classifier import Pose, PoseClassifier, PoseObservation
from src.vision.detector import DetectionResult, HandBox, HandLandmark, palm_width
from src.vision.dynamic_gestures import SwipeDetector
from src.vision.pose_source import (
    BOX_PALM_RATIO,
    LEARNED,
    RULES,
    ClassifierUnavailable,
    SwitchableClassifier,
    box_extent,
    load_learned_classifier,
    observe,
)

WIDTH, HEIGHT = 640, 480
RULE_CLASSIFIER = PoseClassifier()


def result(hands=(), boxes=(), width=WIDTH, height=HEIGHT):
    return DetectionResult(1, width, height, tuple(hands), tuple(boxes))


class Refuses:
    def classify(self, hand):
        raise AssertionError("a box result must not reach the classifier")


# A result with joints: exactly what the modes did before


@pytest.mark.parametrize("pose", sorted(POSES))
def test_a_hand_is_classified_by_the_rules_as_before(pose):
    hand = make_hand(POSES[pose], x=0.4, y=0.6)
    sample = observe(result([hand]), RULE_CLASSIFIER)
    expected = RULE_CLASSIFIER.classify(hand)
    assert (sample.pose, sample.pinch_ratio, sample.middle_pinch_ratio) == (
        expected.pose,
        expected.pinch_ratio,
        expected.middle_pinch_ratio,
    )


def test_a_hand_is_anchored_at_the_index_knuckle_and_sized_by_its_palm():
    hand = make_hand(x=0.4, y=0.6)
    sample = observe(result([hand]), RULE_CLASSIFIER)
    anchor = hand.landmarks[HandLandmark.INDEX_FINGER_MCP]
    assert sample.anchor == (anchor.x, anchor.y)
    assert sample.extent == palm_width(hand.landmarks, WIDTH / HEIGHT)
    assert sample.hand is hand and sample.box is None


def test_only_the_first_hand_counts_and_hands_win_over_boxes():
    first, second = make_hand(POSES["FIST"], x=0.3), make_hand(POSES["OPEN_PALM"], x=0.7)
    box = HandBox(0.2, 0.3, 0.2, 0.3, label="palm")
    sample = observe(result([first, second], [box]), RULE_CLASSIFIER)
    assert sample.pose is Pose.FIST and sample.hand is first and sample.box is box


def test_nothing_found_is_no_hand():
    assert observe(None, Refuses()) is None
    assert observe(result(), Refuses()) is None


# A result with boxes only: the gesture detector


@pytest.mark.parametrize(
    "label, pose",
    [
        ("palm", Pose.OPEN_PALM),
        ("fist", Pose.FIST),
        ("three", Pose.THREE_FINGER),
        ("like", Pose.THUMBS_UP),
        ("no_gesture", Pose.UNKNOWN),
        ("not_a_class", Pose.UNKNOWN),
        (None, Pose.UNKNOWN),  # A plain hand detector has no classes.
    ],
)
def test_a_box_takes_its_pose_from_its_label(label, pose):
    sample = observe(result(boxes=[HandBox(0.1, 0.2, 0.2, 0.3, 0.8, label)]), Refuses())
    assert sample.pose is pose


def test_a_box_is_anchored_at_its_center_and_sized_from_its_shorter_side():
    box = HandBox(0.25, 0.5, 0.1, 0.3, 0.9, "fist")
    sample = observe(result(boxes=[box]), Refuses())
    assert sample.anchor == box.center == pytest.approx((0.3, 0.65))
    # 0.1 of the width is 64 px, 0.3 of the height 144 px: the width is the shorter side.
    assert sample.extent == pytest.approx(BOX_PALM_RATIO * 64 / 480)
    assert sample.extent == box_extent(box, WIDTH / HEIGHT)
    assert sample.box is box and sample.hand is None


def test_a_box_never_reads_as_a_pinch():
    sample = observe(result(boxes=[HandBox(0.1, 0.1, 0.2, 0.2, label="ok")]), Refuses())
    assert sample.pose is Pose.PINCH
    assert sample.pinch_ratio == sample.middle_pinch_ratio == math.inf


def test_a_box_that_is_not_finite_is_skipped():
    bad = HandBox(float("nan"), 0.1, 0.2, 0.2, label="fist")
    good = HandBox(0.5, 0.5, 0.2, 0.2, label="palm")
    assert observe(result(boxes=[bad, good]), Refuses()).box is good
    assert observe(result(boxes=[bad]), Refuses()) is None


# The swipe detector's point entry, which boxes use


def test_update_point_matches_update_on_the_index_knuckle():
    by_landmarks, by_point = SwipeDetector(), SwipeDetector()
    outcomes = []
    for frame in range(40):
        x = 0.3 if frame < 15 else min(0.3 + (frame - 15) * 0.05, 0.9)
        hand = make_hand(x=x, y=0.5)
        anchor = hand.landmarks[HandLandmark.INDEX_FINGER_MCP]
        t = frame / 30
        first = by_landmarks.update(Pose.OPEN_PALM, hand.landmarks, t, WIDTH / HEIGHT)
        second = by_point.update_point(Pose.OPEN_PALM, (anchor.x, anchor.y), t, WIDTH / HEIGHT)
        assert first == second and by_landmarks.phase is by_point.phase
        outcomes.append(first)
    assert any(outcomes)  # The sequence does contain a swipe.


# Choosing the classifier


class FakeLearned:
    def __init__(self, pose=Pose.THUMBS_UP):
        self.pose = pose
        self.aspect_ratio = None
        self.seen_aspects = []

    def classify(self, hand):
        self.seen_aspects.append(self.aspect_ratio)
        return PoseObservation(self.pose, 1.0, 1.0)


def test_rules_by_default():
    classifiers = SwitchableClassifier()
    assert classifiers.name == RULES and isinstance(classifiers.current, PoseClassifier)
    hand = make_hand(POSES["FIST"])
    assert classifiers.classify(hand) == RULE_CLASSIFIER.classify(hand)


def test_switching_to_learned_delegates_and_back_again():
    learned = FakeLearned()
    classifiers = SwitchableClassifier(load_learned=lambda: learned)
    hand = make_hand(POSES["FIST"])
    assert classifiers.use(LEARNED) is None and classifiers.name == LEARNED
    assert classifiers.classify(hand).pose is Pose.THUMBS_UP
    assert classifiers.use(RULES) is None
    assert classifiers.classify(hand).pose is Pose.FIST


def test_learned_is_loaded_once():
    loads = []
    classifiers = SwitchableClassifier(load_learned=lambda: loads.append(1) or FakeLearned())
    for name in (LEARNED, RULES, LEARNED):
        classifiers.use(name)
    assert loads == [1]


def test_a_learned_classifier_that_cannot_load_leaves_rules_and_is_tried_again(caplog):
    attempts = []

    def load():
        attempts.append(1)
        raise ClassifierUnavailable("module missing")

    classifiers = SwitchableClassifier(load_learned=load)
    assert classifiers.use(LEARNED) == "learned classifier: module missing"
    assert classifiers.name == RULES
    assert classifiers.prepare(LEARNED) is not None and len(attempts) == 2
    assert "module missing" in caplog.text


def test_unknown_classifier_names_are_refused():
    classifiers = SwitchableClassifier()
    assert "unknown" in classifiers.use("neural")
    assert classifiers.name == RULES


def test_aspect_ratio_reaches_the_learned_classifier():
    learned = FakeLearned()
    classifiers = SwitchableClassifier(load_learned=lambda: learned)
    classifiers.set_aspect_ratio(4 / 3)  # Before it is loaded: nothing to set, no error.
    classifiers.use(LEARNED)
    classifiers.set_aspect_ratio(16 / 9)
    classifiers.classify(make_hand())
    assert learned.seen_aspects == [16 / 9]


def test_loading_reports_a_missing_module(monkeypatch, tmp_path):
    # None in sys.modules makes the import fail, whether or not the module exists yet.
    monkeypatch.setitem(sys.modules, "src.vision.joint_classifier", None)
    with pytest.raises(ClassifierUnavailable, match="module missing"):
        load_learned_classifier(tmp_path / "joint_classifier.npz")


def fake_module(created):
    module = types.ModuleType("src.vision.joint_classifier")

    class JointPoseClassifier:
        def __init__(self, path):
            created.append(path)

    module.JointPoseClassifier = JointPoseClassifier
    return module


def test_loading_reports_a_missing_model_file(monkeypatch, tmp_path):
    created = []
    monkeypatch.setitem(sys.modules, "src.vision.joint_classifier", fake_module(created))
    with pytest.raises(ClassifierUnavailable, match="no model file joint_classifier.npz"):
        load_learned_classifier(tmp_path / "joint_classifier.npz")
    assert created == []


def test_loading_builds_the_classifier_from_the_file(monkeypatch, tmp_path):
    created = []
    monkeypatch.setitem(sys.modules, "src.vision.joint_classifier", fake_module(created))
    path = tmp_path / "joint_classifier.npz"
    path.write_bytes(b"")
    load_learned_classifier(path)
    assert created == [path]
