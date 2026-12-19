import pytest

from hand_factory import POSES, make_hand
from src.vision.classifier import Pose, PoseClassifier
from src.vision.gesture_map import HAGRID_CLASSES, POSE_BY_LABEL, pose_for_label


def test_hagrid_has_33_gestures_and_no_gesture():
    assert len(HAGRID_CLASSES) == len(set(HAGRID_CLASSES)) == 34 and "no_gesture" in HAGRID_CLASSES


def test_every_mapped_label_is_a_hagrid_class_with_a_pose():
    assert set(POSE_BY_LABEL) <= set(HAGRID_CLASSES)
    assert Pose.UNKNOWN not in POSE_BY_LABEL.values()


@pytest.mark.parametrize("label", [None, "no_gesture", "rock", "not a class"])
def test_labels_without_a_pose_are_unknown(label):
    assert pose_for_label(label) is Pose.UNKNOWN


@pytest.mark.parametrize(
    ("label", "hand"),
    [
        ("fist", "FIST"),
        ("like", "THUMBS_UP"),
        ("palm", "OPEN_PALM"),
        ("one", "POINTING"),
        ("peace", "TWO_FINGER"),
        ("three", "THREE_FINGER"),
    ],
)
def test_map_agrees_with_the_rules_on_the_matching_synthetic_hand(label, hand):
    assert pose_for_label(label) is PoseClassifier().classify(make_hand(POSES[hand])).pose
