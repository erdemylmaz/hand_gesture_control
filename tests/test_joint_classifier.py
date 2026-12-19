import math

import numpy as np
import pytest

from hand_factory import PARTIAL, POSES, make_hand, world_points
from src.vision.classifier import Pose, PoseClassifier
from src.vision.detector import DEFAULT_MODEL_PATH, NUM_LANDMARKS, Hand, Landmark
from src.vision.joint_classifier import DEFAULT_CLASSIFIER_PATH, JointMlp, JointPoseClassifier
from src.vision.joint_features import NUM_FEATURES, joint_features

CLASSES = ["fist", "palm", "like", "ok", "no_gesture", "rock"]


def constant_net(tmp_path, best, probability=0.9, classes=CLASSES):
    """One layer with zero weights: `best` gets `probability` whatever the hand."""
    others = (1 - probability) / (len(classes) - 1)
    logits = np.log([probability if name == best else others for name in classes])
    path = tmp_path / "net.npz"
    np.savez(
        path,
        weights_0=np.zeros((NUM_FEATURES, len(classes)), np.float32),
        bias_0=logits.astype(np.float32),
        classes=np.array(classes),
    )
    return path


def classify(path, pose_name, **options):
    return JointPoseClassifier(path, **options).classify(make_hand(POSES[pose_name]))


def test_forward_pass_is_relu_between_layers_and_softmax_at_the_end(tmp_path):
    rng = np.random.default_rng(0)
    w0, b0 = rng.normal(size=(42, 16)).astype(np.float32), rng.normal(size=16).astype(np.float32)
    w1, b1 = rng.normal(size=(16, 3)).astype(np.float32), rng.normal(size=3).astype(np.float32)
    path = tmp_path / "net.npz"
    classes = np.array(["a", "b", "c"])
    np.savez(path, weights_0=w0, bias_0=b0, weights_1=w1, bias_1=b1, classes=classes)
    mlp = JointMlp.load(path)
    features = rng.normal(size=(5, 42)).astype(np.float32)
    logits = np.maximum(features @ w0 + b0, 0) @ w1 + b1
    expected = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    assert mlp.classes == ("a", "b", "c")
    assert np.allclose(mlp.probabilities(features), expected, atol=1e-6)
    assert np.allclose(mlp.probabilities(features[0]), expected[0], atol=1e-6)


VALID = {"weights_0": np.zeros((42, 2)), "bias_0": np.zeros(2), "classes": np.array(["a", "b"])}


@pytest.mark.parametrize(
    "changes",
    [
        {"bias_0": None},
        {"weights_0": np.zeros((40, 2))},
        {"weights_0": np.zeros((42, 3)), "bias_0": np.zeros(3)},
        {"bias_0": np.zeros(3)},
        {"classes": np.array([1, 2])},
        {"classes": np.array(["a", "b"], dtype=object)},
        {"extra": np.zeros(1)},
        {"weights_0": np.zeros((42, 4)), "bias_0": np.zeros(4), "weights_2": np.zeros((4, 2))},
    ],
)
def test_files_outside_the_contract_are_rejected(tmp_path, changes):
    arrays = {key: value for key, value in {**VALID, **changes}.items() if value is not None}
    path = tmp_path / "net.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        JointMlp.load(path)


def test_missing_file(tmp_path):
    assert DEFAULT_CLASSIFIER_PATH == DEFAULT_MODEL_PATH.parent / "joint_classifier.npz"
    with pytest.raises(FileNotFoundError):
        JointPoseClassifier(tmp_path / "none.npz")


def test_poses_other_than_pinches_come_from_the_mlp(tmp_path):
    rules = PoseClassifier().classify(make_hand(POSES["FIST"]))
    observation = classify(constant_net(tmp_path, "palm"), "FIST")
    assert observation.pose is Pose.OPEN_PALM
    assert observation.pinch_ratio == rules.pinch_ratio
    assert observation.middle_pinch_ratio == rules.middle_pinch_ratio
    assert classify(constant_net(tmp_path, "like"), "OPEN_PALM").pose is Pose.THUMBS_UP


def test_unsure_or_unmapped_classes_are_unknown(tmp_path):
    unsure = constant_net(tmp_path, "palm", 0.6)
    assert classify(unsure, "OPEN_PALM", min_confidence=0.7).pose is Pose.UNKNOWN
    assert classify(unsure, "OPEN_PALM", min_confidence=0.5).pose is Pose.OPEN_PALM
    assert classify(constant_net(tmp_path, "no_gesture"), "OPEN_PALM").pose is Pose.UNKNOWN
    assert classify(constant_net(tmp_path, "rock"), "OPEN_PALM").pose is Pose.UNKNOWN


@pytest.mark.parametrize("name", ["PINCH", "MIDDLE_PINCH"])
def test_rule_pinches_win_over_the_mlp(tmp_path, name):
    rules = PoseClassifier().classify(make_hand(POSES[name]))
    assert classify(constant_net(tmp_path, "fist", 0.99), name) == rules
    assert rules.pose is Pose[name]


def test_the_mlp_never_yields_a_pinch(tmp_path):
    assert classify(constant_net(tmp_path, "ok", 0.99), "OPEN_PALM").pose is Pose.UNKNOWN


def test_pinch_threshold_reaches_the_rules(tmp_path):
    classifier = JointPoseClassifier(constant_net(tmp_path, "palm"), pinch_start_ratio=0.3)
    hand = make_hand(world_points(index=PARTIAL, pinch=0.4))
    assert classifier.pinch_start_ratio == 0.3 and classifier.classify(hand).pose is Pose.OPEN_PALM
    classifier.pinch_start_ratio = 0.55
    assert classifier.classify(hand).pose is Pose.PINCH


def test_features_are_the_image_joints_at_the_current_aspect_ratio(tmp_path):
    classifier = JointPoseClassifier(constant_net(tmp_path, "palm"))
    seen = []

    class Spy:
        classes = ("palm",)

        def probabilities(self, features):
            seen.append(features)
            return np.ones(1, np.float32)

    classifier.mlp = Spy()
    hand = make_hand(POSES["TWO_FINGER"])
    assert classifier.aspect_ratio == pytest.approx(4 / 3)
    classifier.aspect_ratio = 16 / 9
    assert classifier.predict(hand) == ("palm", 1.0)
    points = np.array([(p.x, p.y) for p in hand.landmarks], np.float32)
    assert np.allclose(seen[0], joint_features(points, 16 / 9))


def test_a_hand_with_no_extent_is_unknown(tmp_path):
    flat = tuple(Landmark(0.5, 0.5, 0.0) for _ in range(NUM_LANDMARKS))
    hand = Hand(flat, flat, "Left", 0.0, world_estimated=True)
    classifier = JointPoseClassifier(constant_net(tmp_path, "palm"))
    assert classifier.predict(hand) == (None, 0.0)
    observation = classifier.classify(hand)
    assert observation.pose is Pose.UNKNOWN and math.isinf(observation.pinch_ratio)
