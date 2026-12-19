"""The trained joint-to-gesture classifier: a small MLP over `joint_features`, in numpy.

`JointPoseClassifier` is a drop-in for `PoseClassifier`. HaGRID has no pinch class,
so PINCH, MIDDLE_PINCH and both pinch ratios still come from the rule classifier;
every other pose comes from the MLP's HaGRID class through `gesture_map`.

The `.npz` file holds `weights_0, bias_0, ..., weights_{L-1}, bias_{L-1}` (float32,
`weights_i` shaped (in, out)) and `classes`, the HaGRID class names in output order.
Layers are joined by ReLU and the last one ends in a softmax.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.vision.classifier import PINCH_START_RATIO, Pose, PoseClassifier, PoseObservation
from src.vision.detector import DEFAULT_MODEL_PATH, Hand
from src.vision.gesture_map import pose_for_label
from src.vision.joint_features import NUM_FEATURES, joint_features

DEFAULT_CLASSIFIER_PATH = DEFAULT_MODEL_PATH.parent / "joint_classifier.npz"
DEFAULT_MIN_CONFIDENCE = 0.5
RULE_POSES = frozenset({Pose.PINCH, Pose.MIDDLE_PINCH})


class JointMlp:
    """The network's layers and its forward pass."""

    def __init__(
        self, weights: Sequence[np.ndarray], biases: Sequence[np.ndarray], classes: Sequence[str]
    ) -> None:
        if not weights or len(weights) != len(biases):
            raise ValueError(
                f"need one bias per weight matrix, got {len(weights)} and {len(biases)}"
            )
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]
        self.classes: tuple[str, ...] = tuple(str(name) for name in classes)
        width = NUM_FEATURES
        for layer, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            if w.ndim != 2 or w.shape[0] != width or b.shape != (w.shape[1],):
                raise ValueError(
                    f"layer {layer}: weights {w.shape} and bias {b.shape} "
                    f"do not take {width} inputs"
                )
            width = w.shape[1]
        if width != len(self.classes):
            raise ValueError(f"the last layer has {width} outputs for {len(self.classes)} classes")

    @classmethod
    def load(cls, path: str | Path) -> JointMlp:
        if not Path(path).is_file():
            raise FileNotFoundError(f"joint classifier not found: {path}")
        try:
            with np.load(path, allow_pickle=False) as data:
                arrays = {key: data[key] for key in data.files}
        except ValueError as error:  # Object arrays need pickle, which is never allowed.
            raise ValueError(f"{path}: cannot read without pickle: {error}") from error
        layers = sum(1 for key in arrays if key.startswith("weights_"))
        expected = {f"{kind}_{i}" for i in range(layers) for kind in ("weights", "bias")}
        expected.add("classes")
        if set(arrays) != expected:
            raise ValueError(f"{path}: expected keys {sorted(expected)}, got {sorted(arrays)}")
        classes = arrays["classes"]
        if classes.ndim != 1 or classes.dtype.kind != "U":
            raise ValueError(f"{path}: classes must be a 1-D array of strings, got {classes.dtype}")
        return cls(
            [arrays[f"weights_{i}"] for i in range(layers)],
            [arrays[f"bias_{i}"] for i in range(layers)],
            classes.tolist(),
        )

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """Class probabilities for features of shape (42,) or (N, 42)."""
        x = np.asarray(features, dtype=np.float32)
        last = len(self.weights) - 1
        for layer, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = x @ w + b
            if layer < last:
                np.maximum(x, 0, out=x)
        x = np.exp(x - x.max(axis=-1, keepdims=True))
        return x / x.sum(axis=-1, keepdims=True)


class JointPoseClassifier:
    """Drop-in for `PoseClassifier`: rule pinches, MLP for every other pose.

    The app sets `aspect_ratio` from `DetectionResult.aspect_ratio` every frame, since
    the features need it. A class below `min_confidence`, a class with no pose of ours,
    and a hand with no extent all give UNKNOWN. The MLP never yields a pinch: a class
    the map sends to PINCH (HaGRID's "ok") is UNKNOWN unless the rules see the pinch.
    """

    def __init__(
        self,
        path: str | Path = DEFAULT_CLASSIFIER_PATH,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        pinch_start_ratio: float = PINCH_START_RATIO,
    ) -> None:
        self.mlp = JointMlp.load(path)
        self.min_confidence = min_confidence
        self.aspect_ratio: float = 4 / 3
        self._rules = PoseClassifier(pinch_start_ratio)

    @property
    def pinch_start_ratio(self) -> float:
        return self._rules.pinch_start_ratio

    @pinch_start_ratio.setter
    def pinch_start_ratio(self, value: float) -> None:
        self._rules.pinch_start_ratio = value

    def predict(self, hand: Hand) -> tuple[str | None, float]:
        """The MLP's best class and its probability; (None, 0.0) for a hand with no extent."""
        points = np.array([(p.x, p.y) for p in hand.landmarks], dtype=np.float32)
        features = joint_features(points, self.aspect_ratio)
        if not features.any():
            return None, 0.0
        probabilities = self.mlp.probabilities(features)
        best = int(probabilities.argmax())
        return self.mlp.classes[best], float(probabilities[best])

    def classify(self, hand: Hand) -> PoseObservation:
        rules = self._rules.classify(hand)
        if rules.pose in RULE_POSES:
            return rules
        label, probability = self.predict(hand)
        pose = pose_for_label(label) if probability >= self.min_confidence else Pose.UNKNOWN
        if pose in RULE_POSES:
            pose = Pose.UNKNOWN
        return PoseObservation(pose, rules.pinch_ratio, rules.middle_pinch_ratio)
