"""Maps HaGRID gesture class names to the app's poses.

Used for models that output a HaGRID class: the gesture detector and the joint-to-gesture
classifier. A class with no pose of ours maps to UNKNOWN, which triggers nothing.
"""

from __future__ import annotations

from src.vision.classifier import Pose

# HaGRIDv2: 33 gestures and "no_gesture". Models order them differently (the HaGRID authors'
# detector does), so a class index is read through the model's own names, never this tuple.
HAGRID_CLASSES: tuple[str, ...] = (
    "call", "dislike", "fist", "four", "like", "mute", "ok", "one", "palm", "peace",
    "peace_inverted", "rock", "stop", "stop_inverted", "three", "three2", "two_up",
    "two_up_inverted", "grabbing", "grip", "hand_heart", "hand_heart2", "holy",
    "little_finger", "middle_finger", "point", "take_picture", "three3", "three_gun",
    "thumb_index", "thumb_index2", "timeout", "xsign", "no_gesture",
)  # fmt: skip

# Provisional: to be checked against sample images and the rule classifier's output per class.
POSE_BY_LABEL: dict[str, Pose] = {
    "fist": Pose.FIST,
    "like": Pose.THUMBS_UP,
    "palm": Pose.OPEN_PALM,
    "stop": Pose.OPEN_PALM,
    "stop_inverted": Pose.OPEN_PALM,
    "one": Pose.POINTING,
    "point": Pose.POINTING,
    "peace": Pose.TWO_FINGER,
    "peace_inverted": Pose.TWO_FINGER,
    "two_up": Pose.TWO_FINGER,
    "two_up_inverted": Pose.TWO_FINGER,
    "three": Pose.THREE_FINGER,
    "ok": Pose.PINCH,
}


def pose_for_label(label: str | None) -> Pose:
    return POSE_BY_LABEL.get(label, Pose.UNKNOWN) if label is not None else Pose.UNKNOWN
