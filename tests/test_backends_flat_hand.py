"""The rule classifier on the 2D model's flat hand estimate versus on true 3D landmarks.

A 3D synthetic hand is tilted, projected onto the image the way a camera far away
would see it, and rebuilt with `flat_world_landmarks`. Fingers that are straight or
fully curled keep their state. Partly bent ones do not: a finger bending toward the
camera projects as a fold and reads CURLED or EXTENDED depending on the tilt, so
pinches, which need the index not curled, are left out here.
"""

import math

import numpy as np
import pytest

from hand_factory import PARTIAL, POSES, make_hand, world_points
from src.vision.backends.joints_onnx import flat_world_landmarks, palm_facing_handedness
from src.vision.classifier import PoseClassifier
from src.vision.detector import Hand, Landmark
from src.vision.geometry import PalmFacing, palm_facing, pinch_ratio

ASPECT = 4 / 3
METRES_TO_IMAGE = 2.5  # Image heights per metre: a 0.2 m hand is half the frame tall.
rules = PoseClassifier()


def tilted(world, pitch=0.0, yaw=0.0):
    """Rotate about the image x axis (`pitch`), then the y axis (`yaw`), in degrees."""
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    out = []
    for x, y, z in world:
        y, z = cp * y - sp * z, sp * y + cp * z
        x, z = cy * x + sy * z, -sy * x + cy * z
        out.append(Landmark(x, y, z))
    return tuple(out)


def flat(world):
    """What a 2D joint model would report for this hand, as the backend builds it."""
    image = 0.5 + np.array([(p.x / ASPECT, p.y) for p in world]) * METRES_TO_IMAGE
    estimate = flat_world_landmarks(image, ASPECT)
    landmarks = tuple(Landmark(x, y, 0.0) for x, y in image)
    return Hand(landmarks, estimate, palm_facing_handedness(estimate), 0.0, world_estimated=True)


STRAIGHT_OR_CURLED = [
    "POINTING", "POINTING_THUMB_OUT", "FIST", "TWO_FINGER", "OPEN_PALM", "THUMBS_UP", "THREE_FINGER",
]  # fmt: skip


@pytest.mark.parametrize("name", STRAIGHT_OR_CURLED)
@pytest.mark.parametrize(("pitch", "yaw"), [(0, 0), (-30, 0), (30, 0), (0, -30), (0, 30)])
def test_straight_and_curled_fingers_keep_their_pose_in_2d(name, pitch, yaw):
    world = tilted(POSES[name], pitch, yaw)
    assert rules.classify(flat(world)).pose is rules.classify(make_hand(world)).pose


def test_in_plane_pinch_distance_survives_the_projection():
    world = world_points(index=PARTIAL, pinch=0.1)
    assert pinch_ratio(flat(world).world_landmarks) == pytest.approx(pinch_ratio(world), abs=1e-6)


def test_default_hand_is_labelled_left_and_its_mirror_right():
    assert flat(POSES["OPEN_PALM"]).handedness == "Left"
    mirrored = tuple(Landmark(-p.x, p.y, p.z) for p in POSES["OPEN_PALM"])
    assert flat(mirrored).handedness == "Right"


def test_back_of_the_hand_is_read_as_the_palm_of_the_other_hand():
    back = tilted(POSES["OPEN_PALM"], yaw=180)
    assert palm_facing(back, "Left") is PalmFacing.AWAY_FROM_CAMERA
    hand = flat(back)
    assert hand.handedness == "Right"
    assert palm_facing(hand.world_landmarks, hand.handedness) is PalmFacing.TOWARD_CAMERA
