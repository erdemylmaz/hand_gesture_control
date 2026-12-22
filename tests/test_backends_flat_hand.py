"""The rule classifier on the 2D model's flat hand estimate versus on true 3D landmarks.

A 3D synthetic hand is tilted, projected onto the image the way a camera far away
would see it, and rebuilt with `flat_world_landmarks`. Straight and fully curled
fingers keep their state. A partly bent one does not: bending toward the camera it
projects folded, its angles read CURLED, and on those alone a pinch would never
count. For flagged estimates the classifier judges a pinching finger by where its
tip lies against its knuckle instead, which these tests pin.
"""

import dataclasses
import math

import numpy as np
import pytest

from hand_factory import CURLED, PARTIAL, POSES, THUMB_TUCKED, make_hand, world_points
from src.vision.backends.joints_onnx import flat_world_landmarks, palm_facing_handedness
from src.vision.classifier import (
    FLAT_PINCH_START_RATIO,
    FLAT_REACH_CURLED,
    FLAT_REACH_NOT_CURLED,
    PINCH_START_RATIO,
    Pose,
    PoseClassifier,
)
from src.vision.detector import Hand, HandLandmark, Landmark
from src.vision.geometry import (
    Finger,
    FingerState,
    PalmFacing,
    finger_reach,
    finger_state,
    palm_facing,
    pinch_ratio,
)

ASPECT = 4 / 3
METRES_TO_IMAGE = 2.5  # Image heights per metre: a 0.2 m hand is half the frame tall.
# Pitch tips the fingers toward the camera (+) or away (-); yaw turns the hand sideways.
TILTS = [(0, 0), (-30, 0), (30, 0), (0, -30), (0, 30), (-45, 0), (0, 45)]
CLICKS = {Pose.PINCH, Pose.MIDDLE_PINCH}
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


@pytest.mark.parametrize("name", list(POSES))
@pytest.mark.parametrize(("pitch", "yaw"), TILTS)
def test_every_pose_keeps_its_pose_in_2d(name, pitch, yaw):
    world = tilted(POSES[name], pitch, yaw)
    assert rules.classify(flat(world)).pose is rules.classify(make_hand(world)).pose


@pytest.mark.parametrize("name", ["PINCH", "MIDDLE_PINCH"])
def test_face_on_the_pinching_finger_reads_curled_and_its_reach_overrules_that(name):
    hand = flat(POSES[name])
    finger = Finger.INDEX if name == "PINCH" else Finger.MIDDLE
    assert finger_state(hand.world_landmarks, finger) is FingerState.CURLED
    assert finger_reach(hand.world_landmarks, finger) > FLAT_REACH_NOT_CURLED
    assert rules.classify(hand).pose is Pose[name]


def test_only_hands_flagged_as_estimates_get_the_2d_rule():
    hand = flat(POSES["PINCH"])
    as_3d = dataclasses.replace(hand, world_estimated=False)
    assert rules.classify(hand).pose is Pose.PINCH
    assert rules.classify(as_3d).pose is Pose.UNKNOWN  # The 3D rule, unchanged.


@pytest.mark.parametrize("curl", [CURLED, (70, 90, 40), (90, 110, 60)])
@pytest.mark.parametrize(("pitch", "yaw"), TILTS)
def test_a_thumb_on_a_curled_fingertip_is_never_a_click(curl, pitch, yaw):
    for world in (
        world_points(curl, curl, curl, curl, THUMB_TUCKED, pinch=0.1),
        world_points(curl, curl, curl, curl, THUMB_TUCKED, middle_pinch=0.1),
        world_points(middle=curl, ring=curl, pinky=curl, thumb=THUMB_TUCKED, middle_pinch=0.1),
    ):
        world = tilted(world, pitch, yaw)
        assert rules.classify(make_hand(world)).pose not in CLICKS
        assert rules.classify(flat(world)).pose not in CLICKS


def test_a_fingertip_well_behind_its_knuckle_is_curled_even_when_no_angle_can_be_read():
    # Face on, this finger's first bone points at the camera, so its PIP lands on its MCP.
    world = world_points(*[(90, 110, 60)] * 4, THUMB_TUCKED, pinch=0.1)
    hand = flat(world)
    assert finger_state(hand.world_landmarks, Finger.INDEX) is FingerState.PARTIAL
    assert finger_reach(hand.world_landmarks, Finger.INDEX) <= FLAT_REACH_CURLED
    assert rules.classify(hand).pose not in CLICKS
    assert rules.classify(dataclasses.replace(hand, world_estimated=False)).pose is Pose.PINCH


def test_in_between_a_finger_next_to_a_curled_one_counts_as_curled():
    # Tipped toward the camera, a middle pinch with ring and pinky curled projects much
    # like POINTING tipped away, so neither may click; this costs that one middle pinch.
    middle_pinch = world_points(middle=PARTIAL, ring=CURLED, pinky=CURLED, middle_pinch=0.1)
    pointing = world_points(middle=(70, 90, 40), ring=CURLED, pinky=CURLED, thumb=THUMB_TUCKED)
    for world, pitch in ((middle_pinch, 30), (pointing, -45)):
        hand = flat(tilted(world, pitch))
        reach = finger_reach(hand.world_landmarks, Finger.MIDDLE)
        assert FLAT_REACH_CURLED < reach < FLAT_REACH_NOT_CURLED
        assert rules.classify(hand).pose is Pose.POINTING
    assert rules.classify(make_hand(middle_pinch)).pose is Pose.MIDDLE_PINCH


def test_a_flat_estimate_starts_a_pinch_closer_than_3d_does():
    world = world_points(index=PARTIAL, pinch=0.5)  # Between the two start ratios.
    assert FLAT_PINCH_START_RATIO < 0.5 < PINCH_START_RATIO
    assert rules.classify(make_hand(world)).pose is Pose.PINCH
    assert rules.classify(flat(world)).pose is not Pose.PINCH
    assert rules.classify(flat(world_points(index=PARTIAL, pinch=0.4))).pose is Pose.PINCH


def test_the_flat_start_ratio_never_exceeds_the_configured_one():
    hand = flat(world_points(index=PARTIAL, pinch=0.35))
    assert PoseClassifier(pinch_start_ratio=0.3).classify(hand).pose is not Pose.PINCH
    assert PoseClassifier(flat_pinch_start_ratio=0.3).classify(hand).pose is not Pose.PINCH
    assert PoseClassifier().classify(hand).pose is Pose.PINCH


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


@pytest.mark.parametrize("name, tip", [("PINCH", HandLandmark.INDEX_FINGER_TIP), ("MIDDLE_PINCH", HandLandmark.MIDDLE_FINGER_TIP)])
def test_no_pinch_is_called_on_an_uncertain_fingertip(name, tip):
    hand = flat(POSES[name])
    assert rules.classify(hand).pose is Pose[name]
    for unsure in (HandLandmark.THUMB_TIP, tip):
        assert rules.classify(dataclasses.replace(hand, uncertain_landmarks=frozenset({unsure}))).pose not in CLICKS
    # Other uncertain joints do not matter.
    assert rules.classify(dataclasses.replace(hand, uncertain_landmarks=frozenset({HandLandmark.PINKY_TIP}))).pose is Pose[name]
