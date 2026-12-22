import math
from dataclasses import astuple

import numpy as np
import pytest

from hand_factory import POSES
from src.vision.backends.gestures_onnx import GesturesOnnxBackend
from src.vision.backends.joints_onnx import (
    HAND_BOX_SIDE_M,
    PALM_WIDTH_M,
    JointsOnnxBackend,
    flat_world_landmarks,
    palm_facing_handedness,
)
from src.vision.detector import HandBox, HandLandmark, world_palm_width
from src.vision.geometry import PalmFacing, palm_facing

# A 640x480 frame fed to a fixed 640x640 input: scale 1, 80 rows of padding on top.
FRAME = np.zeros((480, 640, 3), np.uint8)
INPUT_SHAPE = (1, 3, 640, 640)
ASPECT = 640 / 480
HAND_METADATA = {"names": "{0: 'hand'}", "kpt_shape": "[21, 3]", "imgsz": "[640, 640]"}


class FakeModel:
    def __init__(self, metadata, output):
        self.metadata = metadata
        self.input_shape = INPUT_SHAPE
        self.output = output
        self.closed = False

    def run(self, blob):
        return [self.output]

    def close(self):
        self.closed = True


def to_input(xy):
    return np.asarray(xy, np.float64) * [640, 480] + [0, 80]


def hand_keypoints(world=None, center=(0.5, 0.5), height=0.4, visibility=1.0, mirrored=False):
    """Normalized image joints of a `hand_factory` hand, `height` image heights tall."""
    world = POSES["OPEN_PALM"] if world is None else world
    xy = np.array([(p.x, p.y) for p in world])
    if mirrored:
        xy[:, 0] = -xy[:, 0]
    xy *= height / np.ptp(xy[:, 1])
    xy[:, 0] /= ASPECT
    xy += np.asarray(center) - xy.mean(axis=0)
    return np.column_stack([xy, np.broadcast_to(visibility, 21)])


def row(keypoints, score, label=0, margin=0.02):
    """An end-to-end output row in input pixels, boxed around the joints."""
    xy = keypoints[:, :2]
    (x1, y1), (x2, y2) = to_input(xy.min(axis=0) - margin), to_input(xy.max(axis=0) + margin)
    pixels = keypoints.copy()
    pixels[:, :2] = to_input(xy)
    return np.concatenate([[x1, y1, x2, y2, score, label], pixels.ravel()])


def end_to_end(rows, columns=69):
    output = np.zeros((1, 300, columns), np.float32)
    if rows:
        output[0, : len(rows)] = rows
    return output


def classic(rows, num_classes=1):
    """The same objects in the classic layout: one anchor column each, the rest empty."""
    columns = len(rows[0]) - 2 + num_classes if rows else 4 + num_classes
    output = np.zeros((1, columns, 8400), np.float32)
    for anchor, (x1, y1, x2, y2, score, label, *keypoints) in enumerate(rows):
        output[0, :4, anchor] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        output[0, 4 + int(label), anchor] = score
        output[0, 4 + num_classes :, anchor] = keypoints
    return output


def joints(output, metadata=HAND_METADATA, **options):
    model = FakeModel(metadata, output)
    return JointsOnnxBackend("hand.onnx", open_model=lambda path, **_: model, **options), model


def test_joints_and_box_are_normalized_to_the_frame():
    keypoints = hand_keypoints(center=(0.4, 0.6))
    backend, _ = joints(end_to_end([row(keypoints, 0.9)]))
    result = backend.detect(FRAME, 100)
    assert (result.image_width, result.image_height, result.timestamp_ms) == (640, 480, 100)
    assert len(result.hands) == len(result.boxes) == 1
    (hand,), (box,) = result.hands, result.boxes
    assert np.allclose([(p.x, p.y) for p in hand.landmarks], keypoints[:, :2], atol=1e-5)
    assert all(p.z == 0 for p in hand.landmarks)
    low, high = keypoints[:, :2].min(axis=0) - 0.02, keypoints[:, :2].max(axis=0) + 0.02
    assert np.allclose([box.x, box.y, box.width, box.height], [*low, *(high - low)], atol=1e-5)
    assert box.score == pytest.approx(0.9) and box.label is None


def test_world_landmarks_are_a_flat_metric_estimate():
    backend, _ = joints(end_to_end([row(hand_keypoints(), 0.9)]))
    hand = backend.detect(FRAME, 0).hands[0]
    world = np.array(hand.world_landmarks)
    assert hand.world_estimated and hand.handedness_score == 0.0
    assert world_palm_width(hand.world_landmarks) == pytest.approx(PALM_WIDTH_M)
    assert np.allclose(world.mean(axis=0), 0, atol=1e-9) and not world[:, 2].any()
    image = np.array(hand.landmarks)[:, :2] * [ASPECT, 1]  # Both axes in image heights.
    image -= image.mean(axis=0)
    assert np.allclose(world[:, :2], image * (PALM_WIDTH_M / math.dist(image[5], image[17])))


def test_handedness_assumes_the_palm_faces_the_camera():
    for mirrored, label in ((False, "Left"), (True, "Right")):
        backend, _ = joints(end_to_end([row(hand_keypoints(mirrored=mirrored), 0.9)]))
        hand = backend.detect(FRAME, 0).hands[0]
        assert hand.handedness == label
        assert palm_facing(hand.world_landmarks, hand.handedness) is PalmFacing.TOWARD_CAMERA


def test_hands_are_best_first_and_capped_with_their_boxes():
    left, right = hand_keypoints(center=(0.25, 0.5)), hand_keypoints(center=(0.75, 0.5))
    output = end_to_end([row(left, 0.6), row(right, 0.9)])
    backend, _ = joints(output, max_hands=2)
    result = backend.detect(FRAME, 0)
    assert [box.score for box in result.boxes] == pytest.approx([0.9, 0.6])
    for hand, box in zip(result.hands, result.boxes, strict=True):
        x, y = hand.landmarks[HandLandmark.MIDDLE_FINGER_MCP][:2]
        assert box.x < x < box.x + box.width and box.y < y < box.y + box.height
    backend, _ = joints(output)
    assert [box.score for box in backend.detect(FRAME, 0).boxes] == pytest.approx([0.9])


def test_keypoint_policy_drops_a_hand_and_its_box_before_the_cap():
    unsure = hand_keypoints(center=(0.25, 0.5), visibility=0.2)
    one_low = hand_keypoints(center=(0.75, 0.5))
    one_low[HandLandmark.PINKY_TIP, 2] = 0.1
    output = end_to_end([row(unsure, 0.9), row(one_low, 0.6)])
    for policy, scores in (("keep", [0.9]), ("mean", [0.6]), ("all", [])):
        backend, _ = joints(output, keypoint_policy=policy, min_keypoint_confidence=0.5)
        result = backend.detect(FRAME, 0)
        assert [box.score for box in result.boxes] == pytest.approx(scores), policy
        assert len(result.hands) == len(result.boxes)
    with pytest.raises(ValueError):
        joints(output, keypoint_policy="median")


def test_a_model_without_visibility_ignores_the_policy():
    metadata = {**HAND_METADATA, "kpt_shape": "[21, 2]"}
    keypoints = hand_keypoints()[:, :2]
    xy = to_input(keypoints)
    flat_row = np.concatenate([[*xy.min(axis=0), *xy.max(axis=0), 0.9, 0], xy.ravel()])
    backend, _ = joints(end_to_end([flat_row], 6 + 42), metadata, keypoint_policy="all")
    hand = backend.detect(FRAME, 0).hands[0]
    assert np.allclose([(p.x, p.y) for p in hand.landmarks], keypoints, atol=1e-5)


def test_scores_below_the_threshold_give_no_hands():
    backend, _ = joints(end_to_end([row(hand_keypoints(), 0.2)]), conf=0.25)
    result = backend.detect(FRAME, 0)
    assert result.hands == () and result.boxes == ()


def test_classic_layout_gives_the_same_hands():
    rows = [
        row(hand_keypoints(center=(0.3, 0.5)), 0.8),
        row(hand_keypoints(center=(0.7, 0.4)), 0.7),
    ]
    classic_hands = joints(classic(rows), max_hands=2)[0].detect(FRAME, 0)
    end_to_end_hands = joints(end_to_end(rows), max_hands=2)[0].detect(FRAME, 0)
    assert len(classic_hands.hands) == 2
    for a, b in zip(classic_hands.hands, end_to_end_hands.hands, strict=True):
        assert np.allclose(a.landmarks, b.landmarks, atol=1e-5) and a.handedness == b.handedness
    for a, b in zip(classic_hands.boxes, end_to_end_hands.boxes, strict=True):
        assert np.allclose(astuple(a)[:5], astuple(b)[:5], atol=1e-5)


def test_only_a_21_keypoint_pose_model_loads():
    for metadata in ({**HAND_METADATA, "kpt_shape": "[17, 3]"}, {"names": "{0: 'hand'}"}):
        model = FakeModel(metadata, end_to_end([], 6 + 51 if "kpt_shape" in metadata else 6))
        with pytest.raises(ValueError, match="21 keypoints"):
            JointsOnnxBackend("coco.onnx", open_model=lambda path, **_: model)
        assert model.closed


def test_timestamps_default_to_the_clock_and_never_decrease():
    backend, _ = joints(end_to_end([]), clock=lambda: 2.5)
    assert backend.detect(FRAME).timestamp_ms == 2500
    assert backend.detect(FRAME, 2000).timestamp_ms == 2501


def test_close_is_idempotent_and_detect_after_close_fails():
    backend, model = joints(end_to_end([]))
    with backend:
        backend.detect(FRAME, 0)
    assert model.closed
    backend.close()
    with pytest.raises(RuntimeError):
        backend.detect(FRAME, 1)


def test_options_reach_the_model_opener():
    seen = {}

    def open_model(path, **options):
        seen.update(options, path=path)
        return FakeModel(HAND_METADATA, end_to_end([]))

    options = {"provider": "coreml", "threads": 2, "input_hw": [480, 640]}
    JointsOnnxBackend("x.onnx", open_model=open_model, **options)
    assert seen == {**options, "path": "x.onnx", "input_hw": (480, 640)}


def test_flat_world_falls_back_to_the_box_when_the_palm_is_degenerate():
    points = hand_keypoints()[:, :2]
    points[HandLandmark.PINKY_MCP] = points[HandLandmark.INDEX_FINGER_MCP]
    box = HandBox(0.3, 0.2, 0.3, 0.6)  # 0.6 image heights is the longer side.
    world = np.array(flat_world_landmarks(points, ASPECT, box))
    image = points * [ASPECT, 1]
    image -= image.mean(axis=0)
    assert np.allclose(world[:, :2], image * (HAND_BOX_SIDE_M / 0.6))
    assert not np.array(flat_world_landmarks(np.zeros((21, 2)), ASPECT)).any()


def test_flat_world_does_not_depend_on_the_frame_shape():
    points = hand_keypoints()[:, :2]
    wide = points.copy()
    wide[:, 0] = 0.5 + (points[:, 0] - 0.5) * ASPECT / (16 / 9)
    assert np.allclose(flat_world_landmarks(points, ASPECT), flat_world_landmarks(wide, 16 / 9))


def test_handedness_of_a_flat_hand_with_no_palm_is_left():
    assert palm_facing_handedness(flat_world_landmarks(np.zeros((21, 2)), 1.0)) == "Left"


# The HaGRID authors' detector lists the classes in its own order.
GESTURE_METADATA = {
    "names": "{0: 'grabbing', 1: 'fist', 2: 'palm', 3: 'no_gesture'}",
    "imgsz": "[640, 640]",
}


def gestures(rows, **options):
    model = FakeModel(GESTURE_METADATA, end_to_end(rows, 6))
    return GesturesOnnxBackend("g.onnx", open_model=lambda path, **_: model, **options), model


def box_row(x, y, score, label):
    (x1, y1), (x2, y2) = to_input([x, y]), to_input([x + 0.2, y + 0.3])
    return [x1, y1, x2, y2, score, label]


def test_gesture_boxes_carry_the_models_own_class_names():
    backend, _ = gestures([box_row(0.1, 0.2, 0.8, 2), box_row(0.6, 0.2, 0.7, 3)], max_hands=2)
    result = backend.detect(FRAME, 5)
    assert result.hands == () and backend.names == ("grabbing", "fist", "palm", "no_gesture")
    labelled = [(box.label, round(box.score, 3)) for box in result.boxes]
    assert labelled == [("palm", 0.8), ("no_gesture", 0.7)]
    box = result.boxes[0]
    assert np.allclose([box.x, box.y, box.width, box.height], [0.1, 0.2, 0.2, 0.3], atol=1e-5)


def test_gesture_backend_reports_one_box_per_hand_and_caps_them():
    rows = [box_row(0.1, 0.2, 0.9, 1), box_row(0.1, 0.2, 0.5, 2), box_row(0.6, 0.2, 0.4, 2)]
    for max_hands, labels in ((1, ["fist"]), (3, ["fist", "palm"])):
        backend, _ = gestures(rows, max_hands=max_hands)
        assert [box.label for box in backend.detect(FRAME, 0).boxes] == labels


def test_hand_detector_mode_drops_the_labels():
    backend, _ = gestures([box_row(0.1, 0.2, 0.9, 0)], class_labels=False)
    assert [box.label for box in backend.detect(FRAME, 0).boxes] == [None]


def test_gesture_backend_close():
    backend, model = gestures([])
    backend.close()
    backend.close()
    assert model.closed
    with pytest.raises(RuntimeError):
        backend.detect(FRAME, 0)


def test_joints_below_the_tip_confidence_are_passed_on_as_uncertain():
    keypoints = hand_keypoints()
    keypoints[HandLandmark.THUMB_TIP, 2] = 0.8
    keypoints[HandLandmark.INDEX_FINGER_TIP, 2] = 0.995
    output = end_to_end([row(keypoints, 0.9)])
    assert joints(output)[0].detect(FRAME, 0).hands[0].uncertain_landmarks == frozenset()
    backend, _ = joints(output, min_tip_confidence=0.99)
    assert backend.detect(FRAME, 0).hands[0].uncertain_landmarks == {HandLandmark.THUMB_TIP}
