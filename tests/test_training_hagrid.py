"""training.hagrid: annotation parsing and YOLO label lines."""

from __future__ import annotations

import json

import pytest

from src.vision.gesture_map import HAGRID_CLASSES
from training import hagrid

LANDMARKS = [[0.30 + 0.01 * i, 0.40 + 0.005 * i] for i in range(21)]


def _annotation(**overrides):
    annotation = {
        "bboxes": [[0.25, 0.35, 0.2, 0.1], [0.6, 0.7, 0.1, 0.1]],
        "labels": ["call", "no_gesture"],
        "united_bbox": None,
        "united_label": None,
        "user_id": "u1",
        "hand_landmarks": [LANDMARKS, []],
        "meta": {},
    }
    annotation.update(overrides)
    return annotation


def test_class_order_matches_the_app():
    assert hagrid.HAGRID_CLASSES == HAGRID_CLASSES
    assert len(hagrid.HAGRID_CLASSES) == 34 and hagrid.CLASS_INDEX["no_gesture"] == 33


def test_hands_keeps_hands_without_landmarks():
    hands = hagrid.hands(_annotation())
    assert [h.label for h in hands] == ["call", "no_gesture"]
    assert hands[0].landmarks is not None and len(hands[0].landmarks) == 21
    assert hands[1].landmarks is None


def test_hands_rejects_misaligned_lists():
    with pytest.raises(ValueError):
        hagrid.hands(_annotation(labels=["call"]))


def test_yolo_box_converts_and_clips():
    assert hagrid.yolo_box((0.25, 0.35, 0.2, 0.1)) == pytest.approx((0.35, 0.40, 0.2, 0.1))
    cx, cy, w, h = hagrid.yolo_box((0.9, -0.1, 0.2, 0.3))  # sticks out right and top
    assert (cx, cy, w, h) == pytest.approx((0.95, 0.1, 0.1, 0.2))


def test_joints_line_layout_and_visibility():
    hands = hagrid.hands(_annotation())
    fields = hagrid.joints_line(hands[0]).split()
    assert len(fields) == 1 + 4 + 21 * 3
    assert fields[0] == "0"
    keypoints = [float(v) for v in fields[5:]]
    assert keypoints[0:3] == pytest.approx([0.30, 0.40, 2])
    assert all(keypoints[i] == 2 for i in range(2, 63, 3))
    empty = [float(v) for v in hagrid.joints_line(hands[1]).split()[5:]]
    assert empty == [0.0] * 63  # kept as a box, keypoints not labelled


def test_joint_outside_the_image_is_unlabelled():
    points = [list(p) for p in LANDMARKS]
    points[4] = [1.02, 0.5]
    hand = hagrid.hands(_annotation(hand_landmarks=[points, []]))[0]
    keypoints = [float(v) for v in hagrid.joints_line(hand).split()[5:]]
    assert keypoints[12:15] == [0.0, 0.0, 0.0]
    assert keypoints[15:18] == pytest.approx([points[5][0], points[5][1], 2])


def test_gesture_and_hand_lines():
    hands = hagrid.hands(_annotation())
    assert hagrid.gesture_line(hands[0]).split()[0] == str(HAGRID_CLASSES.index("call"))
    assert hagrid.gesture_line(hands[1]).split()[0] == "33"
    assert hagrid.hand_line(hands[1]).split()[0] == "0"
    assert len(hagrid.hand_line(hands[1]).split()) == 5


def test_annotation_files_skip_checkpoint_copies(tmp_path):
    for split in hagrid.SPLITS:
        (tmp_path / split / ".ipynb_checkpoints").mkdir(parents=True)
        (tmp_path / split / "call.json").write_text(json.dumps({f"{split}-a": _annotation()}))
        (tmp_path / split / ".ipynb_checkpoints" / "call-checkpoint.json").write_text("{}")
        (tmp_path / split / "notes.txt").write_text("x")
    files = list(hagrid.annotation_files(str(tmp_path)))
    assert [(s, g) for s, g, _ in files] == [("train", "call"), ("val", "call"), ("test", "call")]
    index = hagrid.load_index(str(tmp_path))
    assert {r["id"] for r in index} == {"train-a", "val-a", "test-a"}
    found = hagrid.load_annotations(str(tmp_path), ["val-a", "missing"])
    assert list(found) == ["val-a"]


def test_zip_name():
    assert hagrid.zip_name("call", "abc") == "HaGRIDv2_dataset_512/call/abc.jpg"
