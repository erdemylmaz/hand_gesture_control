import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.images import report as R
from benchmarks.images import score as S
from benchmarks.images.cache import Prediction, PredictionCache
from benchmarks.images.gt import image_gt

CLASSES = ["like", "fist", "no_gesture"]
POSES = ["UNKNOWN", "THUMBS_UP", "FIST"]
MAPPING = {"like": "THUMBS_UP", "fist": "FIST"}


def joints_in(box):
    """21 joints spread over a normalized [x, y, w, h] box's middle."""
    x, y, w, h = box
    t = np.linspace(0.2, 0.8, 21)
    return np.stack([x + w * t, y + h * t[::-1]], 1)


def ground_truth():
    a = {"bboxes": [[0.1, 0.1, 0.2, 0.2]], "labels": ["like"], "user_id": "u1",
         "hand_landmarks": [joints_in([0.1, 0.1, 0.2, 0.2]).tolist()]}
    b = {"bboxes": [[0.5, 0.5, 0.05, 0.05], [0.1, 0.5, 0.2, 0.2]], "labels": ["fist", "no_gesture"], "user_id": "u2",
         "hand_landmarks": [[], joints_in([0.1, 0.5, 0.2, 0.2]).tolist()]}
    return [image_gt("a", "like", a, 1000, 500), image_gt("b", "fist", b, 1000, 500)]


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def gesture_preds():
    # Image a: the like hand found as "like" (0.9) and a far FP (0.2).
    # Image b: the small fist missed; the no_gesture hand found but called "fist" (0.6).
    return [
        Prediction(boxes=[xyxy([0.1, 0.1, 0.2, 0.2]), [0.7, 0.0, 0.9, 0.2]], scores=[0.9, 0.2], classes=[0, 1]),
        Prediction(boxes=[xyxy([0.1, 0.5, 0.2, 0.2])], scores=[0.6], classes=[1]),
    ]


def test_detection_block_counts_and_ap():
    by_conf, ap = S.detection_block(ground_truth(), gesture_preds(), CLASSES, None, [0.1, 0.5, 0.7], True)
    low = by_conf["conf_0.1"]["by_iou"]["iou_0.5"]
    assert (low["tp"], low["fp"], low["fn"]) == (2, 1, 1)
    high = by_conf["conf_0.7"]["by_iou"]["iou_0.5"]
    assert (high["tp"], high["fp"], high["fn"]) == (1, 0, 2)
    # The missed fist is the only small hand (size 0.05).
    assert low["by_size"]["small"]["fn"] == 1 and low["by_size"]["small"]["tp"] == 0
    recall = by_conf["conf_0.5"]["recall_by_class_iou_0.5"]
    assert recall["like"]["recall"] == 1 and recall["fist"]["recall"] == 0 and recall["no_gesture"]["recall"] == 1
    # Ranked TP (0.9), TP (0.6), FP (0.2) over 3 hands: precision 1 up to recall 2/3.
    assert ap["ap50"] == pytest.approx(67 / 101)
    assert ap["oracle_best_f1_iou_0.5"]["f1"] == pytest.approx(0.8)


def test_class_and_pose_blocks():
    gts, preds = ground_truth(), gesture_preds()
    found = S.associate(gts, preds, None, 0.25)
    assert [f.tolist() for f in found] == [[0], [-1, 0]]
    labels = [[CLASSES[c] for c in p.classes] for p in preds]
    cls = S.class_block(gts, found, labels, CLASSES)
    assert cls["found_hands"] == 2 and cls["accuracy_of_found_hands"] == 0.5
    assert cls["per_class"]["fist"]["end_to_end_recall"] == 0
    poses = [[MAPPING.get(label, "UNKNOWN") for label in ls] for ls in labels]
    block = S.pose_block(gts, found, poses, POSES, MAPPING, CLASSES)
    assert block["class_to_pose"]["like"]["THUMBS_UP"] == 1
    assert block["class_to_pose"]["fist"]["not_detected"] == 1
    assert block["class_to_pose"]["no_gesture"]["FIST"] == 1
    assert block["mapped_hands"] == 2 and block["mapped_found"] == 1
    assert block["pose_accuracy_of_found_mapped_hands"] == 1.0 and block["pose_end_to_end_of_mapped_hands"] == 0.5
    assert block["action_pose_rate_of_found_unmapped_hands"] == 1.0


def test_joint_block_and_padded_joint_boxes():
    gts = ground_truth()
    offset = np.array([0.01, 0.0])  # 10 px in a 1000 px wide image
    preds = [
        Prediction(boxes=np.zeros((1, 4)), keypoints=[joints_in([0.1, 0.1, 0.2, 0.2]) + offset]),
        Prediction(boxes=np.zeros((1, 4)), keypoints=[joints_in([0.1, 0.5, 0.2, 0.2])]),
    ]
    # Joints span 60% of the box; padding by 1/3 of that extent on each side rebuilds the box.
    boxes = S.boxes_of(preds[1], (1 / 3, 1 / 3))
    assert boxes[0].tolist() == pytest.approx(xyxy([0.1, 0.5, 0.2, 0.2]))
    found = S.associate(gts, preds, (1 / 3, 1 / 3), None)
    block = S.joint_block(gts, preds, found)
    assert block["labelled_hands"] == 2 and block["found_labelled_hands"] == 2
    # Hand size sqrt(200 px * 100 px); image a's joints are 10 px off, image b's exact.
    assert block["overall"]["nme_mean"] == pytest.approx((10 / np.sqrt(200 * 100)) / 2)
    assert "not accuracy" in block["note"]


def test_cache_round_trip(tmp_path):
    preds = gesture_preds() + [Prediction(boxes=np.zeros((0, 4)), scores=[], classes=[])]
    cache = PredictionCache(["a", "b", "c"], np.array([10, 20, 30]), np.array([5, 6, 7]), np.array([0.1, 0.2, 0.3]),
                            preds, {"kind": "gestures", "names": CLASSES})
    path = str(tmp_path / "c.npz")
    cache.save(path)
    back = PredictionCache.load(path)
    assert back.ids == ["a", "b", "c"] and back.names == CLASSES
    assert [len(p.boxes) for p in back.predictions] == [2, 1, 0]
    assert back.predictions[0].scores.tolist() == pytest.approx([0.9, 0.2])
    assert back.predictions[1].classes.tolist() == [1]


def test_score_model_and_report_render(tmp_path):
    gts = ground_truth()
    cache = PredictionCache(["a", "b"], np.array([1000, 1000]), np.array([500, 500]), np.array([0.01, 0.02]),
                            gesture_preds(), {"kind": "gestures", "names": CLASSES})
    results = S.score_model(gts, [("score", cache)], "gestures", CLASSES, POSES, MAPPING)
    assert results["default_operating_point"] == "score@conf_0.25"
    # Class-aware: the like hand is found as like (AP 1), the fist is missed (AP 0), the
    # no_gesture hand is found only as "fist" (AP 0 for no_gesture).
    assert results["class_aware_map"]["map50"] == pytest.approx(1 / 3)
    assert results["united_two_hand_ground_truth"]["hands_or_unions"] == 3  # no two-handed gesture here
    json.dumps(results, allow_nan=False)  # JSON-safe
    doc = {"model": {"model": "gestures-x", "kind": "gestures"}, "protocol": {"size_edges": [0.1, 0.15]},
           "data": {"split": "test", "manifest_version": 1, "images": 2, "hands": 3, "hands_with_landmarks": 2,
                    "users": 2}, "results": results}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(doc))
    text = R.detection_table([doc]) + R.size_table([doc]) + R.class_recall_table([doc]) + R.pose_table(
        doc, "poses_via_gesture_map")
    assert "gestures-x score@conf_0.25 (app default threshold)" in text and "| like | 1 | THUMBS_UP |" in text


def thumbs_up_world():
    """Flat world joints (metres) of a thumbs-up: four fingers curled, thumb pointing up."""
    from src.vision.detector import HandLandmark as L

    w = np.zeros((21, 3))
    w[L.WRIST] = (0, 0, 0)
    for mcp, pip, dip, tip, x in ((5, 6, 7, 8, 0.02), (9, 10, 11, 12, 0.0), (13, 14, 15, 16, -0.02), (17, 18, 19, 20, -0.04)):
        w[mcp] = (x, -0.08, 0)
        w[pip] = (x, -0.11, 0)
        w[dip] = (x, -0.09, 0)  # folds back toward the palm
        w[tip] = (x, -0.065, 0)
    w[L.THUMB_CMC] = (0.03, -0.03, 0)
    w[L.THUMB_MCP] = (0.05, -0.07, 0)
    w[L.THUMB_IP] = (0.055, -0.11, 0)
    w[L.THUMB_TIP] = (0.06, -0.15, 0)
    return w


def test_joints_model_scores_end_to_end_with_rules_and_the_delivered_classifier(tmp_path):
    """A `joints` model (box, score, 21 keypoints, flat world joints) through score_model and the report."""
    from src.vision.classifier import Pose
    from src.vision.gesture_map import HAGRID_CLASSES, POSE_BY_LABEL

    gts = ground_truth()
    kp_a = joints_in([0.1, 0.1, 0.2, 0.2])
    kp_b = joints_in([0.1, 0.5, 0.2, 0.2])
    preds = [
        Prediction(boxes=[xyxy([0.1, 0.1, 0.2, 0.2])], scores=[0.9], keypoints=[kp_a], world=[thumbs_up_world()],
                   handedness=("Left",)),
        Prediction(boxes=[xyxy([0.1, 0.5, 0.2, 0.2]), [0.6, 0.0, 0.7, 0.1]], scores=[0.8, 0.3],
                   keypoints=[kp_b, kp_b], world=[thumbs_up_world(), thumbs_up_world()], handedness=("Left", "Left")),
    ]
    cache = PredictionCache(["a", "b"], np.array([1000, 1000]), np.array([500, 500]), np.array([0.01, 0.02]),
                            preds, {"kind": "joints", "names": ["hand"]})
    path = tmp_path / "joints.npz"
    cache.save(str(path))
    cache = PredictionCache.load(str(path))
    npz = Path(__file__).resolve().parents[1] / "models" / "joint_classifier.npz"
    results = S.score_model(gts, [("score", cache)], "joints", HAGRID_CLASSES, [p.name for p in Pose],
                            {k: v.name for k, v in POSE_BY_LABEL.items()}, str(npz) if npz.is_file() else None)
    json.dumps(results, allow_nan=False)
    op = results["operating_points"]["score@conf_0.25"]["by_iou"]["iou_0.5"]
    assert (op["tp"], op["fp"], op["fn"]) == (2, 1, 1)
    rules = results["poses_rule_classifier"]["class_to_pose"]
    assert rules["like"]["THUMBS_UP"] == 1 and rules["fist"]["not_detected"] == 1
    agreement = results["joint_agreement_with_mediapipe_labels"]
    assert agreement["found_labelled_hands"] == 2 and agreement["overall"]["nme_mean"] == pytest.approx(0)
    if npz.is_file():
        found = results["joint_classifier"]["classes_of_found_hands"]["found_hands"]
        assert found == 2
    doc = {"model": {"model": "joints-x", "kind": "joints"}, "protocol": {"size_edges": [0.1, 0.15]},
           "data": {}, "results": results}
    text = R.joint_table([doc]) + R.pose_table(doc, "poses_rule_classifier") + R.size_table([doc])
    assert "| joints-x | 2/2 |" in text and "| like | 1 | THUMBS_UP |" in text


def test_delivered_classifier_matches_its_result_file():
    root = Path(__file__).resolve().parents[1]
    npz, result = root / "models" / "joint_classifier.npz", root / "benchmarks" / "results" / "joint_classifier.json"
    if not (npz.is_file() and result.is_file()):
        pytest.skip("classifier not delivered")
    import hashlib

    from src.vision.gesture_map import HAGRID_CLASSES
    from src.vision.joint_classifier import JointMlp

    doc = json.loads(result.read_text())
    assert hashlib.sha256(npz.read_bytes()).hexdigest() == doc["export"]["sha256"]
    mlp = JointMlp.load(npz)
    assert list(mlp.classes) == doc["classes"] and set(mlp.classes) == set(HAGRID_CLASSES)
    assert "MediaPipe" in doc["inputs"]


def test_box_shape_ceiling_by_hand():
    """Joints spanning exactly a 0.1 x 0.1 box, pad 0: IoU 1 with that box, 0.25 with a 0.2 x 0.2 box."""
    from dataclasses import replace

    from benchmarks.images.gt import ImageGT

    points = np.array([[0.1, 0.1], [0.2, 0.2]] + [[0.15, 0.15]] * 19)
    exact = ImageGT(id="x", gesture="like", user_id="u", boxes=np.array([[0.1, 0.1, 0.2, 0.2]]), labels=("like",),
                    landmarks=points[None], width=100, height=100)
    loose = replace(exact, boxes=np.array([[0.1, 0.1, 0.3, 0.3]]))
    out = S.box_shape_ceiling([exact, loose], (0.0, 0.0))
    assert out["hands"] == 2 and out["mean_iou"] == pytest.approx((1 + 0.25) / 2)
    assert out["share_at_or_above"] == {"iou_0.3": 0.5, "iou_0.5": 0.5, "iou_0.75": 0.5}
