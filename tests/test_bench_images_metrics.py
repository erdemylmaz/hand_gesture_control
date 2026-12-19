import math

import numpy as np
import pytest

from benchmarks.images import metrics as m


def test_box_iou_by_hand_and_axis_scaling():
    a = np.array([[0, 0, 2, 2]])
    b = np.array([[1, 1, 3, 3], [5, 5, 6, 6]])
    iou = m.box_iou(a, b)
    assert iou.shape == (1, 2)
    assert iou[0, 0] == pytest.approx(1 / 7) and iou[0, 1] == 0
    # Scaling x and y differently (pixels vs normalized) leaves IoU unchanged.
    scale = np.array([16 / 9, 1, 16 / 9, 1])
    assert m.box_iou(a * scale, b * scale)[0, 0] == pytest.approx(1 / 7)


def test_xywh_and_size_buckets():
    assert m.xywh_to_xyxy([[0.1, 0.2, 0.3, 0.4]])[0].tolist() == pytest.approx([0.1, 0.2, 0.4, 0.6])
    sizes = np.array([0.05, 0.10, 0.12, 0.15, 0.2])
    assert m.size_bucket(sizes).tolist() == [0, 1, 1, 2, 2]
    assert m.box_size([[0, 0, 0.04, 0.25]])[0] == pytest.approx(0.1)


def test_landmark_box_pads_each_axis_by_its_extent_and_clips():
    pts = np.zeros((1, 21, 2))
    pts[0, :, 0] = np.linspace(0.2, 0.4, 21)
    pts[0, :, 1] = np.linspace(0.55, 0.95, 21)
    box = m.landmark_box(pts, pad=(0.1, 0.25))
    # x: 0.2 - 0.02, 0.4 + 0.02; y: 0.55 - 0.1, 0.95 + 0.1 clipped to 1.
    assert box[0].tolist() == pytest.approx([0.18, 0.45, 0.42, 1.0])


def test_match_takes_best_score_first_like_coco():
    gt = np.array([[0, 0, 1, 1]])
    pred = np.array([[0, 0, 1, 0.5], [0, 0, 1, 0.9]])  # IoU 0.5 and 0.9
    scored = m.match(pred, gt, 0.5, scores=np.array([0.9, 0.8]))
    assert scored.pred_to_gt.tolist() == [0, -1] and scored.gt_to_pred.tolist() == [0]
    assert scored.iou[0] == pytest.approx(0.5)
    # Without scores every prediction ties and the larger IoU wins.
    unscored = m.match(pred, gt, 0.5)
    assert unscored.pred_to_gt.tolist() == [-1, 0]
    # Below the threshold nothing matches.
    assert m.match(pred[:1], gt, 0.51).pred_to_gt.tolist() == [-1]


def test_match_each_prediction_takes_its_best_free_box():
    gt = np.array([[0, 0, 1, 1], [0.2, 0, 1.2, 1]])
    pred = np.array([[0.05, 0, 1.05, 1], [0, 0, 1, 1]])
    res = m.match(pred, gt, 0.5, scores=np.array([0.9, 0.5]))
    # The first prediction takes box 0 (IoU 0.905 vs 0.739). The second overlaps box 0
    # perfectly but it is taken, so it gets box 1 (IoU 0.667).
    assert res.pred_to_gt.tolist() == [0, 1]
    assert res.iou.tolist() == pytest.approx([0.95 / 1.05, 0.8 / 1.2])
    assert m.match(np.zeros((0, 4)), gt, 0.5).gt_to_pred.tolist() == [-1, -1]


def test_prf_by_hand():
    out = m.prf(3, 1, 2)
    assert out["precision"] == 0.75 and out["recall"] == 0.6 and out["f1"] == pytest.approx(6 / 9)
    empty = m.prf(0, 0, 0)
    assert math.isnan(empty["precision"]) and math.isnan(empty["recall"]) and math.isnan(empty["f1"])


def test_average_precision_101_point_by_hand():
    # Ranked: TP, FP, TP with 2 ground-truth boxes. Recall 0.5, 0.5, 1; precision 1, 1/2, 2/3.
    # Envelope: 1 up to recall 0.5 (51 sample points), 2/3 above (50 points).
    ap = m.average_precision(np.array([0.9, 0.8, 0.7]), np.array([1, 0, 1]), 2)
    assert ap == pytest.approx((51 + 50 * 2 / 3) / 101)
    assert m.average_precision(np.array([0.9]), np.array([1]), 4) == pytest.approx(26 / 101)
    assert m.average_precision(np.zeros(0), np.zeros(0, bool), 3) == 0.0
    assert math.isnan(m.average_precision(np.zeros(0), np.zeros(0, bool), 0))


def test_matched_set_counts_by_conf_size_and_group():
    # Image 0: one small hand (size 0.08) found at score 0.9, one large FP at 0.3.
    # Image 1: one large hand (size 0.2) found at 0.4; one medium hand missed.
    gt = [np.array([[0.0, 0.0, 0.08, 0.08]]), np.array([[0.5, 0.5, 0.7, 0.7], [0.0, 0.0, 0.12, 0.12]])]
    pred = [np.array([[0.0, 0.0, 0.08, 0.08], [0.3, 0.3, 0.5, 0.5]]), np.array([[0.5, 0.5, 0.7, 0.7]])]
    scores = [np.array([0.9, 0.3]), np.array([0.4])]
    groups = [np.array([2]), np.array([0, 1])]
    ms = m.match_set(gt, pred, 0.5, scores, groups)
    all_ = ms.at(None)
    assert (all_["overall"]["tp"], all_["overall"]["fp"], all_["overall"]["fn"]) == (2, 1, 1)
    small, medium, large = all_["by_size"]
    assert (small["tp"], small["fp"], small["fn"]) == (1, 0, 0)
    assert (medium["tp"], medium["fp"], medium["fn"]) == (0, 0, 1)
    assert (large["tp"], large["fp"], large["fn"]) == (1, 1, 0)
    high = ms.at(0.5)["overall"]
    assert (high["tp"], high["fp"], high["fn"]) == (1, 0, 2)
    rec = ms.recall_by_group(3, conf=0.35)
    assert [(r["n"], r["tp"]) for r in rec] == [(1, 1), (1, 0), (1, 1)]


def test_matched_set_ap_matches_direct_computation():
    gt = [np.array([[0.0, 0.0, 0.08, 0.08]]), np.array([[0.5, 0.5, 0.7, 0.7], [0.0, 0.0, 0.12, 0.12]])]
    pred = [np.array([[0.0, 0.0, 0.08, 0.08], [0.3, 0.3, 0.5, 0.5]]), np.array([[0.5, 0.5, 0.7, 0.7]])]
    scores = [np.array([0.9, 0.3]), np.array([0.4])]
    ms = m.match_set(gt, pred, 0.5, scores)
    # Ranked 0.9 TP, 0.4 TP, 0.3 FP over 3 boxes: precision 1 up to recall 2/3.
    assert ms.average_precision() == pytest.approx(m.average_precision(np.array([0.9, 0.4, 0.3]), np.array([1, 1, 0]), 3))
    assert ms.average_precision() == pytest.approx(67 / 101)


def test_threshold_after_matching_equals_matching_after_threshold():
    rng = np.random.default_rng(1)
    for _ in range(50):
        gts, preds, scores = [], [], []
        for _ in range(5):
            g = rng.uniform(0, 0.6, (rng.integers(0, 4), 2))
            gts.append(np.concatenate([g, g + rng.uniform(0.05, 0.3, g.shape)], 1))
            p = rng.uniform(0, 0.6, (rng.integers(0, 6), 2))
            preds.append(np.concatenate([p, p + rng.uniform(0.05, 0.3, p.shape)], 1))
            scores.append(rng.uniform(0, 1, len(p)))
        ms = m.match_set(gts, preds, 0.3, scores)
        for t in (0.2, 0.5, 0.8):
            keep = [s >= t for s in scores]
            direct = m.match_set(gts, [p[k] for p, k in zip(preds, keep)], 0.3, [s[k] for s, k in zip(scores, keep)])
            a, b = ms.at(t)["overall"], direct.at(None)["overall"]
            assert (a["tp"], a["fp"], a["fn"]) == (b["tp"], b["fp"], b["fn"])


def test_class_aware_map():
    gt_boxes = [np.array([[0, 0, 0.2, 0.2], [0.5, 0.5, 0.7, 0.7]])]
    gt_classes = [np.array([0, 1])]
    pred_boxes = [np.array([[0, 0, 0.2, 0.2], [0.5, 0.5, 0.7, 0.7]])]
    pred_scores = [np.array([0.9, 0.8])]
    pred_classes = [np.array([0, 0])]  # The second hand is found but called class 0.
    mean, per_class = m.class_aware_map(gt_boxes, gt_classes, pred_boxes, pred_scores, pred_classes, 3, 0.5)
    assert per_class[0] == pytest.approx(1.0) and per_class[1] == 0.0 and math.isnan(per_class[2])
    assert mean == pytest.approx(0.5)


def test_classification_metrics_by_hand():
    out = m.classification_metrics(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 1]), 3)
    assert out["confusion"].tolist() == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]
    assert out["accuracy"] == 0.5
    assert out["f1"][0] == pytest.approx(2 / 3) and out["f1"][1] == pytest.approx(0.5) and out["f1"][2] == 0
    assert math.isnan(out["precision"][2]) and out["recall"][2] == 0
    assert out["macro_f1"] == pytest.approx((2 / 3 + 0.5 + 0) / 3)
    with pytest.raises(ValueError):
        m.confusion_matrix(np.array([3]), np.array([0]), 3, 3)


def test_joint_errors_use_pixels_and_hand_size():
    gt = np.full((1, 21, 2), 0.5)
    pred = gt.copy()
    pred[0, :, 0] += 0.007  # 7 px in a 1000 px wide image
    pred[0, 0, 1] += 0.03  # wrist also 15 px down in a 500 px high image
    errors = m.joint_errors(pred, gt, np.array([1000]), np.array([500]), np.array([100.0]))
    assert errors[0, 1] == pytest.approx(0.07)
    assert errors[0, 0] == pytest.approx(math.hypot(7, 15) / 100)
    summary = m.agreement_summary(errors)
    assert summary["hands"] == 1
    assert summary["pck"]["0.05"] == 0 and summary["pck"]["0.1"] == pytest.approx(20 / 21)
    assert summary["pck"]["0.2"] == 1
    assert summary["nme_mean"] == pytest.approx((20 * 0.07 + math.hypot(7, 15) / 100) / 21)
    assert m.agreement_summary(np.zeros((0, 21)))["hands"] == 0
