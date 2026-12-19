"""Score cached predictions against the ground truth: the content of one result JSON.

Operating points: MediaPipe has one cache per `min_hand_detection_confidence` (no scores);
a scored ONNX model has one cache at a very low threshold and its operating points are
score thresholds on it (`CONF_SWEEP`). The app's own default is the "default" point:
0.5 for MediaPipe, 0.25 for the ONNX backends (`models/backends.json`). Thresholds are
never chosen on the test images; the best-F1 threshold is reported as an oracle only.

Hand detection counts every annotated hand, `no_gesture` hands included. Gesture, pose
and joint results use the hands found at `ASSOC_IOU` (0.3, lenient because a box built
from joints is shaped differently from an annotated box; see the padding sensitivity).

Joint results compare with HaGRID's joint labels, which MediaPipe generated. They measure
agreement with MediaPipe, not accuracy, and are named so everywhere.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from benchmarks.images import metrics as M
from benchmarks.images.cache import Prediction, PredictionCache
from benchmarks.images.gt import ImageGT, united_view

ASSOC_IOU = 0.3
CONF_SWEEP: tuple[float, ...] = (0.1, 0.25, 0.5, 0.7)
DEFAULT_CONF = 0.25  # The ONNX backends' default (models/backends.json).
MEDIAPIPE_DEFAULT_DETECTION = 0.5  # The app's min_detection_confidence.
# Joint box padding (fraction of the joint extent per side, x then y), fitted on the TRAIN
# split's annotations by maximizing the mean IoU between the box around HaGRID's own joints
# and HaGRID's box (mean IoU 0.787 at (0.16, 0.10) over 983,991 train hands); frozen here.
LANDMARK_PAD: tuple[float, float] = (0.16, 0.10)
PAD_SWEEP: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3)
NOT_DETECTED = "not_detected"


def _clean(value):
    """JSON-safe copy: NaN/inf become None, numpy types become Python types."""
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, np.integer):
        return int(value)
    return value


def boxes_of(pred: Prediction, pad: tuple[float, float] | None) -> np.ndarray:
    """A prediction's boxes; for a joints-only model (MediaPipe), the padded joint box."""
    if pad is None:
        return pred.boxes
    if pred.keypoints is None or len(pred.keypoints) == 0:
        return np.zeros((0, 4))
    return M.landmark_box(pred.keypoints, pad)


def _iou_key(t: float) -> str:
    return f"iou_{t:g}"


def detection_block(
    gts: Sequence[ImageGT],
    preds: Sequence[Prediction],
    classes: Sequence[str],
    pad: tuple[float, float] | None,
    confs: Sequence[float | None],
    scored: bool,
) -> tuple[dict, dict]:
    """P/R/F1 per IoU threshold and conf, by size; recall per class at IoU 0.5; AP if scored."""
    gt_boxes = [g.boxes for g in gts]
    pred_boxes = [boxes_of(p, pad) for p in preds]
    scores = [p.scores for p in preds] if scored else None
    index = {c: i for i, c in enumerate(classes)}
    groups = [np.array([index[label] for label in g.labels], np.int64) for g in gts]
    by_conf: dict = {}
    ap: dict = {}
    for t in M.IOU_THRESHOLDS:
        ms = M.match_set(gt_boxes, pred_boxes, t, scores, groups)
        for conf in confs:
            key = "all" if conf is None else f"conf_{conf:g}"
            entry = by_conf.setdefault(key, {"conf": conf, "by_iou": {}})
            result = ms.at(conf)
            entry["by_iou"][_iou_key(t)] = {
                **result["overall"],
                "by_size": {name: r for name, r in zip(M.SIZE_NAMES, result["by_size"], strict=True)},
            }
            if t == 0.5:
                entry["recall_by_class_iou_0.5"] = {
                    c: r for c, r in zip(classes, ms.recall_by_group(len(classes), conf), strict=True) if r["n"]
                }
    if scored:
        aps = {}
        for t in M.COCO_IOU_THRESHOLDS:
            aps[t] = M.match_set(gt_boxes, pred_boxes, t, scores).average_precision()
        ap = {"ap50": aps[0.5], "ap75": aps[0.75], "ap50_95": float(np.mean(list(aps.values()))),
              "definition": "hand-agnostic COCO 101-point AP over all test hands, detections at score >= 0.001, "
                            "at most 100 per image"}
        # Oracle: the threshold with the best F1 at IoU 0.5, chosen ON THE TEST SET (optimistic).
        ms = M.match_set(gt_boxes, pred_boxes, 0.5, scores)
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
        f1s = [(ms.at(float(c))["overall"]["f1"], float(c)) for c in grid]
        best_f1, best_conf = max((f, c) for f, c in f1s if not math.isnan(f))
        ap["oracle_best_f1_iou_0.5"] = {"conf": best_conf, **ms.at(best_conf)["overall"],
                                        "note": "threshold chosen on the test set; optimistic, for reference only"}
    return by_conf, ap


def class_map_block(gts: Sequence[ImageGT], preds: Sequence[Prediction], names: Sequence[str],
                    classes: Sequence[str]) -> dict:
    """Class-aware mAP: a detection counts only for a hand of its own class (COCO 101-point)."""
    index = {c: i for i, c in enumerate(classes)}
    gt_boxes = [g.boxes for g in gts]
    gt_cls = [np.array([index[label] for label in g.labels], np.int64) for g in gts]
    pred_cls = [np.array([index[names[c]] for c in p.classes], np.int64) for p in preds]
    pred_boxes = [p.boxes for p in preds]
    scores = [p.scores for p in preds]
    by_iou, per_class50 = {}, []
    for t in M.COCO_IOU_THRESHOLDS:
        mean, per_class = M.class_aware_map(gt_boxes, gt_cls, pred_boxes, scores, pred_cls, len(classes), t)
        by_iou[t] = mean
        if t == 0.5:
            per_class50 = per_class
    return {
        "map50": by_iou[0.5],
        "map50_95": float(np.mean(list(by_iou.values()))),
        "ap50_by_class": {c: a for c, a in zip(classes, per_class50, strict=True) if not math.isnan(a)},
        "definition": "mean over classes with ground truth of COCO 101-point AP; detections after the app "
                      "backend's class-agnostic NMS",
    }


def box_shape_ceiling(gts: Sequence[ImageGT], pad: tuple[float, float]) -> dict:
    """How well a padded joint box can match HaGRID's box at all: HaGRID's own (MediaPipe-made)
    test joints through `landmark_box`, IoU with the annotated box of the same hand. A joints-only
    model cannot do better than this at IoU 0.75 unless its joints differ from MediaPipe's."""
    ious = []
    for g in gts:
        has = g.has_landmarks
        if has.any():
            boxes = M.landmark_box(g.landmarks[has], pad)
            ious.append(np.diag(M.box_iou(boxes, g.boxes[has])))
    v = np.concatenate(ious) if ious else np.zeros(0)
    return {
        "hands": int(len(v)),
        "pad": list(pad),
        "mean_iou": float(v.mean()) if len(v) else float("nan"),
        "share_at_or_above": {_iou_key(t): float((v >= t).mean()) if len(v) else float("nan") for t in M.IOU_THRESHOLDS},
    }


def associate(gts: Sequence[ImageGT], preds: Sequence[Prediction], pad, conf: float | None) -> list[np.ndarray]:
    """Per image, the index of the prediction found for each ground-truth hand (-1: none)."""
    out = []
    for g, p in zip(gts, preds, strict=True):
        boxes = boxes_of(p, pad)
        scores = p.scores
        keep = np.ones(len(boxes), bool) if conf is None or scores is None else scores >= conf
        idx = np.nonzero(keep)[0]
        m = M.match(boxes[keep], g.boxes, ASSOC_IOU, None if scores is None else scores[keep])
        found = np.full(len(g.boxes), -1, np.int64)
        hit = m.gt_to_pred >= 0
        found[hit] = idx[m.gt_to_pred[hit]]
        out.append(found)
    return out


def pose_block(
    gts: Sequence[ImageGT],
    found: Sequence[np.ndarray],
    pred_poses: Sequence[Sequence[str]],
    pose_names: Sequence[str],
    pose_by_label: Mapping[str, str],
    classes: Sequence[str],
) -> dict:
    """Class-to-pose distribution (mapping-free) and pose metrics under `pose_by_label`."""
    table = {c: {name: 0 for name in [*pose_names, NOT_DETECTED]} for c in classes}
    pose_index = {name: i for i, name in enumerate(pose_names)}
    unknown = pose_names[0]
    true_idx, pred_idx = [], []
    mapped_n = mapped_found = mapped_correct = 0
    unmapped_found = unmapped_action = 0
    for g, f, poses in zip(gts, found, pred_poses, strict=True):
        for label, k in zip(g.labels, f, strict=True):
            predicted = poses[k] if k >= 0 else NOT_DETECTED
            table[label][predicted] += 1
            expected = pose_by_label.get(label, unknown)
            if expected != unknown:
                mapped_n += 1
                if k >= 0:
                    mapped_found += 1
                    mapped_correct += predicted == expected
            elif k >= 0:
                unmapped_found += 1
                unmapped_action += predicted != unknown
            true_idx.append(pose_index[expected])
            pred_idx.append(len(pose_names) if k < 0 else pose_index[predicted])
    cm = M.confusion_matrix(np.array(true_idx), np.array(pred_idx), len(pose_names), len(pose_names) + 1)
    return {
        "class_to_pose": {c: row for c, row in table.items() if sum(row.values())},
        "pose_names": list(pose_names),
        "mapping": dict(pose_by_label),
        "mapped_hands": mapped_n,
        "mapped_found": mapped_found,
        "pose_accuracy_of_found_mapped_hands": mapped_correct / mapped_found if mapped_found else float("nan"),
        "pose_end_to_end_of_mapped_hands": mapped_correct / mapped_n if mapped_n else float("nan"),
        "unmapped_found": unmapped_found,
        "unmapped_found_given_an_action_pose": unmapped_action,
        "action_pose_rate_of_found_unmapped_hands": unmapped_action / unmapped_found if unmapped_found else float("nan"),
        "pose_confusion": {"rows": list(pose_names), "columns": [*pose_names, NOT_DETECTED], "counts": cm},
    }


def class_block(
    gts: Sequence[ImageGT], found: Sequence[np.ndarray], pred_labels: Sequence[Sequence[str]], classes: Sequence[str]
) -> dict:
    """HaGRID-class accuracy of found hands, macro-F1, confusion, and end-to-end class recall."""
    index = {c: i for i, c in enumerate(classes)}
    t, p, n_by, hit_by = [], [], np.zeros(len(classes), int), np.zeros(len(classes), int)
    for g, f, labels in zip(gts, found, pred_labels, strict=True):
        for label, k in zip(g.labels, f, strict=True):
            n_by[index[label]] += 1
            if k >= 0:
                t.append(index[label])
                p.append(index[labels[k]])
                hit_by[index[label]] += labels[k] == label
    cls = M.classification_metrics(np.array(t, int), np.array(p, int), len(classes))
    return {
        "classes": list(classes),
        "found_hands": cls["n"],
        "accuracy_of_found_hands": cls["accuracy"],
        "macro_f1_of_found_hands": cls["macro_f1"],
        "per_class": {
            c: {"precision": cls["precision"][i], "recall": cls["recall"][i], "f1": cls["f1"][i],
                "support": cls["support"][i], "end_to_end_recall": hit_by[i] / n_by[i] if n_by[i] else float("nan")}
            for i, c in enumerate(classes) if n_by[i]
        },
        "confusion": {"rows_true_columns_predicted": list(classes), "counts": cls["confusion"]},
    }


def joint_block(gts: Sequence[ImageGT], preds: Sequence[Prediction], found: Sequence[np.ndarray]) -> dict:
    """Agreement of predicted joints with HaGRID's MediaPipe-made joint labels, by hand size."""
    errors, buckets = [], []
    labelled = matched = 0
    for g, p, f in zip(gts, preds, found, strict=True):
        has = g.has_landmarks
        labelled += int(has.sum())
        for i in np.nonzero(has & (f >= 0))[0]:
            matched += 1
            box = g.boxes[i]
            norm = math.sqrt((box[2] - box[0]) * g.width * (box[3] - box[1]) * g.height)
            errors.append(M.joint_errors(p.keypoints[f[i]][None], g.landmarks[i][None], [g.width], [g.height], [norm])[0])
            buckets.append(int(M.size_bucket(M.box_size(box[None]))[0]))
    e = np.array(errors).reshape(-1, 21)
    b = np.array(buckets, int)
    return {
        "note": "HaGRID's joint labels were generated by MediaPipe: this is agreement with MediaPipe labels, "
                "not accuracy",
        "labelled_hands": labelled,
        "found_labelled_hands": matched,
        "normalizer": "sqrt(width * height) of the annotated hand box, in pixels",
        "overall": M.agreement_summary(e),
        "by_size": {name: M.agreement_summary(e[b == k]) for k, name in enumerate(M.SIZE_NAMES)},
    }


def to_hand(keypoints: np.ndarray, world: np.ndarray, handedness: str):
    from src.vision.detector import Hand, Landmark

    return Hand(
        landmarks=tuple(Landmark(float(x), float(y), 0.0) for x, y in keypoints),
        world_landmarks=tuple(Landmark(float(x), float(y), float(z)) for x, y, z in world),
        handedness=handedness,
        handedness_score=0.0,
    )


def rule_poses(preds: Sequence[Prediction]) -> list[list[str]]:
    """The app's rule classifier (`PoseClassifier`) on each predicted hand's world joints."""
    from src.vision.classifier import PoseClassifier

    classifier = PoseClassifier()
    out = []
    for p in preds:
        out.append([
            classifier.classify(to_hand(k, w, h)).pose.name
            for k, w, h in zip(p.keypoints, p.world, p.handedness or ("Right",) * len(p.boxes), strict=True)
        ])
    return out


def mlp_outputs(preds: Sequence[Prediction], widths, heights, classifier_path: str) -> tuple[list, list]:
    """The app's `JointPoseClassifier` on each predicted hand: (HaGRID class, pose) per hand."""
    from src.vision.joint_classifier import JointPoseClassifier

    classifier = JointPoseClassifier(classifier_path)
    labels, poses = [], []
    for p, w, h in zip(preds, widths, heights, strict=True):
        classifier.aspect_ratio = float(w) / float(h)
        hands = [to_hand(k, wl, hd) for k, wl, hd in
                 zip(p.keypoints, p.world, p.handedness or ("Right",) * len(p.boxes), strict=True)]
        labels.append([classifier.predict(hand)[0] or "no_gesture" for hand in hands])
        poses.append([classifier.classify(hand).pose.name for hand in hands])
    return labels, poses


def score_model(
    gts: Sequence[ImageGT],
    caches: Sequence[tuple[str, PredictionCache]],
    kind: str,
    classes: Sequence[str],
    pose_names: Sequence[str],
    pose_by_label: Mapping[str, str],
    joint_classifier: str | None = None,
) -> dict:
    """Everything for one model. `caches`: (operating point name, cache), the default first."""
    for _, cache in caches:
        if cache.ids != [g.id for g in gts]:
            raise ValueError("cache images differ from the ground truth images (order matters)")
    scored = kind != "api"
    pad = LANDMARK_PAD if kind == "api" else None
    out: dict = {"operating_points": {}}
    for name, cache in caches:
        confs = [None] if not scored else list(CONF_SWEEP)
        by_conf, ap = detection_block(gts, cache.predictions, classes, pad, confs, scored)
        if scored:
            out["operating_points"].update({f"{name}@{k}": v for k, v in by_conf.items()})
            out["ap"] = ap
        else:
            out["operating_points"][name] = by_conf["all"]
    default_name, default = caches[0]
    preds = default.predictions
    conf = DEFAULT_CONF if scored else None
    out["default_operating_point"] = f"{default_name}@conf_{conf:g}" if scored else default_name
    if kind == "api":
        out["box_shape_ceiling"] = box_shape_ceiling(gts, LANDMARK_PAD)
        out["padding_sensitivity"] = {
            "operating_point": default_name,
            "frozen_pad": list(LANDMARK_PAD),
            "pads": {
                f"{px:g},{py:g}": detection_block(gts, preds, classes, (px, py), [None], False)[0]["all"]["by_iou"]
                for px, py in [LANDMARK_PAD, *[(p, p) for p in PAD_SWEEP]]
            },
        }
    found = associate(gts, preds, pad, conf)
    if kind == "gestures":
        names = default.names
        labels = [[names[c] for c in p.classes] for p in preds]
        out["gesture_classes"] = class_block(gts, found, labels, classes)
        out["class_aware_map"] = class_map_block(gts, preds, names, classes)
        poses = [[pose_by_label.get(label, pose_names[0]) for label in ls] for ls in labels]
        out["poses_via_gesture_map"] = pose_block(gts, found, poses, pose_names, pose_by_label, classes)
        # A detector trained on HaGRID's united boxes (one box around both hands of a two-handed
        # gesture, as the authors' model was) is also scored against that ground truth.
        united = [united_view(g) for g in gts]
        by_conf, ap = detection_block(united, preds, classes, None, list(CONF_SWEEP), True)
        found_united = associate(united, preds, None, conf)
        out["united_two_hand_ground_truth"] = {
            "note": "two-handed gestures (hand_heart, hand_heart2, holy, take_picture, thumb_index2, timeout, "
                    "xsign) as ONE box around both hands (HaGRID united_bbox), other hands unchanged; the "
                    "ground truth the HaGRID authors' gesture detector was trained on",
            "hands_or_unions": sum(len(g.labels) for g in united),
            "operating_points": {f"{default_name}@{k}": v for k, v in by_conf.items()},
            "ap": ap,
            "class_aware_map": class_map_block(united, preds, names, classes),
            "gesture_classes": class_block(united, found_united, labels, classes),
        }
    if kind in ("api", "joints"):
        out["poses_rule_classifier"] = pose_block(gts, found, rule_poses(preds), pose_names, pose_by_label, classes)
        out["joint_agreement_with_mediapipe_labels"] = joint_block(gts, preds, found)
        if joint_classifier:
            labels, poses = mlp_outputs(preds, default.widths, default.heights, joint_classifier)
            out["joint_classifier"] = {
                "file": joint_classifier,
                "classes_of_found_hands": class_block(gts, found, labels, classes),
                "poses_app_joint_pose_classifier": pose_block(gts, found, poses, pose_names, pose_by_label, classes),
            }
    out["inference_seconds_per_image_colab_cpu"] = {
        name: {"mean": float(np.mean(c.seconds)), "p50": float(np.median(c.seconds))} for name, c in caches
    }
    return _clean(out)
