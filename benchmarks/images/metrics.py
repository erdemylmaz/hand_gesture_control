"""Detection, classification and joint metrics of the image benchmark. Pure numpy.

Conventions (the result JSON repeats them under "protocol"):

- Boxes are (x1, y1, x2, y2) normalized to image width and height. IoU does not change when
  the two axes are scaled by different factors, so normalized IoU equals pixel IoU.
- Matching (`match`) follows COCO: predictions are taken best score first and each takes
  the still unmatched ground-truth box it overlaps most, if that IoU is at least the
  threshold. Equal scores (MediaPipe has none, so all its boxes tie) fall back to the
  largest IoU first, then to the prediction's index.
  A prediction's match never depends on predictions scored below it, so the matches of
  the predictions with score >= t are the same whether or not lower-scored predictions
  were matched too. `MatchedSet.at` relies on this to give every confidence threshold
  from one matching pass.
- Hand size is sqrt(box area / image area): orientation-free, and the same at any image
  resolution. Buckets use fixed edges (`SIZE_EDGES`), the same for every model.
  By-size counts: a true positive and a miss count in the bucket of the ground-truth hand,
  a false positive in the bucket of its own box (it has no ground truth).
- AP is COCO's 101-point interpolated average precision, as pycocotools computes it:
  the precision envelope sampled at recall 0, 0.01, ..., 1, unreachable recalls counting 0.
- Joint distances are measured in pixels (x times width, y times height) and divided by
  the hand's size sqrt(box width * box height) in pixels, from the ground-truth box.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

IOU_THRESHOLDS: tuple[float, ...] = (0.3, 0.5, 0.75)
COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
SIZE_EDGES: tuple[float, ...] = (0.10, 0.15)
SIZE_NAMES: tuple[str, ...] = ("small", "medium", "large")
PCK_ALPHAS: tuple[float, ...] = (0.05, 0.1, 0.2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """(x, y, width, height) boxes, top-left origin, to (x1, y1, x2, y2)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], axis=1)


def box_area(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in `a` (N, 4) with every box in `b` (M, 4): shape (N, M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    width = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    height = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = width * height
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def box_size(boxes: np.ndarray) -> np.ndarray:
    """sqrt(area) of normalized boxes, i.e. sqrt(box area / image area)."""
    return np.sqrt(box_area(boxes))


def size_bucket(sizes: np.ndarray, edges: Sequence[float] = SIZE_EDGES) -> np.ndarray:
    """Bucket index per size: 0 below edges[0], ..., len(edges) at or above edges[-1]."""
    return np.searchsorted(np.asarray(edges, dtype=np.float64), np.asarray(sizes, dtype=np.float64), side="right")


def landmark_box(points: np.ndarray, pad: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Box around 21 joints per hand, (K, 21, 2) normalized, as (K, 4) x1, y1, x2, y2.

    The joint extent grows by `pad[0]` times its width on the left and on the right and by
    `pad[1]` times its height at the top and at the bottom; the box is then clipped to the
    image. Joints are centres of the knuckles and fingertips, so a box around them is
    smaller than an annotated hand box: the padding stands for the flesh beyond them.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 21, 2)
    low, high = p.min(axis=1), p.max(axis=1)
    extent = high - low
    margin = extent * np.asarray(pad, dtype=np.float64)[None, :]
    box = np.concatenate([low - margin, high + margin], axis=1)
    return np.clip(box, 0.0, 1.0)


@dataclass(frozen=True)
class Matches:
    pred_to_gt: np.ndarray  # (M,) index of the matched ground-truth box, -1 if none
    gt_to_pred: np.ndarray  # (N,) index of the matched prediction, -1 if none
    iou: np.ndarray  # (M,) IoU with the matched box, 0 if none


def match(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float,
    scores: np.ndarray | None = None,
) -> Matches:
    """One-to-one matching of one image's predictions to its ground truth (see module doc)."""
    pred = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    pred_to_gt = np.full(len(pred), -1, dtype=np.int64)
    gt_to_pred = np.full(len(gt), -1, dtype=np.int64)
    matched_iou = np.zeros(len(pred), dtype=np.float64)
    if len(pred) == 0 or len(gt) == 0:
        return Matches(pred_to_gt, gt_to_pred, matched_iou)
    score = np.zeros(len(pred)) if scores is None else np.asarray(scores, dtype=np.float64).reshape(-1)
    if score.shape != (len(pred),):
        raise ValueError(f"{len(pred)} boxes but {score.shape} scores")
    ious = box_iou(pred, gt)
    pi, gi = np.nonzero(ious >= iou_threshold)
    # np.lexsort sorts by its last key first: score, then IoU (both descending), then index.
    order = np.lexsort((gi, pi, -ious[pi, gi], -score[pi]))
    for k in order:
        p, g = pi[k], gi[k]
        if pred_to_gt[p] < 0 and gt_to_pred[g] < 0:
            pred_to_gt[p], gt_to_pred[g], matched_iou[p] = g, p, ious[p, g]
    return Matches(pred_to_gt, gt_to_pred, matched_iou)


def prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    """Counts with precision, recall and F1; a ratio with a zero denominator is NaN."""
    def ratio(num: float, den: float) -> float:
        return float(num / den) if den > 0 else float("nan")

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def average_precision(scores: np.ndarray, is_tp: np.ndarray, num_gt: int) -> float:
    """COCO 101-point interpolated AP of scored detections pooled over images."""
    if num_gt <= 0:
        return float("nan")
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    hit = np.asarray(is_tp, dtype=bool).reshape(-1)
    if s.size == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    tp = np.cumsum(hit[order])
    fp = np.cumsum(~hit[order])
    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.zeros(len(RECALL_POINTS))
    valid = index < len(envelope)
    sampled[valid] = envelope[index[valid]]
    return float(sampled.mean())


@dataclass(frozen=True)
class MatchedSet:
    """Matches of a whole image set at one IoU threshold, flattened over images.

    Predictions without scores get score 1, so `at(None)` and `at(t)` for t <= 1 agree.
    """

    iou_threshold: float
    pred_score: np.ndarray  # (P,)
    pred_tp: np.ndarray  # (P,) bool
    pred_bucket: np.ndarray  # (P,) size bucket of the prediction's own box
    gt_best_score: np.ndarray  # (G,) score of the prediction matched to it, -inf if none
    gt_bucket: np.ndarray  # (G,)
    gt_group: np.ndarray  # (G,) int class index (or 0) of the ground-truth hand
    num_buckets: int

    @property
    def num_gt(self) -> int:
        return len(self.gt_best_score)

    def at(self, conf: float | None = None) -> dict:
        """Counts and P/R/F1 overall and by size bucket for predictions with score >= conf."""
        keep = np.ones(len(self.pred_score), bool) if conf is None else self.pred_score >= conf
        found = np.isfinite(self.gt_best_score) if conf is None else self.gt_best_score >= conf
        fp = keep & ~self.pred_tp
        overall = prf(int(found.sum()), int(fp.sum()), int((~found).sum()))
        by_size = []
        for b in range(self.num_buckets):
            in_b = self.gt_bucket == b
            by_size.append(
                prf(int((found & in_b).sum()), int((fp & (self.pred_bucket == b)).sum()), int((~found & in_b).sum()))
            )
        return {"overall": overall, "by_size": by_size}

    def recall_by_group(self, num_groups: int, conf: float | None = None) -> list[dict]:
        """Recall of the ground-truth hands of each group (class), with counts."""
        found = np.isfinite(self.gt_best_score) if conf is None else self.gt_best_score >= conf
        out = []
        for g in range(num_groups):
            in_g = self.gt_group == g
            n, tp = int(in_g.sum()), int((found & in_g).sum())
            out.append({"n": n, "tp": tp, "recall": tp / n if n else float("nan")})
        return out

    def average_precision(self) -> float:
        return average_precision(self.pred_score, self.pred_tp, self.num_gt)


def match_set(
    gt_boxes: Sequence[np.ndarray],
    pred_boxes: Sequence[np.ndarray],
    iou_threshold: float,
    pred_scores: Sequence[np.ndarray] | None = None,
    gt_groups: Sequence[np.ndarray] | None = None,
    size_edges: Sequence[float] = SIZE_EDGES,
) -> MatchedSet:
    """Match every image and flatten the result. Lists are per image, in the same order."""
    if len(gt_boxes) != len(pred_boxes):
        raise ValueError(f"{len(gt_boxes)} ground-truth images but {len(pred_boxes)} prediction images")
    scores_out, tp_out, pbucket_out = [], [], []
    best_out, gbucket_out, group_out = [], [], []
    for i, (gt, pred) in enumerate(zip(gt_boxes, pred_boxes, strict=True)):
        gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
        pred = np.asarray(pred, dtype=np.float64).reshape(-1, 4)
        score = np.ones(len(pred)) if pred_scores is None else np.asarray(pred_scores[i], np.float64).reshape(-1)
        m = match(pred, gt, iou_threshold, None if pred_scores is None else score)
        scores_out.append(score)
        tp_out.append(m.pred_to_gt >= 0)
        pbucket_out.append(size_bucket(box_size(pred), size_edges))
        best = np.full(len(gt), -np.inf)
        hit = m.gt_to_pred >= 0
        best[hit] = score[m.gt_to_pred[hit]]
        best_out.append(best)
        gbucket_out.append(size_bucket(box_size(gt), size_edges))
        group_out.append(np.zeros(len(gt), np.int64) if gt_groups is None else np.asarray(gt_groups[i], np.int64))

    def cat(parts: list[np.ndarray], dtype) -> np.ndarray:
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)

    return MatchedSet(
        iou_threshold,
        cat(scores_out, np.float64),
        cat(tp_out, bool),
        cat(pbucket_out, np.int64),
        cat(best_out, np.float64),
        cat(gbucket_out, np.int64),
        cat(group_out, np.int64),
        len(size_edges) + 1,
    )


def class_aware_map(
    gt_boxes: Sequence[np.ndarray],
    gt_classes: Sequence[np.ndarray],
    pred_boxes: Sequence[np.ndarray],
    pred_scores: Sequence[np.ndarray],
    pred_classes: Sequence[np.ndarray],
    num_classes: int,
    iou_threshold: float,
) -> tuple[float, list[float]]:
    """Mean over classes with ground truth of the per-class AP (a box matches only its class)."""
    aps = []
    for c in range(num_classes):
        g = [np.asarray(b, np.float64).reshape(-1, 4)[np.asarray(k) == c] for b, k in zip(gt_boxes, gt_classes, strict=True)]
        num_gt = sum(len(x) for x in g)
        if num_gt == 0:
            aps.append(float("nan"))
            continue
        scores, hits = [], []
        for gb, pb, ps, pc in zip(g, pred_boxes, pred_scores, pred_classes, strict=True):
            keep = np.asarray(pc) == c
            boxes = np.asarray(pb, np.float64).reshape(-1, 4)[keep]
            s = np.asarray(ps, np.float64).reshape(-1)[keep]
            m = match(boxes, gb, iou_threshold, s)
            scores.append(s)
            hits.append(m.pred_to_gt >= 0)
        aps.append(average_precision(np.concatenate(scores), np.concatenate(hits), num_gt))
    valid = [a for a in aps if not np.isnan(a)]
    return (float(np.mean(valid)) if valid else float("nan")), aps


def confusion_matrix(true: np.ndarray, pred: np.ndarray, num_rows: int, num_cols: int) -> np.ndarray:
    """Counts with rows = true index, columns = predicted index."""
    t = np.asarray(true, dtype=np.int64).reshape(-1)
    p = np.asarray(pred, dtype=np.int64).reshape(-1)
    if t.shape != p.shape:
        raise ValueError(f"{t.shape} true labels but {p.shape} predictions")
    if t.size and (t.min() < 0 or t.max() >= num_rows or p.min() < 0 or p.max() >= num_cols):
        raise ValueError("label index out of range")
    out = np.zeros((num_rows, num_cols), dtype=np.int64)
    np.add.at(out, (t, p), 1)
    return out


def classification_metrics(true: np.ndarray, pred: np.ndarray, num_classes: int) -> dict:
    """Accuracy, macro-F1 over the classes present in `true`, and per-class P/R/F1/support."""
    cm = confusion_matrix(true, pred, num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.full(num_classes, np.nan), where=predicted > 0)
    recall = np.divide(tp, support, out=np.full(num_classes, np.nan), where=support > 0)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.full(num_classes, np.nan), where=denom > 0)
    present = support > 0
    # A present class that is never predicted has F1 = 0 (2*0 / (support + 0)), not NaN.
    total = cm.sum()
    return {
        "n": int(total),
        "accuracy": float(tp.sum() / total) if total else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support.astype(np.int64),
        "confusion": cm,
    }


def joint_errors(
    pred: np.ndarray, gt: np.ndarray, width: np.ndarray, height: np.ndarray, norm: np.ndarray
) -> np.ndarray:
    """Per-joint distance over hand size, (K, 21), from (K, 21, 2) normalized joints.

    `width`, `height` are each hand's image size in pixels and `norm` its size in pixels.
    """
    p = np.asarray(pred, dtype=np.float64).reshape(-1, 21, 2)
    g = np.asarray(gt, dtype=np.float64).reshape(-1, 21, 2)
    scale = np.stack([np.asarray(width, np.float64), np.asarray(height, np.float64)], axis=-1).reshape(-1, 1, 2)
    distance = np.linalg.norm((p - g) * scale, axis=-1)
    return distance / np.asarray(norm, dtype=np.float64).reshape(-1, 1)


def agreement_summary(errors: np.ndarray, alphas: Sequence[float] = PCK_ALPHAS) -> dict:
    """Mean and median normalized error (per hand, averaged over its joints) and PCK per alpha.

    PCK@a is the fraction of joints closer than a hand sizes to the reference joint.
    """
    e = np.asarray(errors, dtype=np.float64).reshape(-1, 21)
    if len(e) == 0:
        return {"hands": 0, "nme_mean": float("nan"), "nme_median": float("nan"),
                "pck": {str(a): float("nan") for a in alphas}, "per_joint_mean": [float("nan")] * 21}
    per_hand = e.mean(axis=1)
    return {
        "hands": int(len(e)),
        "nme_mean": float(per_hand.mean()),
        "nme_median": float(np.median(per_hand)),
        "pck": {str(a): float((e < a).mean()) for a in alphas},
        "per_joint_mean": [float(v) for v in e.mean(axis=0)],
    }
