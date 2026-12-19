"""Markdown tables from image-benchmark result JSONs (and the joint classifier's JSON).

    python -m benchmarks.images.report benchmarks/results/images__*.json
    python -m benchmarks.images.report --classifier benchmarks/results/joint_classifier.json

Every number printed comes from the files; nothing is computed beyond picking fields.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

SIZE_NAMES = ("small", "medium", "large")


def _f(value, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _pct(value) -> str:
    return "–" if value is None else f"{100 * value:.1f}"


def _rows(doc: dict) -> list[tuple[str, dict]]:
    """(label, operating point) rows: every MediaPipe point, the conf sweep of scored models."""
    res = doc["results"]
    return [(f"{doc['model']['model']} {name}", op) for name, op in res["operating_points"].items()]


def detection_table(docs: Sequence[dict]) -> str:
    lines = [
        "| Model @ operating point | P@0.5 | R@0.5 | F1@0.5 | F1@0.3 | F1@0.75 | AP50 | AP50:95 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for doc in docs:
        ap = doc["results"].get("ap") or {}
        default = doc["results"]["default_operating_point"]
        for label, op in _rows(doc):
            iou = op["by_iou"]
            is_default = label.endswith(default)
            mark = " (app default threshold)" if is_default else ""
            lines.append(
                f"| {label}{mark} | {_f(iou['iou_0.5']['precision'])} | {_f(iou['iou_0.5']['recall'])} | "
                f"{_f(iou['iou_0.5']['f1'])} | {_f(iou['iou_0.3']['f1'])} | {_f(iou['iou_0.75']['f1'])} | "
                f"{_f(ap.get('ap50')) if is_default else ''} | {_f(ap.get('ap50_95')) if is_default else ''} |"
            )
        oracle = ap.get("oracle_best_f1_iou_0.5")
        if oracle:
            lines.append(f"| {doc['model']['model']} oracle conf {oracle['conf']:g} (chosen on test) | "
                         f"{_f(oracle['precision'])} | {_f(oracle['recall'])} | {_f(oracle['f1'])} | | | | |")
    lines.append("\nAP: COCO 101-point, hand-agnostic; only for models with box scores (MediaPipe has none). "
                 "\"App default threshold\" is the score threshold only: the benchmark keeps every hand above it, "
                 "the app keeps one (ONNX) or two (MediaPipe). Precision is against HaGRID's annotations; an "
                 "unannotated real hand counts as a false positive. MediaPipe's box comes from its joints: see the "
                 "box-shape ceiling before reading its IoU 0.75 column.")
    return "\n".join(lines)


def size_table(docs: Sequence[dict]) -> str:
    lines = ["| Model @ operating point | " + " | ".join(f"R {s} | P {s}" for s in SIZE_NAMES) + " | hands per bucket |",
             "|---|" + "---|" * (2 * len(SIZE_NAMES) + 1)]
    for doc in docs:
        default = doc["results"]["default_operating_point"]
        for label, op in _rows(doc):
            if not (label.endswith(default) or doc["model"]["kind"] == "api"):
                continue
            by = op["by_iou"]["iou_0.5"]["by_size"]
            cells = " | ".join(f"{_f(by[s]['recall'])} | {_f(by[s]['precision'])}" for s in SIZE_NAMES)
            counts = "/".join(str(by[s]["tp"] + by[s]["fn"]) for s in SIZE_NAMES)
            lines.append(f"| {label} | {cells} | {counts} |")
    edges = docs[0]["protocol"]["size_edges"] if docs else []
    lines.append(f"\nIoU 0.5. Size = sqrt(GT box area / image area); edges {edges}. "
                 "TP/FN by GT size, FP by the predicted box's size.")
    return "\n".join(lines)


def class_recall_table(docs: Sequence[dict]) -> str:
    names = []
    columns = []
    for doc in docs:
        res = doc["results"]
        op = res["operating_points"][res["default_operating_point"]]
        columns.append((doc["model"]["model"], op["recall_by_class_iou_0.5"]))
        for c in op["recall_by_class_iou_0.5"]:
            if c not in names:
                names.append(c)
    lines = ["| HaGRID class | n | " + " | ".join(m for m, _ in columns) + " |",
             "|---|---|" + "---|" * len(columns)]
    for c in names:
        n = next((col[c]["n"] for _, col in columns if c in col), 0)
        lines.append(f"| {c} | {n} | " + " | ".join(_f(col.get(c, {}).get("recall")) for _, col in columns) + " |")
    lines.append("\nHand detection recall at IoU 0.5 by the hand's HaGRID class, at each model's app default.")
    return "\n".join(lines)


def pose_table(doc: dict, key: str) -> str:
    block = doc["results"][key] if key in doc["results"] else None
    if block is None:
        return ""
    poses = block["pose_names"] + ["not_detected"]
    lines = [f"**{doc['model']['model']} – {key}** (share of each class's hands; mapping column = current "
             "gesture_map)", "",
             "| HaGRID class | n | mapped to | " + " | ".join(poses) + " |",
             "|---|---|---|" + "---|" * len(poses)]
    for c, row in block["class_to_pose"].items():
        n = sum(row.values())
        mapped = block["mapping"].get(c, "–")
        lines.append(f"| {c} | {n} | {mapped} | " + " | ".join(_pct(row[p] / n) for p in poses) + " |")
    lines.append(
        f"\nPose accuracy of found mapped hands {_pct(block['pose_accuracy_of_found_mapped_hands'])}%, "
        f"end to end {_pct(block['pose_end_to_end_of_mapped_hands'])}%; found hands of unmapped classes given an "
        f"action pose {_pct(block['action_pose_rate_of_found_unmapped_hands'])}%."
    )
    return "\n".join(lines)


def joint_table(docs: Sequence[dict]) -> str:
    lines = ["| Model | labelled hands found | NME mean | NME median | PCK@0.05 | PCK@0.1 | PCK@0.2 | "
             "NME small | NME medium | NME large |", "|---|---|---|---|---|---|---|---|---|---|"]
    for doc in docs:
        block = doc["results"].get("joint_agreement_with_mediapipe_labels")
        if not block:
            continue
        o = block["overall"]
        by = block["by_size"]
        lines.append(
            f"| {doc['model']['model']} | {block['found_labelled_hands']}/{block['labelled_hands']} | "
            f"{_f(o['nme_mean'])} | {_f(o['nme_median'])} | {_f(o['pck']['0.05'])} | {_f(o['pck']['0.1'])} | "
            f"{_f(o['pck']['0.2'])} | " + " | ".join(_f(by[s]["nme_mean"]) for s in SIZE_NAMES) + " |"
        )
    lines.append("\nAgreement with MediaPipe labels (HaGRID's joints were made by MediaPipe), not accuracy. "
                 "NME = mean joint distance / sqrt(GT box w*h) in pixels.")
    return "\n".join(lines)


def padding_table(doc: dict) -> str:
    block = doc["results"].get("padding_sensitivity")
    if not block:
        return ""
    lines = [f"**{doc['model']['model']} padding sensitivity** ({block['operating_point']}; frozen pad "
             f"{block['frozen_pad']})", "", "| pad x,y | F1@0.3 | F1@0.5 | F1@0.75 | R@0.5 | P@0.5 |",
             "|---|---|---|---|---|---|"]
    for pad, by in block["pads"].items():
        lines.append(f"| {pad} | {_f(by['iou_0.3']['f1'])} | {_f(by['iou_0.5']['f1'])} | {_f(by['iou_0.75']['f1'])} | "
                     f"{_f(by['iou_0.5']['recall'])} | {_f(by['iou_0.5']['precision'])} |")
    ceiling = doc["results"].get("box_shape_ceiling")
    if ceiling:
        share = ceiling["share_at_or_above"]
        lines.append(
            f"\nBox-shape ceiling: HaGRID's own test joints, boxed with the frozen pad, reach IoU >= 0.3 / 0.5 / "
            f"0.75 with the annotated box for {_pct(share['iou_0.3'])}% / {_pct(share['iou_0.5'])}% / "
            f"{_pct(share['iou_0.75'])}% of {ceiling['hands']} hands (mean IoU {_f(ceiling['mean_iou'])}). "
            "A joint-box detector's F1 at IoU 0.75 mostly measures box shape: compare MediaPipe with box "
            "detectors at IoU 0.3 and 0.5 only."
        )
    return "\n".join(lines)


def gesture_table(doc: dict) -> str:
    res = doc["results"]
    block = res.get("gesture_classes")
    if not block:
        return ""
    lines = ["| Ground truth | P@0.5 | R@0.5 | F1@0.5 | AP50 (hands) | mAP50 (classes) | mAP50:95 (classes) | "
             "class accuracy of found | macro-F1 of found |", "|---|---|---|---|---|---|---|---|---|"]
    default = res["default_operating_point"]
    for name, part in (("per hand (as the app needs)", res),
                       ("united two-hand boxes (authors' training GT)", res.get("united_two_hand_ground_truth"))):
        if not part:
            continue
        op = part["operating_points"][default]["by_iou"]["iou_0.5"]
        cmap, cls = part.get("class_aware_map", {}), part["gesture_classes"]
        lines.append(f"| {name} | {_f(op['precision'])} | {_f(op['recall'])} | {_f(op['f1'])} | "
                     f"{_f(part['ap'].get('ap50'))} | {_f(cmap.get('map50'))} | {_f(cmap.get('map50_95'))} | "
                     f"{_pct(cls['accuracy_of_found_hands'])}% of {cls['found_hands']} | "
                     f"{_f(cls['macro_f1_of_found_hands'])} |")
    note = ("\nThe HaGRID authors' gesture detector was trained on HaGRID's united boxes: one box around both "
            "hands of a two-handed gesture (hand_heart, hand_heart2, holy, take_picture, thumb_index2, timeout, "
            "xsign). Against per-hand boxes it therefore misses those hands by design, which is what pulls its "
            "per-hand recall, size and class tables down; the united row is its own task. Our gesture pilots are "
            "labelled per hand (training/hagrid.gesture_line), so the per-hand row is the one that applies to them "
            "and to the app.")
    return f"**{doc['model']['model']} at {default}**\n\n" + "\n".join(lines) + "\n" + note


def classifier_report(doc: dict) -> str:
    t = doc["test"]
    lines = [f"**Joint classifier** ({doc['training']['architecture']}; chosen epoch "
             f"{doc['training']['chosen']['epoch']}, val macro-F1 {_f(doc['training']['chosen']['val_macro_f1'])})", "",
             f"Test: {t['hands']} hands, accuracy {_pct(t['accuracy'])}%, macro-F1 {_f(t['macro_f1'])}. "
             f"Inputs at training time: MediaPipe-generated joints.", "",
             "| class | F1 | precision | recall | support |", "|---|---|---|---|---|"]
    for c, row in t["per_class"].items():
        lines.append(f"| {c} | {_f(row['f1'])} | {_f(row['precision'])} | {_f(row['recall'])} | {row['support']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="*")
    parser.add_argument("--classifier", default=None)
    args = parser.parse_args(argv)
    docs = []
    for path in args.results:
        with open(path) as handle:
            docs.append(json.load(handle))
    parts = []
    if docs:
        d = docs[0]["data"]
        parts.append(f"Data: {d['split']} split of manifest v{d['manifest_version']}, {d['images']} images, "
                     f"{d['hands']} hands ({d['hands_with_landmarks']} with MediaPipe joint labels), {d['users']} users.")
        parts += ["### Hand detection", detection_table(docs), "### By hand size", size_table(docs),
                  "### Recall by gesture class", class_recall_table(docs), "### Joints", joint_table(docs)]
        for doc in docs:
            parts += [padding_table(doc), gesture_table(doc)]
            for key in ("poses_rule_classifier", "poses_via_gesture_map"):
                parts.append(pose_table(doc, key))
    if args.classifier:
        with open(args.classifier) as handle:
            parts.append(classifier_report(json.load(handle)))
    print("\n\n".join(p for p in parts if p))


if __name__ == "__main__":
    main()
