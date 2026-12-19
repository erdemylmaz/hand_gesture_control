"""Image benchmark CLI (Colab): fetch the test images, run a model into a cache, score the cache.

    python -m benchmarks.images.run fetch   --split test --image-dir /content/data/images/test
    python -m benchmarks.images.run predict --model mediapipe --min-det 0.5 ...
    python -m benchmarks.images.run predict --model models/weights/joints-yolo26n.onnx ...
    python -m benchmarks.images.run score   --model joints-yolo26n --out benchmarks/results/images__joints-yolo26n.json
    python -m benchmarks.images.run inspect --model joints-yolo26n --n 20

See benchmarks/images/README.md for the full sequence on a fresh Colab session.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import gzip
import hashlib
import json
import os
import platform
import random
import sys
import time

import numpy as np

from benchmarks.images import fetch as F
from benchmarks.images import gt as G
from benchmarks.images import metrics as M
from benchmarks.images import score as S
from benchmarks.images.cache import PredictionCache
from benchmarks.images.jpeg import jpeg_size

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MANIFEST = os.path.join(REPO, "training", "manifests", "subset-v1.json.gz")
MEDIAPIPE_TASK = os.path.join(REPO, "models", "hand_landmarker.task")
MEDIAPIPE_SWEEP = (0.5, 0.1, 0.3, 0.7, 0.9)  # The app default first.
SCHEMA = "hgc-images-benchmark/1"


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_records(manifest: dict, split: str) -> list[dict]:
    records = [r for r in manifest["images"] if r["split"] == split]
    if not records:
        raise SystemExit(f"no {split} images in the manifest")
    return records


def users_disjoint(manifest: dict, split: str) -> dict:
    """Users of `split` that also appear in the manifest's other splits (must be none)."""
    mine = {r["user_id"] for r in manifest["images"] if r["split"] == split}
    others = {r["user_id"] for r in manifest["images"] if r["split"] != split}
    return {"users": len(mine), "shared_with_other_splits": len(mine & others)}


def cmd_fetch(args) -> None:
    manifest = F.load_manifest(args.manifest)
    records = split_records(manifest, args.split)
    if args.limit:
        records = records[: args.limit]
    paths = F.fetch_images(manifest["source_zip"], records, args.image_dir, args.workers)
    import cv2

    size_file = os.path.join(args.image_dir, "sizes.json")
    sizes, rotated = {}, set()
    if os.path.exists(size_file):  # A smaller (--limit) run must not drop sizes found before.
        with open(size_file) as handle:
            previous = json.load(handle)
        sizes, rotated = previous["sizes"], set(previous["exif_rotated"])
    mismatched = []
    for record, path in zip(records, paths, strict=True):
        with open(path, "rb") as handle:
            data = handle.read()
        header = jpeg_size(data)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        decoded = (image.shape[1], image.shape[0])
        sizes[record["id"]] = decoded
        if decoded != header:  # EXIF orientation applied by the decoder
            mismatched.append(record["id"])
        rotated.discard(record["id"])
    rotated.update(mismatched)
    with open(size_file, "w") as handle:
        json.dump({"sizes": sizes, "exif_rotated": sorted(rotated)}, handle)
    print(f"{len(records)} images, {len(mismatched)} with a decoded size different from the JPEG header "
          f"({len(sizes)} sizes in {size_file})")


def cmd_sizes(args) -> None:
    """Header-only image sizes of every subset image (the joint classifier's aspect ratios)."""
    manifest = F.load_manifest(args.manifest)
    records = [r for r in manifest["images"] if r["split"] in args.splits.split(",")]
    if args.limit:
        records = records[: args.limit]
    start = time.time()
    sizes = F.fetch_sizes(manifest["source_zip"], records, args.workers)
    with gzip.open(args.out, "wt") as handle:
        json.dump({"manifest_version": manifest["version"], "source": "JPEG frame header via range request",
                   "sizes": sizes}, handle)
    print(f"{len(sizes)} sizes in {time.time() - start:.0f}s -> {args.out}")


def cache_path(work_dir: str, name: str, split: str, min_det: float | None = None) -> str:
    tag = f"{name}__det{min_det:g}" if min_det is not None else name
    return os.path.join(work_dir, f"{tag}__{split}.npz")


def cmd_predict(args) -> None:
    import cv2

    from benchmarks.images.models import model_name, open_model

    manifest = F.load_manifest(args.manifest)
    records = split_records(manifest, args.split)
    if args.limit:
        records = records[: args.limit]
    name = model_name(args.model)
    min_det = args.min_det if args.model == "mediapipe" else None
    out = cache_path(args.work_dir, name, args.split, min_det)
    model = open_model(args.model, MEDIAPIPE_TASK, args.min_det if args.min_det is not None else 0.5, args.threads)
    predictions, seconds, widths, heights = [], [], [], []
    start = time.time()
    for i, record in enumerate(records):
        image = cv2.imread(os.path.join(args.image_dir, f"{record['id']}.jpg"), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"missing image {record['id']}: run the fetch step first")
        t0 = time.perf_counter()
        predictions.append(model.predict(image))
        seconds.append(time.perf_counter() - t0)
        heights.append(image.shape[0])
        widths.append(image.shape[1])
        if (i + 1) % 500 == 0:
            print(f"{name}: {i + 1}/{len(records)} in {time.time() - start:.0f}s", flush=True)
    model.close()
    file = None if args.model == "mediapipe" else args.model
    meta = {
        "model": name,
        "kind": model.kind,
        "names": model.names,
        "settings": model.settings,
        "file": os.path.basename(file) if file else os.path.basename(MEDIAPIPE_TASK),
        "file_sha256": sha256(file or MEDIAPIPE_TASK),
        "file_bytes": os.path.getsize(file or MEDIAPIPE_TASK),
        "split": args.split,
        "images": len(records),
        "environment": environment(),
    }
    os.makedirs(args.work_dir, exist_ok=True)
    PredictionCache([r["id"] for r in records], np.array(widths), np.array(heights), np.array(seconds),
                    predictions, meta).save(out)
    print(f"wrote {out}: {sum(len(p.boxes) for p in predictions)} boxes, {time.time() - start:.0f}s")


def environment() -> dict:
    versions = {"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count()}
    for module in ("numpy", "cv2", "onnxruntime", "mediapipe"):
        try:
            versions[module] = __import__(module).__version__
        except ImportError:
            versions[module] = None
    return versions


def load_gt(args, manifest: dict, records: list[dict]) -> tuple[list[G.ImageGT], dict]:
    from training import hagrid

    with open(os.path.join(args.image_dir, "sizes.json")) as handle:
        size_file = json.load(handle)
    annotations = hagrid.load_annotations(args.annotations, [r["id"] for r in records])
    sizes = {k: tuple(v) for k, v in size_file["sizes"].items()}
    gts = G.build(records, annotations, sizes)
    return gts, {"exif_rotated_images": len(size_file.get("exif_rotated", []))}


def source_hashes() -> dict:
    files = sorted(glob.glob(os.path.join(REPO, "benchmarks", "images", "*.py"))
                   + glob.glob(os.path.join(REPO, "src", "vision", "backends", "*.py"))
                   + [os.path.join(REPO, "src", "vision", p) for p in ("classifier.py", "geometry.py",
                      "gesture_map.py", "joint_features.py", "joint_classifier.py")])
    return {os.path.relpath(f, REPO): sha256(f)[:16] for f in files if os.path.exists(f)}


def cmd_score(args) -> None:
    from src.vision.classifier import Pose
    from src.vision.gesture_map import HAGRID_CLASSES, POSE_BY_LABEL

    manifest = F.load_manifest(args.manifest)
    records = split_records(manifest, args.split)
    if args.limit:
        records = records[: args.limit]
    disjoint = users_disjoint(manifest, args.split)
    if disjoint["shared_with_other_splits"]:
        raise SystemExit(f"test users also in train/val: {disjoint}")
    if args.model == "mediapipe":
        caches = [(f"min_det_{d:g}", cache_path(args.work_dir, "mediapipe", args.split, d)) for d in MEDIAPIPE_SWEEP]
        caches = [(n, p) for n, p in caches if os.path.exists(p)]
    else:
        caches = [("score", cache_path(args.work_dir, args.model, args.split))]
    if not caches or not os.path.exists(caches[0][1]):
        raise SystemExit(f"no prediction cache for {args.model} in {args.work_dir}: run predict first")
    loaded = [(n, PredictionCache.load(p)) for n, p in caches]
    if args.limit:
        for _, c in loaded:
            if len(c.ids) != len(records):
                raise SystemExit("--limit must match the predict step's --limit")
    gts, data_checks = load_gt(args, manifest, records)
    kind = loaded[0][1].meta["kind"]
    started = time.time()
    results = S.score_model(
        gts, loaded, kind, HAGRID_CLASSES, [p.name for p in Pose],
        {label: pose.name for label, pose in POSE_BY_LABEL.items()}, args.joint_classifier,
    )
    meta = loaded[0][1].meta
    document = {
        "schema": SCHEMA,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "model": {k: meta[k] for k in ("model", "kind", "file", "file_sha256", "file_bytes", "names")},
        "model_settings": {n: c.meta["settings"] for n, c in loaded},
        "data": {
            "dataset": "HaGRIDv2 512px (min side 512), official person-separated split",
            "manifest": os.path.relpath(args.manifest, REPO) if args.manifest.startswith(REPO) else args.manifest,
            "manifest_version": manifest["version"],
            "manifest_sha256": sha256(args.manifest),
            "manifest_seed": manifest.get("seed"),
            "source_zip": manifest["source_zip"],
            "split": args.split,
            **G.summary(gts),
            "users_check": disjoint,
            **data_checks,
            "limit": args.limit,
        },
        "protocol": {
            "iou_thresholds": list(M.IOU_THRESHOLDS),
            "ap_iou_thresholds": list(M.COCO_IOU_THRESHOLDS),
            "matching": "COCO greedy: best score first, each takes the unmatched GT box with the highest IoU >= "
                        "threshold; ties (no scores) by IoU",
            "ground_truth": "every annotated hand box incl. no_gesture, clipped to the image",
            "size": "sqrt(GT box area / image area)",
            "size_edges": list(M.SIZE_EDGES),
            "size_names": list(M.SIZE_NAMES),
            "size_attribution": "TP and FN by the GT hand's size, FP by the predicted box's size",
            "association_iou_for_gesture_pose_joints": S.ASSOC_IOU,
            "conf_sweep": list(S.CONF_SWEEP),
            "default_conf_onnx": S.DEFAULT_CONF,
            "mediapipe_sweep_min_hand_detection_confidence": list(MEDIAPIPE_SWEEP),
            "mediapipe_box": "box around the 21 predicted joints, padded per side by (pad_x * joint width, "
                             "pad_y * joint height), clipped",
            "mediapipe_box_pad": list(S.LANDMARK_PAD),
            "mediapipe_box_pad_fit": "maximizes mean IoU of HaGRID's own joint box vs HaGRID's hand box on the "
                                     "TRAIN split annotations (983,991 hands, mean IoU 0.787); not tuned on test",
            "pck_alphas": list(M.PCK_ALPHAS),
            "joint_metrics_name": "agreement with MediaPipe labels (HaGRID joints were generated by MediaPipe)",
            "pose_mapping": "src/vision/gesture_map.POSE_BY_LABEL at run time (provisional)",
        },
        "environment": {"predict": meta["environment"], "score": environment()},
        "code_sha256_prefix": source_hashes(),
        "git_commit": os.environ.get("HGC_GIT_COMMIT"),
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(document, handle, indent=1, allow_nan=False)
    print(f"scored {args.model} in {time.time() - started:.0f}s -> {args.out}")


def cmd_inspect(args) -> None:
    """Print random images' ground truth next to the default operating point's predictions."""
    manifest = F.load_manifest(args.manifest)
    records = split_records(manifest, args.split)
    if args.model == "mediapipe":
        path, pad, conf = cache_path(args.work_dir, "mediapipe", args.split, 0.5), S.LANDMARK_PAD, None
    else:
        path, pad, conf = cache_path(args.work_dir, args.model, args.split), None, S.DEFAULT_CONF
    cache = PredictionCache.load(path)
    records = records[: len(cache.ids)]
    gts, _ = load_gt(args, manifest, records)
    rng = random.Random(args.seed)
    for i in sorted(rng.sample(range(len(gts)), args.n)):
        g, p = gts[i], cache.predictions[i]
        boxes = S.boxes_of(p, pad)
        keep = np.ones(len(boxes), bool) if conf is None else p.scores >= conf
        ious = M.box_iou(g.boxes, boxes[keep])
        print(f"[{i}] {g.id} {g.width}x{g.height} folder={g.gesture}")
        for j, (box, label) in enumerate(zip(g.boxes, g.labels, strict=True)):
            best = f"best IoU {ious[j].max():.2f}" if ious.shape[1] else "no prediction"
            print(f"   GT  {label:16s} {np.round(box, 3).tolist()}  {best}")
        for k in np.nonzero(keep)[0]:
            extra = f" score {p.scores[k]:.2f}" if p.scores is not None else ""
            if p.classes is not None and cache.names:
                extra += f" class {cache.names[p.classes[k]]}"
            print(f"   PRED {np.round(boxes[k].astype(float), 3).tolist()}{extra}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, images=True):
        p.add_argument("--manifest", default=DEFAULT_MANIFEST)
        p.add_argument("--split", default="test")
        p.add_argument("--limit", type=int, default=0, help="first N images only (smoke runs)")
        if images:
            p.add_argument("--image-dir", default="/content/data/images/test")

    p = sub.add_parser("fetch", help="download the split's images by range request")
    common(p)
    p.add_argument("--workers", type=int, default=32)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("sizes", help="image sizes from JPEG headers only, for the joint classifier")
    common(p, images=False)
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--out", default="/content/data/sizes_subset.json.gz")
    p.set_defaults(func=cmd_sizes)

    p = sub.add_parser("predict", help="run one model over the split into a prediction cache")
    common(p)
    p.add_argument("--model", required=True, help="'mediapipe' or an ONNX path named gestures-*, hands-*, joints-*")
    p.add_argument("--min-det", type=float, default=None, help="MediaPipe min_hand_detection_confidence")
    p.add_argument("--threads", type=int, default=0, help="onnxruntime intra-op threads (0: automatic)")
    p.add_argument("--work-dir", default="/content/data/bench")
    p.set_defaults(func=cmd_predict)

    for name, func, help_text in (("score", cmd_score, "score a model's caches into a result JSON"),
                                  ("inspect", cmd_inspect, "print random predictions next to the ground truth")):
        p = sub.add_parser(name, help=help_text)
        common(p)
        p.add_argument("--model", required=True, help="'mediapipe' or the ONNX file's stem")
        p.add_argument("--annotations", default="/content/data/annotations")
        p.add_argument("--work-dir", default="/content/data/bench")
        p.set_defaults(func=func)
        if name == "score":
            p.add_argument("--out", required=True)
            p.add_argument("--joint-classifier", default=None, help="also score this .npz on the model's joints")
        else:
            p.add_argument("--n", type=int, default=20)
            p.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
