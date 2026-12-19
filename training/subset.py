"""Build the HaGRIDv2 training subset on Colab: sample, manifest, fetch by range request, labels.

Steps (each a subcommand of `python -m training.subset`, each resumable):
1. `manifest`: sample about 48k/6k/6k images, balanced over the 34 classes inside each official
   split, with a seeded hash order; write `subset-v1.json.gz` (format fixed, see `write_manifest`).
2. `fetch`: pull every manifest image out of the remote zip (`training.remote_zip.fetch_member`),
   keep the original under `orig/`, write a copy whose long side is at most `--max-side` pixels.
3. `labels`: write the three YOLO label sets (joints, gestures, hands) over the same images, the
   dataset YAMLs, and `label_stats.json`.

Pure helpers (unit-tested on the Mac): `water_fill`, `hash_order`, `sample`, `split_owner`,
`check_user_disjoint`, `manifest_record`.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed

from training import hagrid

SOURCE_ZIP = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/hagridv2_512.zip"
TARGETS = {"train": 48000, "val": 6000, "test": 6000}
MANIFEST_KEYS = ("id", "gesture", "split", "user_id", "zip_name", "header_offset", "compress_size", "file_size", "method")
TASKS = ("joints", "gestures", "hands")


# ---------------------------------------------------------------- sampling (pure) -----------------


def water_fill(total: int, capacities: Mapping[str, int]) -> dict[str, int]:
    """Most even split of `total` over classes with the given capacities (as even as they allow).
    The remainder after equal shares goes to classes in name order, so the result is deterministic."""
    quotas = {name: 0 for name in capacities}
    open_classes = sorted(name for name, cap in capacities.items() if cap > 0)
    remaining = min(total, sum(capacities.values()))
    while remaining > 0 and open_classes:
        share, extra = divmod(remaining, len(open_classes))
        if share == 0:
            for name in open_classes[:extra]:
                quotas[name] += 1
            break
        still_open = []
        for name in open_classes:
            take = min(share, capacities[name] - quotas[name])
            quotas[name] += take
            remaining -= take
            if quotas[name] < capacities[name]:
                still_open.append(name)
        open_classes = still_open
    return quotas


def hash_order(seed: int, image_id: str) -> str:
    return hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()


def split_owner(index: Iterable[Mapping]) -> dict[str, str]:
    """Each user belongs to the first official split (train, val, test) that has an image of them.
    The official HaGRIDv2 split has two users in both train and test; their test images are dropped."""
    order = {split: rank for rank, split in enumerate(hagrid.SPLITS)}
    owner: dict[str, str] = {}
    for record in index:
        current = owner.get(record["user_id"])
        if current is None or order[record["split"]] < order[current]:
            owner[record["user_id"]] = record["split"]
    return owner


def sample(index: list[Mapping], seed: int, targets: Mapping[str, int] = TARGETS) -> list[Mapping]:
    owner = split_owner(index)
    pools: dict[tuple[str, str], list[Mapping]] = collections.defaultdict(list)
    for record in index:
        if owner[record["user_id"]] == record["split"]:
            pools[(record["split"], record["gesture"])].append(record)
    selected = []
    for split, target in targets.items():
        gestures = sorted(g for (s, g) in pools if s == split)
        quotas = water_fill(target, {g: len(pools[(split, g)]) for g in gestures})
        for gesture in gestures:
            pool = sorted(pools[(split, gesture)], key=lambda r: hash_order(seed, r["id"]))
            selected.extend(pool[: quotas[gesture]])
    check_user_disjoint(selected)
    return selected


def check_user_disjoint(images: Iterable[Mapping]) -> None:
    splits_by_user: dict[str, set[str]] = collections.defaultdict(set)
    for image in images:
        splits_by_user[image["user_id"]].add(image["split"])
    shared = {user: sorted(splits) for user, splits in splits_by_user.items() if len(splits) > 1}
    if shared:
        raise AssertionError(f"{len(shared)} user_id(s) appear in more than one split: {list(shared.items())[:3]}")


def manifest_record(image: Mapping, entry: Mapping) -> dict:
    record = {
        "id": image["id"],
        "gesture": image["gesture"],
        "split": image["split"],
        "user_id": image["user_id"],
        "zip_name": entry["zip_name"],
        "header_offset": int(entry["header_offset"]),
        "compress_size": int(entry["compress_size"]),
        "file_size": int(entry["file_size"]),
        "method": int(entry["method"]),
    }
    assert tuple(record) == MANIFEST_KEYS
    return record


def write_manifest(path: str, images: list[dict], seed: int, source_zip: str = SOURCE_ZIP) -> None:
    images = sorted(images, key=lambda r: (hagrid.SPLITS.index(r["split"]), r["gesture"], r["id"]))
    manifest = {"version": 1, "source_zip": source_zip, "seed": seed, "images": images}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(manifest, handle, separators=(",", ":"))
    os.replace(temporary, path)


def read_manifest(path: str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------- Colab steps -----------------------


def cmd_manifest(args) -> None:
    from training.remote_zip import read_central_directory

    index = hagrid.load_index(args.annotations)
    owner = split_owner(index)
    dropped = collections.Counter(r["split"] for r in index if owner[r["user_id"]] != r["split"])
    print(f"index: {len(index)} images; images dropped because their user is in an earlier split: {dict(dropped)}")
    selected = sample(index, args.seed)
    entries = {e["zip_name"]: e for e in read_central_directory(SOURCE_ZIP, cache_path=args.central_directory)}
    images, missing = [], []
    for image in selected:
        entry = entries.get(hagrid.zip_name(image["gesture"], image["id"]))
        if entry is None:
            missing.append(image["id"])
        else:
            images.append(manifest_record(image, entry))
    if missing:
        raise SystemExit(f"{len(missing)} sampled images are not in the zip, e.g. {missing[:3]}")
    write_manifest(args.out, images, args.seed)
    counts = collections.Counter((r["split"], r["gesture"]) for r in images)
    for split in hagrid.SPLITS:
        per_class = [counts[(split, g)] for g in hagrid.HAGRID_CLASSES]
        print(f"{split}: {sum(per_class)} images, per class min {min(per_class)} max {max(per_class)}")
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes)")


def _thread_session(local: threading.local):
    if not hasattr(local, "session"):
        import requests
        from requests.adapters import HTTPAdapter

        local.session = requests.Session()
        local.session.mount("https://", HTTPAdapter(pool_connections=1, pool_maxsize=2))
    return local.session


def _resized_jpeg(data: bytes, max_side: int) -> tuple[bytes, tuple[int, int]]:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("undecodable JPEG")
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return data, (width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("JPEG encode failed")
    return encoded.tobytes(), (width, height)


def _write_atomic(path: str, data: bytes) -> None:
    temporary = path + ".part"
    with open(temporary, "wb") as handle:
        handle.write(data)
    os.replace(temporary, path)


def cmd_fetch(args) -> None:
    from training.remote_zip import fetch_member, read_central_directory

    manifest = read_manifest(args.manifest)
    crc = {e["zip_name"]: e["crc32"] for e in read_central_directory(SOURCE_ZIP, cache_path=args.central_directory)}
    sizes_path = os.path.join(args.root, "orig_sizes.jsonl")
    todo = []
    for image in manifest["images"]:
        resized = os.path.join(args.root, "joints", "images", image["split"], image["id"] + ".jpg")
        if not os.path.exists(resized):
            todo.append(image)
    print(f"fetch: {len(manifest['images'])} images in manifest, {len(todo)} still to fetch", flush=True)
    for split in hagrid.SPLITS:
        os.makedirs(os.path.join(args.root, "orig", split), exist_ok=True)
        os.makedirs(os.path.join(args.root, "joints", "images", split), exist_ok=True)
    local = threading.local()
    lock = threading.Lock()
    sizes_file = open(sizes_path, "a")

    def job(image):
        entry = dict(image, crc32=crc[image["zip_name"]])
        data = fetch_member(manifest["source_zip"], entry, session=_thread_session(local))
        _write_atomic(os.path.join(args.root, "orig", image["split"], image["id"] + ".jpg"), data)
        small, size = _resized_jpeg(data, args.max_side)
        _write_atomic(os.path.join(args.root, "joints", "images", image["split"], image["id"] + ".jpg"), small)
        with lock:
            sizes_file.write(json.dumps({"id": image["id"], "w": size[0], "h": size[1], "bytes": len(data)}) + "\n")
        return len(data)

    start, done, total_bytes, failures = time.time(), 0, 0, []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(job, image): image for image in todo}
        for future in as_completed(futures):
            try:
                total_bytes += future.result()
            except Exception as error:  # keep going; failures are listed and retried on the next run
                failures.append((futures[future]["id"], f"{type(error).__name__}: {error}"[:200]))
            done += 1
            if done % 2000 == 0 or done == len(todo):
                elapsed = time.time() - start
                print(
                    f"fetch: {done}/{len(todo)} in {elapsed:.0f}s, {done / elapsed:.1f} files/s, "
                    f"{total_bytes / 1e6 / elapsed:.1f} MB/s, failed {len(failures)}",
                    flush=True,
                )
    sizes_file.close()
    if failures:
        print("fetch failures (run fetch again to retry):", failures[:10])
        raise SystemExit(1)
    print("fetch: complete", flush=True)


def _data_yaml(task: str, root: str) -> str:
    lines = [f"path: {root}/{task}", "train: images/train", "val: images/val", "test: images/test"]
    if task == "joints":
        lines += ["kpt_shape: [21, 3]", f"flip_idx: {list(range(hagrid.NUM_JOINTS))}", "names:", "  0: hand"]
        lines += ["kpt_names:", "  0:"] + [f"    - {name}" for name in JOINT_NAMES]
    elif task == "gestures":
        lines += ["names:"] + [f"  {i}: {name}" for i, name in enumerate(hagrid.HAGRID_CLASSES)]
    else:
        lines += ["names:", "  0: hand"]
    return "\n".join(lines) + "\n"


JOINT_NAMES = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_mcp", "index_pip", "index_dip",
    "index_tip", "middle_mcp", "middle_pip", "middle_dip", "middle_tip", "ring_mcp", "ring_pip", "ring_dip",
    "ring_tip", "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)  # fmt: skip


def label_lines(annotation: Mapping) -> dict[str, list[str]]:
    hands = hagrid.hands(annotation)
    return {
        "joints": [hagrid.joints_line(h) for h in hands],
        "gestures": [hagrid.gesture_line(h) for h in hands],
        "hands": [hagrid.hand_line(h) for h in hands],
    }


def label_stats(images: list[Mapping], annotations: Mapping[str, Mapping], sizes: Mapping[str, tuple]) -> dict:
    import numpy as np

    stats: dict = {}
    for split in hagrid.SPLITS:
        in_split = [i for i in images if i["split"] == split]
        hands_total = with_lm = joints_out = 0
        classes: collections.Counter = collections.Counter()
        hands_per_image: collections.Counter = collections.Counter()
        rel_side, px_side = [], []
        for image in in_split:
            hands = hagrid.hands(annotations[image["id"]])
            hands_per_image[len(hands)] += 1
            w0, h0 = sizes.get(image["id"], (0, 0))
            scale = 512 / max(w0, h0) if w0 else 0
            for hand in hands:
                hands_total += 1
                classes[hand.label] += 1
                if hand.landmarks is not None:
                    with_lm += 1
                    joints_out += sum(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in hand.landmarks)
                _, _, bw, bh = hagrid.yolo_box(hand.box)
                rel_side.append((bw * bh) ** 0.5)
                if scale:
                    px_side.append((bw * w0 * scale * bh * h0 * scale) ** 0.5)
        px = np.array(px_side) if px_side else np.zeros(1)
        stats[split] = {
            "images": len(in_split),
            "hands": hands_total,
            "hands_with_landmarks": with_lm,
            "hands_without_landmarks": hands_total - with_lm,
            "joints_outside_image_marked_invisible": int(joints_out),
            "hands_per_image": dict(sorted(hands_per_image.items())),
            "hand_classes": {name: classes[name] for name in hagrid.HAGRID_CLASSES},
            "box_side_rel_quantiles_5_25_50_75_95": [round(float(q), 4) for q in np.quantile(rel_side, [0.05, 0.25, 0.5, 0.75, 0.95])],
            "box_side_px_at_long_side_512_quantiles_5_25_50_75_95": [round(float(q), 1) for q in np.quantile(px, [0.05, 0.25, 0.5, 0.75, 0.95])],
            "box_px_at_512_small_lt32_medium_lt96_large": [int((px < 32).sum()), int(((px >= 32) & (px < 96)).sum()), int((px >= 96).sum())],
        }
    image_sizes = collections.Counter(f"{w}x{h}" for w, h in sizes.values())
    stats["original_image_sizes_top"] = dict(image_sizes.most_common(8))
    return stats


def cmd_labels(args) -> None:
    manifest = read_manifest(args.manifest)
    images = manifest["images"]
    annotations = hagrid.load_annotations(args.annotations, (i["id"] for i in images))
    missing = [i["id"] for i in images if i["id"] not in annotations]
    if missing:
        raise SystemExit(f"{len(missing)} manifest images have no annotation, e.g. {missing[:3]}")
    sizes = {}
    sizes_path = os.path.join(args.root, "orig_sizes.jsonl")
    if os.path.exists(sizes_path):
        with open(sizes_path) as handle:
            for line in handle:
                row = json.loads(line)
                sizes[row["id"]] = (row["w"], row["h"])
    for task in TASKS:
        for split in hagrid.SPLITS:
            os.makedirs(os.path.join(args.root, task, "labels", split), exist_ok=True)
            os.makedirs(os.path.join(args.root, task, "images", split), exist_ok=True)
    for image in images:
        lines = label_lines(annotations[image["id"]])
        source = os.path.join(args.root, "joints", "images", image["split"], image["id"] + ".jpg")
        for task in TASKS:
            label_path = os.path.join(args.root, task, "labels", image["split"], image["id"] + ".txt")
            with open(label_path, "w") as handle:
                handle.write("\n".join(lines[task]) + "\n")
            if task != "joints":
                link = os.path.join(args.root, task, "images", image["split"], image["id"] + ".jpg")
                if not os.path.exists(link):
                    os.link(source, link)  # same bytes, separate path: Ultralytics maps images/ -> labels/
    for task in TASKS:
        with open(os.path.join(args.root, f"{task}.yaml"), "w") as handle:
            handle.write(_data_yaml(task, args.root))
    stats = label_stats(images, annotations, sizes)
    with open(os.path.join(args.root, "label_stats.json"), "w") as handle:
        json.dump(stats, handle, indent=1)
    print(json.dumps(stats, indent=1))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.subset")
    parser.add_argument("step", choices=("manifest", "fetch", "labels"))
    parser.add_argument("--annotations", default="/content/hg/raw/annotations")
    parser.add_argument("--central-directory", default="/content/hg/cache/central_directory.json.gz")
    parser.add_argument("--manifest", default="/content/hg/subset-v1.json.gz")
    parser.add_argument("--out", default="/content/hg/subset-v1.json.gz")
    parser.add_argument("--root", default="/content/hg/data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max-side", type=int, default=512)
    args = parser.parse_args(argv)
    {"manifest": cmd_manifest, "fetch": cmd_fetch, "labels": cmd_labels}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
