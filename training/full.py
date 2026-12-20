"""Full HaGRIDv2 train split ("full-v1"): manifest, tar shards on Drive, joint labels, restore.

Built once on a CPU-only Colab session (`python -m training.full build`, normally through the
keep-alive cell `training/colab/run_cell.py`; see training/README.md), restored on every fresh GPU VM
with `python -m training.full restore`. Every step is resumable.

1. `manifest`: every image of the official train split whose person belongs to train
   (`subset.split_owner`), plus the val and test records of subset-v1 unchanged (the pilots' 6k + 6k),
   checked person-disjoint. Same record format as subset-v1. Written to Drive `full-v1/full-v1.json.gz`.
2. `labels`: the joint label file of every manifest image (the pilot writer, `hagrid.joints_line`),
   streamed from the annotations one file at a time into `full-v1/labels-joints.tar.gz`, plus
   `full-v1/label_stats.json`. Runs before `fetch`, so a probe can restore the first shards early.
3. `fetch`: images by range request (`remote_zip.fetch_member`, CRC checked) into tar shards.
   `shard-0000.tar` holds val + test, processed exactly as subset-v1 did (long side 512, JPEG q95, via
   `subset._resized_jpeg`), so test numbers compare with the pilots. Train shards (`--shard-images`
   each, seeded hash order, so every shard is a random mix) keep the original JPEG bytes unless
   `--max-side` / `--reencode-quality` say otherwise. No `orig/` copies: each shard is written straight
   into a local tar, hashed, copied to Drive `full-v1/shards/`, its size checked, and only then listed
   in `full-v1/marker.json`. A failed Drive write stops the build cleanly: the shard is named, its local
   tar is kept (a rerun reuses it), and the marker still lists only complete shards.
4. `build`: steps 1-3 in one process with the watcher's status file (`pilot.Status`).
5. `restore` (GPU VM): stream each listed shard from Drive through sha256 into `tar -x`, check the
   hash and the image counts against the marker, extract the labels, write `joints.yaml`, and put back
   the Ultralytics label caches an earlier session saved. `--train-shards N` restores only N train
   shards (enough for a speed probe).

Pure helpers (unit-tested on the Mac): `select_full`, `valtest_digest`, `plan_shards`,
`marker_params`, `check_params`, `shards_todo`, `restore_selection`, `check_free`, `restore_need_bytes`,
`expected_counts`, `transform_jpeg`.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed

from training import hagrid, subset

NAME = "full-v1"
LOCAL = os.environ.get("HG_LOCAL", "/content/hg")
DRIVE_ROOT = "/content/drive/MyDrive"
DRIVE = f"{DRIVE_ROOT}/hand-gesture"
DRIVE_DIR = f"{DRIVE}/{NAME}"
DATA_ROOT = f"{LOCAL}/{NAME}"
BUILD_DIR = f"{LOCAL}/full-build"
ANNOTATIONS_URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"
# sha256 of the sorted "split/id" lines of subset-v1's 12,000 val + test images
# (training/manifests/subset-v1.json.gz): full-v1 must evaluate on exactly these.
SUBSET_VALTEST_SHA256 = "8a19cea6a79623d6c18f218cfb2c1d7f4415a3f959a2f4998808e499b4d3924e"
VALTEST_SHARD = "shard-0000.tar"
VALTEST_ENCODE = {"max_side": 512, "quality": 95, "as": "subset-v1"}  # subset._resized_jpeg(data, 512)
TAR_MTIME = 1734652800  # fixed member mtime: identical files on every VM keep Ultralytics' label caches valid
CHUNK = 8 << 20
GB = 1e9


class DriveWriteError(RuntimeError):
    """A copy to Drive failed or came out short; the message names the shard or file."""


class FetchError(RuntimeError):
    pass


def iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = f"{path}.tmp{os.getpid()}"
    with open(temporary, "w") as handle:
        json.dump(data, handle, indent=1)
    os.replace(temporary, path)


def read_json(path: str):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def wait_for_drive(minutes: float, root: str = DRIVE_ROOT, poll: float = 30) -> None:
    """Block until the Drive mount exists (the supervisor mounts it from the browser)."""
    deadline = time.time() + minutes * 60
    while not os.path.isdir(root):
        if time.time() > deadline:
            raise SystemExit(f"Drive is not mounted at {root} after {minutes:.0f} min: mount it (colab drivemount) and rerun")
        print(f"waiting for Drive at {root}", flush=True)
        time.sleep(poll)


# ---------------------------------------------------------------- manifest (pure) -------------------


def valtest_digest(records: Iterable[Mapping]) -> str:
    lines = sorted(f"{r['split']}/{r['id']}" for r in records if r["split"] in ("val", "test"))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def select_full(index: list[Mapping], subset_images: list[Mapping]) -> tuple[list[Mapping], list[Mapping], dict]:
    """(train index records, subset-v1 val/test manifest records, counts).

    Train = every official-train image whose person belongs to train (`subset.split_owner`: a person in
    two official splits stays in the first). Val/test = subset-v1's records, unchanged. Raises when a
    person or an image id would be in train and in val/test."""
    owner = subset.split_owner(index)
    train = [r for r in index if r["split"] == "train" and owner[r["user_id"]] == "train"]
    valtest = [r for r in subset_images if r["split"] in ("val", "test")]
    train_ids = {r["id"] for r in train}
    overlap = train_ids.intersection(r["id"] for r in valtest)
    if overlap:
        raise AssertionError(f"{len(overlap)} val/test image ids are also train images, e.g. {sorted(overlap)[:3]}")
    subset.check_user_disjoint(list(train) + list(valtest))
    counts = {
        "index_images": len(index),
        "official_train_images": sum(r["split"] == "train" for r in index),
        "train_images": len(train),
        "train_people": len({r["user_id"] for r in train}),
        "val_images": sum(r["split"] == "val" for r in valtest),
        "test_images": sum(r["split"] == "test" for r in valtest),
    }
    return train, valtest, counts


def manifest_records(train: list[Mapping], entries: Mapping[str, Mapping], valtest: list[Mapping]) -> tuple[list[dict], list[str]]:
    """Manifest records (subset-v1 format) for the train images found in the zip, plus subset-v1's
    val/test records; and the ids of train images missing from the zip."""
    images, missing = [], []
    for image in train:
        entry = entries.get(hagrid.zip_name(image["gesture"], image["id"]))
        if entry is None:
            missing.append(image["id"])
        else:
            images.append(subset.manifest_record(image, entry))
    images += [dict(r) for r in valtest]
    images.sort(key=lambda r: (hagrid.SPLITS.index(r["split"]), r["gesture"], r["id"]))
    return images, missing


def write_full_manifest(path: str, images: list[dict], seed: int, missing: list[str], counts: dict) -> None:
    manifest = {
        "version": 1,
        "name": NAME,
        "source_zip": subset.SOURCE_ZIP,
        "seed": seed,
        "val_test_from": "subset-v1",
        "val_test_sha256": valtest_digest(images),
        "counts": counts,
        "missing_from_zip": missing,
        "images": images,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(manifest, handle, separators=(",", ":"))
    os.replace(temporary, path)


# ---------------------------------------------------------------- shards (pure) ---------------------


def plan_shards(images: list[Mapping], shard_images: int, seed: int) -> list[dict]:
    """Deterministic shard plan: shard 0 = val + test; then train in seeded hash order, `shard_images`
    per shard. Each entry: name, split counts, and the records."""
    valtest = sorted((r for r in images if r["split"] in ("val", "test")), key=lambda r: (r["split"], r["id"]))
    train = sorted((r for r in images if r["split"] == "train"), key=lambda r: subset.hash_order(seed, r["id"]))
    plan = [{"name": VALTEST_SHARD, "counts": dict(collections.Counter(r["split"] for r in valtest)), "images": valtest}]
    for start in range(0, len(train), shard_images):
        chunk = train[start : start + shard_images]
        plan.append({"name": f"shard-{len(plan):04d}.tar", "counts": {"train": len(chunk)}, "images": chunk})
    return plan


def images_digest(images: Iterable[Mapping]) -> str:
    return hashlib.sha256("\n".join(sorted(f"{r['split']}/{r['id']}" for r in images)).encode()).hexdigest()


def marker_params(images: list[Mapping], shard_images: int, seed: int) -> dict:
    """What a resumed build must agree on. The train encoding is not here: it is recorded per shard,
    so a rerun with --reencode-quality can finish the remaining shards smaller."""
    return {"images_sha256": images_digest(images), "shard_images": shard_images, "seed": seed, "valtest_encode": VALTEST_ENCODE}


def check_params(marker: Mapping | None, params: Mapping) -> None:
    if marker and marker.get("params") != dict(params):
        raise SystemExit(
            f"{NAME} on Drive was started with other settings: {marker.get('params')} != {dict(params)}. "
            "Use the same --shard-images and --seed, or move hand-gesture/full-v1 aside to start over."
        )


def new_marker(params: dict, plan: list[dict]) -> dict:
    return {
        "version": 1,
        "name": NAME,
        "params": params,
        "plan": [{"name": s["name"], "counts": s["counts"]} for s in plan],
        "shards": {},
        "labels": None,
        "complete": False,
        "updated": iso_now(),
    }


def marker_complete(marker: Mapping) -> bool:
    return bool(marker.get("labels")) and all(s["name"] in marker["shards"] for s in marker["plan"])


def shards_todo(plan: list[dict], marker: Mapping) -> list[dict]:
    return [s for s in plan if s["name"] not in marker.get("shards", {})]


def drive_mismatches(marker: Mapping, drive_dir: str, names: Iterable[str] | None = None) -> dict[str, tuple[int | None, int]]:
    """Listed files (all, or the shards in `names`, plus the labels) whose Drive copy is missing or not the
    listed size, as {name: (found, listed)}. A VM lost right after a copy can leave a shard listed whose
    upload to Drive never finished."""
    names = None if names is None else set(names)
    def size(path: str) -> int | None:
        try:
            return os.path.getsize(path)
        except OSError:
            return None

    bad = {}
    for name, entry in marker.get("shards", {}).items():
        if names is not None and name not in names:
            continue
        found = size(f"{drive_dir}/shards/{name}")
        if found != entry["bytes"]:
            bad[name] = (found, entry["bytes"])
    if marker.get("labels"):
        found = size(f"{drive_dir}/labels-joints.tar.gz")
        if found != marker["labels"]["bytes"]:
            bad["labels"] = (found, marker["labels"]["bytes"])
    return bad


def train_encode(max_side: int, quality: int | None) -> dict:
    return {"max_side": max_side, "quality": quality, "as": "original" if not max_side and quality is None else "transformed"}


# ---------------------------------------------------------------- disk checks (pure) ----------------


def check_free(path: str, need_bytes: float, what: str, free_bytes: float | None = None) -> float:
    """Stop with a clear message unless `path`'s file system has `need_bytes` free. Returns free bytes."""
    free = shutil.disk_usage(path).free if free_bytes is None else free_bytes
    if free < need_bytes:
        raise SystemExit(
            f"not enough disk for {what}: {free / GB:.1f} GB free at {path}, {need_bytes / GB:.1f} GB needed"
        )
    return free


def fetch_need_bytes(shard: Mapping, reserve_gb: float) -> float:
    """Local disk for one shard while the previous one is still being copied: two shards (at source
    size, an upper bound when re-encoding) plus a reserve for the Drive upload cache."""
    source = sum(int(r["file_size"]) for r in shard["images"])
    return 2 * source + reserve_gb * GB


def restore_selection(marker: Mapping, train_shards: int | None) -> list[str]:
    """Shards a restore extracts: all of the plan (needs a complete build) or, for a probe, the
    val/test shard plus the first `train_shards` train shards that are already on Drive."""
    done = marker.get("shards", {})
    names = [s["name"] for s in marker["plan"]]
    if train_shards is None:
        missing = [n for n in names if n not in done]
        if missing or not marker.get("labels"):
            raise SystemExit(
                f"{NAME} build is not complete on Drive: {len(names) - len(missing)} of {len(names)} shards"
                f"{'' if marker.get('labels') else ', no labels'}; wait for it, or pass --train-shards N for a partial restore"
            )
        return names
    if VALTEST_SHARD not in done or not marker.get("labels"):
        raise SystemExit(f"{NAME}: the val/test shard and the labels must be on Drive before a partial restore")
    train = [n for n in names[1:] if n in done][:train_shards]
    if len(train) < train_shards:
        raise SystemExit(f"{NAME}: only {len(train)} train shards are on Drive, {train_shards} asked")
    return [VALTEST_SHARD] + train


def restore_need_bytes(marker: Mapping, names: Iterable[str], done_local: Iterable[str], reserve_gb: float) -> float:
    """Local disk a restore still needs: the shards not yet extracted (tar size ~ file sizes), one 4 kB
    block per label file, and a reserve for checkpoints, caches, pip and the export."""
    done_local = set(done_local)
    shards = sum(marker["shards"][n]["bytes"] for n in names if n not in done_local)
    labels = 0 if "labels" in done_local else 4096 * int(marker["labels"]["files"])
    return shards + labels + reserve_gb * GB


def expected_counts(marker: Mapping, names: Iterable[str]) -> dict[str, int]:
    """Images per split after extracting `names` (planned counts minus skipped images)."""
    counts: collections.Counter = collections.Counter()
    for name in names:
        counts.update(marker["shards"][name]["counts"])
    return dict(counts)


# ---------------------------------------------------------------- JPEG ------------------------------


def transform_jpeg(data: bytes, max_side: int, quality: int | None) -> bytes:
    """Original bytes unless asked: long side above `max_side` is resized (INTER_AREA) and written at
    `quality` (95 when only resizing); `quality` alone re-encodes at that quality (kept only if smaller)."""
    if not max_side and quality is None:
        return data
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("undecodable JPEG")
    height, width = image.shape[:2]
    scale = max_side / max(height, width) if max_side else 1.0
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    elif quality is None:
        return data
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality or 95])
    if not ok:
        raise ValueError("JPEG encode failed")
    encoded = encoded.tobytes()
    return encoded if scale < 1 or len(encoded) < len(data) else data


# ---------------------------------------------------------------- tar helpers -----------------------


class HashingWriter:
    """File-like sink for `tarfile.open(mode="w|")`: writes through, counts and hashes the bytes."""

    def __init__(self, handle):
        self.handle = handle
        self.sha = hashlib.sha256()
        self.bytes = 0

    def write(self, data) -> int:
        self.handle.write(data)
        self.sha.update(data)
        self.bytes += len(data)
        return len(data)


def add_member(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = TAR_MTIME
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def sha256_file(path: str) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            sha.update(block)
    return sha.hexdigest()


def drive_file_id(path: str) -> str | None:
    """Drive's file id from the mount's extended attribute, when the mount exposes one (best effort:
    an id that does not start with "local" suggests the upload has been registered)."""
    try:
        return os.getxattr(path, "user.drive.id").decode()
    except (OSError, AttributeError):
        return None


def copy_to_drive(source: str, target: str) -> None:
    """Copy through a `.part` name and rename; raises DriveWriteError on any failure or short copy. The
    temporary name is per VM and process: two GPU sessions may save the same label cache at once."""
    temporary = f"{target}.part-{socket.gethostname()}-{os.getpid()}"
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(source, "rb") as src, open(temporary, "wb") as dst:
            shutil.copyfileobj(src, dst, CHUNK)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, target)
        copied = os.path.getsize(target)
    except OSError as error:
        raise DriveWriteError(f"{os.path.basename(target)}: {type(error).__name__}: {error}") from error
    expected = os.path.getsize(source)
    if copied != expected:
        raise DriveWriteError(f"{os.path.basename(target)}: {copied} bytes on Drive, {expected} written locally")


# ---------------------------------------------------------------- fetch -----------------------------


def remote_fetcher(source_zip: str, crc: Mapping[str, int]) -> Callable[[Mapping], bytes]:
    from training.remote_zip import fetch_member

    local = threading.local()

    def fetch(image: Mapping) -> bytes:
        return fetch_member(source_zip, dict(image, crc32=crc[image["zip_name"]]), session=subset._thread_session(local))

    return fetch


def write_shard(
    shard: Mapping, stage_dir: str, fetch: Callable[[Mapping], bytes], encode: Mapping, workers: int,
    rounds: int = 3, max_skips: int = 100, log: Callable[[str], None] = print,
) -> tuple[str, dict]:
    """Fetch one shard's images into `stage_dir/<name>` (a tar) and return (path, marker entry).
    A tar left by an earlier run whose Drive copy failed is reused as it is."""
    os.makedirs(stage_dir, exist_ok=True)
    final = os.path.join(stage_dir, shard["name"])
    sidecar = final + ".json"
    previous = read_json(sidecar)
    if previous and os.path.exists(final) and os.path.getsize(final) == previous.get("bytes"):
        log(f"{shard['name']}: reusing the local tar from an earlier run")
        return final, previous
    valtest = shard["name"] == VALTEST_SHARD

    def job(image: Mapping) -> bytes:
        data = fetch(image)
        if valtest:
            return subset._resized_jpeg(data, VALTEST_ENCODE["max_side"])[0]
        return transform_jpeg(data, encode["max_side"], encode["quality"])

    part = final + ".part"
    started = time.time()
    todo = list(shard["images"])
    counts: collections.Counter = collections.Counter()
    source_bytes = 0
    with open(part, "wb") as handle:
        sink = HashingWriter(handle)
        with tarfile.open(fileobj=sink, mode="w|", format=tarfile.GNU_FORMAT) as tar:
            for attempt in range(rounds):
                failures = []
                with ThreadPoolExecutor(workers) as pool:
                    futures = {pool.submit(job, image): image for image in todo}
                    for future in as_completed(futures):
                        image = futures.pop(future)  # drop the reference: a shard's bytes need not stay in memory
                        try:
                            data = future.result()
                        except Exception as error:  # retried in the next round
                            failures.append((image, f"{type(error).__name__}: {error}"[:200]))
                            continue
                        add_member(tar, f"joints/images/{image['split']}/{image['id']}.jpg", data)
                        counts[image["split"]] += 1
                        source_bytes += int(image["file_size"])
                todo = [image for image, _ in failures]
                if not todo:
                    break
                log(f"{shard['name']}: {len(todo)} images failed in round {attempt + 1}, e.g. {failures[0][1]}")
    skipped = sorted(image["id"] for image in todo)
    if skipped and (valtest or len(skipped) > max_skips):
        os.remove(part)
        raise FetchError(f"{shard['name']}: {len(skipped)} images still failing after {rounds} rounds, e.g. {skipped[:3]}; rerun to retry")
    os.replace(part, final)
    entry = {
        "name": shard["name"],
        "counts": dict(counts),
        "skipped": skipped,
        "bytes": sink.bytes,
        "sha256": sink.sha.hexdigest(),
        "source_bytes": source_bytes,
        "encode": VALTEST_ENCODE if valtest else dict(encode),
        "fetch_seconds": round(time.time() - started, 1),
    }
    write_json(sidecar, entry)
    return final, entry


def publish_shard(local: str, entry: dict, drive_dir: str, marker: dict, lock: threading.Lock, keep_local: bool,
                  copy: Callable[[str, str], None] = copy_to_drive) -> None:
    """Copy one finished shard to Drive, then list it in the marker; the local tar goes only after both."""
    target = f"{drive_dir}/shards/{entry['name']}"
    copy(local, target)
    entry = dict(entry, drive_id=drive_file_id(target), completed=iso_now())
    with lock:
        marker["shards"][entry["name"]] = entry
        marker["complete"] = marker_complete(marker)
        marker["updated"] = iso_now()
        try:
            write_json(f"{drive_dir}/marker.json", marker)
        except OSError as error:
            del marker["shards"][entry["name"]]
            raise DriveWriteError(f"marker.json after {entry['name']}: {type(error).__name__}: {error}") from error
    if not keep_local:
        os.remove(local)
        os.remove(local + ".json")


def fetch_shards(
    plan: list[dict], marker: dict, *, drive_dir: str, stage_dir: str, fetch: Callable[[Mapping], bytes],
    encode: Mapping, workers: int = 64, keep_local: bool = False, reserve_gb: float = 10,
    copy: Callable[[str, str], None] = copy_to_drive, event: Callable[[str, str], None] | None = None,
    max_skips: int = 100,
) -> dict:
    """Write every shard the marker does not list. The Drive copy of shard k runs while shard k+1 is
    fetched; a failed copy stops the loop with DriveWriteError (local tars kept, marker unchanged)."""
    event = event or (lambda kind, text: print(f"[{kind}] {text}", flush=True))
    lock = threading.Lock()
    todo = shards_todo(plan, marker)
    event("fetch", f"{len(plan) - len(todo)} of {len(plan)} shards already on Drive, {len(todo)} to fetch")
    pending = None
    os.makedirs(stage_dir, exist_ok=True)
    with ThreadPoolExecutor(1) as copier:
        for number, shard in enumerate(todo, 1):
            if pending is not None and pending.done():
                pending.result()  # a failed copy stops before the next fetch
            check_free(stage_dir, fetch_need_bytes(shard, reserve_gb), f"fetching {shard['name']}")
            local, entry = write_shard(shard, stage_dir, fetch, encode, workers, max_skips=max_skips,
                                       log=lambda text: event("fetch", text))
            if pending is not None:
                pending.result()
            rate = sum(entry["counts"].values()) / max(entry["fetch_seconds"], 1e-3)
            event(
                "shard",
                f"{entry['name']} fetched ({number}/{len(todo)}): {sum(entry['counts'].values())} images, "
                f"{entry['bytes'] / GB:.2f} GB, {rate:.0f} files/s, skipped {len(entry['skipped'])}; copying to Drive",
            )
            pending = copier.submit(publish_shard, local, entry, drive_dir, marker, lock, keep_local, copy)
        if pending is not None:
            pending.result()
    return marker


# ---------------------------------------------------------------- labels ----------------------------


def write_labels(manifest_images: list[Mapping], annotations_root: str, out_path: str) -> dict:
    """Stream the joints labels of every manifest image into a tar.gz, one annotation file at a time.
    Returns counts and stats; raises when an image has no annotation."""
    wanted = {r["id"]: r["split"] for r in manifest_images}
    seen: set[str] = set()
    stats = {split: {"images": 0, "hands": 0, "hands_with_landmarks": 0, "joints_outside_image_marked_invisible": 0,
                     "hands_per_image": collections.Counter(), "hand_classes": collections.Counter()} for split in hagrid.SPLITS}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    part = out_path + ".part"
    with open(part, "wb") as handle:
        sink = HashingWriter(handle)
        with gzip.GzipFile(fileobj=sink, mode="wb", compresslevel=6, mtime=TAR_MTIME) as zipped:
            with tarfile.open(fileobj=zipped, mode="w|", format=tarfile.GNU_FORMAT) as tar:
                for _, _, path in hagrid.annotation_files(annotations_root):
                    with open(path) as source:
                        data = json.load(source)
                    for image_id in sorted(set(data).intersection(wanted).difference(seen)):
                        split = wanted[image_id]
                        hands = hagrid.hands(data[image_id])
                        text = "\n".join(hagrid.joints_line(h) for h in hands) + "\n"
                        add_member(tar, f"joints/labels/{split}/{image_id}.txt", text.encode())
                        seen.add(image_id)
                        row = stats[split]
                        row["images"] += 1
                        row["hands"] += len(hands)
                        row["hands_per_image"][len(hands)] += 1
                        for hand in hands:
                            row["hand_classes"][hand.label] += 1
                            if hand.landmarks is not None:
                                row["hands_with_landmarks"] += 1
                                row["joints_outside_image_marked_invisible"] += sum(
                                    not (0 <= x <= 1 and 0 <= y <= 1) for x, y in hand.landmarks)
                    del data
    missing = sorted(set(wanted) - seen)
    if missing:
        os.remove(part)
        raise SystemExit(f"{len(missing)} manifest images have no annotation, e.g. {missing[:3]}")
    os.replace(part, out_path)
    counts = dict(collections.Counter(wanted.values()))
    for row in stats.values():
        row["hands_per_image"] = dict(sorted(row["hands_per_image"].items()))
        row["hand_classes"] = {name: row["hand_classes"][name] for name in hagrid.HAGRID_CLASSES}
    return {"files": len(seen), "counts": counts, "bytes": sink.bytes, "sha256": sink.sha.hexdigest(), "stats": stats}


# ---------------------------------------------------------------- restore ---------------------------


def stream_extract(source: str, root: str, gzip_member: bool = False) -> tuple[str, int]:
    """Read `source` once, hash it and pipe it into `tar -x` under `root`. Returns (sha256, bytes)."""
    command = ["tar", "-x", "-C", root, "-f", "-"] + (["-z"] if gzip_member else [])
    sha, size = hashlib.sha256(), 0
    with tempfile.TemporaryFile() as errors:  # a file, not a pipe: a chatty tar cannot block on it
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            with open(source, "rb") as handle:
                while block := handle.read(CHUNK):
                    sha.update(block)
                    size += len(block)
                    process.stdin.write(block)
            process.stdin.close()
        except BrokenPipeError:
            pass
        code = process.wait()
        errors.seek(0)
        text = errors.read().decode(errors="replace")
    if code != 0:
        raise RuntimeError(f"tar failed on {source}: {text[-500:]}")
    return sha.hexdigest(), size


def count_files(folder: str, suffix: str) -> int:
    try:
        return sum(1 for entry in os.scandir(folder) if entry.name.endswith(suffix))
    except FileNotFoundError:
        return 0


def restore_key(marker: Mapping, names: Iterable[str]) -> str:
    """Names the exact image set extracted; Ultralytics label caches are saved under it on Drive."""
    text = "\n".join(f"{n}:{marker['shards'][n]['sha256']}" for n in sorted(names)) + f"\nlabels:{marker['labels']['sha256']}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def restore(drive_dir: str, root: str, train_shards: int | None = None, parallel: int = 3, reserve_gb: float = 15,
            log: Callable[[str], None] = print) -> dict:
    marker = read_json(f"{drive_dir}/marker.json")
    if not marker:
        raise SystemExit(f"no {drive_dir}/marker.json: build {NAME} first (python -m training.full build)")
    names = restore_selection(marker, train_shards)
    # a full restore checks every listed file; a probe restore only what it extracts (the build may
    # still be uploading later shards)
    bad = drive_mismatches(marker, drive_dir, None if train_shards is None else names)
    if bad:
        raise SystemExit(f"Drive copies differ from {drive_dir}/marker.json (found, listed bytes): {bad}. If the build "
                         "session is still uploading, wait for its `flushed` line; otherwise rerun the build on a CPU "
                         "session: it unlists and fetches them again.")
    done_dir = f"{root}/.restored"
    os.makedirs(done_dir, exist_ok=True)
    done_local = []
    for name in names + ["labels"]:
        expected = marker["labels"]["sha256"] if name == "labels" else marker["shards"][name]["sha256"]
        if (read_json(f"{done_dir}/{name}.json") or {}).get("sha256") == expected:
            done_local.append(name)
    check_free(root, restore_need_bytes(marker, names, done_local, reserve_gb), f"restoring {NAME} to {root}")
    started = time.time()
    jobs = [(n, f"{drive_dir}/shards/{n}", marker["shards"][n]["sha256"], False) for n in names if n not in done_local]
    if "labels" not in done_local:
        jobs.append(("labels", f"{drive_dir}/labels-joints.tar.gz", marker["labels"]["sha256"], True))

    def job(item):
        name, source, expected, zipped = item
        sha, size = stream_extract(source, root, zipped)
        if sha != expected:
            raise RuntimeError(f"{name}: sha256 {sha} != marker {expected} (incomplete Drive upload?); rerun restore")
        write_json(f"{done_dir}/{name}.json", {"sha256": sha, "bytes": size, "time": iso_now()})
        log(f"restored {name} ({size / GB:.2f} GB) after {time.time() - started:.0f}s")
        return name

    errors = []
    with ThreadPoolExecutor(parallel) as pool:
        for future in as_completed([pool.submit(job, item) for item in jobs]):
            try:
                future.result()
            except Exception as error:
                errors.append(str(error))
    if errors:
        raise SystemExit("restore failed: " + "; ".join(errors[:5]))
    expected = expected_counts(marker, names)
    found = {split: count_files(f"{root}/joints/images/{split}", ".jpg") for split in hagrid.SPLITS}
    labels = {split: count_files(f"{root}/joints/labels/{split}", ".txt") for split in hagrid.SPLITS}
    bad = {s: (found[s], expected.get(s, 0)) for s in hagrid.SPLITS if found[s] != expected.get(s, 0)}
    bad.update({f"labels/{s}": (labels[s], n) for s, n in marker["labels"]["counts"].items() if labels[s] != n})
    if bad:
        raise SystemExit(f"restore counts differ from the marker (found, expected): {bad}")
    with open(f"{root}/joints.yaml", "w") as handle:
        handle.write(subset._data_yaml("joints", root))
    key = restore_key(marker, names)
    cache_dir = f"{drive_dir}/cache/{key}"
    caches = []
    for split in hagrid.SPLITS:
        source = f"{cache_dir}/{split}.cache"
        if os.path.exists(source):
            shutil.copyfile(source, f"{root}/joints/labels/{split}.cache")
            caches.append(split)
    info = {
        "name": NAME,
        "drive_dir": drive_dir,
        "complete": train_shards is None,
        "shards": names,
        "images": found,
        "labels": labels,
        "key": key,
        "cache_dir": cache_dir,
        "caches_restored": caches,
        "train_encode": sorted({json.dumps(marker["shards"][n]["encode"], sort_keys=True) for n in names[1:]}),
        "seconds": round(time.time() - started, 1),
        "time": iso_now(),
        # the first restore on this VM, a few minutes after the session started: the runner counts a
        # session's units from here (a later restore on the same VM keeps it)
        "first_started": (read_json(f"{root}/restore.json") or {}).get("first_started")
        or dt.datetime.fromtimestamp(started, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_json(f"{root}/restore.json", info)
    return info


# ---------------------------------------------------------------- Colab steps -----------------------


def ensure_annotations(path: str) -> None:
    if os.path.isdir(os.path.join(path, "train")):
        return
    raw = os.path.dirname(path.rstrip("/"))
    os.makedirs(raw, exist_ok=True)
    archive = os.path.join(raw, "annotations.zip")
    if not os.path.exists(archive) or os.path.exists(archive + ".part"):
        open(archive + ".part", "w").close()
        subprocess.run(["curl", "-sS", "-L", "-C", "-", "-o", archive, ANNOTATIONS_URL], check=True)
        os.remove(archive + ".part")
    import zipfile

    with zipfile.ZipFile(archive) as handle:
        handle.extractall(raw)
    if not os.path.isdir(os.path.join(path, "train")):
        raise SystemExit(f"annotations not found at {path} after unpacking {archive}")


def central_directory(args) -> list[dict]:
    from training.remote_zip import read_central_directory

    local, remote = args.central_directory, f"{args.drive_dir}/central_directory.json.gz"
    if not os.path.exists(local) and os.path.exists(remote):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        shutil.copyfile(remote, local)
    entries = read_central_directory(subset.SOURCE_ZIP, cache_path=local)
    if os.path.isdir(os.path.dirname(args.drive_dir.rstrip("/"))) and not os.path.exists(remote):
        try:
            copy_to_drive(local, remote)
        except DriveWriteError as error:
            print(f"central directory not cached on Drive: {error}", flush=True)
    return entries


def load_manifest(args) -> dict:
    """The full manifest from local disk or Drive (built by `manifest`)."""
    for path in (args.manifest, f"{args.drive_dir}/{NAME}.json.gz"):
        if os.path.exists(path):
            if path != args.manifest:
                os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
                shutil.copyfile(path, args.manifest)
            return subset.read_manifest(args.manifest)
    raise SystemExit(f"no {NAME} manifest at {args.manifest} or on Drive: run the manifest step first")


def cmd_manifest(args, event=None) -> dict:
    event = event or (lambda kind, text: print(f"[{kind}] {text}", flush=True))
    drive_copy = f"{args.drive_dir}/{NAME}.json.gz"
    if not args.rebuild and (os.path.exists(args.manifest) or os.path.exists(drive_copy)):
        manifest = load_manifest(args)
        event("manifest", f"using the existing {NAME} manifest: {len(manifest['images'])} images")
        return manifest
    subset_path = next((p for p in (args.subset_manifest, f"{DRIVE}/subset-v1.json.gz") if p and os.path.exists(p)), None)
    if subset_path is None:
        raise SystemExit("subset-v1 manifest not found: pass --subset-manifest (Drive hand-gesture/subset-v1.json.gz)")
    subset_manifest = subset.read_manifest(subset_path)
    if valtest_digest(subset_manifest["images"]) != SUBSET_VALTEST_SHA256:
        raise SystemExit(f"{subset_path}: its val/test images are not the pilots' (digest differs)")
    ensure_annotations(args.annotations)
    index = hagrid.load_index(args.annotations)
    train, valtest, counts = select_full(index, subset_manifest["images"])
    entries = {e["zip_name"]: e for e in central_directory(args)}
    images, missing = manifest_records(train, entries, valtest)
    if len(missing) > args.max_missing:
        raise SystemExit(f"{len(missing)} train images are not in the zip (limit {args.max_missing}), e.g. {missing[:3]}")
    counts["train_images_missing_from_zip"] = len(missing)
    counts["train_images"] = sum(r["split"] == "train" for r in images)
    counts["train_source_bytes"] = sum(int(r["file_size"]) for r in images if r["split"] == "train")
    write_full_manifest(args.manifest, images, args.seed, missing, counts)
    copy_to_drive(args.manifest, drive_copy)
    event("manifest", f"{NAME}: {json.dumps(counts)}")
    return subset.read_manifest(args.manifest)


def open_marker(args, images: list[dict], event=None) -> tuple[dict, list[dict]]:
    """The build's marker on Drive (new if none). Listed files whose Drive copy is missing or short are
    dropped from it first, so this build fetches them again."""
    event = event or (lambda kind, text: print(f"[{kind}] {text}", flush=True))
    plan = plan_shards(images, args.shard_images, args.seed)
    params = marker_params(images, args.shard_images, args.seed)
    marker = read_json(f"{args.drive_dir}/marker.json")
    check_params(marker, params)
    if not marker:
        marker = new_marker(params, plan)
        write_json(f"{args.drive_dir}/marker.json", marker)
        return marker, plan
    bad = drive_mismatches(marker, args.drive_dir)
    if bad:
        for name in bad:
            if name == "labels":
                marker["labels"] = None
            else:
                del marker["shards"][name]
        marker["complete"] = marker_complete(marker)
        marker["updated"] = iso_now()
        write_json(f"{args.drive_dir}/marker.json", marker)
        event("repair", f"unlisted from the marker, Drive copy missing or short (found, listed bytes): {bad}; fetching them again")
    return marker, plan


def cmd_labels(args, event=None) -> dict:
    event = event or (lambda kind, text: print(f"[{kind}] {text}", flush=True))
    manifest = load_manifest(args)
    marker, _ = open_marker(args, manifest["images"], event)
    if marker.get("labels") and os.path.exists(f"{args.drive_dir}/labels-joints.tar.gz"):
        event("labels", f"labels already on Drive: {marker['labels']['files']} files")
        return marker
    ensure_annotations(args.annotations)
    local = f"{args.build_dir}/labels-joints.tar.gz"
    result = write_labels(manifest["images"], args.annotations, local)
    copy_to_drive(local, f"{args.drive_dir}/labels-joints.tar.gz")
    write_json(f"{args.drive_dir}/label_stats.json", result.pop("stats"))
    marker["labels"] = dict(result, completed=iso_now())
    marker["complete"] = marker_complete(marker)
    marker["updated"] = iso_now()
    write_json(f"{args.drive_dir}/marker.json", marker)
    event("labels", f"labels-joints.tar.gz on Drive: {result['files']} files, {result['bytes'] / 1e6:.0f} MB")
    return marker


def cmd_fetch(args, event=None) -> dict:
    event = event or (lambda kind, text: print(f"[{kind}] {text}", flush=True))
    manifest = load_manifest(args)
    marker, plan = open_marker(args, manifest["images"], event)
    encode = train_encode(args.max_side, args.reencode_quality)
    done_encodes = {json.dumps(e["encode"], sort_keys=True) for n, e in marker["shards"].items() if n != VALTEST_SHARD}
    if done_encodes and json.dumps(encode, sort_keys=True) not in done_encodes:
        event("fetch", f"note: earlier train shards used {sorted(done_encodes)}; the remaining ones use {encode}")
    crc = {e["zip_name"]: e["crc32"] for e in central_directory(args)}
    try:
        fetch_shards(plan, marker, drive_dir=args.drive_dir, stage_dir=f"{args.build_dir}/stage",
                     fetch=remote_fetcher(manifest["source_zip"], crc), encode=encode, workers=args.workers,
                     keep_local=args.keep_local, reserve_gb=args.reserve_gb, event=event, max_skips=args.max_skips)
    except DriveWriteError as error:
        listed = len(marker["shards"])
        event("error", f"Drive write failed: {error}. Marker lists {listed} complete shards; local tars stay in {args.build_dir}/stage "
                       "while this VM lives. Free Drive space and rerun (it resumes from the marker, reusing local tars on this VM), "
                       "or rerun with --reencode-quality 85.")
        raise SystemExit(3) from error
    except FetchError as error:
        event("error", f"fetch stopped: {error}")
        raise SystemExit(4) from error
    images = expected_counts(marker, [s["name"] for s in plan if s["name"] in marker["shards"]])
    total = sum(e["bytes"] for e in marker["shards"].values())
    event("fetch", f"{len(marker['shards'])}/{len(plan)} shards on Drive, images {images}, {total / GB:.1f} GB, complete={marker['complete']}")
    return marker


def cmd_build(args) -> None:
    """manifest -> labels -> fetch, with the watcher's status file. The state ends as `uploading` when
    run under the keep-alive cell (HG_DEFER_DONE=1): the cell flushes Drive, then marks it `done`."""
    from training.pilot import Status

    if args.drive_dir.startswith(DRIVE_ROOT):
        wait_for_drive(args.wait_minutes)
    os.makedirs(args.build_dir, exist_ok=True)
    status = Status(args.session, DRIVE, [NAME])
    status.data["state"] = "running"
    status.event("launch", f"{NAME} build on {os.cpu_count()} CPUs: manifest, labels, fetch")
    finished = "uploading" if os.environ.get("HG_DEFER_DONE") == "1" else "done"
    state = "failed"  # an unexpected exception: the keep-alive cell restarts the build, which resumes
    try:
        cmd_manifest(args, status.event)
        cmd_labels(args, status.event)
        marker = cmd_fetch(args, status.event)
        if not marker["complete"]:
            raise SystemExit(f"{NAME} incomplete after fetch")
        status.event("finished", f"{NAME} complete on Drive: {len(marker['shards'])} shards, "
                                 f"{sum(e['bytes'] for e in marker['shards'].values()) / GB:.1f} GB")
        state = finished
    except SystemExit as error:  # a deliberate stop needs the supervisor; a restart would hit the same wall
        status.event("error", f"{NAME} build stopped: {error.code}")
        state = finished
        raise
    except Exception as error:
        status.event("error", f"{NAME} build failed: {type(error).__name__}: {str(error)[:300]}")
        raise
    finally:
        status.data["state"] = state
        status.event("state", f"{NAME} build: {state}")


def cmd_restore(args) -> None:
    if args.drive_dir.startswith(DRIVE_ROOT):
        wait_for_drive(args.wait_minutes)
    os.makedirs(args.root, exist_ok=True)
    info = restore(args.drive_dir, args.root, args.train_shards, args.parallel, args.reserve_gb)
    print("RESTORED", json.dumps(info), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.full")
    parser.add_argument("step", choices=("manifest", "labels", "fetch", "build", "restore"))
    parser.add_argument("--annotations", default=f"{LOCAL}/raw/annotations")
    parser.add_argument("--central-directory", default=f"{LOCAL}/cache/central_directory.json.gz")
    parser.add_argument("--subset-manifest", default=None, help="subset-v1 manifest (default: Drive hand-gesture/subset-v1.json.gz)")
    parser.add_argument("--manifest", default=f"{BUILD_DIR}/{NAME}.json.gz")
    parser.add_argument("--drive-dir", default=DRIVE_DIR)
    parser.add_argument("--build-dir", default=BUILD_DIR)
    parser.add_argument("--root", default=DATA_ROOT, help="restore target")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-images", type=int, default=25000, help="train images per shard (~2.9 GB of originals)")
    parser.add_argument("--max-side", type=int, default=0, help="train images: resize long side to this (0 = keep the original bytes)")
    parser.add_argument("--reencode-quality", type=int, default=None, help="train images: re-encode at this JPEG quality (default: keep)")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--keep-local", action="store_true", help="keep each local shard tar after its Drive copy")
    parser.add_argument("--max-missing", type=int, default=1000, help="train images allowed to be absent from the zip")
    parser.add_argument("--max-skips", type=int, default=100, help="train images per shard allowed to fail after 3 rounds")
    parser.add_argument("--reserve-gb", type=float, default=None, help="free disk kept back (fetch 10, restore 15)")
    parser.add_argument("--train-shards", type=int, default=None, help="restore: only the val/test shard and N train shards")
    parser.add_argument("--parallel", type=int, default=3, help="restore: shards extracted at once")
    parser.add_argument("--wait-minutes", type=float, default=120, help="how long to wait for the Drive mount")
    parser.add_argument("--rebuild", action="store_true", help="manifest: rebuild even if one exists")
    parser.add_argument("--session", default="hgdata", help="build: status file session name")
    parser.add_argument("--deadline", default=None, help="accepted from the keep-alive cell; unused")
    parser.add_argument("--hard-deadline", default=None, help="accepted from the keep-alive cell; unused")
    args = parser.parse_args(argv)
    if args.reserve_gb is None:
        args.reserve_gb = 15 if args.step == "restore" else 10
    if args.reencode_quality is not None and not 1 <= args.reencode_quality <= 100:
        parser.error("--reencode-quality must be 1..100")
    if args.step in ("manifest", "labels", "fetch"):
        if args.drive_dir.startswith(DRIVE_ROOT):
            wait_for_drive(args.wait_minutes)
        os.makedirs(args.build_dir, exist_ok=True)
    {"manifest": cmd_manifest, "labels": cmd_labels, "fetch": cmd_fetch, "build": cmd_build, "restore": cmd_restore}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
