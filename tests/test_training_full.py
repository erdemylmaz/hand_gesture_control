"""training.full: full-v1 manifest selection, shard plan, marker/resume, disk checks, shards and restore."""

from __future__ import annotations

import gzip
import json
import os
import random
import tarfile

import cv2
import numpy as np
import pytest

from training import full, hagrid, subset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _index(seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    index = []
    for split, users in (("train", 30), ("val", 6), ("test", 6)):
        for number in range(200 if split == "train" else 40):
            gesture = hagrid.HAGRID_CLASSES[number % 5]
            index.append({"id": f"{split}-{number:04d}", "gesture": gesture, "split": split,
                          "user_id": f"{split}-u{rng.randrange(users)}"})
    return index


def _subset_images(index: list[dict]) -> list[dict]:
    """subset-v1-like manifest records for half the val/test images, plus a few train ones."""
    picked = [r for r in index if r["split"] in ("val", "test")][::2] + [r for r in index if r["split"] == "train"][:10]
    return [_record(r) for r in picked]


def _record(image: dict, offset: int = 0) -> dict:
    entry = {"zip_name": hagrid.zip_name(image["gesture"], image["id"]), "header_offset": offset, "compress_size": 100,
             "file_size": 1000, "method": 8, "crc32": 0}
    return subset.manifest_record(image, entry)


def _entries(index: list[dict]) -> dict:
    return {hagrid.zip_name(r["gesture"], r["id"]): {"zip_name": hagrid.zip_name(r["gesture"], r["id"]), "header_offset": i,
                                                     "compress_size": 100, "file_size": 1000 + i, "method": 8, "crc32": 0}
            for i, r in enumerate(index)}


# ---------------------------------------------------------------- manifest selection --------------


def test_select_full_takes_every_train_image_and_the_subset_val_test():
    index = _index()
    subset_images = _subset_images(index)
    train, valtest, counts = full.select_full(index, subset_images)
    assert {r["id"] for r in train} == {r["id"] for r in index if r["split"] == "train"}
    assert {r["id"] for r in valtest} == {r["id"] for r in subset_images if r["split"] != "train"}
    assert counts["train_images"] == 200 and counts["val_images"] + counts["test_images"] == len(valtest)


def test_select_full_keeps_a_two_split_person_in_train_only():
    index = _index()
    leak_user = next(r["user_id"] for r in index if r["split"] == "train")
    index.append({"id": "test-leak", "gesture": "call", "split": "test", "user_id": leak_user})
    train, valtest, _ = full.select_full(index, _subset_images(index[:-1]))
    assert "test-leak" not in {r["id"] for r in train + valtest}
    assert sum(r["user_id"] == leak_user for r in train) >= 1


def test_select_full_refuses_a_val_test_person_in_train():
    index = _index()
    subset_images = _subset_images(index)
    val_user = next(r["user_id"] for r in subset_images if r["split"] == "val")
    index.append({"id": "train-extra", "gesture": "call", "split": "train", "user_id": val_user})
    # the person now owns train (first split), so their subset val images would leak
    with pytest.raises(AssertionError, match="more than one split"):
        full.select_full(index, subset_images)


def test_manifest_records_keep_the_format_and_list_missing():
    index = _index()
    train, valtest, _ = full.select_full(index, _subset_images(index))
    entries = _entries(index)
    gone = hagrid.zip_name(train[3]["gesture"], train[3]["id"])
    del entries[gone]
    images, missing = full.manifest_records(train, entries, valtest)
    assert missing == [train[3]["id"]]
    assert all(tuple(r) == subset.MANIFEST_KEYS for r in images)
    assert len(images) == len(train) - 1 + len(valtest)
    assert [hagrid.SPLITS.index(r["split"]) for r in images] == sorted(hagrid.SPLITS.index(r["split"]) for r in images)


def test_written_manifest_reads_back_with_the_val_test_digest(tmp_path):
    index = _index()
    train, valtest, counts = full.select_full(index, _subset_images(index))
    images, missing = full.manifest_records(train, _entries(index), valtest)
    path = str(tmp_path / "full-v1.json.gz")
    full.write_full_manifest(path, images, seed=0, missing=missing, counts=counts)
    manifest = subset.read_manifest(path)
    assert manifest["name"] == "full-v1" and manifest["images"] == images
    assert manifest["val_test_sha256"] == full.valtest_digest(valtest)
    assert manifest["source_zip"] == subset.SOURCE_ZIP


def test_committed_subset_val_test_matches_the_pinned_digest():
    manifest = subset.read_manifest(os.path.join(REPO, "training", "manifests", "subset-v1.json.gz"))
    assert full.valtest_digest(manifest["images"]) == full.SUBSET_VALTEST_SHA256


# ---------------------------------------------------------------- shard plan and marker -----------


def _images(n_train: int = 23, n_val: int = 4, n_test: int = 3) -> list[dict]:
    images = []
    for split, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        for number in range(count):
            image = {"id": f"{split}{number:03d}", "gesture": "call", "split": split, "user_id": f"{split}-u"}
            images.append(_record(image, offset=number))
    return images


def test_plan_shards_puts_val_test_first_then_even_train_shards():
    images = _images()
    plan = full.plan_shards(images, shard_images=10, seed=0)
    assert [s["name"] for s in plan] == ["shard-0000.tar", "shard-0001.tar", "shard-0002.tar", "shard-0003.tar"]
    assert plan[0]["counts"] == {"test": 3, "val": 4}
    assert [s["counts"]["train"] for s in plan[1:]] == [10, 10, 3]
    ids = [r["id"] for s in plan for r in s["images"]]
    assert sorted(ids) == sorted(r["id"] for r in images) and len(ids) == len(set(ids))


def test_plan_shards_is_deterministic_and_order_independent():
    images = _images()
    shuffled = list(images)
    random.Random(4).shuffle(shuffled)
    names = lambda plan: [[r["id"] for r in s["images"]] for s in plan]  # noqa: E731
    assert names(full.plan_shards(images, 10, 0)) == names(full.plan_shards(shuffled, 10, 0))
    assert names(full.plan_shards(images, 10, 0))[1:] != names(full.plan_shards(images, 10, 1))[1:]


def test_marker_params_must_match_to_resume():
    images = _images()
    params = full.marker_params(images, 10, 0)
    marker = full.new_marker(params, full.plan_shards(images, 10, 0))
    full.check_params(None, params)
    full.check_params(marker, params)
    with pytest.raises(SystemExit, match="other settings"):
        full.check_params(marker, full.marker_params(images, 12, 0))
    with pytest.raises(SystemExit, match="other settings"):
        full.check_params(marker, full.marker_params(images[:-1], 10, 0))


def test_shards_todo_and_complete_follow_the_marker():
    images = _images()
    plan = full.plan_shards(images, 10, 0)
    marker = full.new_marker(full.marker_params(images, 10, 0), plan)
    assert [s["name"] for s in full.shards_todo(plan, marker)] == [s["name"] for s in plan]
    for shard in plan[:2]:
        marker["shards"][shard["name"]] = {"counts": shard["counts"]}
    assert [s["name"] for s in full.shards_todo(plan, marker)] == ["shard-0002.tar", "shard-0003.tar"]
    for shard in plan[2:]:
        marker["shards"][shard["name"]] = {"counts": shard["counts"]}
    assert not full.marker_complete(marker)  # labels still missing
    marker["labels"] = {"files": 30}
    assert full.marker_complete(marker)


# ---------------------------------------------------------------- disk checks ---------------------


def test_check_free_stops_with_a_clear_message():
    assert full.check_free("/", 5e9, "x", free_bytes=6e9) == 6e9
    with pytest.raises(SystemExit, match=r"not enough disk for restoring: 4\.0 GB free at /data, 5\.0 GB needed"):
        full.check_free("/data", 5e9, "restoring", free_bytes=4e9)


def test_fetch_and_restore_need_bytes():
    shard = {"images": [{"file_size": 1000}] * 5}
    assert full.fetch_need_bytes(shard, reserve_gb=1) == 2 * 5000 + 1e9
    marker = {"shards": {"a": {"bytes": 100}, "b": {"bytes": 50}}, "labels": {"files": 10}}
    assert full.restore_need_bytes(marker, ["a", "b"], [], reserve_gb=0) == 150 + 4096 * 10
    assert full.restore_need_bytes(marker, ["a", "b"], ["a", "labels"], reserve_gb=1) == 50 + 1e9


def test_restore_selection_full_partial_and_refusals():
    plan = [{"name": n} for n in ("shard-0000.tar", "shard-0001.tar", "shard-0002.tar")]
    marker = {"plan": plan, "shards": {"shard-0000.tar": {}, "shard-0001.tar": {}}, "labels": {"files": 1}}
    with pytest.raises(SystemExit, match="not complete"):
        full.restore_selection(marker, None)
    assert full.restore_selection(marker, 1) == ["shard-0000.tar", "shard-0001.tar"]
    with pytest.raises(SystemExit, match="only 1 train shards"):
        full.restore_selection(marker, 2)
    marker["shards"]["shard-0002.tar"] = {}
    assert full.restore_selection(marker, None) == [p["name"] for p in plan]
    with pytest.raises(SystemExit, match="labels"):
        full.restore_selection(dict(marker, labels=None), 1)


def test_expected_counts_leave_out_skipped_images():
    marker = {"shards": {"s0": {"counts": {"val": 4, "test": 3}}, "s1": {"counts": {"train": 9}}, "s2": {"counts": {"train": 10}}}}
    assert full.expected_counts(marker, ["s0", "s1", "s2"]) == {"val": 4, "test": 3, "train": 19}


# ---------------------------------------------------------------- JPEG ----------------------------


def _jpeg(width: int, height: int, quality: int = 100) -> bytes:
    rng = np.random.default_rng(0)
    image = (rng.random((height, width, 3)) * 255).astype(np.uint8)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def test_transform_jpeg_keeps_originals_by_default_and_resizes_or_reencodes_on_request():
    data = _jpeg(120, 90)
    assert full.transform_jpeg(data, 0, None) is data
    small = full.transform_jpeg(data, 60, None)
    assert cv2.imdecode(np.frombuffer(small, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (45, 60)
    reencoded = full.transform_jpeg(data, 0, 50)
    assert len(reencoded) < len(data)
    already_small = _jpeg(40, 30, quality=30)
    assert full.transform_jpeg(already_small, 0, 95) == already_small  # a bigger re-encode is not kept


# ---------------------------------------------------------------- shards, Drive, restore ----------


def _fake_fetch(failing: set[str] | None = None):
    calls = []

    def fetch(image):
        calls.append(image["id"])
        if failing and image["id"] in failing:
            raise OSError("network")
        return _jpeg(40, 30) if image["split"] != "train" else f"jpeg-bytes-{image['id']}".encode()

    fetch.calls = calls
    return fetch


def _annotations(tmp_path, images) -> str:
    root = tmp_path / "annotations"
    for split in hagrid.SPLITS:
        (root / split).mkdir(parents=True)
        data = {r["id"]: {"bboxes": [[0.1, 0.2, 0.3, 0.4]], "labels": ["call"], "user_id": r["user_id"],
                          "hand_landmarks": [[[0.2, 0.3]] * 21]}
                for r in images if r["split"] == split}
        (root / split / "call.json").write_text(json.dumps(data))
    (root / "train" / ".ipynb_checkpoints").mkdir()  # ignored, like the real archive's copies
    return str(root)


def _build(tmp_path, images, copy=full.copy_to_drive, fetch=None, keep_local=False):
    drive = str(tmp_path / "drive")
    plan = full.plan_shards(images, 10, 0)
    marker = full.new_marker(full.marker_params(images, 10, 0), plan)
    labels = full.write_labels(images, _annotations(tmp_path, images), str(tmp_path / "labels.tar.gz"))
    full.copy_to_drive(str(tmp_path / "labels.tar.gz"), f"{drive}/labels-joints.tar.gz")
    labels.pop("stats")
    marker["labels"] = labels
    fetch = fetch or _fake_fetch()
    full.fetch_shards(plan, marker, drive_dir=drive, stage_dir=str(tmp_path / "stage"), fetch=fetch,
                      encode=full.train_encode(0, None), workers=4, keep_local=keep_local, reserve_gb=0, copy=copy,
                      event=lambda kind, text: None)
    return drive, plan, marker


def test_shards_on_drive_match_the_marker_and_restore_verifies_counts(tmp_path):
    images = _images()
    drive, plan, marker = _build(tmp_path, images)
    on_disk = json.load(open(f"{drive}/marker.json"))
    assert on_disk["complete"] and set(on_disk["shards"]) == {s["name"] for s in plan}
    for name, entry in on_disk["shards"].items():
        assert full.sha256_file(f"{drive}/shards/{name}") == entry["sha256"]
        assert os.path.getsize(f"{drive}/shards/{name}") == entry["bytes"]
    assert not os.listdir(tmp_path / "stage")  # local tars removed after a verified copy
    with tarfile.open(f"{drive}/shards/shard-0001.tar") as tar:
        member = tar.getmembers()[0]
        assert member.name.startswith("joints/images/train/") and member.mtime == full.TAR_MTIME
    root = str(tmp_path / "root")
    os.makedirs(root)
    info = full.restore(drive, root, reserve_gb=0, log=lambda text: None)
    assert info["complete"] and info["images"] == {"train": 23, "val": 4, "test": 3}
    assert info["labels"] == {"train": 23, "val": 4, "test": 3}
    train_id = plan[1]["images"][0]["id"]
    assert open(f"{root}/joints/images/train/{train_id}.jpg", "rb").read() == f"jpeg-bytes-{train_id}".encode()
    label = open(f"{root}/joints/labels/train/{train_id}.txt").read()
    assert label == hagrid.joints_line(hagrid.hands({"bboxes": [[0.1, 0.2, 0.3, 0.4]], "labels": ["call"],
                                                     "hand_landmarks": [[[0.2, 0.3]] * 21]})[0]) + "\n"
    assert "kpt_shape: [21, 3]" in open(f"{root}/joints.yaml").read()
    # val/test go through the pilots' resize (long side 512): a small image keeps its bytes
    val_id = plan[0]["images"][-1]["id"]
    assert os.path.getsize(f"{root}/joints/images/val/{val_id}.jpg") == len(_jpeg(40, 30))
    # a second restore skips the extracted shards; a missing file is caught by the count check
    again = full.restore(drive, root, reserve_gb=0, log=lambda text: None)
    assert again["images"] == info["images"]
    os.remove(f"{root}/joints/images/train/{train_id}.jpg")
    with pytest.raises(SystemExit, match="counts differ"):
        full.restore(drive, root, reserve_gb=0, log=lambda text: None)


def test_restore_puts_back_saved_label_caches(tmp_path):
    drive, _, marker = _build(tmp_path, _images())
    root = str(tmp_path / "root")
    os.makedirs(root)
    info = full.restore(drive, root, reserve_gb=0, log=lambda text: None)
    assert info["caches_restored"] == []
    os.makedirs(info["cache_dir"])
    open(f"{info['cache_dir']}/train.cache", "wb").write(b"cache")
    info = full.restore(drive, root, reserve_gb=0, log=lambda text: None)
    assert info["caches_restored"] == ["train"]
    assert open(f"{root}/joints/labels/train.cache", "rb").read() == b"cache"


def test_restore_refuses_when_disk_is_short(tmp_path, monkeypatch):
    drive, _, _ = _build(tmp_path, _images())
    root = str(tmp_path / "root")
    os.makedirs(root)
    with pytest.raises(SystemExit, match="not enough disk"):
        full.restore(drive, root, reserve_gb=1e9, log=lambda text: None)


def test_drive_write_failure_stops_cleanly_and_a_rerun_reuses_the_local_tar(tmp_path):
    images = _images()
    failing = {"name": "shard-0002.tar"}

    def flaky_copy(source, target):
        if os.path.basename(target) == failing["name"]:
            raise full.DriveWriteError(f"{failing['name']}: OSError: [Errno 28] No space left on device")
        full.copy_to_drive(source, target)

    with pytest.raises(full.DriveWriteError, match="shard-0002.tar"):
        _build(tmp_path, images, copy=flaky_copy)
    marker = json.load(open(tmp_path / "drive" / "marker.json"))
    assert set(marker["shards"]) == {"shard-0000.tar", "shard-0001.tar"}  # only complete shards listed
    assert os.path.exists(tmp_path / "stage" / "shard-0002.tar")  # local data intact
    assert os.path.exists(tmp_path / "stage" / "shard-0002.tar.json")
    # rerun: the marker resumes; shard-0002 is not fetched again
    plan = full.plan_shards(images, 10, 0)
    fetch = _fake_fetch()
    full.fetch_shards(plan, marker, drive_dir=str(tmp_path / "drive"), stage_dir=str(tmp_path / "stage"), fetch=fetch,
                      encode=full.train_encode(0, None), workers=2, reserve_gb=0, event=lambda kind, text: None)
    assert set(marker["shards"]) == {s["name"] for s in plan}
    assert {r["id"] for r in plan[2]["images"]}.isdisjoint(fetch.calls)
    # shard-0003 may have been fetched while shard-0002 was copying; its local tar is reused too
    assert set(fetch.calls) <= {r["id"] for r in plan[3]["images"]}


def test_copy_to_drive_reports_a_short_copy(tmp_path, monkeypatch):
    source = tmp_path / "a.tar"
    source.write_bytes(b"x" * 100)
    real = os.path.getsize
    monkeypatch.setattr(full.os.path, "getsize", lambda path: 10 if str(path).endswith("drive/a.tar") else real(path))
    with pytest.raises(full.DriveWriteError, match="10 bytes on Drive, 100 written locally"):
        full.copy_to_drive(str(source), str(tmp_path / "drive" / "a.tar"))


def test_copy_to_drive_turns_os_errors_into_a_named_failure(tmp_path):
    source = tmp_path / "a.tar"
    source.write_bytes(b"x")
    blocker = tmp_path / "drive"
    blocker.write_text("a file where the folder should be")
    with pytest.raises(full.DriveWriteError, match="a.tar"):
        full.copy_to_drive(str(source), str(blocker / "shards" / "a.tar"))


def test_failing_images_are_retried_then_skipped_only_in_train(tmp_path):
    images = _images()
    plan = full.plan_shards(images, 10, 0)
    bad_train = plan[1]["images"][0]["id"]
    fetch = _fake_fetch({bad_train})
    path, entry = full.write_shard(plan[1], str(tmp_path / "stage"), fetch, full.train_encode(0, None), workers=2,
                                   log=lambda text: None)
    assert entry["skipped"] == [bad_train] and entry["counts"] == {"train": 9}
    assert fetch.calls.count(bad_train) == 3
    with pytest.raises(full.FetchError, match="still failing"):
        full.write_shard(plan[2], str(tmp_path / "stage2"), _fake_fetch({r["id"] for r in plan[2]["images"][:3]}),
                         full.train_encode(0, None), workers=2, max_skips=2, log=lambda text: None)
    with pytest.raises(full.FetchError, match="shard-0000"):
        full.write_shard(plan[0], str(tmp_path / "stage3"), _fake_fetch({plan[0]["images"][0]["id"]}),
                         full.train_encode(0, None), workers=2, log=lambda text: None)


def test_write_labels_streams_every_manifest_image_and_refuses_gaps(tmp_path):
    images = _images()
    root = _annotations(tmp_path, images)
    result = full.write_labels(images, root, str(tmp_path / "labels.tar.gz"))
    assert result["files"] == len(images) and result["counts"] == {"train": 23, "val": 4, "test": 3}
    assert result["stats"]["train"]["hands_with_landmarks"] == 23
    with tarfile.open(tmp_path / "labels.tar.gz") as tar:
        names = tar.getnames()
    assert len(names) == len(images) and all(n.startswith("joints/labels/") for n in names)
    extra = images + [_record({"id": "nowhere", "gesture": "call", "split": "train", "user_id": "x"})]
    with pytest.raises(SystemExit, match="no annotation"):
        full.write_labels(extra, root, str(tmp_path / "labels2.tar.gz"))
    assert not os.path.exists(tmp_path / "labels2.tar.gz")


def test_build_steps_resume_from_the_drive_manifest(tmp_path, monkeypatch):
    images = _images()
    drive = tmp_path / "drive"
    path = str(tmp_path / "build" / "full-v1.json.gz")
    full.write_full_manifest(path, images, seed=0, missing=[], counts={})
    os.makedirs(drive)
    os.replace(path, drive / "full-v1.json.gz")  # a fresh VM: only Drive has it
    args = type("Args", (), {"manifest": path, "drive_dir": str(drive), "rebuild": False})()
    manifest = full.cmd_manifest(args, event=lambda kind, text: None)
    assert manifest["images"] == images and os.path.exists(path)
    with gzip.open(path, "rt") as handle:
        assert json.load(handle)["name"] == "full-v1"


def test_a_short_drive_copy_is_unlisted_on_build_resume_and_refused_by_restore(tmp_path):
    images = _images()
    drive, plan, marker = _build(tmp_path, images)
    # a VM lost while Drive was still uploading shard-0002: listed in the marker, short on Drive
    short = f"{drive}/shards/shard-0002.tar"
    with open(short, "r+b") as handle:
        handle.truncate(1000)
    assert full.drive_mismatches(marker, drive) == {"shard-0002.tar": (1000, marker["shards"]["shard-0002.tar"]["bytes"])}
    root = str(tmp_path / "root")
    os.makedirs(root)
    # a full restore checks every listed file up front; a probe restore only the shards it extracts
    with pytest.raises(SystemExit, match="shard-0002.tar"):
        full.restore(drive, root, reserve_gb=0, log=lambda text: None)
    probe_root = str(tmp_path / "probe-root")
    os.makedirs(probe_root)
    assert full.restore(drive, probe_root, train_shards=1, reserve_gb=0, log=lambda text: None)["shards"] == ["shard-0000.tar", "shard-0001.tar"]
    with pytest.raises(SystemExit, match="shard-0002.tar"):
        full.restore(drive, probe_root, train_shards=2, reserve_gb=0, log=lambda text: None)
    events = []
    args = type("Args", (), {"drive_dir": drive, "shard_images": 10, "seed": 0})()
    repaired, _ = full.open_marker(args, images, event=lambda kind, text: events.append(kind))
    assert "shard-0002.tar" not in repaired["shards"] and not repaired["complete"] and events == ["repair"]
    assert "shard-0002.tar" not in json.load(open(f"{drive}/marker.json"))["shards"]
    fetch = _fake_fetch()
    full.fetch_shards(plan, repaired, drive_dir=drive, stage_dir=str(tmp_path / "stage"), fetch=fetch,
                      encode=full.train_encode(0, None), workers=4, reserve_gb=0, event=lambda kind, text: None)
    assert set(fetch.calls) == {r["id"] for r in plan[2]["images"]}  # only the short shard again
    assert full.drive_mismatches(repaired, drive) == {} and repaired["complete"]
    info = full.restore(drive, root, reserve_gb=0, log=lambda text: None)
    assert info["images"] == {"train": 23, "val": 4, "test": 3}
