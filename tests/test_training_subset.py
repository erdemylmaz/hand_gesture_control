"""training.subset: balanced seeded sampling, split disjointness, manifest format."""

from __future__ import annotations

import collections
import gzip
import json
import random

import pytest

from training import hagrid, subset


def _index(seed: int = 3) -> list[dict]:
    rng = random.Random(seed)
    index = []
    sizes = {"train": 60, "val": 12, "test": 12}
    for split, per_class in sizes.items():
        for gesture in hagrid.HAGRID_CLASSES:
            count = 5 if gesture == "no_gesture" else per_class
            for number in range(count):
                index.append({
                    "id": f"{split}-{gesture}-{number}",
                    "gesture": gesture,
                    "split": split,
                    "user_id": f"{split}-user-{rng.randrange(40)}",
                })
    return index


def test_water_fill_is_even_and_respects_capacity():
    assert subset.water_fill(10, {"a": 100, "b": 100}) == {"a": 5, "b": 5}
    assert subset.water_fill(10, {"a": 2, "b": 100}) == {"a": 2, "b": 8}
    assert subset.water_fill(7, {"b": 100, "a": 100}) == {"a": 4, "b": 3}  # remainder in name order
    assert subset.water_fill(50, {"a": 3, "b": 4}) == {"a": 3, "b": 4}
    assert subset.water_fill(5, {"a": 0, "b": 9}) == {"a": 0, "b": 5}


def test_sample_is_balanced_and_takes_what_small_classes_have():
    selected = subset.sample(_index(), seed=0, targets={"train": 340, "val": 68, "test": 68})
    counts = collections.Counter((r["split"], r["gesture"]) for r in selected)
    train = [counts[("train", g)] for g in hagrid.HAGRID_CLASSES if g != "no_gesture"]
    assert counts[("train", "no_gesture")] == 5
    assert max(train) - min(train) <= 1 and sum(train) + 5 == 340
    assert sum(counts[("val", g)] for g in hagrid.HAGRID_CLASSES) == 68


def test_sample_is_deterministic_and_order_independent():
    index = _index()
    shuffled = list(index)
    random.Random(9).shuffle(shuffled)
    targets = {"train": 200, "val": 40, "test": 40}
    first = {r["id"] for r in subset.sample(index, seed=5, targets=targets)}
    again = {r["id"] for r in subset.sample(shuffled, seed=5, targets=targets)}
    other = {r["id"] for r in subset.sample(index, seed=6, targets=targets)}
    assert first == again
    assert first != other


def test_users_in_two_official_splits_stay_in_the_first():
    index = _index()
    index.append({"id": "leak", "gesture": "call", "split": "test", "user_id": index[0]["user_id"]})
    owner = subset.split_owner(index)
    assert owner[index[0]["user_id"]] == "train"
    selected = subset.sample(index, seed=0, targets={"train": 3000, "val": 600, "test": 600})
    assert "leak" not in {r["id"] for r in selected}
    subset.check_user_disjoint(selected)


def test_check_user_disjoint_raises_on_overlap():
    images = [{"user_id": "u", "split": "train"}, {"user_id": "u", "split": "test"}]
    with pytest.raises(AssertionError, match="more than one split"):
        subset.check_user_disjoint(images)


def test_manifest_has_the_contract_format(tmp_path):
    image = {"id": "x1", "gesture": "call", "split": "val", "user_id": "u"}
    entry = {"zip_name": "HaGRIDv2_dataset_512/call/x1.jpg", "header_offset": 10, "compress_size": 5,
             "file_size": 7, "method": 8, "crc32": 1}
    record = subset.manifest_record(image, entry)
    assert tuple(record) == ("id", "gesture", "split", "user_id", "zip_name", "header_offset",
                             "compress_size", "file_size", "method")
    path = str(tmp_path / "subset-v1.json.gz")
    subset.write_manifest(path, [record], seed=4)
    with gzip.open(path, "rt") as handle:
        manifest = json.load(handle)
    assert manifest == {"version": 1, "source_zip": subset.SOURCE_ZIP, "seed": 4, "images": [record]}


def test_label_lines_cover_three_tasks():
    annotation = {"bboxes": [[0.1, 0.1, 0.2, 0.2]], "labels": ["like"], "hand_landmarks": [[]], "user_id": "u"}
    lines = subset.label_lines(annotation)
    assert set(lines) == {"joints", "gestures", "hands"}
    assert lines["gestures"][0].split()[0] == str(hagrid.CLASS_INDEX["like"])
    assert len(lines["joints"][0].split()) == 68
