"""Browser labelling pages: part split, page data, and the import of returned labels."""

import json

import pytest

from benchmarks.tools import label_pack
from benchmarks.tools.joint_labels import JOINT_NAMES, LabelFile, Sample, make_header


def samples(n):
    return [Sample(f"clip:{i}", "clip", i, "pose", "FIST", "normal") for i in range(n)]


def test_parts_are_round_robin_and_cover_every_frame_once():
    parts = label_pack.split_parts(samples(11), 5)
    assert [len(part) for part in parts] == [3, 2, 2, 2, 2]
    assert sorted(s.frame for part in parts for s in part) == list(range(11))
    with pytest.raises(ValueError):
        label_pack.split_parts(samples(3), 0)


def test_page_embeds_the_data_and_cannot_close_its_script_early():
    frames = [{"id": "clip:1", "target": "</script><b>", "width": 4, "height": 3, "jpeg": "AA=="}]
    html = label_pack.page_html(2, 5, "pack-x", frames)
    assert "/*PACK_DATA*/null" not in html and "</script><b>" not in html
    payload = html.split("const P = ", 1)[1].split(";\nconst KEY", 1)[0]
    data = json.loads(payload.replace("<\\/", "</"))
    assert (data["part"], data["parts"], data["pack"]) == (2, 5, "pack-x")
    assert data["joints"] == list(JOINT_NAMES) and data["frames"][0]["target"] == "</script><b>"


def write_pack(tmp_path, n=3):
    header = make_header(samples(n), "full", 0, n, ["pose"], "records/clips")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": label_pack.PACK_VERSION, "pack": "p1", "header": header}))
    return manifest


def returned(tmp_path, results, pack="p1", name="r.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"version": label_pack.PACK_VERSION, "pack": pack, "part": 1, "labeller": "can", "results": results}))
    return path


def full_joints(hidden=()):
    return {name: None if name in hidden else [10.0, 20.0] for name in JOINT_NAMES}


def test_import_merges_labelled_and_skipped_frames_and_is_idempotent(tmp_path):
    manifest = write_pack(tmp_path)
    out = tmp_path / "labels.jsonl"
    result = {"status": "labelled", "width": 640, "height": 480, "joints": full_joints({"PINKY_TIP"}), "seconds": 9.5, "at": "t"}
    files = [returned(tmp_path, {"clip:0": result, "clip:1": {"status": "skipped", "width": 640, "height": 480, "joints": None}, "other:9": result})]
    assert label_pack.import_labels(manifest, files, out) == (1, 1)
    assert label_pack.import_labels(manifest, files, out) == (0, 0)
    records = LabelFile.load(out).records
    assert set(records) == {"clip:0", "clip:1"}
    assert records["clip:0"]["joints"]["PINKY_TIP"] is None and records["clip:0"]["labeller"] == "can"
    assert records["clip:0"]["joints"]["WRIST"] == [10.0, 20.0] and records["clip:1"]["status"] == "skipped"


def test_import_refuses_another_pack_or_missing_joints(tmp_path):
    manifest = write_pack(tmp_path)
    out = tmp_path / "labels.jsonl"
    with pytest.raises(SystemExit):
        label_pack.import_labels(manifest, [returned(tmp_path, {}, pack="other")], out)
    partial = {"status": "labelled", "width": 640, "height": 480, "joints": {"WRIST": [1, 2]}}
    with pytest.raises(SystemExit):
        label_pack.import_labels(manifest, [returned(tmp_path, {"clip:0": partial}, name="p.json")], out)
