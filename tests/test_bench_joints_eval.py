"""Joint error against human labels, with every expected number worked out by hand."""

import numpy as np
import pytest

from benchmarks import joints_eval
from benchmarks.clips.labels import Segment, read_labels, write_labels
from benchmarks.clips.protocol import PROTOCOL_VERSION
from benchmarks.clips.video import ClipWriter
from benchmarks.tools.joint_labels import JOINT_NAMES, LabelFile, Sample, make_header
from src.vision.detector import DetectionResult, Hand, Landmark

JOINTS = ["WRIST", "THUMB_TIP", "INDEX_FINGER_TIP", "MIDDLE_FINGER_TIP"]


def hand(**points):
    """21 pixel points, all far away except the named joints."""
    result = [(500.0, 500.0)] * 21
    for name, point in points.items():
        result[JOINT_NAMES.index(name)] = point
    return result


RECORDS = [
    # Box 20 x 40 -> size 40. Errors 2, 4 and 0 px: 0.05, 0.1 and 0.
    {"id": "r1", "status": "labelled", "joints": {"WRIST": [10, 10], "THUMB_TIP": [30, 10], "INDEX_FINGER_TIP": [10, 50], "MIDDLE_FINGER_TIP": None}},
    # Size 20, but the backend finds no hand: three visible joints missed.
    {"id": "r2", "status": "labelled", "joints": {"WRIST": [0, 0], "THUMB_TIP": [20, 0], "INDEX_FINGER_TIP": None, "MIDDLE_FINGER_TIP": [0, 20]}},
    {"id": "r3", "status": "skipped", "joints": None},
    # One visible joint: no hand size.
    {"id": "r4", "status": "labelled", "joints": {"WRIST": [5, 5], "THUMB_TIP": None, "INDEX_FINGER_TIP": None, "MIDDLE_FINGER_TIP": None}},
    # Size 10. Errors 5, 0, 0.5 and 0 px: 0.5, 0, 0.05 and 0.
    {"id": "r5", "status": "labelled", "joints": {"WRIST": [0, 0], "THUMB_TIP": [10, 0], "INDEX_FINGER_TIP": [0, 10], "MIDDLE_FINGER_TIP": [10, 10]}},
]
PREDICTIONS = {
    "r1": [hand(), hand(WRIST=(12, 10), THUMB_TIP=(30, 14), INDEX_FINGER_TIP=(10, 50))],  # The closer hand counts.
    "r2": [],
    "r5": [hand(WRIST=(3, 4), THUMB_TIP=(10, 0), INDEX_FINGER_TIP=(0, 10.5), MIDDLE_FINGER_TIP=(10, 10))],
}


def test_frame_counts():
    result = joints_eval.score_joints(RECORDS, PREDICTIONS, JOINTS)
    assert result["frames"] == {"labelled": 4, "skipped": 1, "unusable": 1, "no_hand": 1, "evaluated": 2}


def test_per_joint_errors_and_pck():
    per_joint = joints_eval.score_joints(RECORDS, PREDICTIONS, JOINTS)["per_joint"]
    assert per_joint["WRIST"] == {
        "joints": 2,
        "joints_no_hand": 1,
        "mean_error": 0.275,
        "median_error": 0.275,
        "mean_error_px": 3.5,
        "pck": {"0.05": 0.5, "0.1": 0.5},
        "pck_all": {"0.05": pytest.approx(1 / 3, abs=1e-4), "0.1": pytest.approx(1 / 3, abs=1e-4)},
    }
    assert per_joint["THUMB_TIP"]["mean_error"] == 0.05
    assert per_joint["THUMB_TIP"]["pck"] == {"0.05": 0.5, "0.1": 1.0}
    assert per_joint["THUMB_TIP"]["pck_all"]["0.1"] == pytest.approx(2 / 3, abs=1e-4)
    assert per_joint["INDEX_FINGER_TIP"]["pck_all"] == {"0.05": 1.0, "0.1": 1.0}
    assert per_joint["MIDDLE_FINGER_TIP"]["joints"] == 1 and per_joint["MIDDLE_FINGER_TIP"]["pck_all"]["0.1"] == 0.5


def test_overall_pools_every_joint():
    overall = joints_eval.score_joints(RECORDS, PREDICTIONS, JOINTS)["overall"]
    assert (overall["joints"], overall["joints_no_hand"]) == (7, 3)
    assert overall["mean_error"] == pytest.approx(0.1)
    assert overall["pck"] == {"0.05": pytest.approx(5 / 7, abs=1e-4), "0.1": pytest.approx(6 / 7, abs=1e-4)}
    assert overall["pck_all"]["0.1"] == 0.6


def test_groups_split_the_same_errors():
    groups = {"r1": "normal", "r2": "dim", "r5": "dim"}
    by_group = joints_eval.score_joints(RECORDS, PREDICTIONS, JOINTS, groups=groups)["by_group"]
    assert (by_group["normal"]["joints"], by_group["normal"]["joints_no_hand"]) == (3, 0)
    assert (by_group["dim"]["joints"], by_group["dim"]["joints_no_hand"]) == (4, 3)


class PointBackend:
    """One hand with every landmark at the same normalized point, per frame index."""

    def __init__(self, times):
        self.frames = {int(t * 1000): index for index, t in enumerate(times)}
        self.calls = []

    def detect(self, image, timestamp_ms=None):
        index = self.frames[timestamp_ms]
        self.calls.append(index)
        points = tuple(Landmark(0.25 + index / 100, 0.5, 0.0) for _ in range(21))
        found = (Hand(points, points, "Left", 0.9),) if index != 3 else ()
        return DetectionResult(timestamp_ms, image.shape[1], image.shape[0], found)

    def close(self):
        pass


@pytest.fixture
def clip(tmp_path):
    writer = ClipWriter(tmp_path / "c.mp4", (64, 48), 30.0)
    for _ in range(12):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    header = {"protocol": PROTOCOL_VERSION, "clip_id": "c", "condition": "dim", "video": "c.mp4", "mirrored": True}
    times = [2.0 + index / 30 for index in range(12)]
    write_labels(tmp_path / "c.jsonl", header, times, list(range(12)), [Segment(0, "pose", "FIST", 1, 0, 1, 11, 12)], [], {})
    return read_labels(tmp_path / "c.jsonl")


def test_predict_frames_runs_in_order_to_the_last_wanted_frame_and_returns_pixels(clip):
    backend = PointBackend(clip.timestamps)
    hands = joints_eval.predict_frames(clip, {2, 5}, lambda: backend)
    assert backend.calls == [0, 1, 2, 3, 4, 5]
    assert set(hands) == {2, 5}
    assert hands[5][0][0] == pytest.approx((0.30 * 64, 0.5 * 48))


def test_evaluate_matches_labels_to_their_frames(clip, tmp_path):
    samples = [Sample(f"c:{frame}", "c", frame, "pose", "FIST", "dim") for frame in (2, 3)]
    file = LabelFile.create(tmp_path / "l.jsonl", make_header(samples, "quick", 0, 2, ["pose"], "x"))
    # Frame 2: hand at x = 0.27 * 64 = 17.28 px, y = 24 px for every joint.
    labelled = {name: None for name in file.header["joints"]}
    labelled["WRIST"], labelled["THUMB_TIP"] = [17.28, 24.0], [17.28, 44.0]
    file.append({"id": "c:2", "clip": "c", "frame": 2, "status": "labelled", "joints": labelled})
    file.append({"id": "c:3", "clip": "c", "frame": 3, "status": "labelled", "joints": labelled})
    result = joints_eval.evaluate(file, {"c": clip}, lambda: PointBackend(clip.timestamps))
    assert result["frames"]["evaluated"] == 1 and result["frames"]["no_hand"] == 1
    assert result["per_joint"]["WRIST"]["mean_error"] == pytest.approx(0.0, abs=1e-6)
    assert result["per_joint"]["THUMB_TIP"]["mean_error"] == pytest.approx(1.0)  # 20 px off, size 20.
    assert set(result["by_condition"]) == {"dim"} and set(result["by_target"]) == {"FIST"}
    assert "### x" in "\n".join(joints_eval.render("x", result))


class Spec:
    def __init__(self, name, available=True, provides_landmarks=True):
        self.name, self.label, self.available, self.provides_landmarks = name, name, available, provides_landmarks
        self.model_path = f"/nowhere/{name}.onnx"


def test_cli_refuses_unknown_and_missing_backends(clip, tmp_path, monkeypatch, capsys):
    import src.vision.backends as backends

    samples = [Sample("c:2", "c", 2, "pose", "FIST", "dim")]
    labels = tmp_path / "labels" / "l.jsonl"  # Kept out of the clips folder, as the tool does.
    file = LabelFile.create(labels, make_header(samples, "quick", 0, 1, ["pose"], "x"))
    file.append({"id": "c:2", "clip": "c", "frame": 2, "status": "labelled", "joints": {"WRIST": [1, 2], "THUMB_TIP": [5, 9]}})
    monkeypatch.setattr(backends, "available_backends", lambda: [Spec("there"), Spec("gone", available=False)])
    base = ["--labels", str(labels), "--clips", str(clip.label_path.parent), "--out", str(tmp_path / "out")]
    assert joints_eval.main([*base, "--backend", "nope"]) == 2
    assert joints_eval.main([*base, "--backend", "gone"]) == 2
    err = capsys.readouterr().err
    assert "unknown backend 'nope'" in err and "no model file" in err
    assert not (tmp_path / "out").exists()
