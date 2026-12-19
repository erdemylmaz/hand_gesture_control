"""Joint labelling: frame sampling, the resumable label file, clicks and the zoom mapping."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from benchmarks.clips.labels import Clip, Segment
from benchmarks.tools import label_joints
from benchmarks.tools.joint_labels import (
    FULL_JOINTS,
    JOINT_NAMES,
    QUICK_JOINTS,
    JointClicks,
    LabelFile,
    ZoomView,
    make_header,
    plan_samples,
)
from src.vision.detector import HandLandmark


def fake_clip(clip_id, poses=4, condition="normal"):
    """Pose segments of 80 frames at 32 fps (exact steps): GO at +8, the 1 s settle ends at
    +40 and the hold at +64, so 24 scored frames each. A rest segment follows them."""
    segments = [Segment(i, "pose", f"P{i}", 1, i * 80, i * 80 + 8, i * 80 + 64, i * 80 + 80) for i in range(poses)]
    rest = poses * 80
    segments.append(Segment(poses, "rest", "hands_out_of_view", 1, rest, rest + 8, rest + 64, rest + 80))
    times = tuple(1.0 + index / 32 for index in range(rest + 80))
    return Clip(Path(f"{clip_id}.jsonl"), {"clip_id": clip_id, "condition": condition}, times, tuple(segments), {})


CLIPS = [fake_clip("a"), fake_clip("b"), fake_clip("c", condition="dim")]


def test_sampling_is_seeded_and_spreads_over_clips_before_repeating():
    first = plan_samples(CLIPS, 10, seed=4)
    assert first == plan_samples(CLIPS, 10, seed=4)
    assert first != plan_samples(CLIPS, 10, seed=5)
    per_clip = Counter(sample.clip for sample in first)
    assert sorted(per_clip.values()) == [3, 3, 4]
    # One frame per segment until every segment has one.
    assert len({(sample.clip, sample.target) for sample in first}) == 10


def test_sampled_frames_lie_in_scored_pose_windows_and_spread_within_a_segment():
    samples = plan_samples(CLIPS, 36, seed=1)  # 12 pose segments, 3 frames each.
    assert len({sample.id for sample in samples}) == 36
    for clip in CLIPS:
        for segment in clip.segments:
            frames = sorted(s.frame for s in samples if s.clip == clip.clip_id and s.target == segment.target)
            if segment.kind == "rest":
                assert frames == []
                continue
            # One frame from each third of the 24 scored frames, which start at GO + 32.
            first = segment.start_frame + 32
            assert len(frames) == 3
            assert first <= frames[0] < first + 8 <= frames[1] < first + 16 <= frames[2] < first + 24


def test_sampling_is_capped_by_the_available_frames():
    assert len(plan_samples(CLIPS[:1], 1000, seed=0)) == 4 * 24
    assert plan_samples([], 10, seed=0) == []


def test_label_file_resumes_and_a_later_record_wins(tmp_path):
    samples = plan_samples(CLIPS, 4, seed=0)
    path = tmp_path / "labels.jsonl"
    file = LabelFile.create(path, make_header(samples, "quick", 0, 4, ["pose"], "clips"))
    file.append({"id": samples[0].id, "status": "skipped", "joints": None})
    file.append({"id": samples[1].id, "status": "labelled", "joints": {"WRIST": [1, 2]}})
    file.append({"id": samples[0].id, "status": "labelled", "joints": {"WRIST": [3, 4]}})
    with path.open("a") as handle:
        handle.write('{"type": "label", "id": "cut sh')  # A crash mid-line.
    again = LabelFile.load(path)
    assert again.samples == samples
    assert again.joints == QUICK_JOINTS
    assert again.records[samples[0].id]["joints"] == {"WRIST": [3, 4]}
    assert [sample.id for sample in again.pending()] == [samples[2].id, samples[3].id]
    with pytest.raises(FileExistsError):
        LabelFile.create(path, make_header(samples, "quick", 0, 4, ["pose"], "clips"))


def test_joint_clicks_undo_and_occlusion():
    clicks = JointClicks(QUICK_JOINTS)
    clicks.place(1.0, 2.0)
    clicks.occlude()
    assert clicks.current == 8
    clicks.undo()
    assert clicks.current == 4
    for _ in range(5):
        clicks.place(5.0, 6.0)
    assert clicks.complete and clicks.current is None
    clicks.place(9.0, 9.0)  # Ignored once complete.
    values = clicks.as_dict()
    assert list(values) == ["WRIST", "THUMB_TIP", "INDEX_FINGER_TIP", "MIDDLE_FINGER_TIP", "RING_FINGER_TIP", "PINKY_TIP"]
    assert values["WRIST"] == [1.0, 2.0]


def test_joint_names_follow_the_apps_landmark_order():
    assert JOINT_NAMES == tuple(landmark.name for landmark in HandLandmark)
    assert FULL_JOINTS == tuple(range(21))


def test_zoom_view_maps_clicks_back_to_frame_pixels():
    view = ZoomView((64, 48), (256, 192))  # 4x.
    assert view.to_image(0, 0) == pytest.approx((0.125, 0.125))
    assert view.to_image(*view.to_view(10.3, 7.7)) == pytest.approx((10.3, 7.7))
    view.zoom_to(30, 26, 10, 10)  # Corners in any order.
    assert view.rect == (10, 10, 30, 26)
    assert view.scale == 12  # min(256 / 20, 192 / 16)
    assert view.to_image(*view.to_view(15.25, 12.5)) == pytest.approx((15.25, 12.5))
    view.zoom_to(5, 5, 6, 6)  # Widened to 16 pixels, then moved inside the frame.
    assert view.rect == (0, 0, 16, 16)
    view.zoom_to(60, 40, 63, 47)
    assert view.rect == (48, 32, 64, 48)


def test_zoom_view_drawing_and_mapping_agree():
    image = np.zeros((48, 64, 3), np.uint8)
    image[7, 10] = 255  # The pixel spanning x 10..11, y 7..8.
    view = ZoomView((64, 48), (512, 384))  # 8x, nearest-neighbour drawing.
    canvas = view.render(image)
    ys, xs = np.nonzero(canvas[:, :, 0])
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (80, 87, 56, 63)
    assert view.to_image(80, 56) == pytest.approx((10.0625, 7.0625))


def session(joints=QUICK_JOINTS):
    sample = plan_samples(CLIPS, 1, seed=0)[0]
    return label_joints.FrameSession(np.zeros((48, 64, 3), np.uint8), sample, joints, 0, 1, view_size=(256, 192))


def test_frame_session_click_drag_and_save():
    current = session()
    current.mouse(cv2.EVENT_LBUTTONDOWN, 41, 29)
    current.mouse(cv2.EVENT_LBUTTONUP, 41, 29)
    assert current.clicks.values == [(pytest.approx(10.375), pytest.approx(7.375))]
    current.key(ord("o"))
    current.key(13)
    assert current.outcome is None  # Not every joint is placed yet.
    current.mouse(cv2.EVENT_LBUTTONDOWN, 0, 0)
    current.mouse(cv2.EVENT_MOUSEMOVE, 100, 80, cv2.EVENT_FLAG_LBUTTON)
    current.mouse(cv2.EVENT_LBUTTONUP, 100, 80)
    assert len(current.clicks.values) == 2  # A drag zooms; it places nothing.
    assert current.view.rect[2] < 64
    for _ in range(4):
        current.mouse(cv2.EVENT_LBUTTONDOWN, 128, 96)
        current.mouse(cv2.EVENT_LBUTTONUP, 128, 96)
    assert current.render().shape == (192, 256 + label_joints.PANEL_WIDTH, 3)
    current.key(13)
    record = current.record("ann")
    assert current.outcome == "save"
    assert record["status"] == "labelled" and record["labeller"] == "ann"
    assert record["joints"]["THUMB_TIP"] is None
    assert record["joints"]["WRIST"] == [10.38, 7.38]


def test_frame_session_skip_records_no_joints():
    current = session()
    current.key(ord("s"))
    assert current.record(None)["status"] == "skipped" and current.record(None)["joints"] is None


class ScriptedWindow:
    """Plays one outcome per frame shown, placing every joint before a save."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.shown = []

    def run(self, session):
        self.shown.append(session.sample.id)
        outcome = self.outcomes.pop(0)
        if outcome == "save":
            while not session.clicks.complete:
                session.clicks.place(1.0, 2.0)
        session.outcome = outcome
        return outcome


def test_label_all_saves_skips_goes_back_and_resumes(tmp_path):
    samples = plan_samples(CLIPS, 3, seed=0)
    file = LabelFile.create(tmp_path / "l.jsonl", make_header(samples, "quick", 0, 3, ["pose"], "clips"))
    images = {sample.id: np.zeros((48, 64, 3), np.uint8) for sample in samples}
    window = ScriptedWindow(["save", "skip", "back", "save", "quit"])
    label_joints.label_all(file, images, "ann", window)
    ids = [sample.id for sample in samples]
    assert window.shown == [ids[0], ids[1], ids[2], ids[1], ids[2]]
    reloaded = LabelFile.load(tmp_path / "l.jsonl")
    assert reloaded.records[ids[1]]["status"] == "labelled"  # Relabelled after going back.
    assert [sample.id for sample in reloaded.pending()] == [ids[2]]
    window = ScriptedWindow(["save"])
    label_joints.label_all(reloaded, images, "ann", window)
    assert window.shown == [ids[2]] and reloaded.pending() == []


def test_cli_refuses_a_file_planned_differently(tmp_path, capsys):
    samples = plan_samples(CLIPS, 3, seed=0)
    path = tmp_path / "l.jsonl"
    LabelFile.create(path, make_header(samples, "full", 0, 3, ["pose"], "clips"))
    assert label_joints.main(["--out", str(path), "--n", "200"]) == 2
    assert "planned with" in capsys.readouterr().err
