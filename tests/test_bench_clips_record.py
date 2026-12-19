"""The prompted recorder: segment timing, redo, pause, abort and the files it leaves.

Frames are 0.125 s apart (exact in floating point). With the protocol timings a rest
segment is 1.5 + 5.0 + 0.5 s = 56 frames and a pose segment 1.5 + 3.0 + 1.0 s = 44.
"""

import itertools
import os
import time

import numpy as np
import pytest

from benchmarks.clips import record
from benchmarks.clips.labels import Segment, read_labels
from benchmarks.clips.protocol import POSE, REST, PlannedSegment
from benchmarks.clips.video import iter_frames
from src.camera.stream import CameraError, Frame

DT = 0.125
T0 = 50.0
SCRIPT = [PlannedSegment(REST, "hands_out_of_view", 1), PlannedSegment(POSE, "PINCH", 1)]
GB = 1024**3


def feed(controller, frames, start=0, keys=None):
    """Offer frames start..start+frames-1; `keys` maps a frame to controller calls before it."""
    kept = []
    for frame in range(start, start + frames):
        for action in (keys or {}).get(frame, ()):
            getattr(controller, action)()
        if controller.accept(T0 + frame * DT):
            kept.append(frame)
    return kept


def test_segments_advance_on_capture_time():
    controller = record.TakeController(SCRIPT)
    kept = feed(controller, 120)
    assert controller.done
    assert kept == list(range(100))  # Frame 100 would start a third segment: not kept.
    assert controller.segments == [
        Segment(0, REST, "hands_out_of_view", 1, 0, 12, 52, 56),
        Segment(1, POSE, "PINCH", 1, 56, 68, 92, 100),
    ]
    assert controller.voids == []


def test_redo_in_the_active_phase_restarts_the_segment():
    controller = record.TakeController(SCRIPT)
    feed(controller, 130, keys={20: ["redo"]})
    assert controller.voids == [{"from_frame": 0, "to_frame": 20, "reason": "redo"}]
    assert controller.segments[0] == Segment(0, REST, "hands_out_of_view", 1, 20, 32, 72, 76)
    assert controller.segments[1].cue_frame == 76


def test_redo_during_the_next_countdown_redoes_the_finished_segment():
    controller = record.TakeController(SCRIPT)
    feed(controller, 200, keys={60: ["redo"]})  # Frame 60 is in the PINCH cue.
    assert controller.voids == [{"from_frame": 0, "to_frame": 60, "reason": "redo"}]
    assert [segment.cue_frame for segment in controller.segments] == [60, 116]
    assert controller.segments[0].kind == REST


def test_pause_voids_the_attempt_keeps_nothing_and_restarts_on_resume():
    controller = record.TakeController(SCRIPT)
    kept = feed(controller, 30, keys={20: ["toggle_pause"]})
    assert kept == list(range(20))
    assert controller.voids == [{"from_frame": 0, "to_frame": 20, "reason": "pause"}]
    controller.toggle_pause()
    kept = feed(controller, 120, start=40)  # The camera ran on while paused.
    assert kept[0] == 40 and controller.written == 120
    # Index 20 is the first frame kept after the pause, captured at frame time 40.
    assert controller.segments[0] == Segment(0, REST, "hands_out_of_view", 1, 20, 32, 72, 76)


def test_a_camera_stall_voids_the_attempt():
    controller = record.TakeController(SCRIPT)
    for frame in range(10):
        controller.accept(T0 + frame * DT)
    controller.accept(T0 + 9 * DT + 0.6)  # 0.6 s without a frame.
    assert controller.voids == [{"from_frame": 0, "to_frame": 10, "reason": "camera_gap"}]


def test_abort_needs_a_second_press_and_can_be_cancelled():
    controller = record.TakeController(SCRIPT)
    feed(controller, 10)
    controller.request_abort()
    assert controller.confirming_abort and not controller.aborted
    assert controller.accept(T0 + 10 * DT) is False
    controller.cancel_abort()
    assert controller.accept(T0 + 11 * DT) is True
    controller.request_abort()
    controller.request_abort()
    assert controller.aborted


def test_view_reports_phase_progress_and_what_redo_would_redo():
    controller = record.TakeController(SCRIPT)
    feed(controller, 30)
    view = controller.view(T0 + 29 * DT)
    assert view.phase is record.Phase.ACTIVE
    assert view.progress == pytest.approx((29 * DT - 1.5) / 5.0)
    assert view.redo_title == "REST"
    feed(controller, 30, start=30)  # Into the PINCH cue at frame 56.
    view = controller.view(T0 + 59 * DT)
    assert (view.phase, view.number, view.redo_title) == (record.Phase.CUE, 2, "REST")


class FakeCamera:
    def __init__(self, count, size=(64, 48), fail_at=None):
        self.frames = [
            Frame(np.full((size[1], size[0], 3), (frame * 2) % 250, np.uint8), frame + 1, T0 + frame * DT)
            for frame in range(count)
        ]
        self.fail_at = fail_at
        self.position = 0
        self.started = self.stopped = 0
        self.dropped_frames = 0

    def start(self):
        self.started += 1

    def read(self, timeout=None):
        if self.position == self.fail_at or self.position >= len(self.frames):
            raise CameraError("camera stream is stopped")
        frame = self.frames[self.position]
        self.position += 1
        return frame

    def stop(self):
        self.stopped += 1


class FakeWindow:
    def __init__(self, keys=None):
        self.keys = keys or {}
        self.shown = []
        self.closed = 0

    def show(self, image):
        self.shown.append(image.shape)
        return self.keys.get(len(self.shown) - 1, record.KEY_NONE)

    def poll(self):
        return record.KEY_NONE

    def close(self):
        self.closed += 1


def make_recorder(tmp_path, camera, window=None, free=lambda path: 10 * GB, clock=None):
    header = {"protocol": "clips-v1", "clip_id": "take", "condition": "normal", "subject": "s1", "mirrored": True}
    return record.Recorder(
        camera,
        window or FakeWindow(),
        tmp_path,
        "take",
        header,
        SCRIPT,
        free_bytes=free,
        clock=clock or time.monotonic,
    )


def test_a_finished_take_leaves_a_video_and_labels_that_agree(tmp_path):
    camera = FakeCamera(130)
    window = FakeWindow()
    result = make_recorder(tmp_path, camera, window).run()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["take.jsonl", "take.mp4"]
    clip = read_labels(result.labels)
    assert clip.frame_count == result.frames == 100
    assert [segment.span_end_frame for segment in clip.segments] == [56, 100]
    assert clip.header["width"] == 64 and clip.header["height"] == 48
    assert clip.footer["completed"] is True and clip.footer["seq_gaps"] == 0
    assert clip.timestamps[:2] == (T0, T0 + DT)
    decoded = list(iter_frames(clip))
    assert len(decoded) == 100
    # The clean camera frame is encoded, not the canvas with the prompt.
    assert abs(float(decoded[40].mean()) - 80) < 4
    assert window.shown[0] == (48 + record.PANEL_HEIGHT, 64, 3)
    assert camera.started == camera.stopped == 1 and window.closed == 1


def test_an_aborted_take_leaves_no_files(tmp_path):
    camera = FakeCamera(130)
    window = FakeWindow({30: ord("q"), 31: ord("q")})
    with pytest.raises(record.TakeAborted):
        make_recorder(tmp_path, camera, window).run()
    assert list(tmp_path.iterdir()) == []
    assert camera.stopped == 1


def test_closing_the_window_aborts_at_once(tmp_path):
    with pytest.raises(record.TakeAborted):
        make_recorder(tmp_path, FakeCamera(130), FakeWindow({10: record.KEY_CLOSED})).run()
    assert list(tmp_path.iterdir()) == []


def test_a_camera_failure_mid_take_leaves_no_files(tmp_path):
    with pytest.raises(CameraError):
        make_recorder(tmp_path, FakeCamera(130, fail_at=50)).run()
    assert list(tmp_path.iterdir()) == []


def test_refuses_to_start_below_two_gigabytes(tmp_path):
    camera = FakeCamera(130)
    with pytest.raises(record.DiskSpaceError, match="2 GB"):
        make_recorder(tmp_path, camera, free=lambda path: int(1.9 * GB)).run()
    assert camera.started == 0


def test_stops_and_discards_when_the_disk_fills_during_the_take(tmp_path):
    answers = iter([10 * GB, int(0.5 * GB)])  # At the start, then at the first check.
    ticks = itertools.count()  # Each clock read is one second later.
    with pytest.raises(record.DiskSpaceError):
        make_recorder(tmp_path, FakeCamera(130), free=lambda path: next(answers), clock=lambda: next(ticks)).run()
    assert list(tmp_path.iterdir()) == []


def test_never_overwrites_an_existing_clip(tmp_path):
    (tmp_path / "take.jsonl").write_text("")
    with pytest.raises(FileExistsError):
        make_recorder(tmp_path, FakeCamera(130)).run()


def test_render_leaves_the_frame_untouched():
    image = np.full((48, 64, 3), 77, np.uint8)
    controller = record.TakeController([PlannedSegment("swipe", "LEFT", 1)])
    controller.accept(T0)
    for when in (T0, T0 + 2.0, T0 + 5.0):  # Cue, active, release.
        canvas = record.render(image, controller.view(when), "info")
        assert canvas.shape == (48 + record.PANEL_HEIGHT, 64, 3)
    assert (image == 77).all()


def test_stale_partials_are_removed_but_recent_ones_kept(tmp_path):
    old, recent = tmp_path / "a.partial.mp4", tmp_path / "b.partial.mp4"
    old.write_bytes(b"x")
    recent.write_bytes(b"x")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    assert record.clean_stale_partials(tmp_path) == [old]
    assert recent.exists()


def test_dry_run_prints_the_script_without_a_camera(capsys):
    assert record.main(["--condition", "dim", "--dry-run", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert "48 segments" in out and "SWIPE" in out


def test_condition_must_be_a_slug(capsys):
    assert record.main(["--condition", "../x", "--dry-run"]) == 2


def test_a_window_that_is_gone_reads_as_closed(monkeypatch):
    def gone(title, prop):
        raise record.cv2.error("NULL window")  # What OpenCV on macOS does for a closed window.

    monkeypatch.setattr(record.cv2, "waitKey", lambda delay: -1)
    monkeypatch.setattr(record.cv2, "getWindowProperty", gone)
    assert record.window_visible("x") is False
    window = record.PromptWindow("x")
    window._shown = True
    assert window.poll() == record.KEY_CLOSED
    window.close()  # Does not try to destroy what is gone.
    monkeypatch.setattr(record.cv2, "getWindowProperty", lambda title, prop: 1.0)
    assert record.window_visible("x") is True
    assert window.poll() == record.KEY_NONE  # Not shown yet: never reads as closed.
