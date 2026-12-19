"""The prompted recorder: segment timing, review screen, retry, back, skip, pause, abort.

Frames are 0.125 s apart (exact in floating point). With the protocol timings a rest
segment is 4 + 6 + 1 s = 88 frames, a pose segment 4 + 3.5 + 1 s = 68, and the review
screen after each segment 2.5 s = 20 frames.
"""

import itertools
import os
import time

import numpy as np
import pytest

from benchmarks.clips import record, screen
from benchmarks.clips.labels import Segment, read_labels
from benchmarks.clips.metrics import ScoreConfig, Track, score_clip
from benchmarks.clips.protocol import DISTRACTOR, POSE, REST, SWIPE, PlannedSegment, build_script
from benchmarks.clips.video import iter_frames
from src.camera.stream import CameraError, Frame

DT = 0.125
T0 = 50.0
SCRIPT = [PlannedSegment(REST, "hands_out_of_view", 1), PlannedSegment(POSE, "PINCH", 1)]
THREE = [*SCRIPT, PlannedSegment(SWIPE, "LEFT", 1)]  # Swipe: 4 + 3.5 + 1 s = 68 frames.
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


def covered(controller):
    """Every kept frame lies in exactly one segment or void."""
    ranges = [(s.cue_frame, s.span_end_frame) for s in controller.segments]
    ranges += [(v["from_frame"], v["to_frame"]) for v in controller.voids]
    frames = sorted(f for start, stop in ranges for f in range(start, stop))
    return frames == list(range(controller.written))


def test_segments_advance_on_capture_time_with_a_review_after_each():
    controller = record.TakeController(SCRIPT)
    kept = feed(controller, 220)
    assert controller.done
    assert kept == list(range(196))  # 88 + 20 + 68 + 20; frame 196 ends the take: not kept.
    assert controller.segments == [
        Segment(0, REST, "hands_out_of_view", 1, 0, 32, 80, 88),
        Segment(1, POSE, "PINCH", 1, 108, 140, 168, 176),
    ]
    assert controller.voids == [
        {"from_frame": 88, "to_frame": 108, "reason": "review"},
        {"from_frame": 176, "to_frame": 196, "reason": "review"},
    ]
    assert covered(controller)


def test_space_on_the_review_screen_continues_at_once():
    controller = record.TakeController(SCRIPT)
    feed(controller, 200, keys={90: ["proceed"]})
    assert controller.segments[1].cue_frame == 90
    assert controller.voids[0] == {"from_frame": 88, "to_frame": 90, "reason": "review"}


def test_retry_on_the_review_screen_redoes_that_segment():
    controller = record.TakeController(SCRIPT)
    feed(controller, 300, keys={95: ["redo"]})
    assert controller.voids[0] == {"from_frame": 0, "to_frame": 95, "reason": "redo"}
    assert controller.segments[0] == Segment(0, REST, "hands_out_of_view", 1, 95, 127, 175, 183)
    assert controller.segments[1].index == 1 and covered(controller)


def test_redo_in_the_active_phase_restarts_the_segment():
    controller = record.TakeController(SCRIPT)
    feed(controller, 300, keys={40: ["redo"]})
    assert controller.voids[0] == {"from_frame": 0, "to_frame": 40, "reason": "redo"}
    assert controller.segments[0].cue_frame == 40


def test_back_on_the_review_screen_redoes_the_previous_segment_too():
    controller = record.TakeController(SCRIPT)
    feed(controller, 400, keys={170: ["back"]})  # Frame 170: review of PINCH.
    # One void from REST's cue to the key; REST's earlier review void is folded into it.
    assert controller.voids[0] == {"from_frame": 0, "to_frame": 170, "reason": "back"}
    assert [(s.index, s.cue_frame) for s in controller.segments] == [(0, 170), (1, 278)]
    assert controller.done and covered(controller)


def test_back_on_the_first_segment_retries_it():
    controller = record.TakeController(SCRIPT)
    feed(controller, 300, keys={10: ["back"]})
    assert controller.voids[0] == {"from_frame": 0, "to_frame": 10, "reason": "back"}
    assert controller.segments[0].cue_frame == 10


def test_skip_on_the_review_screen_leaves_the_segment_out():
    controller = record.TakeController(THREE)
    feed(controller, 400, keys={170: ["skip"]})  # Review of PINCH.
    assert [segment.index for segment in controller.segments] == [0, 2]
    assert controller.skipped == {1}
    assert {"from_frame": 108, "to_frame": 170, "reason": "skip"} in controller.voids
    assert controller.segments[1].cue_frame == 170 and covered(controller)


def test_skip_during_a_segment_goes_straight_to_the_next_cue():
    controller = record.TakeController(THREE)
    feed(controller, 400, keys={115: ["skip"]})  # PINCH cue.
    assert [segment.index for segment in controller.segments] == [0, 2]
    assert controller.segments[1].cue_frame == 115


def test_back_over_a_skipped_segment_brings_it_back():
    controller = record.TakeController(THREE)
    feed(controller, 600, keys={115: ["skip"], 120: ["back"]})
    assert controller.skipped == set()
    assert [segment.index for segment in controller.segments] == [0, 1, 2]
    assert covered(controller)


def test_pause_voids_the_attempt_keeps_nothing_and_restarts_on_resume():
    controller = record.TakeController(SCRIPT)
    kept = feed(controller, 30, keys={20: ["toggle_pause"]})
    assert kept == list(range(20))
    assert controller.voids == [{"from_frame": 0, "to_frame": 20, "reason": "pause"}]
    controller.toggle_pause()
    kept = feed(controller, 120, start=40)  # The camera ran on while paused.
    assert kept[0] == 40 and controller.written == 140
    # Index 20 is the first frame kept after the pause, captured at frame time 40.
    assert controller.segments[0] == Segment(0, REST, "hands_out_of_view", 1, 20, 52, 100, 108)


def test_pause_on_the_review_screen_keeps_the_segment_and_reviews_again():
    controller = record.TakeController(SCRIPT)
    feed(controller, 95)
    controller.toggle_pause()
    assert controller.view(T0 + 95 * DT).phase is screen.Phase.PAUSED
    controller.toggle_pause()
    feed(controller, 200, start=200)
    assert controller.segments[0].span_end_frame == 88
    assert controller.voids[0] == {"from_frame": 88, "to_frame": 95, "reason": "review"}
    # The review runs its full time again from the first frame after the pause.
    assert controller.voids[1] == {"from_frame": 95, "to_frame": 115, "reason": "review"}
    assert controller.segments[1].cue_frame == 115 and covered(controller)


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


def test_view_reports_phase_progress_and_what_comes_next():
    controller = record.TakeController(SCRIPT)
    feed(controller, 40)
    view = controller.view(T0 + 39 * DT)
    assert view.phase is screen.Phase.ACTIVE
    assert view.progress == pytest.approx((39 * DT - 4.0) / 6.0)
    assert view.upcoming == SCRIPT[1]
    feed(controller, 60, start=40)  # Into the review at frame 88.
    view = controller.view(T0 + 99 * DT)
    assert (view.phase, view.number, view.upcoming) == (screen.Phase.REVIEW, 1, SCRIPT[1])
    feed(controller, 20, start=100)
    view = controller.view(T0 + 119 * DT)
    assert (view.phase, view.segment, view.upcoming) == (screen.Phase.CUE, SCRIPT[1], None)


def test_keys_are_locked_while_typing_but_not_in_its_cue():
    controller = record.TakeController([PlannedSegment(DISTRACTOR, "type", 1), *SCRIPT])
    feed(controller, 20)
    assert not controller.keys_locked
    feed(controller, 20, start=20)  # Active from frame 32.
    assert controller.keys_locked
    feed(controller, 40, start=40)  # Review from frame 80; locked for its first second.
    assert controller.keys_locked
    feed(controller, 12, start=80)
    assert not controller.keys_locked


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


def make_recorder(tmp_path, camera, window=None, free=lambda path: 10 * GB, clock=None, script=SCRIPT):
    header = {"protocol": "clips-v2", "clip_id": "take", "condition": "normal", "subject": "s1", "mirrored": True}
    return record.Recorder(
        camera,
        window or FakeWindow(),
        tmp_path,
        "take",
        header,
        script,
        free_bytes=free,
        clock=clock or time.monotonic,
    )


def test_a_finished_take_leaves_a_video_and_labels_that_agree(tmp_path):
    camera = FakeCamera(200)
    window = FakeWindow()
    result = make_recorder(tmp_path, camera, window).run()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["take.jsonl", "take.mp4"]
    clip = read_labels(result.labels)
    assert clip.frame_count == result.frames == 196
    assert [segment.span_end_frame for segment in clip.segments] == [88, 176]
    assert clip.header["width"] == 64 and clip.header["height"] == 48
    assert clip.footer["completed"] is True and clip.footer["seq_gaps"] == 0
    assert clip.footer["review_frames"] == 40 and clip.footer["voided_frames"] == 0
    assert clip.footer["skipped_segments"] == []
    assert clip.timestamps[:2] == (T0, T0 + DT)
    decoded = list(iter_frames(clip))
    assert len(decoded) == 196
    # The clean camera frame is encoded, not the canvas with the prompt.
    assert abs(float(decoded[40].mean()) - 80) < 4
    assert window.shown[0] == (screen.canvas_size(64, 48)[1], screen.canvas_size(64, 48)[0], 3)
    assert camera.started == camera.stopped == 1 and window.closed == 1


def test_keys_drive_the_take_and_a_skip_never_reaches_the_labels(tmp_path):
    # Retry REST in its review (Caps Lock on), skip PINCH in its cue, continue after SWIPE.
    keys = {95: ord("R"), 220: ord("s"), 292: ord(" ")}
    result = make_recorder(tmp_path, FakeCamera(400), FakeWindow(keys), script=THREE).run()
    clip = read_labels(result.labels)
    assert [segment.index for segment in clip.segments] == [0, 2]
    assert clip.footer["skipped_segments"] == [1] and result.skipped == 1
    track = Track(clip.timestamps, [0] * clip.frame_count, ["UNKNOWN"] * clip.frame_count)
    counts, outcomes = score_clip(clip.segments, track, {"mouse": [], "media": []}, ScoreConfig())
    assert [outcome["index"] for outcome in outcomes] == [0, 2]
    assert counts["actions"] == {"swipe:LEFT": {"event": "prev_track", "pass": "media", "segments": 1, "hits": 0, "extra": 0, "latencies_s": []}}


def test_typing_does_not_pause_or_abort_the_take(tmp_path):
    script = [PlannedSegment(DISTRACTOR, "type", 1), SCRIPT[1]]
    keys = {frame: ord(char) for frame, char in zip(range(40, 70), "q q p r s b hello  world")}
    result = make_recorder(tmp_path, FakeCamera(300), FakeWindow(keys), script=script).run()
    clip = read_labels(result.labels)
    assert [segment.index for segment in clip.segments] == [0, 1]
    assert clip.footer["voided_frames"] == 0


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


def test_render_leaves_the_frame_untouched_and_fits_every_screen():
    image = np.full((48, 64, 3), 77, np.uint8)
    controller = record.TakeController([PlannedSegment("swipe", "LEFT", 1), *SCRIPT])
    controller.accept(T0)
    for when in (T0, T0 + 5.0, T0 + 7.0, T0 + 8.0):  # Cue, active, release, review.
        controller.accept(when)
        canvas = record.render(image, controller.view(when), "info")
        assert canvas.shape == (*reversed(screen.canvas_size(64, 48)), 3)
    assert (image == 77).all()


def test_every_prompt_fits_the_panel_in_every_phase():
    script = build_script(1)
    for position, segment in enumerate(script):
        upcoming = script[position + 1] if position + 1 < len(script) else None
        for phase in screen.Phase:
            for reviewing in (False, True):
                view = screen.View(phase, segment, position + 1, len(script), 1.0, 0.5, upcoming, reviewing)
                assert not screen.build_panel(view, screen.PANEL_HEIGHT).overflow, (phase, segment)


def test_large_camera_frames_are_shown_scaled_down():
    assert screen.canvas_size(1280, 720) == (853 + screen.PANEL_WIDTH, screen.PANEL_HEIGHT)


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
    assert "48 segments" in out and "SWIPE" in out and "KAYDIR" in out and "9.1 min" in out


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
