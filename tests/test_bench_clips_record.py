"""The prompted recorder: segment timing, review screen, retry, back, skip, pause, abort.

Frames are 0.125 s apart (exact in floating point). With the protocol timings a rest
segment is 4 + 6 + 1 s = 88 frames, a pose or swipe segment 4 + 3.5 + 1 s = 68. The frame
that ends a segment and every frame of its review screen are not recorded, and the review
waits for `proceed` (space or Enter). So after the first review, the camera frame numbers
`feed` and the windows count differ from the kept frame indices in segments and voids.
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


def test_segments_advance_on_capture_time_and_each_review_waits_for_a_key():
    controller = record.TakeController(SCRIPT)
    kept = feed(controller, 300, keys={100: ["proceed"], 200: ["proceed"]})
    assert controller.done
    # REST is frames 0-87; frame 88 ends it and opens its review, which keeps nothing until
    # the key before frame 100. PINCH is frames 100-167; frame 168 opens the last review.
    assert kept == [*range(88), *range(100, 168)]
    assert controller.segments == [
        Segment(0, REST, "hands_out_of_view", 1, 0, 32, 80, 88),
        Segment(1, POSE, "PINCH", 1, 88, 120, 148, 156),
    ]
    assert controller.voids == [] and controller.written == 156
    assert covered(controller)


def test_the_review_waits_for_a_key_however_long_it_takes():
    controller = record.TakeController(SCRIPT)
    kept = feed(controller, 2000)  # 250 s of camera frames after an 11 s segment.
    assert kept == list(range(88)) and controller.written == 88
    assert controller.reviewing and not controller.done
    assert controller.segments == [Segment(0, REST, "hands_out_of_view", 1, 0, 32, 80, 88)]
    assert controller.voids == []
    # An hour later it still waits, shows no countdown and keeps nothing.
    assert controller.accept(T0 + 3600.0) is False
    for when in (T0 + 89 * DT, T0 + 3600.0):
        view = controller.view(when)
        assert (view.phase, view.number, view.phase_left_s, view.progress) == (screen.Phase.REVIEW, 1, 0.0, 0.0)
    assert controller.written == 88 and controller.reviewing
    controller.proceed()
    assert controller.accept(T0 + 3600.125) is True
    assert controller.view(T0 + 3600.125).phase is screen.Phase.CUE
    assert controller.written == 89 and controller.voids == []


def test_proceed_on_the_review_screen_starts_the_next_segment_at_once():
    controller = record.TakeController(SCRIPT)
    kept = feed(controller, 200, keys={90: ["proceed"]})
    assert kept == [*range(88), *range(90, 158)]
    # PINCH's cue is the next kept frame after REST's span: no review frame lies between.
    assert controller.segments[1] == Segment(1, POSE, "PINCH", 1, 88, 120, 148, 156)
    assert controller.voids == [] and covered(controller)


def test_retry_on_the_review_screen_redoes_that_segment():
    controller = record.TakeController(SCRIPT)
    feed(controller, 300, keys={95: ["redo"], 190: ["proceed"]})
    assert controller.voids == [{"from_frame": 0, "to_frame": 88, "reason": "redo"}]
    # The retry runs on camera frames 95-182.
    assert controller.segments[0] == Segment(0, REST, "hands_out_of_view", 1, 88, 120, 168, 176)
    assert controller.segments[1] == Segment(1, POSE, "PINCH", 1, 176, 208, 236, 244)
    assert covered(controller)


def test_redo_in_the_active_phase_restarts_the_segment():
    controller = record.TakeController(SCRIPT)
    feed(controller, 300, keys={40: ["redo"]})
    assert controller.voids[0] == {"from_frame": 0, "to_frame": 40, "reason": "redo"}
    assert controller.segments[0].cue_frame == 40


def test_back_on_the_review_screen_redoes_the_previous_segment_too():
    controller = record.TakeController(SCRIPT)
    # Frame 165: review of PINCH, which ran on camera frames 90-157 (kept 88-155).
    feed(controller, 400, keys={90: ["proceed"], 165: ["back"], 260: ["proceed"], 340: ["proceed"]})
    # One void from REST's cue to the key; no review frame lies in between.
    assert controller.voids == [{"from_frame": 0, "to_frame": 156, "reason": "back"}]
    assert [(s.index, s.cue_frame) for s in controller.segments] == [(0, 156), (1, 244)]
    assert controller.done and covered(controller)


def test_back_on_the_first_segment_retries_it():
    controller = record.TakeController(SCRIPT)
    feed(controller, 300, keys={10: ["back"]})
    assert controller.voids[0] == {"from_frame": 0, "to_frame": 10, "reason": "back"}
    assert controller.segments[0].cue_frame == 10


def test_skip_on_the_review_screen_leaves_the_segment_out():
    controller = record.TakeController(THREE)
    feed(controller, 400, keys={90: ["proceed"], 165: ["skip"], 240: ["proceed"]})  # 165: review of PINCH.
    assert [segment.index for segment in controller.segments] == [0, 2]
    assert controller.skipped == {1}
    assert controller.voids == [{"from_frame": 88, "to_frame": 156, "reason": "skip"}]
    assert controller.segments[1].cue_frame == 156 and controller.done and covered(controller)


def test_skip_during_a_segment_goes_straight_to_the_next_cue():
    controller = record.TakeController(THREE)
    feed(controller, 400, keys={90: ["proceed"], 115: ["skip"]})  # 115: PINCH cue.
    assert [segment.index for segment in controller.segments] == [0, 2]
    # PINCH kept camera frames 90-114 (indices 88-112); SWIPE's cue is the next kept frame.
    assert controller.voids == [{"from_frame": 88, "to_frame": 113, "reason": "skip"}]
    assert controller.segments[1].cue_frame == 113


def test_back_over_a_skipped_segment_brings_it_back():
    controller = record.TakeController(THREE)
    keys = {90: ["proceed"], 115: ["skip"], 120: ["back"], 200: ["proceed"], 280: ["proceed"]}
    feed(controller, 600, keys=keys)
    assert controller.skipped == set()
    assert [segment.index for segment in controller.segments] == [0, 1, 2]
    assert controller.voids == [
        {"from_frame": 88, "to_frame": 113, "reason": "skip"},
        {"from_frame": 113, "to_frame": 118, "reason": "back"},
    ]
    assert controller.done and covered(controller)


def test_pause_voids_the_attempt_keeps_nothing_and_restarts_on_resume():
    controller = record.TakeController(SCRIPT)
    kept = feed(controller, 30, keys={20: ["toggle_pause"]})
    assert kept == list(range(20))
    assert controller.voids == [{"from_frame": 0, "to_frame": 20, "reason": "pause"}]
    controller.toggle_pause()
    kept = feed(controller, 120, start=40)  # The camera ran on while paused.
    # Camera frames 40-127 are REST; frame 128 opens its review, which keeps nothing.
    assert kept == list(range(40, 128)) and controller.written == 108 and controller.reviewing
    # Index 20 is the first frame kept after the pause, captured at frame time 40.
    assert controller.segments[0] == Segment(0, REST, "hands_out_of_view", 1, 20, 52, 100, 108)


def test_pause_on_the_review_screen_keeps_the_segment_and_reviews_again():
    controller = record.TakeController(SCRIPT)
    feed(controller, 95)
    controller.toggle_pause()
    assert controller.view(T0 + 95 * DT).phase is screen.Phase.PAUSED
    controller.toggle_pause()
    # After the pause the review shows again and waits for a key; it keeps nothing.
    assert feed(controller, 50, start=200) == []
    assert controller.view(T0 + 249 * DT).phase is screen.Phase.REVIEW
    assert controller.segments[0].span_end_frame == 88 and controller.written == 88
    feed(controller, 100, start=250, keys={250: ["proceed"]})
    assert controller.voids == []
    assert controller.segments[1].cue_frame == 88 and covered(controller)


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
    feed(controller, 20, start=100, keys={100: ["proceed"]})
    view = controller.view(T0 + 119 * DT)
    assert (view.phase, view.number, view.segment, view.upcoming) == (screen.Phase.CUE, 2, SCRIPT[1], None)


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
    window = FakeWindow({95: ord(" "), 170: 13})  # Keep REST in its review, then PINCH.
    result = make_recorder(tmp_path, camera, window).run()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["take.jsonl", "take.mp4"]
    clip = read_labels(result.labels)
    assert clip.frame_count == result.frames == 156
    assert [segment.span_end_frame for segment in clip.segments] == [88, 156]
    assert clip.header["width"] == 64 and clip.header["height"] == 48
    assert clip.footer["completed"] is True and clip.footer["seq_gaps"] == 0
    assert clip.footer["review_frames"] == 0 and clip.footer["voided_frames"] == 0
    assert clip.footer["skipped_segments"] == []
    # Recorded time leaves the review waits out: 87 + 67 pairs of frames 0.125 s apart.
    assert clip.footer["duration_s"] == result.duration_s == 19.25
    assert clip.footer["measured_fps"] == result.measured_fps == 8.0
    assert clip.timestamps[:2] == (T0, T0 + DT)
    decoded = list(iter_frames(clip))
    assert len(decoded) == 156
    # The clean camera frame is encoded, not the canvas with the prompt.
    assert abs(float(decoded[40].mean()) - 80) < 4
    assert window.shown[0] == (screen.canvas_size(64, 48)[1], screen.canvas_size(64, 48)[0], 3)
    assert camera.started == camera.stopped == 1 and window.closed == 1


def test_keys_drive_the_take_and_a_skip_never_reaches_the_labels(tmp_path):
    # Retry REST in its review (Caps Lock on), keep the retry with Enter, skip PINCH in its
    # cue, keep SWIPE with space. A key shown with camera frame k acts from frame k + 1.
    keys = {95: ord("R"), 190: 13, 200: ord("s"), 280: ord(" ")}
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
    # Typing runs on camera frames 32-71 and its review opens at frame 80. A space in the
    # review's first second (frame 81) is still typing and does nothing; the one at 100 keeps it.
    keys.update({81: ord(" "), 100: ord(" "), 175: 13})
    result = make_recorder(tmp_path, FakeCamera(300), FakeWindow(keys), script=script).run()
    clip = read_labels(result.labels)
    assert [segment.index for segment in clip.segments] == [0, 1]
    assert clip.footer["voided_frames"] == 0
    assert clip.timestamps[80] == T0 + 101 * DT  # PINCH's cue: after the key at 100, not 81.


def test_without_a_key_the_review_never_ends_the_take(tmp_path):
    camera = FakeCamera(1000)
    with pytest.raises(CameraError):  # The camera runs out while REST's review still waits.
        make_recorder(tmp_path, camera).run()
    assert camera.position == 1000 and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("key", [ord(" "), 13, 10], ids=["space", "enter", "linefeed"])
def test_space_and_enter_keep_the_segment_and_go_on(tmp_path, key):
    result = make_recorder(tmp_path, FakeCamera(200), FakeWindow({95: key, 170: key})).run()
    clip = read_labels(result.labels)
    assert [segment.index for segment in clip.segments] == [0, 1]
    assert clip.timestamps[88] == T0 + 96 * DT  # PINCH's cue starts on the frame after the key.


def test_the_review_screen_is_not_recorded(tmp_path):
    # REST is camera frames 0-87; frames 88-150 show its review; PINCH runs on 151-218.
    result = make_recorder(tmp_path, FakeCamera(400), FakeWindow({150: ord(" "), 260: ord(" ")})).run()
    clip = read_labels(result.labels)
    assert clip.frame_count == 88 + 68
    assert clip.timestamps[87] == T0 + 87 * DT and clip.timestamps[88] == T0 + 151 * DT
    assert not any(T0 + 88 * DT <= t <= T0 + 150 * DT for t in clip.timestamps)
    assert clip.segments[1].cue_frame == clip.segments[0].span_end_frame == 88
    assert clip.footer["review_frames"] == 0 and clip.footer["voided_frames"] == 0
    # The unrecorded review is neither a camera drop nor recorded time.
    assert clip.footer["seq_gaps"] == 0 and clip.footer["measured_fps"] == 8.0
    decoded = list(iter_frames(clip))
    assert len(decoded) == 156
    assert abs(float(decoded[88].mean()) - (151 * 2) % 250) < 4  # PINCH's first frame.


def test_camera_drops_while_recording_still_count_as_seq_gaps(tmp_path):
    camera = FakeCamera(200)
    # The camera loses 3 frames before camera frame 50, in REST's GO phase.
    camera.frames = [Frame(f.image, f.seq + (3 if i >= 50 else 0), f.timestamp) for i, f in enumerate(camera.frames)]
    result = make_recorder(tmp_path, camera, FakeWindow({95: ord(" "), 170: ord(" ")})).run()
    assert read_labels(result.labels).footer["seq_gaps"] == 3


def test_the_review_replays_only_the_last_attempts_go_and_release_frames(tmp_path, monkeypatch):
    real_render = record.render
    shown = []  # (phase, shape, pixel) of each camera image given to the screen.

    def spy(image, view, info=""):
        shown.append((view.phase, image.shape, int(image[0, 0, 0])))
        return real_render(image, view, info)

    monkeypatch.setattr(record, "render", spy)
    # Retry REST in its review, keep the retry, keep PINCH once its replay has looped.
    keys = {95: ord("r"), 190: ord(" "), 300: 13}
    make_recorder(tmp_path, FakeCamera(400), FakeWindow(keys)).run()

    def value(frame):
        return (frame * 2) % 250  # FakeCamera's pixel value of a camera frame.

    def review(first, last):
        assert all(phase is screen.Phase.REVIEW and shape == (48, 64, 3) for phase, shape, _ in shown[first : last + 1])
        return [pixel for _, _, pixel in shown[first : last + 1]]

    # REST's first attempt: GO and release on camera frames 32-87.
    assert review(88, 95) == [value(frame) for frame in range(32, 40)]
    # The retry ran on camera frames 96-183 with GO from 128: only its frames replay.
    assert review(184, 190) == [value(frame) for frame in range(128, 135)]
    # PINCH ran on 191-258 with GO from 223: 36 frames, replayed in a loop.
    assert review(259, 300) == [value(223 + i % 36) for i in range(42)]
    assert len(shown) == 301
    # Every other phase shows the live frame.
    live = [(i, pixel) for i, (phase, _, pixel) in enumerate(shown) if phase is not screen.Phase.REVIEW]
    assert len(live) == 88 + 88 + 68 and all(pixel == value(i) for i, pixel in live)


def test_the_replay_buffer_keeps_small_copies_of_recorded_go_and_release_frames(tmp_path):
    recorder = make_recorder(tmp_path, FakeCamera(1))
    live = np.full((480, 640, 3), 9, np.uint8)
    assert recorder._replay_frame(live) is live  # Nothing kept yet: the live frame.
    frames = {value: np.full((480, 640, 3), value, np.uint8) for value in (10, 20, 30, 40)}
    recorder._remember(frames[10], screen.Phase.CUE, True)
    recorder._remember(frames[20], screen.Phase.ACTIVE, True)
    recorder._remember(frames[30], screen.Phase.RELEASE, True)
    recorder._remember(frames[40], screen.Phase.ACTIVE, False)  # Not recorded: not replayed.
    assert [int(copy[0, 0, 0]) for copy in recorder._replay] == [20, 30]
    assert all(copy.shape == (240, record.REPLAY_WIDTH, 3) for copy in recorder._replay)
    replayed = [recorder._replay_frame(live) for _ in range(3)]
    assert all(frame.shape == live.shape and frame.dtype == live.dtype for frame in replayed)
    assert [int(frame[0, 0, 0]) for frame in replayed] == [20, 30, 20]  # It loops.
    assert (live == 9).all()  # The live frame is not drawn on.
    recorder._remember(frames[10], screen.Phase.CUE, True)  # The next attempt's cue clears it.
    assert recorder._replay == [] and recorder._replay_frame(live) is live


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
    assert "48 segments" in out and "SWIPE" in out and "KAYDIR" in out
    assert "7.1 min of prompts, plus your review after each segment" in out
    assert "9.1 min" not in out  # The review waits for a key: no fixed length is claimed.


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
