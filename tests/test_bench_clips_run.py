"""The clip runner end to end: a tiny generated video, a scripted backend, the real app.

The backend ignores the pixels and returns synthetic hands from `hand_factory` by frame
index, so the real classifier, voting, swipe detector, state machine and mode switch
decide what fires. Frames are 1/30 s apart.

    frames    segment             GO    hand
    0-29      rest                10    none
    30-89     pose THUMBS_UP      40    THUMBS_UP on 40-79
    90-149    pose PINCH          100   PINCH on 100-139
    150-239   swipe RIGHT         160   OPEN_PALM still on 160-189, stroke 190-195, still to 229
    240-299   pose THREE_FINGER   250   THREE_FINGER on 250-289
    300-359   distractor drink    310   PINCH on 320-339 (a false detection)
    360-399   two hands           370   two still open palms on 370-394
    400-409   voided attempt      -     PINCH on 400-409
"""

import json

import numpy as np
import pytest

from benchmarks.clips import run
from benchmarks.clips.labels import Segment, read_labels, write_labels
from benchmarks.clips.metrics import ScoreConfig
from benchmarks.clips.protocol import PROTOCOL_VERSION
from benchmarks.clips.video import ClipWriter
from hand_factory import POSES, make_hand
from src.main import HAND_LOSS_TIMEOUT
from src.vision.backends.base import BackendKind, BackendSpec
from src.vision import pose_source
from src.vision.classifier import PoseClassifier, TemporalVotingFilter
from src.vision.detector import DetectionResult, HandBox

WIDTH, HEIGHT = 64, 48
T0 = 100.0
SEGMENTS = (
    Segment(0, "rest", "hands_out_of_view", 1, 0, 10, 25, 30),
    Segment(1, "pose", "THUMBS_UP", 1, 30, 40, 80, 90),
    Segment(2, "pose", "PINCH", 1, 90, 100, 140, 150),
    Segment(3, "swipe", "RIGHT", 1, 150, 160, 230, 240),
    Segment(4, "pose", "THREE_FINGER", 1, 240, 250, 290, 300),
    Segment(5, "distractor", "drink", 1, 300, 310, 350, 360),
    Segment(6, "two_hands", "both_open_palms", 1, 360, 370, 395, 400),
)
FRAMES = 410
CONFIG = ScoreConfig(settle_s=0.5, hand_loss_timeout_s=HAND_LOSS_TIMEOUT)


def hands_on(frame):
    def one(pose, x=0.3, y=0.5):
        return (make_hand(POSES[pose], x=x, y=y),)

    if 40 <= frame < 80:
        return one("THUMBS_UP")
    if 100 <= frame < 140 or 320 <= frame < 340 or 400 <= frame < 410:
        return one("PINCH")
    if 160 <= frame < 190:
        return one("OPEN_PALM")
    if 190 <= frame < 196:
        return one("OPEN_PALM", x=0.3 + 0.06 * (frame - 189))
    if 196 <= frame < 230:
        return one("OPEN_PALM", x=0.66)
    if 250 <= frame < 290:
        return one("THREE_FINGER")
    if 370 <= frame < 395:
        return (
            make_hand(POSES["OPEN_PALM"], x=0.3, y=0.5),
            make_hand(POSES["OPEN_PALM"], x=0.7, y=0.5, handedness="Right"),
        )
    return ()


def frame_time(frame):
    return T0 + frame / 30


class ScriptedBackend:
    """Returns `hands_on(frame)`, finding the frame from the requested timestamp."""

    def __init__(self, bump_at=None):
        self.frames = {int(frame_time(frame) * 1000): frame for frame in range(FRAMES)}
        self.bump_at = bump_at
        self.shapes = set()
        self.closed = 0

    def detect(self, image, timestamp_ms=None):
        self.shapes.add(image.shape)
        frame = self.frames[timestamp_ms]
        returned = timestamp_ms + 1 if frame == self.bump_at else timestamp_ms
        return DetectionResult(returned, image.shape[1], image.shape[0], hands_on(frame))

    def close(self):
        self.closed += 1


SPEC = BackendSpec("scripted", "Scripted", BackendKind.JOINTS, factory=ScriptedBackend)


@pytest.fixture
def clip(tmp_path):
    writer = ClipWriter(tmp_path / "take.mp4", (WIDTH, HEIGHT), 30.0)
    for frame in range(FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), frame % 200, np.uint8))
    writer.release()
    header = {
        "protocol": PROTOCOL_VERSION,
        "clip_id": "take",
        "condition": "normal",
        "subject": "s1",
        "seed": 1,
        "video": "take.mp4",
        "mirrored": True,
        "width": WIDTH,
        "height": HEIGHT,
    }
    times = [frame_time(frame) for frame in range(FRAMES)]
    write_labels(tmp_path / "take.jsonl", header, times, list(range(1, FRAMES + 1)), SEGMENTS, [], {"frames": FRAMES})
    return read_labels(tmp_path / "take.jsonl")


@pytest.fixture
def result(clip):
    return run.benchmark_clip(clip, SPEC, ScriptedBackend, CONFIG)


def test_every_intended_action_fires_through_the_real_app(result):
    actions = result["counts"]["actions"]
    assert {key: (entry["event"], entry["hits"], entry["segments"]) for key, entry in actions.items()} == {
        "pose:THUMBS_UP": ("play_pause", 1, 1),
        "pose:PINCH": ("left_press", 1, 1),
        "swipe:RIGHT": ("next_track", 1, 1),
        "pose:THREE_FINGER": ("mode_switch", 1, 1),
    }
    # The third THUMBS_UP vote is frame 42, two frames after GO; the same for the pinch.
    assert actions["pose:THUMBS_UP"]["latencies_s"] == [pytest.approx(2 / 30, abs=0.002)]
    assert actions["pose:PINCH"]["latencies_s"] == [pytest.approx(2 / 30, abs=0.002)]
    # The stroke starts 1 s after GO and needs 0.15 image heights of travel.
    assert 1.0 < actions["swipe:RIGHT"]["latencies_s"][0] < 1.2
    assert all(entry["extra"] == 0 for entry in actions.values())


def test_unintended_activations_are_counted_where_they_happen(result):
    mouse, media = result["counts"]["unintended"]["mouse"], result["counts"]["unintended"]["media"]
    assert mouse["idle"] == {"count": 1, "by_event": {"left_press": 1}, "by_segment": {"distractor:drink": 1}}
    assert mouse["task"]["count"] == 0
    assert mouse["unscored"] == 1  # The pinch on the voided frames.
    assert media["idle"]["count"] == 0 and media["task"]["count"] == 0


def test_hand_found_and_pose_accuracy(result):
    counts = result["counts"]
    # Scored: 25 frames of each pose (GO + 15 to the end), 55 of the swipe, 10 of two hands.
    assert counts["hand"]["frames"] == 25 * 3 + 55 + 10
    assert counts["hand"]["found"] == counts["hand"]["frames"]
    assert counts["hand"]["dropouts"] == 0
    assert counts["two_hands"] == {"frames": 10, "found_two": 10}
    pose = counts["pose"]
    # The frame that switched modes and the two the vote needs afterwards are masked.
    assert pose["masked"] == 3
    assert pose["frames"] == 75 - 3
    assert pose["correct"] == pose["frames"]


def test_the_mode_switch_never_leaves_the_pass_mode_and_posts_nothing(clip, monkeypatch):
    swaps = []
    monkeypatch.setattr(run.NoEventsSwap, "next_space", lambda self: swaps.append("next"))
    detections = run.detect_clip(clip, ScriptedBackend)
    for name in ("mouse", "media"):
        result = run.run_pass(detections, name)
        switches = [event.frame for event in result.events if event.name == "mode_switch"]
        assert len(switches) == 1 and 250 < switches[0] < 290
        assert result.masked == {switches[0], switches[0] + 1, switches[0] + 2}
    assert swaps == []


def test_the_backend_sees_every_frame_at_full_size_and_is_closed(clip):
    backend = ScriptedBackend()
    detections = run.detect_clip(clip, lambda: backend)
    assert len(detections.results) == FRAMES
    assert backend.shapes == {(HEIGHT, WIDTH, 3)}
    assert backend.closed == 1
    assert detections.times[0] == int(frame_time(0) * 1000) / 1000


def test_a_backend_that_shifts_a_timestamp_is_rejected(clip):
    backend = ScriptedBackend(bump_at=5)
    with pytest.raises(run.BackendError, match="frame 5"):
        run.detect_clip(clip, lambda: backend)
    assert backend.closed == 1


def test_the_swap_stub_refuses_to_post(clip):
    with pytest.raises(RuntimeError, match="never post"):
        run.NoEventsSwap._refuse(object())
    stub = run.NoEventsSwap()
    stub.next_space()
    stub.mission_control()
    assert stub.calls == ["next_space", "mission_control"]


def test_result_document_is_reproducible_apart_from_timing(clip, tmp_path):
    first = run.benchmark_clip(clip, SPEC, ScriptedBackend, CONFIG)
    second = run.benchmark_clip(clip, SPEC, ScriptedBackend, CONFIG)
    for document in (first, second):
        document.pop("timing")
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["meta"]["backend"] == "scripted"
    assert first["meta"]["clip_id"] == "take"
    assert first["meta"]["protocol"] == PROTOCOL_VERSION
    assert first["meta"]["frames"] == FRAMES
    assert first["meta"]["app"]["hand_loss_timeout_s"] == HAND_LOSS_TIMEOUT


def test_timing_leaves_out_the_warmup_frames(result):
    timing = result["timing"]
    assert timing["inference_ms"]["count"] == FRAMES - run.LATENCY_WARMUP_FRAMES
    assert sum(timing["inference_histogram_0.1ms"].values()) == FRAMES - run.LATENCY_WARMUP_FRAMES
    assert timing["tick_ms"]["mouse"]["count"] == FRAMES - run.LATENCY_WARMUP_FRAMES


def test_cli_writes_one_result_per_backend_and_clip(clip, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "available_backends", lambda: [SPEC])
    monkeypatch.setattr(run, "create_backend", lambda name: ScriptedBackend())
    out = tmp_path / "results"
    code = run.main(["--clips", str(clip.label_path.parent), "--backend", "scripted", "--out", str(out), "--settle", "0.5"])
    assert code == 0
    written = json.loads((out / "clips__scripted__take.json").read_text())
    assert written["summary"]["action_hits"] == 4
    assert "| scripted | normal | 1 |" in capsys.readouterr().out


def test_cli_rejects_an_unknown_backend(clip, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "available_backends", lambda: [SPEC])
    assert run.main(["--clips", str(clip.label_path.parent), "--backend", "nope", "--out", str(tmp_path)]) == 2
    assert "unknown backend" in capsys.readouterr().err


def test_mirrored_constants_match_the_app():
    assert run.VOTES_TO_SETTLE == TemporalVotingFilter().min_votes
    assert ScoreConfig().hand_loss_timeout_s == HAND_LOSS_TIMEOUT


# HaGRID labels that the gesture map turns into the poses the script holds.
LABELS = {"THUMBS_UP": "like", "PINCH": "ok", "OPEN_PALM": "palm", "THREE_FINGER": "three"}


def pose_on(frame):
    """The pose of the hands `hands_on(frame)` returns."""
    if 40 <= frame < 80:
        return "THUMBS_UP"
    if 100 <= frame < 140 or 320 <= frame < 340 or 400 <= frame < 410:
        return "PINCH"
    if 250 <= frame < 290:
        return "THREE_FINGER"
    return "OPEN_PALM"


class BoxBackend(ScriptedBackend):
    """A gesture detector: the scripted hands as labelled boxes around their joints, no joints."""

    def detect(self, image, timestamp_ms=None):
        result = super().detect(image, timestamp_ms)
        label = LABELS[pose_on(self.frames[timestamp_ms])]
        boxes = []
        for hand in result.hands:
            xs, ys = [point.x for point in hand.landmarks], [point.y for point in hand.landmarks]
            boxes.append(HandBox(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), label=label))
        return DetectionResult(result.timestamp_ms, result.image_width, result.image_height, (), tuple(boxes))


BOX_SPEC = BackendSpec("boxes", "Boxes", BackendKind.GESTURES, factory=BoxBackend)


def test_a_gesture_only_backend_runs_the_media_pass_alone(clip):
    result = run.benchmark_clip(clip, BOX_SPEC, BoxBackend, CONFIG)
    assert result["meta"]["classifier"] == "box_label" and result["meta"]["variant"] == "boxes"
    assert result["meta"]["params"]["passes"] == {"media": "media"}
    assert set(result["timing"]["tick_ms"]) == {"media"}
    counts, summary = result["counts"], result["summary"]
    # PINCH and THREE_FINGER are scored in the mouse pass, which a box detector never drives.
    assert {key: (entry["hits"], entry["segments"]) for key, entry in counts["actions"].items()} == {
        "pose:THUMBS_UP": (1, 1),
        "swipe:RIGHT": (1, 1),
    }
    assert summary["unintended_mouse"] is None
    assert counts["unintended"]["media"]["idle"]["count"] == 0
    # Boxes count as hands, and their labels give the poses.
    assert counts["hand"]["found"] == counts["hand"]["frames"] == 25 * 3 + 55 + 10
    assert counts["two_hands"]["found_two"] == 10
    assert counts["pose"]["masked"] == 3
    assert counts["pose"]["correct"] == counts["pose"]["frames"] == 72
    assert [entry["hit"] for entry in result["segments"]] == [None, True, None, True, None, None, None]


def test_the_learned_classifier_names_its_own_result(clip, monkeypatch):
    # The learned classifier swapped for the rule one, so the same poses must come out.
    monkeypatch.setattr(run, "SwitchableClassifier", lambda: pose_source.SwitchableClassifier(load_learned=PoseClassifier))
    learned = run.benchmark_clip(clip, SPEC, ScriptedBackend, CONFIG, classifier="learned")
    rules = run.benchmark_clip(clip, SPEC, ScriptedBackend, CONFIG)
    assert learned["meta"]["variant"] == "scripted+learned" and learned["meta"]["classifier"] == "learned"
    assert learned["counts"] == rules["counts"]
    assert run.variant(BOX_SPEC, "learned") == "boxes"
    assert run.result_path(clip.label_path.parent, "scripted+learned", "take").name == "clips__scripted+learned__take.json"


def test_cli_refuses_a_learned_classifier_it_cannot_load(clip, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "available_backends", lambda: [SPEC])
    monkeypatch.setattr(pose_source, "LEARNED_CLASSIFIER_PATH", tmp_path / "missing.npz")
    argv = ["--clips", str(clip.label_path.parent), "--backend", "scripted", "--classifier", "learned", "--out", str(tmp_path)]
    assert run.main(argv) == 2
    assert "not usable" in capsys.readouterr().err


def test_a_take_with_a_skipped_segment_is_scored(clip, tmp_path):
    # The PINCH segment (script index 2) was skipped: its frames are a void, the index a gap.
    kept = tuple(segment for segment in SEGMENTS if segment.index != 2)
    times = [frame_time(frame) for frame in range(FRAMES)]
    path = tmp_path / "take.jsonl"
    write_labels(path, {**clip.header}, times, list(range(1, FRAMES + 1)), kept, [{"from_frame": 90, "to_frame": 150, "reason": "skip"}], {"frames": FRAMES})
    result = run.benchmark_clip(read_labels(path), SPEC, ScriptedBackend, CONFIG)
    assert [outcome["index"] for outcome in result["segments"]] == [0, 1, 3, 4, 5, 6]
    assert "pose:PINCH" not in result["counts"]["actions"]
    assert result["counts"]["unintended"]["mouse"]["unscored"] == 2  # The skipped and the voided pinch.
    assert result["summary"]["action_hits"] == 3
