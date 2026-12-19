"""Label files and clip videos: round trip, validation and frame orientation."""

import json

import numpy as np
import pytest

from benchmarks.clips.labels import ClipFormatError, Segment, find_clips, read_labels, write_labels
from benchmarks.clips.protocol import PROTOCOL_VERSION
from benchmarks.clips.video import ClipWriter, count_frames, iter_frames

HEADER = {"protocol": PROTOCOL_VERSION, "clip_id": "c1", "condition": "dim", "video": "c1.mp4", "mirrored": True}
SEGMENTS = [Segment(0, "rest", "hands_out_of_view", 1, 0, 2, 4, 5), Segment(1, "pose", "FIST", 1, 7, 8, 9, 10)]
TIMES = [10.0 + index / 30 for index in range(10)]


def write(path, header=HEADER, times=TIMES, segments=SEGMENTS):
    write_labels(path, header, times, list(range(1, len(times) + 1)), segments, [{"from_frame": 5, "to_frame": 7, "reason": "redo"}], {"frames": len(times)})
    return path


def make_video(path, count, size=(32, 24)):
    writer = ClipWriter(path, size, 30.0)
    for index in range(count):
        image = np.zeros((size[1], size[0], 3), np.uint8)
        image[:, : size[0] // 2] = 200  # Bright left half, to see flips.
        image[0, 0] = index
        writer.write(image)
    writer.release()


def test_round_trip_keeps_every_timestamp_digit(tmp_path):
    clip = read_labels(write(tmp_path / "c1.jsonl"))
    assert clip.timestamps == tuple(TIMES)
    assert clip.segments == tuple(SEGMENTS)
    assert (clip.clip_id, clip.condition, clip.mirrored, clip.frame_count) == ("c1", "dim", True, 10)
    assert clip.video_path == tmp_path / "c1.mp4"
    assert clip.footer == {"frames": 10}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"times": [*TIMES[:5], TIMES[4], *TIMES[6:]]}, "strictly increasing"),
        ({"segments": [SEGMENTS[0], Segment(1, "pose", "FIST", 1, 4, 8, 9, 10)]}, "overlaps"),
        ({"segments": [Segment(0, "pose", "FIST", 1, 0, 5, 3, 8)]}, "out of order"),
        ({"segments": [Segment(0, "pose", "FIST", 1, 0, 5, 9, 11)]}, "out of order"),
        ({"segments": [Segment(0, "jump", "x", 1, 0, 1, 2, 3)]}, "unknown kind"),
        ({"header": {**HEADER, "protocol": "clips-v0"}}, "protocol"),
        ({"header": {key: value for key, value in HEADER.items() if key != "mirrored"}}, "mirrored"),
    ],
)
def test_inconsistent_label_files_are_rejected(tmp_path, change, message):
    with pytest.raises(ClipFormatError, match=message):
        read_labels(write(tmp_path / "c1.jsonl", **change))


def test_frame_indices_must_run_from_zero(tmp_path):
    path = write(tmp_path / "c1.jsonl")
    lines = path.read_text().splitlines()
    record = json.loads(lines[3])
    record["i"] = 7
    lines[3] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ClipFormatError, match="0..n-1"):
        read_labels(path)


def test_find_clips_skips_partial_takes(tmp_path):
    write(tmp_path / "c1.jsonl")
    write(tmp_path / "c2.partial.jsonl", header={**HEADER, "clip_id": "c2"})
    assert [clip.clip_id for clip in find_clips(tmp_path)] == ["c1"]


def test_video_round_trip_counts_every_frame(tmp_path):
    make_video(tmp_path / "c1.mp4", 10)
    assert count_frames(tmp_path / "c1.mp4") == 10
    frames = list(iter_frames(read_labels(write(tmp_path / "c1.jsonl"))))
    assert len(frames) == 10
    assert frames[0][:, :16].mean() > 150 and frames[0][:, 16:].mean() < 50


def test_an_unmirrored_clip_is_flipped_to_the_apps_orientation(tmp_path):
    make_video(tmp_path / "c1.mp4", 10)
    clip = read_labels(write(tmp_path / "c1.jsonl", header={**HEADER, "mirrored": False}))
    first = next(iter_frames(clip))
    assert first[:, :16].mean() < 50 and first[:, 16:].mean() > 150


def test_a_video_shorter_or_longer_than_its_labels_is_an_error(tmp_path):
    make_video(tmp_path / "c1.mp4", 9)
    with pytest.raises(ClipFormatError, match="ended after 9"):
        list(iter_frames(read_labels(write(tmp_path / "c1.jsonl"))))
    make_video(tmp_path / "c1.mp4", 11)
    with pytest.raises(ClipFormatError, match="more frames"):
        list(iter_frames(read_labels(write(tmp_path / "c1.jsonl"))))


def test_stop_reads_only_the_first_frames(tmp_path):
    make_video(tmp_path / "c1.mp4", 10)
    assert len(list(iter_frames(read_labels(write(tmp_path / "c1.jsonl")), stop=4))) == 4


def test_the_writer_rejects_a_frame_of_another_size(tmp_path):
    writer = ClipWriter(tmp_path / "c1.mp4", (32, 24), 30.0)
    try:
        with pytest.raises(ValueError, match="does not match"):
            writer.write(np.zeros((48, 64, 3), np.uint8))
    finally:
        writer.release()



def test_clips_v1_files_are_still_read(tmp_path):
    clip = read_labels(write(tmp_path / "c1.jsonl", header={**HEADER, "protocol": "clips-v1"}))
    assert clip.header["protocol"] == "clips-v1"
