"""The sidecar label file of a clip: one JSON object per line.

    {"type": "header", "protocol": "clips-v2", "clip_id": ..., "condition": ..., ...}
    {"type": "frame", "i": 0, "t": 81234.512345, "seq": 1}      one per video frame
    {"type": "segment", "index": 0, "kind": "rest", "target": ..., "repeat": 1,
     "cue_frame": 0, "start_frame": 45, "end_frame": 195, "span_end_frame": 210}
    {"type": "void", "from_frame": 210, "to_frame": 230, "reason": "review"}
    {"type": "footer", "frames": 9000, ...}

`t` is the capture time in seconds on `time.perf_counter`, as `CameraStream` stamped the
frame; the app passes the same value (in whole ms) to the detector. Frame indices count
decoded video frames from 0. A segment covers frames [cue_frame, span_end_frame); its
prompt was on screen from cue_frame, GO was at start_frame, the hold ended at end_frame.
Frames outside every segment (review screens, and retried, skipped or paused attempts, each
a void line with its reason) are replayed through the app but not scored. Segment indices
are positions in the script; a skipped segment leaves a gap. Both clips-v1 and clips-v2
files are read: the format is the same.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmarks.clips.protocol import KINDS, SUPPORTED_PROTOCOLS


class ClipFormatError(ValueError):
    """A label file is malformed or does not match its video."""


@dataclass(frozen=True)
class Segment:
    index: int
    kind: str
    target: str
    repeat: int
    cue_frame: int
    start_frame: int  # GO.
    end_frame: int  # End of the active phase, exclusive.
    span_end_frame: int  # End of the release phase, exclusive.

    def to_json(self) -> dict[str, object]:
        return {"type": "segment", **asdict(self)}


@dataclass(frozen=True)
class Clip:
    label_path: Path
    header: Mapping[str, object]
    timestamps: tuple[float, ...]
    segments: tuple[Segment, ...]
    footer: Mapping[str, object]

    @property
    def clip_id(self) -> str:
        return str(self.header["clip_id"])

    @property
    def condition(self) -> str:
        return str(self.header["condition"])

    @property
    def video_path(self) -> Path:
        return self.label_path.parent / str(self.header["video"])

    @property
    def mirrored(self) -> bool:
        return bool(self.header["mirrored"])

    @property
    def frame_count(self) -> int:
        return len(self.timestamps)


def write_labels(
    path: Path,
    header: Mapping[str, object],
    timestamps: Sequence[float],
    seqs: Sequence[int],
    segments: Iterable[Segment],
    voids: Iterable[Mapping[str, object]],
    footer: Mapping[str, object],
) -> None:
    if len(timestamps) != len(seqs):
        raise ValueError("one sequence number per timestamp is required")
    with Path(path).open("w", encoding="utf-8") as file:
        file.write(json.dumps({"type": "header", **header}) + "\n")
        for index, (timestamp, seq) in enumerate(zip(timestamps, seqs)):
            # repr keeps every digit of the float, so the file is the exact clock reading.
            file.write(f'{{"type": "frame", "i": {index}, "t": {timestamp!r}, "seq": {seq}}}\n')
        for segment in segments:
            file.write(json.dumps(segment.to_json()) + "\n")
        for void in voids:
            file.write(json.dumps({"type": "void", **void}) + "\n")
        file.write(json.dumps({"type": "footer", **footer}) + "\n")


def read_labels(path: str | Path) -> Clip:
    """Load and check a label file. Raises `ClipFormatError` on anything inconsistent."""
    path = Path(path)
    header: dict[str, object] | None = None
    footer: dict[str, object] = {}
    frames: list[tuple[int, float]] = []
    segments: list[Segment] = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                kind = record.pop("type")
            except (json.JSONDecodeError, KeyError, AttributeError) as error:
                raise ClipFormatError(f"{path}:{number}: not a label record") from error
            if kind == "header":
                header = record
            elif kind == "frame":
                frames.append((int(record["i"]), float(record["t"])))
            elif kind == "segment":
                segments.append(Segment(**record))
            elif kind == "footer":
                footer = record
            elif kind != "void":
                raise ClipFormatError(f"{path}:{number}: unknown record type {kind!r}")
    if header is None:
        raise ClipFormatError(f"{path}: no header")
    if header.get("protocol") not in SUPPORTED_PROTOCOLS:
        raise ClipFormatError(
            f"{path}: protocol {header.get('protocol')!r}, expected one of {', '.join(SUPPORTED_PROTOCOLS)}"
        )
    for key in ("clip_id", "condition", "video", "mirrored"):
        if key not in header:
            raise ClipFormatError(f"{path}: header has no {key!r}")
    if [index for index, _ in frames] != list(range(len(frames))):
        raise ClipFormatError(f"{path}: frame indices are not 0..n-1 in order")
    timestamps = tuple(timestamp for _, timestamp in frames)
    if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ClipFormatError(f"{path}: frame timestamps are not strictly increasing")
    _check_segments(path, segments, len(timestamps))
    return Clip(path, header, timestamps, tuple(sorted(segments, key=lambda s: s.cue_frame)), footer)


def find_clips(directory: str | Path) -> list[Clip]:
    """Every finished clip in `directory`, by clip id. Partial takes are never listed."""
    clips = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        if ".partial" in path.name:
            continue
        clips.append(read_labels(path))
    return sorted(clips, key=lambda clip: clip.clip_id)


def _check_segments(path: Path, segments: Sequence[Segment], frame_count: int) -> None:
    previous_end = 0
    for segment in sorted(segments, key=lambda s: s.cue_frame):
        if segment.kind not in KINDS:
            raise ClipFormatError(f"{path}: segment {segment.index} has unknown kind {segment.kind!r}")
        if not (
            0 <= segment.cue_frame
            <= segment.start_frame
            <= segment.end_frame
            <= segment.span_end_frame
            <= frame_count
        ):
            raise ClipFormatError(f"{path}: segment {segment.index} has frames out of order")
        if segment.cue_frame < previous_end:
            raise ClipFormatError(f"{path}: segment {segment.index} overlaps the one before it")
        previous_end = segment.span_end_frame
