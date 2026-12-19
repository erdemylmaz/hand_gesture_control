"""Writing clip videos and reading their frames back in the orientation the live app uses.

H.264 through the libx264 that ships inside the opencv-python wheel, so every teammate's
Mac encodes the same way without an ffmpeg install. OpenCV fixes the rate control at
CRF 23 (`OPENCV_FFMPEG_WRITER_OPTIONS` does not reach it); the size therefore follows
the content, and the recorder prints what it wrote.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from benchmarks.clips.labels import Clip, ClipFormatError

FOURCC = "avc1"
EXTENSION = ".mp4"
CODEC_DESCRIPTION = "H.264 (libx264 in the opencv-python wheel, CRF 23 set by OpenCV)"


class ClipWriter:
    """Encodes BGR frames of one fixed size. A frame of another size raises at once,
    because OpenCV would drop it silently and the labels would no longer line up."""

    def __init__(self, path: str | Path, size: tuple[int, int], nominal_fps: float) -> None:
        self.path = Path(path)
        self.size = size  # (width, height)
        self._writer = cv2.VideoWriter(
            str(self.path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*FOURCC), nominal_fps, size
        )
        if not self._writer.isOpened():
            self._writer.release()
            raise OSError(f"cannot open an {FOURCC} video writer for {self.path}")
        self.frames = 0

    def write(self, image: np.ndarray) -> None:
        height, width = image.shape[:2]
        if (width, height) != self.size or image.ndim != 3 or image.dtype != np.uint8:
            raise ValueError(f"frame {image.shape} {image.dtype} does not match the clip size {self.size}")
        self._writer.write(image)
        self.frames += 1

    def release(self) -> None:
        self._writer.release()


def count_frames(path: str | Path) -> int:
    """Decode the whole video and count its frames; container metadata is not trusted."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise OSError(f"cannot open video {path}")
    count = 0
    try:
        while capture.grab():
            count += 1
    finally:
        capture.release()
    return count


def iter_frames(clip: Clip, stop: int | None = None) -> Iterator[np.ndarray]:
    """Yield the clip's frames in order, mirrored as the live app's detector receives them.

    Frames are decoded one by one, never by seeking, because seeking in H.264 is not
    frame-accurate. Raises `ClipFormatError` if the video and the label file disagree on
    the number of frames. `stop` ends early, after frame `stop - 1`.
    """
    capture = cv2.VideoCapture(str(clip.video_path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise OSError(f"cannot open video {clip.video_path}")
    expected = clip.frame_count if stop is None else min(stop, clip.frame_count)
    index = 0
    try:
        while index < expected:
            ok, image = capture.read()
            if not ok:
                raise ClipFormatError(
                    f"{clip.video_path} ended after {index} frames; the labels list {clip.frame_count}"
                )
            # The recorder stores what `CameraStream(mirror=True)` delivers; flip anything else.
            yield image if clip.mirrored else cv2.flip(image, 1)
            index += 1
        if stop is None and capture.grab():
            raise ClipFormatError(
                f"{clip.video_path} has more frames than the {clip.frame_count} its labels list"
            )
    finally:
        capture.release()
