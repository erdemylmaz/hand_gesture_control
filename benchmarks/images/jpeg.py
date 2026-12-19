"""Image size of a JPEG from the first bytes of the file, without decoding it.

HaGRID's annotations carry no image size, but the joint features need each image's
aspect ratio. Reading the start-of-frame segment from a short prefix of each zip member
(one HTTP range request) is far cheaper than fetching tens of thousands of images.
"""

from __future__ import annotations

import struct

# Start-of-frame markers: baseline, extended, progressive, lossless and their variants.
# 0xC4 (DHT), 0xC8 (JPG) and 0xCC (DAC) share the range but are not frames.
SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
STANDALONE = frozenset({0x01, *range(0xD0, 0xD8)})  # TEM and RST0-7 carry no length.


class NeedMoreData(Exception):
    """The prefix ended before the frame header; `needed` is the prefix length to retry with."""

    def __init__(self, needed: int) -> None:
        super().__init__(f"need at least {needed} bytes")
        self.needed = needed


def jpeg_size(data: bytes) -> tuple[int, int]:
    """(width, height) from the frame header. Raises NeedMoreData or ValueError (not a JPEG).

    The size is as stored, before any EXIF orientation is applied.
    """
    if len(data) < 2:
        raise NeedMoreData(2)
    if data[0] != 0xFF or data[1] != 0xD8:
        raise ValueError("not a JPEG: missing SOI marker")
    position = 2
    while True:
        # Skip fill bytes to the next marker.
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            raise NeedMoreData(position + 2)
        marker = data[position]
        if data[position - 1] != 0xFF:
            raise ValueError(f"expected a marker at byte {position - 1}")
        position += 1
        if marker in STANDALONE:
            continue
        if marker in (0xD9, 0xDA):  # EOI or start of scan before any frame header
            raise ValueError("no frame header before the image data")
        if position + 2 > len(data):
            raise NeedMoreData(position + 2)
        (length,) = struct.unpack(">H", data[position : position + 2])
        if length < 2:
            raise ValueError(f"bad segment length {length}")
        if marker in SOF_MARKERS:
            if position + 7 > len(data):
                raise NeedMoreData(position + 7)
            height, width = struct.unpack(">HH", data[position + 3 : position + 7])
            if width == 0 or height == 0:
                raise ValueError("frame header with zero size")
            return width, height
        position += length
