"""Read single members of a remote ZIP (ZIP64 included) with HTTP range requests.

The HaGRIDv2 image archive is one 128 GB zip; we never download it. We read its central
directory once (cached to a local file), then fetch each wanted member by one range request.

Public functions:
- `fetch_member(url, entry, session=None) -> bytes`: the decompressed bytes of one member.
  `entry` needs `header_offset`, `compress_size`, `file_size`, `method` (0 stored, 8 deflate);
  `zip_name` (checked against the local header) and `crc32` (checked) are used when present.
  `session` is anything with a requests-like `get(url, headers=..., timeout=...)`; without one,
  urllib from the standard library is used. Transient errors are retried.
- `read_central_directory(url, session=None, cache_path=None) -> list[dict]`: one dict per member
  with `zip_name`, `header_offset`, `compress_size`, `file_size`, `method`, `crc32`.
- `get_range(url, start, end, session=None) -> bytes`: bytes `start..end` inclusive (206 required).
"""

from __future__ import annotations

import gzip
import json
import os
import struct
import time
import urllib.request
import zlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

EOCD_SIG = 0x06054B50
ZIP64_LOCATOR_SIG = 0x07064B50
ZIP64_EOCD_SIG = 0x06064B50
CENTRAL_SIG = 0x02014B50
LOCAL_SIG = 0x04034B50
CENTRAL_STRUCT = struct.Struct("<IHHHHHHIIIHHHHHII")  # 46 bytes
LOCAL_STRUCT = struct.Struct("<IHHHHHIIIHH")  # 30 bytes
LOCAL_EXTRA_SLACK = 64  # local extra fields are usually 0-32 bytes; a second request covers more
TIMEOUT = 60
RETRY_DELAY = 1.0  # seconds before the first retry; doubles each time


class RangeError(RuntimeError):
    pass


def _get(url: str, headers: dict, session=None) -> tuple[int, bytes, Mapping]:
    if session is not None:
        response = session.get(url, headers=headers, timeout=TIMEOUT)
        return response.status_code, response.content, response.headers
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310 (fixed https URL)
        return response.status, response.read(), response.headers


def _with_retries(func, retries: int = 4):
    delay = RETRY_DELAY
    for attempt in range(retries + 1):
        try:
            return func()
        except (OSError, RangeError, zlib.error):  # network errors are OSError subclasses
            if attempt == retries:
                raise
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def get_range(url: str, start: int, end: int, session=None) -> bytes:
    """Bytes `start..end` inclusive. Raises RangeError unless the server honours the range."""
    status, body, _ = _get(url, {"Range": f"bytes={start}-{end}"}, session)
    if status != 206:
        raise RangeError(f"expected 206 for range {start}-{end}, got {status}")
    if len(body) != end - start + 1:
        raise RangeError(f"short read for range {start}-{end}: {len(body)} bytes")
    return body


def _tail(url: str, size: int, session=None) -> tuple[bytes, int]:
    status, body, headers = _get(url, {"Range": f"bytes=-{size}"}, session)
    if status != 206:
        raise RangeError(f"expected 206 for suffix range, got {status}")
    content_range = headers.get("Content-Range") or headers.get("content-range") or ""
    total = int(content_range.rsplit("/", 1)[1])
    return body, total


def _locate_central_directory(url: str, session=None) -> tuple[int, int, int]:
    """(offset, size, entry count) of the central directory."""
    tail, total = _with_retries(lambda: _tail(url, 65536 + 22, session))
    position = tail.rfind(struct.pack("<I", EOCD_SIG))
    if position < 0:
        raise ValueError("end of central directory record not found")
    (_, _, _, _, count, size, offset, _) = struct.unpack("<IHHHHIIH", tail[position : position + 22])
    locator_at = position - 20
    if locator_at >= 0 and struct.unpack("<I", tail[locator_at : locator_at + 4])[0] == ZIP64_LOCATOR_SIG:
        _, _, eocd64_offset, _ = struct.unpack("<IIQI", tail[locator_at : locator_at + 20])
        record = _with_retries(lambda: get_range(url, eocd64_offset, eocd64_offset + 55, session))
        fields = struct.unpack("<IQHHIIQQQQ", record)
        if fields[0] != ZIP64_EOCD_SIG:
            raise ValueError("ZIP64 end of central directory record not found")
        count, size, offset = fields[7], fields[8], fields[9]
    return offset, size, count


def parse_central_directory(data: bytes) -> list[dict]:
    entries = []
    position = 0
    while position + CENTRAL_STRUCT.size <= len(data):
        fields = CENTRAL_STRUCT.unpack_from(data, position)
        if fields[0] != CENTRAL_SIG:
            break
        (_, _, _, flags, method, _, _, crc, csize, usize, name_len, extra_len, comment_len, disk, _, _, offset) = fields
        position += CENTRAL_STRUCT.size
        raw_name = data[position : position + name_len]
        name = raw_name.decode("utf-8" if flags & 0x800 else "cp437")
        extra = data[position + name_len : position + name_len + extra_len]
        position += name_len + extra_len + comment_len
        if usize == 0xFFFFFFFF or csize == 0xFFFFFFFF or offset == 0xFFFFFFFF or disk == 0xFFFF:
            usize, csize, offset = _apply_zip64_extra(extra, usize, csize, offset, disk)
        entries.append(
            {
                "zip_name": name,
                "header_offset": offset,
                "compress_size": csize,
                "file_size": usize,
                "method": method,
                "crc32": crc,
            }
        )
    return entries


def _apply_zip64_extra(extra: bytes, usize: int, csize: int, offset: int, disk: int) -> tuple[int, int, int]:
    position = 0
    while position + 4 <= len(extra):
        header_id, length = struct.unpack_from("<HH", extra, position)
        body = extra[position + 4 : position + 4 + length]
        position += 4 + length
        if header_id != 0x0001:
            continue
        values = list(struct.unpack_from(f"<{len(body) // 8}Q", body))
        if usize == 0xFFFFFFFF:
            usize = values.pop(0)
        if csize == 0xFFFFFFFF:
            csize = values.pop(0)
        if offset == 0xFFFFFFFF:
            offset = values.pop(0)
        break
    return usize, csize, offset


def read_central_directory(
    url: str, session=None, cache_path: str | None = None, chunk: int = 8 << 20, workers: int = 8
) -> list[dict]:
    """Parsed central directory; cached as gzipped JSON at `cache_path` when given."""
    if cache_path and os.path.exists(cache_path):
        with gzip.open(cache_path, "rt") as handle:
            return json.load(handle)["entries"]
    offset, size, count = _locate_central_directory(url, session)
    ranges = [(start, min(start + chunk, offset + size) - 1) for start in range(offset, offset + size, chunk)]
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(lambda r: _with_retries(lambda: get_range(url, r[0], r[1], session)), ranges))
    entries = parse_central_directory(b"".join(parts))
    if len(entries) != count:
        raise ValueError(f"central directory lists {len(entries)} entries, expected {count}")
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        temporary = cache_path + ".tmp"
        with gzip.open(temporary, "wt") as handle:
            json.dump({"url": url, "offset": offset, "size": size, "entries": entries}, handle)
        os.replace(temporary, cache_path)
    return entries


def _fetch_member_once(url: str, entry: Mapping, session=None) -> bytes:
    start = int(entry["header_offset"])
    csize = int(entry["compress_size"])
    name = entry.get("zip_name")
    name_len = len(name.encode("utf-8")) if name else 256
    guess = LOCAL_STRUCT.size + name_len + LOCAL_EXTRA_SLACK + csize
    data = get_range(url, start, start + guess - 1, session)
    fields = LOCAL_STRUCT.unpack_from(data, 0)
    if fields[0] != LOCAL_SIG:
        raise ValueError(f"no local file header at offset {start}")
    local_name_len, local_extra_len = fields[9], fields[10]
    if name is not None:
        local_name = data[LOCAL_STRUCT.size : LOCAL_STRUCT.size + local_name_len].decode("utf-8", "replace")
        if local_name != name:
            raise ValueError(f"local header names {local_name!r}, expected {name!r}")
    data_start = LOCAL_STRUCT.size + local_name_len + local_extra_len
    if len(data) < data_start + csize:  # unusually long local extra field: fetch the rest
        data += get_range(url, start + len(data), start + data_start + csize - 1, session)
    raw = data[data_start : data_start + csize]
    method = int(entry["method"])
    if method == 0:
        content = raw
    elif method == 8:
        content = zlib.decompress(raw, -15)
    else:
        raise ValueError(f"unsupported compression method {method}")
    if len(content) != int(entry["file_size"]):
        raise ValueError(f"size mismatch: {len(content)} != {entry['file_size']}")
    if "crc32" in entry and zlib.crc32(content) != int(entry["crc32"]):
        raise RangeError("crc32 mismatch")  # retried: a corrupted transfer
    return content


def fetch_member(url: str, entry: Mapping, session=None) -> bytes:
    """Decompressed bytes of the zip member described by `entry` (see module docstring)."""
    return _with_retries(lambda: _fetch_member_once(url, entry, session))
