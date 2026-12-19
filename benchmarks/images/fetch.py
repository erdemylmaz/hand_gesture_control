"""Pull subset images, or only their sizes, out of the remote HaGRID zip (Colab only).

Uses `training.remote_zip` (one HTTP range request per member). Nothing here runs on the Mac:
the dataset must never be downloaded there.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed

from benchmarks.images.jpeg import NeedMoreData, jpeg_size
from training import remote_zip

HEADER_PREFIX = 16384  # JPEG bytes to read for the size; EXIF can push the frame header later.
RETRIES = 4

_local = threading.local()


def load_manifest(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        manifest = json.load(handle)
    if manifest.get("version") != 1:
        raise ValueError(f"{path}: unsupported manifest version {manifest.get('version')!r}")
    return manifest


def _session():
    """One requests session per thread (connection reuse); urllib if requests is missing."""
    if not hasattr(_local, "session"):
        try:
            import requests

            _local.session = requests.Session()
        except ImportError:
            _local.session = None
    return _local.session


def _retry(func: Callable[[], object]) -> object:
    delay = 1.0
    for attempt in range(RETRIES + 1):
        try:
            return func()
        except (OSError, remote_zip.RangeError, zlib.error):
            if attempt == RETRIES:
                raise
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def _parallel(items: Sequence, work: Callable, workers: int, label: str) -> list:
    results: list = [None] * len(items)
    start = time.time()
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(work, item): i for i, item in enumerate(items)}
        for done, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            if done % 1000 == 0 or done == len(items):
                print(f"{label}: {done}/{len(items)} in {time.time() - start:.0f}s", flush=True)
    return results


def fetch_images(url: str, records: Sequence[Mapping], out_dir: str, workers: int = 32) -> list[str]:
    """Write each record's image to `out_dir/<id>.jpg` (skipped if present); return the paths."""
    os.makedirs(out_dir, exist_ok=True)

    def one(record: Mapping) -> str:
        path = os.path.join(out_dir, f"{record['id']}.jpg")
        if not os.path.exists(path):
            data = remote_zip.fetch_member(url, record, _session())
            temporary = f"{path}.{threading.get_ident()}.tmp"
            with open(temporary, "wb") as handle:
                handle.write(data)
            os.replace(temporary, path)
        return path

    return _parallel(records, one, workers, "images")


def member_prefix(url: str, record: Mapping, size: int, session=None) -> bytes:
    """The first `size` bytes of a member's content (decompressed), or all of it if shorter."""
    start = int(record["header_offset"])
    name_length = len(record["zip_name"].encode("utf-8"))
    slack = remote_zip.LOCAL_STRUCT.size + name_length + remote_zip.LOCAL_EXTRA_SLACK
    want = min(size, int(record["compress_size"]))
    data = remote_zip.get_range(url, start, start + slack + want - 1, session)
    fields = remote_zip.LOCAL_STRUCT.unpack_from(data, 0)
    if fields[0] != remote_zip.LOCAL_SIG:
        raise ValueError(f"no local file header at offset {start}")
    data_start = remote_zip.LOCAL_STRUCT.size + fields[9] + fields[10]
    end = data_start + want
    if len(data) < end:  # A longer local extra field than the slack allowed for.
        data += remote_zip.get_range(url, start + len(data), start + end - 1, session)
    raw = data[data_start:end]
    method = int(record["method"])
    if method == 0:
        return raw
    if method == 8:
        return zlib.decompressobj(-15).decompress(raw)
    raise ValueError(f"unsupported compression method {method}")


def image_size(url: str, record: Mapping, session=None) -> tuple[int, int]:
    """(width, height) of one member from a prefix; the prefix grows until it holds the header."""
    size = HEADER_PREFIX
    while True:
        prefix = member_prefix(url, record, size, session)
        try:
            return jpeg_size(prefix)
        except NeedMoreData as more:
            if size >= int(record["compress_size"]):
                raise ValueError(f"{record['id']}: no frame header in the whole file") from more
            size = max(more.needed + 4096, size * 4)


def fetch_sizes(url: str, records: Sequence[Mapping], workers: int = 48) -> dict[str, tuple[int, int]]:
    """Image sizes of all records by range requests of their first bytes."""

    def one(record: Mapping) -> tuple[int, int]:
        return _retry(lambda: image_size(url, record, _session()))

    sizes = _parallel(records, one, workers, "sizes")
    return {record["id"]: tuple(size) for record, size in zip(records, sizes, strict=True)}
