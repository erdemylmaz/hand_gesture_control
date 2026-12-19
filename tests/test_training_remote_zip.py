"""training.remote_zip against a small local zip served over HTTP with Range support."""

from __future__ import annotations

import io
import os
import random
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from training import remote_zip


def _make_zip(force_zip64: bool) -> bytes:
    rng = random.Random(7)
    buffer = io.BytesIO()
    previous_limit = zipfile.ZIP64_LIMIT
    if force_zip64:
        zipfile.ZIP64_LIMIT = 64  # offsets past 64 bytes get ZIP64 extra fields and a ZIP64 end record
    try:
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("data/", b"")
            for index in range(12):
                payload = bytes(rng.getrandbits(8) for _ in range(rng.randint(100, 5000)))
                compression = zipfile.ZIP_DEFLATED if index % 2 else zipfile.ZIP_STORED
                archive.writestr(f"data/gesture{index % 3}/img{index:03d}.jpg", payload, compress_type=compression)
            archive.writestr("data/text.txt", b"hello " * 500, compress_type=zipfile.ZIP_DEFLATED)
    finally:
        zipfile.ZIP64_LIMIT = previous_limit
    return buffer.getvalue()


class _Server:
    def __init__(self, blob: bytes, honour_ranges: bool = True):
        self.blob = blob
        self.requests = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                server.requests += 1
                header = self.headers.get("Range")
                if not header or not server.honour_ranges:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(server.blob)))
                    self.end_headers()
                    self.wfile.write(server.blob)
                    return
                spec = header.split("=", 1)[1]
                start_text, end_text = spec.split("-", 1)
                size = len(server.blob)
                if start_text == "":
                    start, end = max(0, size - int(end_text)), size - 1
                else:
                    start, end = int(start_text), min(int(end_text) if end_text else size - 1, size - 1)
                body = server.blob[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.honour_ranges = honour_ranges
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/archive.zip"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(params=[False, True], ids=["zip32", "zip64"])
def served(request):
    blob = _make_zip(force_zip64=request.param)
    server = _Server(blob)
    yield server, blob
    server.close()


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(remote_zip, "RETRY_DELAY", 0.0)


def test_central_directory_matches_zipfile(served):
    server, blob = served
    entries = remote_zip.read_central_directory(server.url)
    infos = zipfile.ZipFile(io.BytesIO(blob)).infolist()
    assert [e["zip_name"] for e in entries] == [i.filename for i in infos]
    for entry, info in zip(entries, infos):
        assert entry["header_offset"] == info.header_offset
        assert entry["compress_size"] == info.compress_size
        assert entry["file_size"] == info.file_size
        assert entry["method"] == info.compress_type
        assert entry["crc32"] == info.CRC


def test_fetch_member_returns_member_bytes(served):
    server, blob = served
    archive = zipfile.ZipFile(io.BytesIO(blob))
    entries = remote_zip.read_central_directory(server.url)
    methods = set()
    for entry in entries:
        if entry["zip_name"].endswith("/"):
            continue
        methods.add(entry["method"])
        assert remote_zip.fetch_member(server.url, entry) == archive.read(entry["zip_name"])
    assert methods == {0, 8}


def test_fetch_member_with_only_contract_keys(served):
    server, blob = served
    archive = zipfile.ZipFile(io.BytesIO(blob))
    entry = next(e for e in remote_zip.read_central_directory(server.url) if e["method"] == 8)
    minimal = {k: entry[k] for k in ("header_offset", "compress_size", "file_size", "method")}
    assert remote_zip.fetch_member(server.url, minimal) == archive.read(entry["zip_name"])


def test_fetch_member_rejects_wrong_name(served):
    server, _ = served
    entry = dict(next(e for e in remote_zip.read_central_directory(server.url) if e["file_size"] > 0))
    entry["zip_name"] = "data/other.jpg"
    with pytest.raises(ValueError, match="local header names"):
        remote_zip.fetch_member(server.url, entry)


def test_fetch_member_uses_a_requests_like_session(served):
    server, blob = served
    calls = []

    class Response:
        def __init__(self, status, content, headers):
            self.status_code, self.content, self.headers = status, content, headers

    class Session:
        def get(self, url, headers, timeout):
            calls.append(headers["Range"])
            status, body, response_headers = remote_zip._get(url, headers)
            return Response(status, body, response_headers)

    entry = next(e for e in remote_zip.read_central_directory(server.url) if e["file_size"] > 0)
    data = remote_zip.fetch_member(server.url, entry, session=Session())
    assert data == zipfile.ZipFile(io.BytesIO(blob)).read(entry["zip_name"])
    assert len(calls) == 1 and calls[0].startswith(f"bytes={entry['header_offset']}-")


def test_central_directory_cache_avoids_network(served, tmp_path):
    server, _ = served
    cache = str(tmp_path / "cd.json.gz")
    first = remote_zip.read_central_directory(server.url, cache_path=cache)
    assert os.path.exists(cache)
    requests_before = server.requests
    assert remote_zip.read_central_directory(server.url, cache_path=cache) == first
    assert server.requests == requests_before


def test_server_without_range_support_is_an_error():
    server = _Server(_make_zip(False), honour_ranges=False)
    try:
        with pytest.raises(remote_zip.RangeError):
            remote_zip.get_range(server.url, 0, 9)
    finally:
        server.close()


def test_crc_mismatch_is_detected(served):
    server, _ = served
    entry = dict(next(e for e in remote_zip.read_central_directory(server.url) if e["file_size"] > 0))
    entry["crc32"] = (entry["crc32"] + 1) & 0xFFFFFFFF
    with pytest.raises(remote_zip.RangeError, match="crc32"):
        remote_zip.fetch_member(server.url, entry)
