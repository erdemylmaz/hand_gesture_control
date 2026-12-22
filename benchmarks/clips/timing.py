"""Latency statistics, mergeable histograms and the description of the machine that ran them.

Percentiles use linear interpolation between order statistics (numpy's default, and the
same definition as `src.utils.profiler.percentile`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import os
import platform
import subprocess
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path

import numpy as np

HISTOGRAM_BIN_MS = 0.1
REPO_ROOT = Path(__file__).resolve().parents[2]


def latency_stats(samples_ms: Sequence[float]) -> dict[str, float | int | None]:
    if not samples_ms:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    values = np.asarray(samples_ms, dtype=float)
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "count": int(values.size),
        "mean": round(float(values.mean()), 3),
        "p50": round(float(p50), 3),
        "p95": round(float(p95), 3),
        "p99": round(float(p99), 3),
        "max": round(float(values.max()), 3),
    }


def fps_from_mean(stats: Mapping[str, float | int | None]) -> float | None:
    """Frames per second if every frame took the mean time, run back to back."""
    mean = stats.get("mean")
    return None if not mean else round(1000 / mean, 2)


def histogram(samples_ms: Sequence[float], bin_ms: float = HISTOGRAM_BIN_MS) -> dict[str, int]:
    """Sparse histogram, key = bin index as a string (bin i covers [i*bin, (i+1)*bin))."""
    counts: dict[int, int] = {}
    for value in samples_ms:
        index = math.floor(value / bin_ms + 1e-9)  # 0.3 / 0.1 is 2.9999999999999996.
        counts[index] = counts.get(index, 0) + 1
    return {str(index): counts[index] for index in sorted(counts)}


def merge_histograms(histograms: Sequence[Mapping[str, int]]) -> dict[str, int]:
    merged: dict[int, int] = {}
    for hist in histograms:
        for key, count in hist.items():
            merged[int(key)] = merged.get(int(key), 0) + count
    return {str(index): merged[index] for index in sorted(merged)}


def histogram_stats(hist: Mapping[str, int], bin_ms: float = HISTOGRAM_BIN_MS) -> dict[str, float | int | None]:
    """Stats as if every sample sat at its bin's centre: within half a bin of the exact value."""
    values: list[float] = []
    for key, count in sorted(hist.items(), key=lambda item: int(item[0])):
        values.extend([(int(key) + 0.5) * bin_ms] * count)
    return latency_stats(values)


def sha256_prefix(path: str | Path, length: int = 16) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:length]


def git_state() -> dict[str, object]:
    """Commit of the code that produced a result, and whether src/ or benchmarks/ differed."""
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=10, check=True
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = git("rev-parse", "HEAD")
    # Result files are written into benchmarks/results/ during a batch; they are not code.
    status = git("status", "--porcelain", "--", "src", "benchmarks", ":!benchmarks/results")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def machine_info() -> dict[str, object]:
    def sysctl(name: str) -> str | None:
        try:
            return subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=True
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    def version(package: str) -> str | None:
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    memory = sysctl("hw.memsize")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_gb": round(int(memory) / 2**30, 1) if memory and memory.isdigit() else None,
        "power": _power_source(),
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in ("numpy", "opencv-python", "mediapipe", "onnxruntime")
        },
        "thread_env": {
            name: os.environ[name]
            for name in ("OMP_NUM_THREADS", "OPENCV_FFMPEG_THREADS", "ORT_NUM_THREADS")
            if name in os.environ
        },
    }


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _power_source() -> str | None:
    # Apple silicon throttles differently on battery, so speed numbers note it.
    try:
        output = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if "AC Power" in output:
        return "AC"
    if "Battery Power" in output:
        return "battery"
    return None
