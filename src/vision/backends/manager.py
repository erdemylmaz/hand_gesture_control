"""Runs the selected backend on each frame, and optionally a second one to compare it with.

The manager is itself a `HandBackend`, so the frame source uses it wherever it used
a detector. Backends are created on first use and kept until `close`.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from src.utils.profiler import percentile
from src.vision.backends.base import BackendSpec, HandBackend
from src.vision.backends.registry import DEFAULT_BACKEND, available_backends
from src.vision.detector import DetectionResult

logger = logging.getLogger(__name__)

LATENCY_WINDOW = 120  # Frames per backend behind the reported percentiles.
SELECT = "select"
COMPARE = "compare"


@dataclass(frozen=True)
class BackendRun:
    """One backend's output for one frame."""

    name: str
    result: DetectionResult
    latency_ms: float


class BackendManager:
    """Owns the backends and decides which one a frame goes to.

    `need_landmarks` is set by the app for modes that cannot work from boxes. While it
    is set and the active backend has no joints, frames go to `fallback` instead.
    A backend that fails to load leaves the selection as it was, so a missing model file
    can never stop the app. `error` says why the last failed `select` or `set_compare`
    failed, until a later call of the same one succeeds: a compare that works does not
    hide why a selection failed, nor the other way round.
    """

    def __init__(
        self,
        specs: Sequence[BackendSpec] | None = None,
        active: str = DEFAULT_BACKEND,
        fallback: str = DEFAULT_BACKEND,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._specs = {spec.name: spec for spec in (available_backends() if specs is None else specs)}
        if fallback not in self._specs:
            raise KeyError(f"unknown fallback backend {fallback!r}")
        self._fallback = fallback
        self._clock = clock
        self._instances: dict[str, HandBackend] = {}
        self._latencies: dict[str, deque[float]] = {}
        self._active = fallback
        self._compare: str | None = None
        self.need_landmarks = False
        self.error: str | None = None
        self._error_from: str | None = None  # SELECT or COMPARE, whichever set `error`.
        self.primary: BackendRun | None = None
        self.secondary: BackendRun | None = None
        self._instance(fallback)  # Fails loudly: without the fallback there is nothing to run.
        if active != fallback:
            self.select(active)

    @property
    def specs(self) -> tuple[BackendSpec, ...]:
        return tuple(self._specs.values())

    @property
    def active(self) -> str:
        return self._active

    @property
    def compare(self) -> str | None:
        return self._compare

    @property
    def effective(self) -> str:
        """The backend the next frame goes to, which is the fallback when joints are needed."""
        if self.need_landmarks and not self._specs[self._active].provides_landmarks:
            return self._fallback
        return self._active

    def spec(self, name: str) -> BackendSpec:
        return self._specs[name]

    def load(self, name: str) -> str | None:
        """Create `name`'s backend without selecting it. Returns why it cannot load, or None.

        Lets a caller find out that a model loads before it changes anything else.
        `error` is left alone, as neither the selection nor the compare was asked to change.
        """
        try:
            self._instance(name)
        except Exception as error:  # A model that cannot load must not take the app down.
            logger.warning("backend %s is not usable: %s", name, error)
            return f"{name}: {error}"
        return None

    def select(self, name: str) -> bool:
        """Make `name` the active backend. Returns False and sets `error` if it cannot load."""
        if not self._load(name, SELECT):
            return False
        self._active = name
        if self._compare == name:
            self._compare = None
        self.primary = self.secondary = None
        return True

    def cycle(self) -> str:
        """Select the next backend that loads, in menu order, and return the active name."""
        names = list(self._specs)
        start = names.index(self._active)
        for offset in range(1, len(names)):
            if self.select(names[(start + offset) % len(names)]):
                break
        return self._active

    def set_compare(self, name: str | None) -> bool:
        """Run `name` next to the active backend on every frame; None turns comparing off."""
        if name is None or name == self._active:
            self._compare = None
            self.secondary = None
            if name is None:
                self._clear_error(COMPARE)
            return name is None
        if not self._load(name, COMPARE):
            return False
        self._compare = name
        return True

    def detect(self, image_bgr: np.ndarray, timestamp_ms: int | None = None) -> DetectionResult:
        """Return the result the app acts on. `primary` and `secondary` hold this frame's runs."""
        effective = self.effective
        self.primary = self._run(effective, image_bgr, timestamp_ms)
        self.secondary = None
        if self._compare is not None and self._compare != effective:
            self.secondary = self._run(self._compare, image_bgr, timestamp_ms)
        return self.primary.result

    def latency(self, name: str) -> tuple[float, float] | None:
        """Rolling (p50, p95) in milliseconds of a backend's own inference time."""
        samples = self._latencies.get(name)
        if not samples:
            return None
        return percentile(samples, 50), percentile(samples, 95)

    def close(self) -> None:
        """Release every backend. Each one is closed even if another fails."""
        first_error: Exception | None = None
        for instance in self._instances.values():
            try:
                instance.close()
            except Exception as error:
                logger.exception("closing a backend failed")
                first_error = first_error or error
        self._instances.clear()
        if first_error is not None:
            raise first_error

    def _run(self, name: str, image_bgr: np.ndarray, timestamp_ms: int | None) -> BackendRun:
        start = self._clock()
        result = self._instances[name].detect(image_bgr, timestamp_ms)
        latency_ms = (self._clock() - start) * 1000
        self._latencies.setdefault(name, deque(maxlen=LATENCY_WINDOW)).append(latency_ms)
        return BackendRun(name, result, latency_ms)

    def _load(self, name: str, request: str) -> bool:
        reason = self.load(name)
        if reason is not None:
            self.error, self._error_from = reason, request
            return False
        self._clear_error(request)
        return True

    def _clear_error(self, request: str) -> None:
        if self._error_from == request:
            self.error = self._error_from = None

    def _instance(self, name: str) -> HandBackend:
        if name not in self._instances:
            spec = self._specs.get(name)
            if spec is None:
                raise KeyError(f"unknown backend {name!r}")
            if not spec.available:
                raise FileNotFoundError(f"model file not found: {spec.model_path}")
            self._instances[name] = spec.factory()
        return self._instances[name]
