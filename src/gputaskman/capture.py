"""One-shot VRAM spike capture: keep a bounded pre-trigger window, then stream through the post-trigger deadline."""

from __future__ import annotations

import json
import math
import sys
from collections import deque, namedtuple

GiB = 1 << 30
HISTORY_LIMIT = 64 << 20
HISTORY_WARN = "retained history exceeded the size limit; older samples were dropped"

_Frame = namedtuple("_Frame", "at payload nbytes")


def encode(sample: dict) -> str:
    return json.dumps(sample, default=str, separators=(",", ":"))


def payload_size(payload: str) -> int:
    return len(payload.encode("utf-8"))


def vram_reading(sample) -> int | float | None:
    if not isinstance(sample, dict):
        return None
    value = sample.get("vram_used")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value) or value < 0:
            return None
    except OverflowError:
        return None
    return value


def threshold_bytes(gib: float):
    if isinstance(gib, bool) or not isinstance(gib, (int, float)):
        raise ValueError("--vram-above-gib must be a finite number zero or greater")
    try:
        if not math.isfinite(gib) or gib < 0:
            raise ValueError("--vram-above-gib must be a finite number zero or greater")
    except OverflowError:
        raise ValueError("--vram-above-gib must be a finite number zero or greater") from None
    raw = gib * GiB
    try:
        if not math.isfinite(raw):
            raise ValueError("--vram-above-gib must be a finite number zero or greater")
    except OverflowError:
        raise ValueError("--vram-above-gib must be a finite number zero or greater") from None
    return int(raw) if raw == int(raw) else raw


class Capture:
    def __init__(self, threshold, before: float, after: float, *,
                 history_limit: int = HISTORY_LIMIT, warn=None):
        self.threshold = threshold
        self.before = before
        self.after = after
        self.history_limit = history_limit
        self._warn = warn if warn is not None else _warn_stderr
        self.history = deque()
        self.retained_bytes = 0
        self.triggered = False
        self.done = False
        self.history_shortened = False
        self.triggered_at = None
        self._warned = False
        self._deadline = None

    def observe(self, at: float, sample: dict) -> list[str]:
        if self.done:
            return []
        if self.triggered:
            return self._after_trigger(at, sample)
        self._expire(at)
        payload = encode(sample)
        reading = vram_reading(sample)
        if reading is not None and reading > self.threshold:
            return self._trigger(at, payload)
        self._retain(at, payload)
        return []

    def _after_trigger(self, at: float, sample: dict) -> list[str]:
        if at > self._deadline:
            self.done = True
            return []
        payload = encode(sample)
        if at >= self._deadline:
            self.done = True
        return [payload]

    def _trigger(self, at: float, payload: str) -> list[str]:
        lines = [frame.payload for frame in self.history]
        lines.append(payload)
        self.history.clear()
        self.retained_bytes = 0
        self.triggered = True
        self.triggered_at = at
        self._deadline = at + self.after
        if self.after <= 0:
            self.done = True
        return lines

    def _expire(self, at: float) -> None:
        if self.before <= 0:
            self.history.clear()
            self.retained_bytes = 0
            return
        cutoff = at - self.before
        while self.history and self.history[0].at < cutoff:
            frame = self.history.popleft()
            self.retained_bytes -= frame.nbytes

    def _retain(self, at: float, payload: str) -> None:
        if self.before <= 0:
            return
        nbytes = payload_size(payload)
        if nbytes > self.history_limit:
            self._lose()
            return
        while self.history and self.retained_bytes + nbytes > self.history_limit:
            frame = self.history.popleft()
            self.retained_bytes -= frame.nbytes
            self._lose()
        if self.retained_bytes + nbytes > self.history_limit:
            self._lose()
            return
        self.history.append(_Frame(at, payload, nbytes))
        self.retained_bytes += nbytes

    def _lose(self) -> None:
        self.history_shortened = True
        if not self._warned:
            self._warned = True
            self._warn(HISTORY_WARN)


def _warn_stderr(message: str) -> None:
    print(message, file=sys.stderr)
