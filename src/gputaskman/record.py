"""gputaskman record: append one --json snapshot per interval to a JSON Lines file."""

from __future__ import annotations

import errno
import functools
import json
import os
import stat
import time
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

from .report import to_json_dict
from .vllm_endpoints import EndpointSampler

if TYPE_CHECKING:
    from .config import AppConfig


def make_sample(collect, system=None, *, vllm_endpoints: EndpointSampler | None = None):
    """A callable returning one record: exactly the object --json prints, so every saved line is a normal snapshot."""

    def sample() -> dict:
        snapshot = collect()
        if vllm_endpoints:
            snapshot.vllm_endpoints = vllm_endpoints.sample()
        host, error = None, None
        if system is not None:
            try:
                host = system()
            except Exception as exc:  # system RAM/CPU is extra: its failure must not cost the GPU record
                error = f"{type(exc).__name__}: {exc}"
        return to_json_dict(snapshot, host, error)

    return sample


def run(sample, out, *, interval: float, duration: float | None = None,
        clock=None, sleep=None) -> int:
    """Write one compact JSON line per interval, flushed as it goes; return how many were written.

    Stops after duration seconds, or on Ctrl+C. An interrupted sample writes nothing, so every line is complete.
    A slow sample delays the next one instead of triggering a burst to catch up.
    """
    def emit(_at, data):
        out.write(json.dumps(data, default=str, separators=(",", ":")) + "\n")
        out.flush()
        return 1

    count, _interrupted, _due = _loop(sample, emit, interval=interval, duration=duration, clock=clock, sleep=sleep)
    return count


def run_capture(sample, path: str, capture, *, interval: float, duration: float | None = None,
                clock=None, sleep=None):
    """Sample until one VRAM trigger, writing history only after the match."""
    out = None
    last_at = None
    flushed = 0

    def emit(at, data):
        nonlocal out, last_at, flushed
        lines = capture.observe(at, data)
        if not lines:
            return 0
        if out is None:
            out = append_to(path)
        for line in lines:
            out.write(line + "\n")
            flushed += 1
            out.flush()
        last_at = at
        return 0

    def halt(due):
        if due is None:
            return capture.done
        if capture.triggered and capture.triggered_at is not None and due > capture.triggered_at + capture.after:
            return True
        return False

    interrupted = False
    next_due = None
    try:
        _count, interrupted, next_due = _loop(sample, emit, interval=interval, duration=duration,
                                             clock=clock, sleep=sleep, halt=halt)
    finally:
        if out is not None:
            try:
                out.close()
            except KeyboardInterrupt:
                interrupted = True
    shortened = False
    if capture.triggered and interrupted:
        shortened = True
    elif capture.triggered and not capture.done:
        deadline = capture.triggered_at + capture.after
        schedule_done = last_at is not None and (last_at >= deadline or next_due > deadline)
        shortened = not schedule_done
    return flushed, capture.triggered, shortened, interrupted


def _loop(sample, emit, *, interval: float, duration: float | None, clock, sleep, halt=None):
    clock = time.monotonic if clock is None else clock
    sleep = time.sleep if sleep is None else sleep
    count = 0
    interrupted = False
    start = due = clock()
    try:
        while duration is None or due - start < duration:
            if halt is not None and halt(due):
                break
            if (wait := due - clock()) > 0:
                sleep(wait)
            at = clock()
            count += emit(at, sample())
            if halt is not None and halt(None):
                due = max(due + interval, clock())
                break
            due = max(due + interval, clock())
    except KeyboardInterrupt:
        interrupted = True
    return count, interrupted, due


def windows_pipe_path(path: str) -> bool:
    normalized = path.replace("/", "\\").lower()
    return normalized in (r"\\.\pipe", r"\\?\pipe") or normalized.startswith((r"\\.\pipe" + "\\", r"\\?\pipe" + "\\"))


def check_destination(path: str) -> None:
    if not path:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
    if windows_pipe_path(path):
        raise OSError(errno.EINVAL, os.strerror(errno.EINVAL), path)
    parent = os.path.dirname(path) or os.curdir
    if not os.path.exists(parent):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
    if not os.path.isdir(parent):
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), path)
    if os.path.isdir(path):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
    if os.path.exists(path) and not stat.S_ISREG(os.stat(path).st_mode):
        raise OSError(errno.EINVAL, os.strerror(errno.EINVAL), path)


def append_to(path: str):
    """Open path for appending (never overwriting); a record never glues onto a last line that was cut short."""
    needs_newline = False
    try:
        with open(path, "rb") as existing:
            existing.seek(-1, os.SEEK_END)
            needs_newline = existing.read(1) != b"\n"
    except OSError:
        pass  # missing, empty, or not seekable: nothing to protect
    out = open(path, "a", encoding="utf-8", newline="\n")
    if needs_newline:
        out.write("\n")
    return out


@contextmanager
def source(gpu: int, *, host: bool = True, system: bool = True, config: AppConfig | None = None,
           vllm_endpoints: EndpointSampler | None = None):
    """Sample the way the TUI does and yield a sample() callable.

    Scanning is budgeted like the TUI's, and on Windows a GPU that is disabled and re-enabled is rediscovered:
    the records in between carry null measurements and the reason, never zeros.
    """
    from .collector import BACKEND, Collector, enumerate_adapters
    from .host import HostSampler

    sampler = None

    def read_system():
        nonlocal sampler
        if sampler is None:
            sampler = HostSampler()
        return sampler.sample()

    with ExitStack() as stack:
        if BACKEND == "wddm":
            from .recovery import LiveCollectors

            factory = Collector if config is None else functools.partial(Collector, config=config)
            live = LiveCollectors(gpu, collector_factory=factory, discover=enumerate_adapters)
            stack.callback(live.close)

            def collect():
                return live.sample()[0]
        else:
            collector = Collector(gpu, host=host) if config is None else Collector(gpu, host=host, config=config)
            stack.callback(collector.close)
            if collector.host is not None:
                collector.host.wait(15.0)  # WSL: the first Windows counter sample takes several seconds
            if hasattr(collector.counters, "warm_up"):
                collector.counters.warm_up(15.0)  # macOS: per-process GPU memory comes from a background pass
            collect = collector.sample
        if system:
            try:
                read_system()  # per-process CPU% is a rate too; this primes it
            except Exception:
                pass  # each record carries the reason if it still fails
        time.sleep(1.0)  # engine utilization is a rate; needs two samples
        yield make_sample(collect, read_system if system else None, vllm_endpoints=vllm_endpoints)
