"""Opt-in vLLM telemetry with an association asserted by the user."""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass

import psutil

from . import llm


def endpoint_mappings(values: list[str]) -> dict[int, int]:
    mappings: dict[int, int] = {}
    for value in values:
        match = re.fullmatch(r"([1-9][0-9]{0,9})=http://127\.0\.0\.1:([0-9]{1,5})/?", value)
        if not match or int(match[1]) > 2**31 - 1 or not 1 <= int(match[2]) <= 65535:
            raise ValueError("--vllm-endpoint expects HOST_PID=http://127.0.0.1:PORT")
        pid, port = int(match[1]), int(match[2])
        if pid in mappings or port in mappings.values():
            raise ValueError("--vllm-endpoint requires unique PIDs and endpoints")
        mappings[pid] = port
    return mappings


@dataclass(frozen=True)
class EndpointReading:
    host_pid: int
    endpoint: str
    server: llm.ServerInfo | None
    unavailable_reason: str | None = None

    def text(self) -> str:
        parts = [f"vLLM host PID {self.host_pid} → {self.endpoint} (user-supplied association)"]
        if self.unavailable_reason:
            parts.append(f"unavailable: {self.unavailable_reason}")
        if self.server:
            parts.extend(filter(None, (llm.server_gauge_text(self.server), llm.vllm_rate_text(self.server))))
            if len(parts) == 1:
                parts.append("runtime-reported token counters available; rates need two readings")
        return " · ".join(parts)


class EndpointSampler:
    def __init__(self, mappings: dict[int, int]) -> None:
        self._endpoints = {pid: f"http://127.0.0.1:{port:d}" for pid, port in mappings.items()}
        self._started: dict[int, float] = {}
        self._gone: set[int] = set()
        self._cache: dict[int, tuple[float, EndpointReading]] = {}

    def sample(self) -> list[EndpointReading]:
        if sys.platform.startswith("linux"):
            from .linux import in_child_pid_namespace

            if in_child_pid_namespace() is not False:
                return [EndpointReading(pid, url, None, "host PID namespace unavailable")
                        for pid, url in self._endpoints.items()]
        return [self._sample(pid, url) for pid, url in self._endpoints.items()]

    def _sample(self, pid: int, url: str) -> EndpointReading:
        def check_process() -> str | None:
            try:
                process = psutil.Process(pid)
                started = process.create_time()
                if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                    self._gone.add(pid)
                    return "process is gone"
                if pid in self._gone or self._started.setdefault(pid, started) != started:
                    return "PID was reused; restart with the intended mapping"
            except psutil.NoSuchProcess:
                self._gone.add(pid)
                return "process is gone"
            except (psutil.Error, OSError):
                return "process identity is unavailable"
            return None

        if reason := check_process():
            self._cache.pop(pid, None)
            return EndpointReading(pid, url, None, reason)
        now = time.monotonic()
        cached = self._cache.get(pid)
        if cached:
            ttl = llm.ServerProber.TTL_MISS if cached[1].unavailable_reason else llm.ServerProber.TTL_HIT
            if now - cached[0] < ttl:
                return cached[1]
        response = llm._get(url + "/v1/models")
        server = None
        if response is llm.UNAUTHORIZED:
            reason = "/v1/models returned HTTP 401"
        elif response is None:
            reason = "/v1/models is unreachable or unreadable"
        elif models := llm.vllm_models(response):
            server = llm.ServerInfo("vllm", url, models=models)
            reason = llm.read_vllm_metrics(server, cached[1].server if cached else None)
        else:
            reason = "/v1/models did not advertise usable model IDs"
        if process_error := check_process():
            self._cache.pop(pid, None)
            return EndpointReading(pid, url, None, process_error)
        result = EndpointReading(pid, url, server, reason)
        self._cache[pid] = (time.monotonic(), result)
        return result
