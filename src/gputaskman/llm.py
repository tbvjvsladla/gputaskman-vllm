"""What's inside an LLM process's VRAM: weights vs KV cache vs compute/runtime.

Evidence, best first:
  1. llama.cpp / Ollama load logs  -> timestamped load-time buffer history
  2. Local server endpoints        -> llama-server /props,/v1/models,/slots,/metrics; Ollama /api/ps;
                                      LM Studio /api/v1/models (falls back to /api/v0/models);
                                      Foundry Local /models/loaded (loaded IDs only)
  3. GGUF header + command line    -> estimates (weights per layer, KV bytes per token x context)
The process's real VRAM total always comes from Windows, so the remainder is never invented.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import http.client
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from .gguf import GgufInfo, is_gguf, merge_split, read_gguf, split_key
from .procinfo import (VLLM_PIPELINE_NOTE, MappedModel, ProcDetail, VllmRole, file_key,
                       is_secret_flag, make_model, target_path)

MiB = 1 << 20
KV_TYPE_BYTES = {"f32": 4, "f16": 2, "bf16": 2, "q8_0": 34 / 32, "q4_0": 18 / 32, "q4_1": 20 / 32,
                 "q5_0": 22 / 32, "q5_1": 24 / 32, "iq4_nl": 18 / 32}

_FLAGS = {
    "-c": "ctx", "--ctx-size": "ctx", "-ngl": "ngl", "--n-gpu-layers": "ngl", "--gpu-layers": "ngl",
    "-np": "parallel", "--parallel": "parallel", "-ctk": "ctk", "--cache-type-k": "ctk",
    "-ctv": "ctv", "--cache-type-v": "ctv", "--port": "port", "--log-file": "log_file",
    "-sm": "split_mode", "--split-mode": "split_mode", "-dev": "device", "--device": "device",
}
_BOOL_FLAGS = {"--no-mmap": "no_mmap"}


def sleep_idle_enabled(cmd: list[str]) -> bool:
    """True when llama-server's own command line turns on --sleep-idle-seconds (0 or more; -1 disables it).

    The last occurrence wins, as in llama.cpp's parser. LLAMA_ARG_SLEEP_IDLE_SECONDS and router presets
    can't be seen from outside the process, so those configurations read as off.
    """
    value = None
    for i, arg in enumerate(cmd):
        if arg == "--sleep-idle-seconds" and i + 1 < len(cmd):
            value = cmd[i + 1]
        elif arg.startswith("--sleep-idle-seconds="):
            value = arg.split("=", 1)[1]
    try:
        return value is not None and int(value) >= 0
    except ValueError:
        return False


def parse_flags(cmd: list[str]) -> dict:
    out: dict = {}
    i = 0
    while i < len(cmd):
        arg = cmd[i]
        key, val = arg, None
        if arg.startswith("--") and "=" in arg:
            key, val = arg.split("=", 1)
        if is_secret_flag(key):
            i += 2 if val is None else 1
            continue
        if key in _BOOL_FLAGS:
            out[_BOOL_FLAGS[key]] = True
            i += 1
            continue
        if key in _FLAGS:
            consumed = 1
            if val is None and i + 1 < len(cmd):
                val = cmd[i + 1]
                consumed = 2
            if val is not None:
                name = _FLAGS[key]
                if name in ("ctx", "ngl", "parallel", "port"):
                    try:
                        parsed = int(val)
                        if name == "ngl" or parsed >= 0:
                            out[name] = parsed
                    except ValueError:
                        if name == "ngl" and val in ("all", "auto"):
                            out[name] = -1
                else:
                    out[name] = val
            i += consumed
            continue
        i += 1
    return out


# ---------------------------------------------------------------- runtime log history

# (?<!\S) lets a match start only at the beginning of a token. Without it, a long run of non-space characters made
# (\S+) retry from every position and backtrack through the rest of the run, which is quadratic.
_LLAMA_BUF = re.compile(r"(?<!\S)(\S+)\s+(model|KV|compute|output|RS|LoRA)\s+buffer size\s*=\s*(\d+(?:\.\d+)?)\s*MiB")
_OLLAMA_BUF = re.compile(r'msg="(model weights|kv cache|compute graph)"\s+device=(\S+)\s+size="(\d+(?:\.\d+)?)\s*(GiB|MiB|KiB|B)"')
_LOG_TIMESTAMP = re.compile(
    r'^\s*(?:time="?|\[)?(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?'
    r'(?:Z|[+-]\d{2}:?\d{2})?)(?=[\s"\]]|$)'
)
_UNIT = {"GiB": 1 << 30, "MiB": 1 << 20, "KiB": 1 << 10, "B": 1}
_KIND = {"model": "weights", "model weights": "weights", "KV": "kv", "kv cache": "kv", "RS": "kv",
         "compute": "compute", "compute graph": "compute", "output": "compute", "LoRA": "lora"}


@dataclass
class LoggedBuffer:
    device: str
    kind: str
    bytes: int
    timestamp: str | None
    timestamp_epoch: float | None
    timestamp_issue: str | None
    tier: str = ""

    def __post_init__(self) -> None:
        if not self.tier:
            self.tier = buffer_tier(self.device)


def _log_timestamp(line: str) -> tuple[str | None, float | None, str | None]:
    match = _LOG_TIMESTAMP.search(line)
    if not match:
        return None, None, "missing"
    value = match[1]
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value, None, "unparseable"
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return value, None, "timezone-unknown"
    try:
        return value, _datetime_epoch(parsed), None
    except (OSError, OverflowError, ValueError):
        return value, None, "unrepresentable"


def _datetime_epoch(value: datetime.datetime) -> float:
    return value.timestamp()


def buffer_tier(dev: str) -> str:
    """Memory tier named by a llama.cpp / Ollama buffer device string.

    'gpu' for device memory (CUDA0, Vulkan0, Metal, ROCm0, ...),
    'host' for CPU or host-side buffers (CPU, CPU_Mapped, CPU_REPACK, CUDA_Host, Vulkan_Host, MMAP),
    'remote' for RPC backend buffers (RPC[host:port]), 'unknown' for empty strings.
    """
    d = dev.strip().upper()
    if not d:
        return "unknown"
    if d.startswith("RPC"):
        return "remote"
    if d.startswith("CPU") or "HOST" in d or d.startswith("MMAP"):
        return "host"
    return "gpu"


def is_gpu_device(dev: str) -> bool:
    return buffer_tier(dev) == "gpu"


def parse_load_log(path: str) -> list[LoggedBuffer]:
    """Read recent buffer records, not a proven load block or a set of simultaneous allocations."""
    limit = 512 << 10
    try:
        with open(path, "rb") as f:
            offset = max(f.seek(0, 2) - limit, 0)
            f.seek(offset)
            tail = f.read(limit)
    except OSError:
        return []
    if offset:
        # A clipped line could lose its timestamp or contain only part of a buffer record.
        tail = tail.partition(b"\n")[2]
    lines = tail.decode("utf-8", "replace").splitlines()
    start = None
    for i in range(len(lines) - 1, -1, -1):  # Bound displayed history to the most recent weights run onward.
        if "model buffer size" in lines[i] or 'msg="model weights"' in lines[i]:
            start = i
            while start > 0 and ("model buffer size" in lines[start - 1] or 'msg="model weights"' in lines[start - 1]):
                start -= 1
            break
    if start is None:
        return []
    out = []
    for line in lines[start:]:
        m = _LLAMA_BUF.search(line)
        if m:
            dev, kind, raw_bytes = m[1].rstrip(":"), _KIND[m[2]], float(m[3]) * MiB
        else:
            m = _OLLAMA_BUF.search(line)
            if not m:
                continue
            dev, kind, raw_bytes = m[2], _KIND[m[1]], float(m[3]) * _UNIT[m[4]]
        if not math.isfinite(raw_bytes):
            continue
        out.append(LoggedBuffer(dev, kind, int(raw_bytes), *_log_timestamp(line[:m.start()])))
    return out


def ollama_log_path() -> str:
    if sys.platform == "win32":
        return os.path.join(os.environ.get("LOCALAPPDATA", ""), "Ollama", "server.log")
    # Linux service installs log to the systemd journal; a user-run `ollama serve` may write here.
    return os.path.join(os.path.expanduser("~"), ".ollama", "logs", "server.log")


# ---------------------------------------------------------------- vLLM init log profile

_VLLM_LOG_LIMIT = 512 << 10
_VLLM_LOG_MAX_SCAN = 32 << 20
_VLLM_LOG_HEAD_FALLBACK = 2 << 20
_VLLM_LOG_SCAN_OVERLAP = 4 << 10
_VLLM_LOG_UNITS = {
    "gib": 1 << 30,
    "gb": 1 << 30,
    "mib": 1 << 20,
    "mb": 1 << 20,
    "kib": 1 << 10,
    "kb": 1 << 10,
    "b": 1,
}
_VLLM_ENGINE_BANNER = re.compile(r"\bInitializing (?:a V1|an) LLM engine\b", re.I)
_VLLM_PRE_INIT_BANNER = re.compile(rf"{_VLLM_ENGINE_BANNER.pattern}|\bvLLM API server version\b", re.I)
_VLLM_START_SERVER_BANNER = re.compile(r"\bStarting vLLM\b", re.I)
_VLLM_WEIGHTS_RX = re.compile(
    r"(?:Model loading took|Loading model weights took)\s+([\d.]+)\s*(GiB|GB|MiB|MB)\b", re.I
)
_VLLM_PROFILE_WEIGHTS_RX = re.compile(
    r"(?:weights memory:|model weights take)\s*([\d.]+)\s*(GiB|GB|MiB|MB)\b", re.I
)
_VLLM_KV_AVAIL_RX = re.compile(
    r"Available KV cache memory:\s*([\d.]+)\s*(GiB|GB|MiB|MB)\b", re.I
)
_VLLM_KV_RESERVED_RX = re.compile(
    r"reserved for KV Cache is\s*([\d.]+)\s*(GiB|GB|MiB|MB)\b", re.I
)
_VLLM_KV_TOKENS_RX = re.compile(r"KV cache size:\s*([\d,]+)\s*tokens\b", re.I)
_VLLM_GPU_BLOCKS_RX = re.compile(r"#\s*GPU blocks:\s*([\d,]+)\b", re.I)
_VLLM_TORCH_PEAK_RX = re.compile(
    r"(?:torch peak memory increase|PyTorch activation peak memory takes):?\s*([\d.]+)\s*(GiB|GB|MiB|MB)\b", re.I
)
_VLLM_NON_TORCH_RX = re.compile(
    r"(?:non[-_ ]torch(?: forward)?(?: increase)? memory|non_torch_memory takes):?\s*([\d.]+)\s*(GiB|GB|MiB|MB)\b",
    re.I,
)
_VLLM_CUDA_GRAPH_RX = re.compile(
    r"Graph capturing finished in\s+[\d.]+\s*secs?,\s*took\s+([\d.]+)\s*(GiB|GB|MiB|MB)\b", re.I
)
_VLLM_INFO_PEAK_ACT_RX = re.compile(
    r"([\d.]+)\s*(GiB|GB|MiB|MB)\s+for\s+peak\s+activation\b", re.I
)
_VLLM_INFO_CUDAGRAPH_RX = re.compile(
    r"([\d.]+)\s*(GiB|GB|MiB|MB)\s+for\s+CUDAGraph\s+memory\b", re.I
)
_VLLM_INFO_KV_IN_USE_RX = re.compile(
    r"Current\s+kv\s+cache\s+memory\s+in\s+use\s+is\s+([\d.]+)\s*(GiB|GB|MiB|MB)\b", re.I
)
_VLLM_ISO_TS_RX = re.compile(
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)"
)
_VLLM_SHORT_TS_RX = re.compile(r"\b(\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\b")
_VLLM_INIT_BYTES_RX = re.compile(
    rb"(?:Model loading took|Loading model weights took|weights memory:|model weights take|"
    rb"Available KV cache memory:|reserved for KV Cache is|KV cache size:|#\s*GPU blocks:|"
    rb"torch peak memory increase|PyTorch activation peak memory takes|"
    rb"non[-_ ]torch(?: forward)?(?: increase)? memory|non_torch_memory takes|"
    rb"Graph capturing finished in|for peak activation|for CUDAGraph memory|"
    rb"Current kv cache memory in use is)",
    re.I,
)

_ANSI_SGR = re.compile(r"\x1b\[[0-9;]*m")
# vLLM-Omni runs one engine core per (stage, replica) and prefixes its log lines with it.
_VLLM_STAGE_PREFIX = re.compile(r"\(StageEngineCoreProc_stage(\d+)_replica(\d+)(?:_DP\d+)?\s+pid=\d+\)")
_VLLM_STAGE_BANNER_BYTES = re.compile(rb"StageEngineCoreProc_stage[^\n]*Initializing ")

_vllm_log_cache: dict[tuple[str, float], tuple[tuple[int, int, int], VllmInitProfile | None]] = {}
# (container id + start, checked at, profile, whether the startup was seen to finish)
_vllm_docker_log_cache: dict[tuple[str, float], tuple[str | None, float, VllmInitProfile | None, bool]] = {}
_VLLM_DOCKER_CHECK_TTL = 5.0
_VLLM_DOCKER_FAIL_TTL = 10.0
_VLLM_DOCKER_STARTUP_WINDOW = 3600.0  # after this long, a start without the server start line is not waited for
_docker_id_cache: dict[str, tuple[float, str | None]] = {}
_DOCKER_ID = re.compile(r"[0-9a-f]{64}")


@dataclass
class VllmStageProfile:
    """What one stage engine (stage, replica) reported in its startup log. None is unreported, not 0."""

    stage: int
    replica: int
    weights_bytes: int | None = None
    kv_allocated_bytes: int | None = None
    activation_peak_bytes: int | None = None
    cuda_graph_bytes: int | None = None


@dataclass
class VllmInitProfile:
    """Startup memory profile parsed from the latest vLLM initialization block in a log file."""

    path: str
    weights_bytes: int | None = None
    kv_allocated_bytes: int | None = None
    kv_cache_size_tokens: int | None = None
    torch_peak_increase_bytes: int | None = None
    non_torch_increase_bytes: int | None = None
    activation_peak_bytes: int | None = None
    cuda_graph_bytes: int | None = None
    num_gpu_blocks: int | None = None
    timestamp: str | None = None
    timestamp_epoch: float | None = None
    file_mtime: float | None = None
    stale: bool = False
    stale_reason: str | None = None
    # One entry per stage engine of a multi-stage server; empty for logs without stage prefixes.
    stages: list[VllmStageProfile] = field(default_factory=list)


def _parse_bytes_match(match: re.Match[str] | None) -> int | None:
    if not match:
        return None
    try:
        value = float(match[1])
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    scale = _VLLM_LOG_UNITS.get(match[2].lower())
    return round(value * scale) if scale is not None else None


def _parse_int_match(match: re.Match[str] | None) -> int | None:
    if not match:
        return None
    try:
        value = int(match[1].replace(",", ""))
    except ValueError:
        return None
    return value if value >= 0 else None


def _parse_vllm_timestamp(raw: object) -> tuple[str | None, float | None]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val) or val <= 0:
            return None, None
        if val > 1e12:
            val /= 1000.0
        try:
            iso = datetime.datetime.fromtimestamp(val, tz=datetime.timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            iso = None
        return iso, val
    if not isinstance(raw, str) or not raw.strip():
        return None, None
    text = raw.strip()
    m_iso = _VLLM_ISO_TS_RX.search(text)
    if m_iso:
        ts_str = m_iso[1]
        norm = ts_str.replace(",", ".").replace("Z", "+00:00")
        try:
            parsed = datetime.datetime.fromisoformat(norm)
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                return ts_str, None
            return ts_str, _datetime_epoch(parsed)
        except (OSError, OverflowError, ValueError):
            return ts_str, None
    m_short = _VLLM_SHORT_TS_RX.search(text)
    if m_short:
        return m_short[1], None
    return None, None


def _decode_vllm_log_line(raw_line: str) -> tuple[str, str | None, float | None]:
    stripped = _ANSI_SGR.sub("", raw_line).strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            msg = None
            for k in ("message", "msg", "log"):
                if isinstance(obj.get(k), str):
                    msg = obj[k]
                    break
            if msg is not None:
                ts_val = None
                for k in ("asctime", "timestamp", "time", "ts"):
                    if obj.get(k) is not None:
                        ts_val = obj[k]
                        break
                ts_str, ts_epoch = _parse_vllm_timestamp(ts_val)
                if ts_str is None:
                    ts_str, ts_epoch = _parse_vllm_timestamp(msg)
                return msg, ts_str, ts_epoch
    ts_str, ts_epoch = _parse_vllm_timestamp(stripped)
    return stripped, ts_str, ts_epoch


def _read_latest_vllm_init_lines(f, file_size: int) -> list[str]:
    """Read a bounded window containing the latest vLLM startup block.

    Scans backwards in 512 KiB chunks up to `_VLLM_LOG_MAX_SCAN` (32 MiB) so
    long-running or restarted servers whose logs grew past 512 KiB still expose
    their most recent init profile. If nothing is found in the last 32 MiB of a
    very large log, falls back to the first `_VLLM_LOG_HEAD_FALLBACK` (2 MiB).
    """
    if file_size <= 0:
        return []
    if file_size <= _VLLM_LOG_LIMIT:
        f.seek(0)
        return f.read(file_size).decode("utf-8", "replace").splitlines()

    min_offset = max(0, file_size - _VLLM_LOG_MAX_SCAN)
    end = file_size
    while end > min_offset:
        start = max(min_offset, end - _VLLM_LOG_LIMIT)
        read_end = min(file_size, end + _VLLM_LOG_SCAN_OVERLAP) if end < file_size else file_size
        f.seek(start)
        chunk = f.read(read_end - start)
        if _VLLM_INIT_BYTES_RX.search(chunk):
            win_start = max(0, start - _VLLM_LOG_LIMIT)
            win_end = min(file_size, read_end + (128 << 10))
            f.seek(win_start)
            data = f.read(win_end - win_start)
            if win_start > 0:
                data = data.partition(b"\n")[2]
            return data.decode("utf-8", "replace").splitlines()
        end = start

    if min_offset > 0:
        f.seek(0)
        head = f.read(min(file_size, _VLLM_LOG_HEAD_FALLBACK))
        if _VLLM_INIT_BYTES_RX.search(head):
            return head.decode("utf-8", "replace").splitlines()
    return []


def _vllm_profile_staleness(
    timestamp_epoch: float | None,
    file_mtime: float,
    process_start: float,
) -> tuple[bool, str | None]:
    if process_start > 0:
        if timestamp_epoch is not None:
            if timestamp_epoch < process_start - 5:
                return True, "init log timestamp predates process start"
        elif file_mtime < process_start - 5:
            return True, "init log mtime predates process start"
    return False, None


def parse_vllm_init_log(path: str, process_start: float = 0.0) -> VllmInitProfile | None:
    """Parse the most recent vLLM startup block using bounded reverse-chunk scanning and append-only caching."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    sig = (st.st_ino, st.st_mtime_ns, st.st_size)
    cache_key = (path, process_start)
    hit = _vllm_log_cache.get(cache_key)
    if hit and hit[0] == sig:
        return hit[1]

    try:
        with open(path, "rb") as f:
            file_size = st.st_size
            # Steady-state append-only fast path: when the same inode only grew,
            # inspect only newly appended bytes for a new startup block.
            if hit is not None:
                prev_ino, _prev_mtime_ns, prev_size = hit[0]
                prev_profile = hit[1]
                if (
                    st.st_ino == prev_ino
                    and file_size > prev_size
                    and prev_profile is not None
                    and (file_size - prev_size) <= _VLLM_LOG_MAX_SCAN
                ):
                    delta_start = prev_size
                    if prev_size > 0:
                        f.seek(prev_size - 1)
                        if f.read(1) != b"\n":
                            back = max(0, prev_size - _VLLM_LOG_SCAN_OVERLAP)
                            f.seek(back)
                            prefix = f.read(prev_size - back)
                            nl = prefix.rfind(b"\n")
                            delta_start = back + nl + 1 if nl >= 0 else back
                    f.seek(delta_start)
                    delta = f.read(file_size - delta_start)
                    if not (_VLLM_INIT_BYTES_RX.search(delta) or _VLLM_STAGE_BANNER_BYTES.search(delta)):
                        stale, stale_reason = _vllm_profile_staleness(
                            prev_profile.timestamp_epoch,
                            st.st_mtime,
                            process_start,
                        )
                        updated = dataclasses.replace(
                            prev_profile,
                            file_mtime=st.st_mtime,
                            stale=stale,
                            stale_reason=stale_reason,
                        )
                        _vllm_log_cache[cache_key] = (sig, updated)
                        return updated
            lines = _read_latest_vllm_init_lines(f, file_size)
    except OSError:
        return None

    result = _parse_vllm_init_lines(
        lines,
        path=path,
        file_mtime=st.st_mtime,
        process_start=process_start,
    )

    if len(_vllm_log_cache) > 128:
        _vllm_log_cache.clear()
    _vllm_log_cache[cache_key] = (sig, result)
    return result


def _parse_vllm_init_lines(
    lines: list[str],
    *,
    path: str,
    file_mtime: float | None,
    process_start: float | None,
) -> VllmInitProfile | None:
    """Extract the latest vLLM initialization memory profile from decoded log lines."""
    def _empty_block() -> dict:
        return {
            "weights_bytes": None,
            "kv_allocated_bytes": None,
            "kv_cache_size_tokens": None,
            "torch_peak_increase_bytes": None,
            "non_torch_increase_bytes": None,
            "info_peak_activation_bytes": None,
            "cuda_graph_bytes": None,
            "num_gpu_blocks": None,
            "timestamp": None,
            "timestamp_epoch": None,
            "has_metric": False,
            "saw_banner": False,
            "saw_model_load": False,
            "server_started": False,
        }

    # Keyed by (stage, replica); None collects the lines without a stage prefix.
    blocks: dict[tuple[int, int] | None, dict] = {None: _empty_block()}
    last_timestamp: str | None = None
    last_timestamp_epoch: float | None = None

    for raw_line in lines:
        if not raw_line.strip():
            continue
        text, ts_str, ts_epoch = _decode_vllm_log_line(raw_line)

        prefix = _VLLM_STAGE_PREFIX.search(text)
        unit = (int(prefix[1]), int(prefix[2])) if prefix else None

        if _VLLM_PRE_INIT_BANNER.search(text):
            if unit is None:
                # An engine without a stage prefix after stage blocks is a later single-engine run.
                # The API server version line also appears among a multi-stage run's own stage lines.
                if len(blocks) > 1 and _VLLM_ENGINE_BANNER.search(text):
                    blocks = {None: _empty_block()}
                elif blocks[None]["has_metric"]:
                    blocks[None] = _empty_block()
                continue
            # A stage initializing again means the server restarted: every stage of the old run is gone.
            if unit in blocks and blocks[unit]["saw_banner"]:
                blocks = {None: _empty_block()}
            blocks.setdefault(unit, _empty_block())["saw_banner"] = True
            continue

        if _VLLM_START_SERVER_BANNER.search(text):
            if unit is None and blocks[None]["has_metric"]:
                blocks[None]["server_started"] = True
            continue

        w_load = _parse_bytes_match(_VLLM_WEIGHTS_RX.search(text))
        w_prof = _parse_bytes_match(_VLLM_PROFILE_WEIGHTS_RX.search(text))
        kv_avail = _parse_bytes_match(_VLLM_KV_AVAIL_RX.search(text))
        kv_res = _parse_bytes_match(_VLLM_KV_RESERVED_RX.search(text))
        kv_in_use = _parse_bytes_match(_VLLM_INFO_KV_IN_USE_RX.search(text))
        kv_toks = _parse_int_match(_VLLM_KV_TOKENS_RX.search(text))
        gpu_blocks = _parse_int_match(_VLLM_GPU_BLOCKS_RX.search(text))
        torch_peak = _parse_bytes_match(_VLLM_TORCH_PEAK_RX.search(text))
        non_torch = _parse_bytes_match(_VLLM_NON_TORCH_RX.search(text))
        info_peak_act = _parse_bytes_match(_VLLM_INFO_PEAK_ACT_RX.search(text))
        cuda_graph = _parse_bytes_match(_VLLM_CUDA_GRAPH_RX.search(text))
        info_cuda_graph = _parse_bytes_match(_VLLM_INFO_CUDAGRAPH_RX.search(text))

        any_metric = any(
            v is not None
            for v in (
                w_load, w_prof, kv_avail, kv_res, kv_in_use, kv_toks, gpu_blocks,
                torch_peak, non_torch, info_peak_act, cuda_graph, info_cuda_graph,
            )
        )
        if not any_metric:
            continue

        # A new metric after "Starting vLLM..." or a repeated "Model loading took" starts a new run block.
        block = blocks.setdefault(unit, _empty_block())
        if block["server_started"] or (w_load is not None and block["saw_model_load"]):
            if unit is not None:
                blocks = {None: _empty_block()}
            block = blocks[unit] = _empty_block()

        if w_load is not None:
            block["weights_bytes"] = w_load
            block["saw_model_load"] = True
        elif w_prof is not None and block["weights_bytes"] is None:
            block["weights_bytes"] = w_prof

        if kv_avail is not None:
            block["kv_allocated_bytes"] = kv_avail
        elif kv_res is not None and block["kv_allocated_bytes"] is None:
            block["kv_allocated_bytes"] = kv_res
        elif kv_in_use is not None and block["kv_allocated_bytes"] is None:
            block["kv_allocated_bytes"] = kv_in_use

        if kv_toks is not None:
            block["kv_cache_size_tokens"] = kv_toks
        if gpu_blocks is not None:
            block["num_gpu_blocks"] = gpu_blocks
        if torch_peak is not None:
            block["torch_peak_increase_bytes"] = torch_peak
        if non_torch is not None:
            block["non_torch_increase_bytes"] = non_torch
        if info_peak_act is not None:
            block["info_peak_activation_bytes"] = info_peak_act
        if cuda_graph is not None:
            block["cuda_graph_bytes"] = cuda_graph
        elif info_cuda_graph is not None and block["cuda_graph_bytes"] is None:
            block["cuda_graph_bytes"] = info_cuda_graph

        block["has_metric"] = True
        if ts_str is not None:
            block["timestamp"] = last_timestamp = ts_str
        if ts_epoch is not None:
            block["timestamp_epoch"] = last_timestamp_epoch = ts_epoch

    unprefixed = blocks.pop(None)
    units = sorted(blocks)
    reporting = [blocks[unit] for unit in units] if units else [unprefixed]
    if not any(block["has_metric"] for block in reporting):
        return None

    stages = [
        VllmStageProfile(
            stage=stage,
            replica=replica,
            weights_bytes=blocks[stage, replica]["weights_bytes"],
            kv_allocated_bytes=blocks[stage, replica]["kv_allocated_bytes"],
            activation_peak_bytes=_block_activation_peak(blocks[stage, replica]),
            cuda_graph_bytes=blocks[stage, replica]["cuda_graph_bytes"],
        )
        for stage, replica in units
    ]
    if len(reporting) == 1:
        block = reporting[0]
        values = {name: block[name] for name in (
            "weights_bytes", "kv_allocated_bytes", "kv_cache_size_tokens", "torch_peak_increase_bytes",
            "non_torch_increase_bytes", "cuda_graph_bytes", "num_gpu_blocks")}
        values["activation_peak_bytes"] = _block_activation_peak(block)
        timestamp, timestamp_epoch = block["timestamp"], block["timestamp_epoch"]
    else:
        # Bytes add up over the stages that reported them; token and block counts are per engine.
        values = {name: _sum_reported(getattr(stage, name) for stage in stages) for name in (
            "weights_bytes", "kv_allocated_bytes", "activation_peak_bytes", "cuda_graph_bytes")}
        timestamp, timestamp_epoch = last_timestamp, last_timestamp_epoch

    stale, stale_reason = _vllm_profile_staleness(timestamp_epoch, file_mtime, process_start)

    return VllmInitProfile(
        path=path,
        **values,
        timestamp=timestamp,
        timestamp_epoch=timestamp_epoch,
        file_mtime=file_mtime,
        stale=stale,
        stale_reason=stale_reason,
        stages=stages,
    )


def _block_activation_peak(block: dict) -> int | None:
    torch_peak = block["torch_peak_increase_bytes"]
    non_torch = block["non_torch_increase_bytes"]
    if torch_peak is not None:
        return torch_peak + (non_torch or 0)
    if block["info_peak_activation_bytes"] is not None:
        return block["info_peak_activation_bytes"]
    return non_torch


def _sum_reported(values) -> int | None:
    """Sum of the values that are known, or None when none is."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def docker_container_id(container: str) -> str | None:
    """The full ID of a running or stopped container, or None when docker cannot confirm it (cached briefly)."""
    name = (container or "").strip()
    if not name or any(ch.isspace() for ch in name):
        return None
    now = time.monotonic()
    cached = _docker_id_cache.get(name)
    if cached is not None:
        checked_at, container_id = cached
        if now - checked_at < (_VLLM_DOCKER_FAIL_TTL if container_id is None else _VLLM_DOCKER_CHECK_TTL):
            return container_id
    container_id = None
    try:
        inspected = subprocess.run(["docker", "inspect", "--format", "{{.Id}}", name],
                                   capture_output=True, text=True, timeout=2.0, check=False)
    except (OSError, subprocess.SubprocessError):
        inspected = None
    if inspected is not None and inspected.returncode == 0:
        value = inspected.stdout.strip()
        if _DOCKER_ID.fullmatch(value):
            container_id = value
    _docker_id_cache[name] = (now, container_id)
    return container_id


def _vllm_startup_finished(lines: list[str]) -> bool:
    """Whether the API server started after the last engine initialization in these lines."""
    finished = False
    for line in lines:
        if _VLLM_PRE_INIT_BANNER.search(line):
            finished = False
        elif _VLLM_START_SERVER_BANNER.search(line):
            finished = True
    return finished


def parse_vllm_docker_logs(
    container: str,
    *,
    process_start: float | None = None,
    timeout_s: float = 3.0,
) -> VllmInitProfile | None:
    """Parse vLLM startup memory metrics from `docker logs <container>`.

    The logs of the current container start are read again after each TTL until the API server has
    started, because a read made during startup can hold only some of the stages. A container that
    started more than `_VLLM_DOCKER_STARTUP_WINDOW` ago is not waited for.
    """
    name = (container or "").strip()
    if not name or any(ch.isspace() for ch in name):
        return None
    now = time.monotonic()
    cache_key = (name, round(process_start or 0.0, 1))
    cached = _vllm_docker_log_cache.get(cache_key)
    if cached is not None:
        prev_sig, checked_at, prev_profile, _ = cached
        ttl = _VLLM_DOCKER_FAIL_TTL if prev_sig is None else _VLLM_DOCKER_CHECK_TTL
        if now - checked_at < ttl:
            return prev_profile

    try:
        insp = subprocess.run(
            ["docker", "inspect", "--format", "{{.Id}} {{.State.StartedAt}}", name],
            capture_output=True,
            text=True,
            timeout=min(timeout_s, 2.0),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        _vllm_docker_log_cache[cache_key] = (None, now, None, False)
        return None

    if insp.returncode != 0 or not insp.stdout.strip():
        _vllm_docker_log_cache[cache_key] = (None, now, None, False)
        return None

    parts = insp.stdout.strip().split(None, 1)
    cid = parts[0]
    started_raw = parts[1].strip() if len(parts) > 1 else ""
    sig = f"{cid}:{started_raw}"

    previous = None
    if cached is not None and cached[0] == sig:
        previous, finished = cached[2], cached[3]
        if finished:
            _vllm_docker_log_cache[cache_key] = (sig, now, previous, True)
            return previous

    _, started_epoch = _parse_vllm_timestamp(started_raw)
    startup_over = started_epoch is not None and time.time() - started_epoch > _VLLM_DOCKER_STARTUP_WINDOW
    # docker logs keeps the output of earlier starts; --since leaves it out.
    since = ["--since", started_raw] if started_raw else []
    try:
        logs_proc = subprocess.run(
            ["docker", "logs", *since, name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        _vllm_docker_log_cache[cache_key] = (None if previous is None else sig, now, previous, False)
        return previous

    if logs_proc.returncode != 0 or not logs_proc.stdout:
        _vllm_docker_log_cache[cache_key] = (sig, now, previous, startup_over)
        return previous

    raw_bytes = logs_proc.stdout
    lines = _read_latest_vllm_init_lines(io.BytesIO(raw_bytes), len(raw_bytes))
    result = _parse_vllm_init_lines(
        lines,
        path=f"docker://{name}",
        file_mtime=started_epoch if started_epoch is not None else time.time(),
        process_start=process_start,
    )
    if result is None:
        result = previous
    # Without the server start line, reading stops once the output passes the scan limit or the start is old.
    finished = startup_over or len(raw_bytes) > _VLLM_LOG_MAX_SCAN or _vllm_startup_finished(lines)
    if len(_vllm_docker_log_cache) > 64:
        _vllm_docker_log_cache.clear()
    _vllm_docker_log_cache[cache_key] = (sig, now, result, finished)
    return result


# ---------------------------------------------------------------- local servers

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, **kwargs) -> None:
        super().__init__("localhost", **kwargs)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)
        pid = self.sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED)  # the first int of struct ucred
        if not self.path.startswith(f"/proc/{pid}/"):
            raise ConnectionRefusedError("another process has taken over this path")


class _UnixHandler(urllib.request.AbstractHTTPHandler):
    """unix://<percent-encoded path from unix_sockets()>/<request path>"""

    unix_response = urllib.request.HTTPErrorProcessor.http_response  # raise on error statuses, as for http

    def unix_open(self, req):
        return self.do_open(_UnixConnection, req)


# Stay on the selected listener, with or without credentials.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect, _UnixHandler)


UNAUTHORIZED = object()  # _get result for HTTP 401: the server wants a key


def api_key(cmd: list[str]) -> str | None:
    """llama-server's API key from its own launch arguments, if it was given one there.

    `--api-key` may list several comma-separated keys; any of them works. `--api-key-file` is not read: its path
    comes from another process's command line, and opening it would read a file on that process's behalf. A key
    set only through the LLAMA_API_KEY environment variable can't be seen from outside the process.
    The key is only sent back to that process's own localhost port or socket and is never stored or shown.
    """
    for i, arg in enumerate(cmd):
        key, val = arg, None
        if "=" in arg and arg.startswith("--"):
            key, val = arg.split("=", 1)
        if key != "--api-key":
            continue
        if val is None and i + 1 < len(cmd):
            val = cmd[i + 1]
        if val:
            return next((k.strip() for k in val.split(",") if k.strip()), None)
    return None


def redact_cmdline(cmd: list[str]) -> list[str]:
    """Command line with API keys and key-file paths replaced, for display."""
    out, hide = [], False
    for arg in cmd:
        if hide:
            out.append("***")
            hide = False
        elif is_secret_flag(arg):
            out.append(arg)
            hide = True
        elif "=" in arg and is_secret_flag(arg.split("=", 1)[0]):
            out.append(arg.split("=", 1)[0] + "=***")
        else:
            out.append(arg)
    return out


def _get(url: str, timeout: float = 0.5, key: str | None = None):
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        with _opener.open(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            if r.status != 200:
                return None
            body = r.read(4 << 20)
    except urllib.error.HTTPError as e:
        return UNAUTHORIZED if e.code == 401 else None
    except Exception:
        return None
    try:
        return json.loads(body)
    except RecursionError:  # nested too deeply for Python's JSON parser
        return None
    except ValueError:
        return body.decode("utf-8", "replace")


@dataclass
class VllmStageGauges:
    """One stage engine's /metrics gauges on a multi-stage server."""

    stage: int
    replica: int
    requests_running: int | None = None
    requests_waiting: int | None = None
    kv_cache_usage: float | None = None


@dataclass
class ServerInfo:
    kind: str  # llama-server | ollama | lmstudio | vllm | foundry-local
    url: str
    n_ctx: int | None = None
    slots_total: int | None = None
    slots_busy: int | None = None
    gen_tok_s: float | None = None
    prompt_tok_s: float | None = None
    model_path: str | None = None  # llama-server: the file it says it loaded
    models: list[dict] = field(default_factory=list)  # normalized: name, type, quant, ctx, size, size_vram, path
    # Server-level runtime reports, never per-process or per-GPU memory measurements.
    requests_running: int | None = None
    requests_waiting: int | None = None
    kv_cache_usage: float | None = None  # fraction 0-1 of KV-cache pool, not of GPU memory
    cache_config: dict | None = None  # vLLM only: parsed vllm:cache_config_info labels
    # llama-server only: /props "is_sleeping" (model unloaded by --sleep-idle-seconds). None when not reported.
    sleeping: bool | None = None
    # llama-server only: endpoints left out so polling doesn't wake the model or hold off its sleep. Kept out of JSON.
    skipped: tuple[str, ...] = field(default=(), metadata={"json": False})
    # vLLM only: per-stage gauges of a server with two or more stage engines. Reported through the breakdown.
    stages: list[VllmStageGauges] = field(default_factory=list, metadata={"json": False})
    # vLLM only: last token-counter reading, the baseline for the next probe's rates. Kept out of JSON.
    token_sample: TokenSample | None = field(default=None, repr=False, compare=False, metadata={"json": False})
    probed_at: float | None = field(default=None, repr=False, compare=False, metadata={"json": False})
    # internal guard against inferring a singleton from partial API data. Kept out of JSON.
    models_complete: bool = field(default=True, metadata={"json": False})


def _metric(text: str, name: str) -> float | None:
    m = re.search(rf"^llamacpp:{name}\s+(\S+)", text, re.M)
    if not m:
        return None
    try:
        value = float(m[1])
    except ValueError:
        return None
    return value if math.isfinite(value) else None


_VLLM_GAUGES = {"vllm:num_requests_running": "requests_running",
                "vllm:num_requests_waiting": "requests_waiting",
                "vllm:kv_cache_usage_perc": "kv_cache_usage"}
_PROM_SAMPLE = re.compile(r"([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?[ \t]+(\S+)(?:[ \t]+-?\d+)?[ \t]*")
_PROM_LABEL = re.compile(r'[ \t]*([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"[ \t]*(?:,|$)')


def _prom_labels(text: str) -> dict[str, str] | None:
    labels, pos = {}, 0
    while pos < len(text):
        m = _PROM_LABEL.match(text, pos)
        if not m or m[1] in labels:
            return None
        labels[m[1]] = re.sub(r"\\(.)", lambda e: "\n" if e[1] == "n" else e[1], m[2])
        pos = m.end()
    return labels


_HF_SNAPSHOT_MODEL_RX = re.compile(
    r"(?:^|[/\\])models--(?P<slug>[^/\\]+)[/\\]snapshots[/\\][^/\\]+[/\\]?$"
)


def _hf_snapshot_model_id(value: str) -> str | None:
    """Recover <org>/<repo> (or <repo>) from a standard HuggingFace Hub cache snapshot path."""
    m = _HF_SNAPSHOT_MODEL_RX.search(value.strip())
    if not m:
        return None
    slug = m.group("slug")
    if "--" in slug:
        org, repo = slug.split("--", 1)
        return f"{org}/{repo}" if org and repo else None
    return slug or None


def _vllm_model_matches(
    metric_model: str,
    model_ids: list[str],
    extra_model_ids: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Verify that a Prometheus model_name label matches /v1/models IDs or verified launch paths.

    Accepts:
      (a) exact match against advertised /v1/models IDs,
      (b) standard HuggingFace Hub cache snapshot path normalization
          (models--<org>--<repo>/snapshots/<rev> -> <org>/<repo>),
      (c) exact (or trailing-slash-normalized) match against caller-supplied launch --model paths
          when /v1/models advertises at least one model.
    Unrelated aliases (e.g. "production-llm" vs ["org/model"]) are strictly rejected.
    """
    if not model_ids:
        return False
    if metric_model in model_ids:
        return True
    hf_id = _hf_snapshot_model_id(metric_model)
    if hf_id is not None and hf_id in model_ids:
        return True
    if extra_model_ids:
        norm_metric = metric_model.rstrip("/\\") or metric_model
        for extra in extra_model_ids:
            if not extra:
                continue
            if (metric_model == extra
                    or norm_metric == (extra.rstrip("/\\") or extra)
                    or (hf_id is not None and hf_id == extra)):
                return True
    return False


def _metric_value(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _vllm_series(text: str, model_ids: list[str],
                 wanted, extra_model_ids: list[str] | tuple[str, ...] | None = None
                 ) -> tuple[str, dict[tuple[str | None, int | None, int], dict[str, list[float | None]]]] | None:
    """(model_name, {(engine, stage, replica): samples}) for the wanted metric names, or None when unverifiable.

    Every wanted sample must carry a model_name label and an engine or stage label. vLLM labels metrics with
    its first --served-model-name (or, in newer releases, the local HF snapshot path), so the one shared
    model_name must match the advertised /v1/models IDs via _vllm_model_matches. Two or more identities are
    accepted only as the stage engines of one server (all carry a stage label). Unparseable or non-finite
    values are kept as None so callers can reject them individually.
    """
    units: dict[tuple[str | None, int | None, int], dict[str, list[float | None]]] = {}
    model_names = set()
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        m = _PROM_SAMPLE.fullmatch(line)
        if not m or m[1] not in wanted:
            continue
        labels = _prom_labels(m[2] or "")
        if labels is None or not labels.get("model_name"):
            return None
        engine, stage, replica = labels.get("engine") or None, labels.get("stage"), labels.get("replica") or "0"
        if (engine is None and not stage) or (stage and not (stage.isdecimal() and replica.isdecimal())):
            return None
        unit = (engine, int(stage) if stage else None, int(replica) if stage else 0)
        model_names.add(labels["model_name"])
        units.setdefault(unit, {}).setdefault(m[1], []).append(_metric_value(m[3]))
    if len(model_names) != 1 or (len(units) > 1 and any(stage is None for _, stage, _ in units)):
        return None
    model_name = model_names.pop()
    if not _vllm_model_matches(model_name, model_ids, extra_model_ids):
        return None
    return model_name, units


def _vllm_stage_count(units) -> int:
    return len({(stage, replica) for _, stage, replica in units if stage is not None})


def _vllm_pipeline_samples(text: str, wanted) -> dict[str, list[float | None]]:
    """Samples of vLLM-Omni's whole-pipeline series. Their model_name is a path, so the caller must have
    verified the server from the same response's vllm: samples."""
    samples: dict[str, list[float | None]] = {}
    for line in text.splitlines():
        if not line.startswith("vllm_omni:"):
            continue
        m = _PROM_SAMPLE.fullmatch(line)
        if m and m[1] in wanted:
            samples.setdefault(m[1], []).append(_metric_value(m[3]))
    return samples


def _vllm_gauge(samples: dict[str, list[float | None]], metric: str, key: str) -> int | float | None:
    """A single usable sample of one gauge; missing, duplicated or out-of-range is unknown."""
    values = samples.get(metric, [])
    value = values[0] if len(values) == 1 else None
    if value is None:
        return None
    if key == "kv_cache_usage":
        return value if 0 <= value <= 1 else None
    return int(value) if value >= 0 and value.is_integer() else None


def _vllm_stage_samples(units) -> dict[tuple[int, int], dict[str, list[float | None]]]:
    """Samples per (stage, replica); engines sharing one stage replica make its gauges ambiguous."""
    merged: dict[tuple[int, int], dict[str, list[float | None]]] = {}
    for (_, stage, replica), samples in units.items():
        for name, values in samples.items():
            merged.setdefault((stage, replica), {}).setdefault(name, []).extend(values)
    return merged


def vllm_metrics(text: str, model_ids: list[str],
                 extra_model_ids: list[str] | tuple[str, ...] | None = None) -> dict[str, int | float | None]:
    """Three server-level gauges from vLLM's Prometheus text, or unknown for each.

    Accepted only for one advertised metric model identity (see _vllm_series). With one engine they are that
    engine's gauges. With several stage engines, request counts come from vLLM-Omni's pipeline series (one
    request spans stages, so they are never summed) and KV usage has no server-wide gauge.
    A reported 0 stays 0; a missing, duplicated, malformed or out-of-range sample stays None.
    """
    out: dict[str, int | float | None] = dict.fromkeys(_VLLM_GAUGES.values())
    found = _vllm_series(text, model_ids, _VLLM_GAUGES, extra_model_ids=extra_model_ids)
    if found is None:
        return out
    units = found[1]
    if _vllm_stage_count(units) >= 2:
        pipeline = {"vllm_omni:" + metric.removeprefix("vllm:"): key
                    for metric, key in _VLLM_GAUGES.items() if key != "kv_cache_usage"}
        samples = _vllm_pipeline_samples(text, pipeline)
        for metric, key in pipeline.items():
            out[key] = _vllm_gauge(samples, metric, key)
    elif len(units) == 1:
        samples = next(iter(units.values()))
        for metric, key in _VLLM_GAUGES.items():
            out[key] = _vllm_gauge(samples, metric, key)
    return out


def vllm_stage_gauges(text: str, model_ids: list[str],
                      extra_model_ids: list[str] | tuple[str, ...] | None = None) -> list[VllmStageGauges]:
    """Gauges of each stage engine, only for a server with two or more of them."""
    found = _vllm_series(text, model_ids, _VLLM_GAUGES, extra_model_ids=extra_model_ids)
    if found is None or _vllm_stage_count(found[1]) < 2:
        return []
    return [
        VllmStageGauges(stage, replica,
                        **{key: _vllm_gauge(samples, metric, key) for metric, key in _VLLM_GAUGES.items()})
        for (stage, replica), samples in sorted(_vllm_stage_samples(found[1]).items())
    ]


def _cfg_str(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned in ("None", "null"):
        return None
    return cleaned


def _cfg_int(value: str | None, *, minimum: int = 0) -> int | None:
    cleaned = _cfg_str(value)
    if cleaned is None:
        return None
    try:
        parsed = int(cleaned)
    except ValueError:
        return None
    return parsed if parsed >= minimum else None


def _cfg_float(value: str | None, *, lo: float | None = None, hi: float | None = None) -> float | None:
    cleaned = _cfg_str(value)
    if cleaned is None:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    if lo is not None and parsed < lo:
        return None
    if hi is not None and parsed > hi:
        return None
    return parsed


def _cfg_bool(value: str | None) -> bool | None:
    cleaned = _cfg_str(value)
    if cleaned is None:
        return None
    lower = cleaned.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    return None


def vllm_cache_config(text: str) -> dict | None:
    """Parse a single vllm:cache_config_info sample (engine-only labels, no model_name).

    Returns None if 0 samples, 2+ samples (multi-engine ambiguity), or malformed labels/value.
    """
    found: list[dict[str, str]] = []
    for line in text.splitlines():
        if not line.startswith("vllm:cache_config_info"):
            continue
        m = _PROM_SAMPLE.fullmatch(line)
        if not m or m[1] != "vllm:cache_config_info":
            continue
        labels = _prom_labels(m[2] or "")
        if labels is None:
            return None
        try:
            sample_val = float(m[3])
        except ValueError:
            return None
        if not math.isfinite(sample_val):
            return None
        found.append(labels)
    if len(found) != 1:
        return None
    labels = found[0]
    return {
        "engine": _cfg_str(labels.get("engine")),
        "block_size": _cfg_int(labels.get("block_size"), minimum=1),
        "num_gpu_blocks": _cfg_int(labels.get("num_gpu_blocks"), minimum=0),
        "num_cpu_blocks": _cfg_int(labels.get("num_cpu_blocks"), minimum=0),
        "gpu_memory_utilization": _cfg_float(labels.get("gpu_memory_utilization"), lo=0.0, hi=1.0),
        "cache_dtype": _cfg_str(labels.get("cache_dtype")),
        "enable_prefix_caching": _cfg_bool(labels.get("enable_prefix_caching")),
        "kv_cache_memory_bytes": _cfg_int(labels.get("kv_cache_memory_bytes"), minimum=1),
        "kv_cache_size_tokens": _cfg_int(labels.get("kv_cache_size_tokens"), minimum=0),
    }


_VLLM_TOKENS = ("vllm:prompt_tokens_total", "vllm:generation_tokens_total")
VLLM_RATE_MAX_GAP = 60.0  # seconds; an older baseline is stale and gives no rate


@dataclass(frozen=True)
class TokenSample:
    """One vLLM token-counter reading, kept between probes to derive rates. Not serialized."""
    taken: float  # time.monotonic()
    identity: tuple[str, str]  # (engine, stage unit or "pipeline", model_name)
    prompt: float | None
    generation: float | None


def vllm_token_counters(text: str, model_ids: list[str], taken: float,
                        extra_model_ids: list[str] | tuple[str, ...] | None = None) -> TokenSample | None:
    """Cumulative prompt/generation token counters for one verified server and model, or None."""
    found = _vllm_series(text, model_ids, _VLLM_TOKENS, extra_model_ids=extra_model_ids)
    if found is None:
        return None
    model_name, units = found
    if _vllm_stage_count(units) >= 2:
        names = ["vllm_omni:" + name.removeprefix("vllm:") for name in _VLLM_TOKENS]
        samples = _vllm_pipeline_samples(text, names)
        if not samples:
            return None
        identity = ("pipeline", model_name)
    elif len(units) == 1:
        names = _VLLM_TOKENS
        (engine, stage, replica), samples = next(iter(units.items()))
        identity = (engine or f"stage{stage}_replica{replica}", model_name)
    else:
        return None
    counts = []
    for name in names:
        values = samples.get(name, [])
        value = values[0] if len(values) == 1 else None
        counts.append(value if value is not None and value >= 0 else None)
    return TokenSample(taken, identity, *counts)


def vllm_token_rates(before: TokenSample | None, now: TokenSample) -> tuple[float | None, float | None]:
    """(prompt, generation) tokens per second between two readings of the same engine and model.

    None until two usable readings exist, after a counter decrease (restart or reset), an identity change,
    or a gap longer than VLLM_RATE_MAX_GAP. A real 0 rate stays 0.
    """
    if before is None or before.identity != now.identity:
        return None, None
    elapsed = now.taken - before.taken
    if not 0 < elapsed <= VLLM_RATE_MAX_GAP:
        return None, None
    return tuple(None if a is None or b is None or b < a else (b - a) / elapsed
                 for a, b in ((before.prompt, now.prompt), (before.generation, now.generation)))


def server_gauge_text(s: ServerInfo) -> str | None:
    """One runtime-gauge line, or None when none is known. Unknown shows as n/a, 0 as 0."""
    if s.kind not in ("vllm", "llama-server") or all(
            v is None for v in (s.requests_running, s.requests_waiting, s.kv_cache_usage)):
        return None
    running, waiting = ("n/a" if v is None else str(v) for v in (s.requests_running, s.requests_waiting))
    kv = "n/a" if s.kv_cache_usage is None else f"{s.kv_cache_usage * 100:.1f}%"
    source = "vLLM /metrics" if s.kind == "vllm" else "llama-server"
    return f"{source} (runtime-reported): requests running {running}, waiting {waiting}, KV-cache pool {kv}"


def sleep_note(s: ServerInfo) -> str | None:
    """Why llama-server slot or gauge readings are missing on purpose, or None when nothing was skipped."""
    if s.sleeping:
        return ("llama-server reports it is sleeping (--sleep-idle-seconds): it has unloaded its model until the "
                "next request. /slots and /metrics are not polled while it sleeps, because /slots would reload "
                "the model, so busy slots and gauges are unknown.")
    if not s.skipped:
        return None
    note = ("llama-server was started with --sleep-idle-seconds. /slots is not polled, because each request "
            "restarts its idle timer and the model would never unload, so busy slots are unknown.")
    if "/metrics" in s.skipped:
        note += (" /metrics is skipped too: llama.cpp builds before b10519 also count it as activity, and this "
                 "server reports an older build or none.")
    return note


def vllm_rate_text(s: ServerInfo) -> str | None:
    """One line for vLLM's derived token rates, or None before two usable readings. 0 stays 0."""
    if s.kind != "vllm" or (s.prompt_tok_s is None and s.gen_tok_s is None):
        return None
    prompt, gen = ("n/a" if v is None else f"{v:.1f}" for v in (s.prompt_tok_s, s.gen_tok_s))
    return f"vLLM token rates (derived from /metrics counters): prompt {prompt} tok/s, generation {gen} tok/s"


def _model_entry(name, type_=None, quant=None, ctx=None, size=None, size_vram=None, path=None) -> dict:
    return {"name": name, "type": type_, "quant": quant, "ctx": ctx, "size": size, "size_vram": size_vram, "path": path}


def _runtime_text(value) -> str | None:
    return value if isinstance(value, str) else None


def _runtime_int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


_MODALITY = {"text": "llm", "decisions": "decision", "embeddings": "embedding", "embedding": "embedding"}


def llama_server_models(v1: dict, model_path: str | None) -> list[dict]:
    out = []
    entries = v1.get("data")
    for m in entries if isinstance(entries, list) else []:
        if not isinstance(m, dict):
            continue
        architecture = m.get("architecture")
        outs = architecture.get("output_modalities") if isinstance(architecture, dict) else None
        outs = [o for o in outs if isinstance(o, str)] if isinstance(outs, list) else []
        meta = m.get("meta")
        meta = meta if isinstance(meta, dict) else {}
        model_id = _runtime_text(m.get("id"))
        path = _runtime_text(model_path)
        name = os.path.basename(model_id if model_id else path or "?")
        out.append(_model_entry(name, next((_MODALITY.get(o, o) for o in outs), None),
                                _runtime_text(meta.get("ftype")), _runtime_int(meta.get("n_ctx")),
                                _runtime_int(meta.get("size")), None, path))
    return out


def ollama_models(ps: dict) -> list[dict]:
    entries = ps.get("models")
    out = []
    for m in entries if isinstance(entries, list) else []:
        if not isinstance(m, dict):
            continue
        details = m.get("details")
        details = details if isinstance(details, dict) else {}
        out.append(_model_entry(_runtime_text(m.get("name")), "llm",
                                _runtime_text(details.get("quantization_level")),
                                _runtime_int(m.get("context_length")), _runtime_int(m.get("size")),
                                _runtime_int(m.get("size_vram"))))
    return out


def lmstudio_models(v1: dict | None, v0: dict | None) -> tuple[list[dict], bool] | None:
    """Loaded models from LM Studio's /api/v1/models (preferred) or /api/v0/models."""
    if isinstance(v1, dict) and isinstance(v1.get("models"), list):
        out = []
        complete = True
        for m in v1["models"]:
            if not isinstance(m, dict):
                complete = False
                continue
            instances = m.get("loaded_instances")
            if not isinstance(instances, list):
                complete = False
                continue
            for inst in instances:
                if not isinstance(inst, dict):
                    complete = False
                    continue
                q = m.get("quantization")
                q = q if isinstance(q, dict) else {}
                t = _runtime_text(m.get("type"))
                decision_type = _runtime_text(m.get("decision_type"))
                if t == "decision" and isinstance(decision_type, str) and decision_type:
                    t = f"decision ({decision_type})"
                config = inst.get("config")
                config = config if isinstance(config, dict) else {}
                name = _runtime_text(inst.get("id"))
                if not name or not name.strip():
                    name = _runtime_text(m.get("key"))
                if not name or not name.strip():
                    complete = False
                    continue
                out.append(_model_entry(name, t, _runtime_text(q.get("name")),
                                        _runtime_int(config.get("context_length")), _runtime_int(m.get("size_bytes"))))
        return out, complete
    if isinstance(v0, dict) and isinstance(v0.get("data"), list):
        out = []
        complete = True
        for m in v0["data"]:
            if not isinstance(m, dict) or not isinstance(m.get("state"), str):
                complete = False
                continue
            if m["state"] != "loaded":
                continue
            name = _runtime_text(m.get("id"))
            if not name or not name.strip():
                complete = False
                continue
            ctx = _runtime_int(m.get("loaded_context_length"))
            if ctx is None:
                ctx = _runtime_int(m.get("max_context_length"))
            out.append(_model_entry(name, _runtime_text(m.get("type")), _runtime_text(m.get("quantization")), ctx))
        return out, complete
    return None


def vllm_models(response) -> list[dict] | None:
    """Model identifiers only: the OpenAI list says nothing about bytes or worker placement."""
    if not isinstance(response, dict) or not isinstance(response.get("data"), list):
        return None
    entries = response["data"]
    if any(not isinstance(m, dict) or not isinstance(m.get("id"), str) or not m["id"].strip() for m in entries):
        return None
    return [_model_entry(m["id"]) for m in entries]


def foundry_models(response) -> list[dict] | None:
    """Foundry Local's loaded IDs, not its catalog or a per-model memory report."""
    if not isinstance(response, list) or any(not isinstance(m, str) or not m.strip() for m in response):
        return None
    return [_model_entry(m) for m in response]


def probe_vllm_url(base_url: str, prev: ServerInfo | None = None, key: str | None = None,
                   *, timeout: float = 0.5,
                   extra_model_ids: list[str] | tuple[str, ...] | None = None) -> ServerInfo | None:
    """Read-only GET probe against a vLLM base URL (/v1/models with optional Bearer key, keyless /metrics)."""
    base = base_url.rstrip("/")
    response = _get(base + "/v1/models", timeout=timeout, key=key)
    if response is UNAUTHORIZED:
        return UNAUTHORIZED
    models = vllm_models(response)
    if models is None:
        return None
    s = ServerInfo("vllm", base, models=models, probed_at=time.time())
    read_vllm_metrics(s, prev, timeout=timeout, extra_model_ids=extra_model_ids)
    return s


def read_vllm_metrics(server: ServerInfo, prev: ServerInfo | None, *,
                      timeout: float = 0.5, extra_model_ids=None) -> str | None:
    """Read keyless metrics after model discovery and return the reason if metrics are unavailable."""
    metrics = _get(server.url + "/metrics", timeout=timeout)
    if metrics is UNAUTHORIZED:
        return "/metrics returned HTTP 401"
    if not isinstance(metrics, str):
        return "/metrics is unreachable or unreadable"
    ids = [m["name"] for m in server.models]
    server.cache_config = vllm_cache_config(metrics)
    gauges = vllm_metrics(metrics, ids, extra_model_ids=extra_model_ids)
    for name, value in gauges.items():
        setattr(server, name, value)
    server.stages = vllm_stage_gauges(metrics, ids, extra_model_ids=extra_model_ids)
    server.token_sample = vllm_token_counters(metrics, ids, time.monotonic(), extra_model_ids=extra_model_ids)
    if server.token_sample is not None:
        before = prev.token_sample if prev is not None and prev.kind == "vllm" else None
        server.prompt_tok_s, server.gen_tok_s = vllm_token_rates(before, server.token_sample)
    if all(value is None for value in gauges.values()) and server.token_sample is None and not server.stages:
        return "/metrics has no usable samples for a single advertised model and engine"
    return None


METRICS_IDLE_SAFE_BUILD = 10519  # first llama.cpp build where GET /metrics doesn't reset the sleep timer


def _llama_build(props: dict) -> int | None:
    """llama.cpp build number from /props build_info ("b12633-abc1234"), or None."""
    match = re.match(r"b(\d+)-", _runtime_text(props.get("build_info")) or "")
    return int(match.group(1)) if match else None


def probe_server(port: int | str, prev: ServerInfo | None = None, key: str | None = None,
                 kind: str | None = None, sleep_idle: bool = False, *,
                 extra_model_ids: list[str] | tuple[str, ...] | None = None) -> ServerInfo | None:
    """Read-only GETs. Never calls inference, load or download endpoints.

    port: a localhost port, or an address from unix_sockets().

    Returns UNAUTHORIZED when the port answers 401 and no key (or a wrong one) was sent. Probing stops there,
    so a locked server logs one rejected request per probe instead of one per endpoint.

    sleep_idle: the server's command line enables --sleep-idle-seconds. llama-server counts every /slots
    request as activity, so polling it would keep the model loaded forever; /slots is then never sent.
    """
    base = port if isinstance(port, str) else f"http://127.0.0.1:{port}"
    if kind == "foundry-local":
        response = _get(base + "/models/loaded")
        if response is UNAUTHORIZED:
            return UNAUTHORIZED
        models = foundry_models(response)
        return ServerInfo("foundry-local", base, models=models) if models is not None else None
    if kind == "vllm":
        return probe_vllm_url(base, prev=prev, key=key, extra_model_ids=extra_model_ids)
    props = _get(base + "/props", key=key)
    if props is UNAUTHORIZED:
        return UNAUTHORIZED
    if isinstance(props, dict) and ("default_generation_settings" in props or "model_path" in props):
        s = ServerInfo("llama-server", urllib.parse.unquote(base), model_path=_runtime_text(props.get("model_path")))
        dgs = props.get("default_generation_settings")
        dgs = dgs if isinstance(dgs, dict) else {}
        s.n_ctx = _runtime_int(dgs.get("n_ctx"))
        if s.n_ctx is None:
            s.n_ctx = _runtime_int(props.get("n_ctx"))
        s.slots_total = _runtime_int(props.get("total_slots"))
        if prev and prev.kind == "llama-server" and prev.model_path == s.model_path:
            s.models = prev.models  # identity only changes when the model does
        else:
            v1 = _get(base + "/v1/models", key=key)
            s.models = llama_server_models(v1, s.model_path) if isinstance(v1, dict) else []
        sleeping = props.get("is_sleeping")
        s.sleeping = sleeping if isinstance(sleeping, bool) else None
        # /props and /v1/models never count as activity. /slots always does, and on a sleeping server it
        # blocks until the model is reloaded. /metrics stopped counting in llama.cpp b10519 (PR #27376);
        # before that build it was an ordinary task too. A sleeping server's /metrics is a pre-sleep snapshot.
        build = _llama_build(props)
        skipped = []
        if s.sleeping or sleep_idle:
            skipped.append("/slots")
        if s.sleeping or (sleep_idle and (build is None or build < METRICS_IDLE_SAFE_BUILD)):
            skipped.append("/metrics")
        s.skipped = tuple(skipped)
        slots = None if "/slots" in skipped else _get(base + "/slots", key=key)
        if isinstance(slots, list) and all(
                isinstance(slot, dict) and isinstance(slot.get("is_processing"), bool) for slot in slots):
            s.slots_total = len(slots)
            s.slots_busy = sum(1 for slot in slots if slot["is_processing"])
            s.requests_running = s.slots_busy
        metrics = None if "/metrics" in skipped else _get(base + "/metrics", key=key)
        if isinstance(metrics, str):
            s.gen_tok_s = _metric(metrics, "predicted_tokens_seconds")
            s.prompt_tok_s = _metric(metrics, "prompt_tokens_seconds")
            kv_ratio = _metric(metrics, "kv_cache_usage_ratio")
            if kv_ratio is not None and 0.0 <= kv_ratio <= 1.0:
                s.kv_cache_usage = kv_ratio
            req_proc = _metric(metrics, "requests_processing")
            if req_proc is not None and req_proc >= 0 and req_proc.is_integer():
                s.requests_running = int(req_proc)
            req_def = _metric(metrics, "requests_deferred")
            if req_def is not None and req_def >= 0 and req_def.is_integer():
                s.requests_waiting = int(req_def)
        return s
    ps = _get(base + "/api/ps")
    if isinstance(ps, dict) and isinstance(ps.get("models"), list):
        return ServerInfo("ollama", base, models=ollama_models(ps))
    # Older LM Studio answers unknown endpoints with HTTP 200 + {"error": ...}, so fall back on shape, not status
    loaded = lmstudio_models(_get(base + "/api/v1/models"), None)
    if loaded is None:
        loaded = lmstudio_models(None, _get(base + "/api/v0/models"))
    if loaded is not None:
        models, complete = loaded
        return ServerInfo("lmstudio", base, models=models, models_complete=complete)
    return None


class ServerProber:
    """Throttled, cached probes. Only localhost, only read-only GET endpoints."""

    TTL_HIT, TTL_MISS = 3.0, 30.0

    def __init__(self) -> None:
        self._cache: dict[tuple, tuple[float, ServerInfo | None]] = {}
        self._last: dict[tuple, ServerInfo] = {}
        self._locked: set[tuple] = set()
        self.locked: set[int | str] = set()  # ports whose last probe was refused with 401

    @staticmethod
    def _identity(port: int | str, key: str | None, kind: str | None, origin: object) -> tuple:
        # Never retain the key itself; authenticated own-port results cannot satisfy a parent probe.
        return port, kind, origin, hashlib.sha256(key.encode()).digest() if key else None

    def get(self, ports: list[int | str], key: str | None = None, *, kind: str | None = None,
            origin: object = "process", sleep_idle: bool = False,
            extra_model_ids: list[str] | tuple[str, ...] | None = None) -> ServerInfo | None:
        now = time.time()
        for port in ports:
            identity = self._identity(port, key, kind, origin)
            hit = self._cache.get(identity)
            if hit and now - hit[0] < (self.TTL_HIT if hit[1] else self.TTL_MISS):
                info = hit[1]
            else:
                if extra_model_ids:
                    info = probe_server(port, self._last.get(identity), key, kind=kind,
                                        sleep_idle=sleep_idle, extra_model_ids=extra_model_ids)
                else:
                    info = probe_server(port, self._last.get(identity), key, kind=kind,
                                        sleep_idle=sleep_idle)
                if info is UNAUTHORIZED:
                    self._locked.add(identity)
                    self.locked.add(port)
                    info = None
                else:
                    self._locked.discard(identity)
                    self.locked.discard(port)
                self._cache[identity] = (now, info)
                if info:
                    self._last[identity] = info
            if info:
                return info
        return None

    def locked_port(self, ports: list[int | str], key: str | None = None, *, kind: str | None = None,
                    origin: object = "process") -> int | str | None:
        """First of these ports whose last probe was refused for a missing or wrong API key."""
        return next((p for p in ports if self._identity(p, key, kind, origin) in self._locked), None)

    @staticmethod
    def _url_identity(url: str, key: str | None, origin: object) -> tuple:
        return "url", url.rstrip("/"), "vllm", origin, hashlib.sha256(key.encode()).digest() if key else None

    def get_url(self, url: str, key: str | None = None, *, timeout: float = 2.0,
                origin: object = "config",
                extra_model_ids: list[str] | tuple[str, ...] | None = None) -> ServerInfo | None:
        """Throttled, cached read-only GET probe against an explicit vLLM URL."""
        now = time.time()
        identity = self._url_identity(url, key, origin)
        hit = self._cache.get(identity)
        if hit and now - hit[0] < (self.TTL_HIT if hit[1] else self.TTL_MISS):
            return hit[1]
        if extra_model_ids:
            info = probe_vllm_url(url, self._last.get(identity), key, timeout=timeout,
                                  extra_model_ids=extra_model_ids)
        else:
            info = probe_vllm_url(url, self._last.get(identity), key, timeout=timeout)
        if info is UNAUTHORIZED:
            self._locked.add(identity)
            info = None
        else:
            self._locked.discard(identity)
        self._cache[identity] = (now, info)
        if info:
            self._last[identity] = info
        return info

    def locked_url(self, url: str, key: str | None = None, *, origin: object = "config") -> bool:
        """True when the last probe to this URL was refused with HTTP 401."""
        return self._url_identity(url, key, origin) in self._locked


# ---------------------------------------------------------------- the breakdown


MAX_TENSOR_OVERRIDES = 32
MAX_OFFLOAD_PARAMS = 32


@dataclass
class TensorOverride:
    pattern: str
    buffer_type: str
    tier: str


@dataclass
class OffloadSettings:
    """Launch-flag offload configuration (runtime-configured; not measured residency or allocation)."""
    runtime: str  # "llama.cpp" | "vllm"
    source: str = "process"  # "process" | "parent"
    # llama.cpp launch flags
    n_gpu_layers: int | None = None
    kv_offload: bool | None = None
    cpu_moe: bool | None = None
    n_cpu_moe: int | None = None
    n_cpu_ffn: int | None = None
    moe_cache_mib: int | None = None
    moe_cache_fit: bool | None = None
    tensor_overrides: list[TensorOverride] = field(default_factory=list)
    tensor_overrides_truncated: bool = False
    # vLLM launch flags
    offload_backend: str | None = None
    cpu_offload_gb: float | None = None
    cpu_offload_params: list[str] = field(default_factory=list)
    offload_group_size: int | None = None
    offload_num_in_group: int | None = None
    offload_prefetch_step: int | None = None
    offload_params: list[str] = field(default_factory=list)
    kv_offloading_size_gib: float | None = None
    kv_offloading_backend: str | None = None
    swap_space_gib: float | None = None
    config_file_present: bool = False


def _parse_nonneg_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _parse_nonneg_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def _fmt_number(value: float) -> str:
    return f"{value:g}"


def parse_llama_offload(cmd: list[str], *, total_layers: int | None = None) -> OffloadSettings | None:
    """Parse llama.cpp weight, MoE expert, KV cache, and tensor-override offload flags from a command line.

    Returns None when no offload-relevant flag is present (a normal all-GPU launch stays quiet).
    Flags are runtime-configured intent, never measured residency.
    """
    n_gpu_layers: int | None = None
    kv_offload: bool | None = None
    cpu_moe: bool | None = None
    n_cpu_moe: int | None = None
    n_cpu_ffn: int | None = None
    moe_cache_mib: int | None = None
    moe_cache_fit: bool | None = None
    overrides: list[TensorOverride] = []
    truncated = False

    i = 0
    while i < len(cmd):
        arg = cmd[i]
        key, val, inline = arg, None, False
        if arg.startswith("--") and "=" in arg:
            key, val = arg.split("=", 1)
            inline = True
        if is_secret_flag(key):
            i += 1 if inline else 2
            continue
        if key in ("-cmoe", "--cpu-moe"):
            cpu_moe = True
            i += 1
        elif key == "--moe-cache-fit":
            moe_cache_fit = True
            i += 1
        elif key in ("-nkvo", "--no-kv-offload"):
            kv_offload = False
            i += 1
        elif key in ("-kvo", "--kv-offload"):
            kv_offload = True
            i += 1
        elif key in ("-ngl", "--n-gpu-layers", "--gpu-layers"):
            if not inline and i + 1 < len(cmd) and (cmd[i + 1] == "-1" or not cmd[i + 1].startswith("-")):
                val = cmd[i + 1]
                i += 2
            else:
                i += 1
            if val in ("all", "auto", "-1"):
                n_gpu_layers = -1
            else:
                parsed = _parse_nonneg_int(val)
                if parsed is not None:
                    n_gpu_layers = parsed
        elif key in ("-ncmoe", "--n-cpu-moe"):
            if not inline and i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
                val = cmd[i + 1]
                i += 2
            else:
                i += 1
            parsed = _parse_nonneg_int(val)
            if parsed is not None:
                n_cpu_moe = parsed
        elif key in ("-ncffn", "--n-cpu-ffn"):
            if not inline and i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
                val = cmd[i + 1]
                i += 2
            else:
                i += 1
            parsed = _parse_nonneg_int(val)
            if parsed is not None:
                n_cpu_ffn = parsed
        elif key == "--moe-cache-mib":
            if not inline and i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
                val = cmd[i + 1]
                i += 2
            else:
                i += 1
            parsed = _parse_nonneg_int(val)
            if parsed is not None:
                moe_cache_mib = parsed
        elif key in ("-ot", "--override-tensor"):
            if not inline and i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
                val = cmd[i + 1]
                i += 2
            else:
                i += 1
            if val:
                for entry in val.split(","):
                    pattern, sep, buft = entry.partition("=")
                    pattern, buft = pattern.strip(), buft.strip()
                    if not sep or not pattern or not buft:
                        continue
                    if len(overrides) < MAX_TENSOR_OVERRIDES:
                        overrides.append(TensorOverride(pattern, buft, buffer_tier(buft)))
                    else:
                        truncated = True
        else:
            i += 1

    partial_ngl = (
        n_gpu_layers == 0
        or (n_gpu_layers is not None and n_gpu_layers > 0 and total_layers is not None and n_gpu_layers < total_layers)
    )
    has_offload = any((
        cpu_moe is not None,
        n_cpu_moe is not None,
        n_cpu_ffn is not None,
        moe_cache_mib is not None,
        moe_cache_fit is not None,
        kv_offload is not None,
        bool(overrides),
        partial_ngl,
    ))
    if not has_offload:
        return None
    return OffloadSettings(
        runtime="llama.cpp",
        source="process",
        n_gpu_layers=n_gpu_layers,
        kv_offload=kv_offload,
        cpu_moe=cpu_moe,
        n_cpu_moe=n_cpu_moe,
        n_cpu_ffn=n_cpu_ffn,
        moe_cache_mib=moe_cache_mib,
        moe_cache_fit=moe_cache_fit,
        tensor_overrides=overrides,
        tensor_overrides_truncated=truncated,
    )


def parse_vllm_offload(cmd: list[str], *, source: str = "process") -> OffloadSettings | None:
    """Parse vLLM weight and KV-cache offload launch flags from a command line.

    Follows vLLM's FlexibleArgumentParser underscore-to-dash mapping and nargs='+' param lists
    (vllm/engine/arg_utils.py, vllm/config/offload.py, vllm/config/cache.py). Never opens --config.
    Returns None when no offload-relevant flag is present.
    """
    offload_backend: str | None = None
    cpu_offload_gb: float | None = None
    cpu_offload_params: list[str] = []
    offload_group_size: int | None = None
    offload_num_in_group: int | None = None
    offload_prefetch_step: int | None = None
    offload_params: list[str] = []
    kv_offloading_size_gib: float | None = None
    kv_offloading_backend: str | None = None
    swap_space_gib: float | None = None
    config_file_present = False

    i = 0
    while i < len(cmd):
        arg = cmd[i]
        flag, sep, val = arg.partition("=")
        inline = bool(sep)
        norm = flag.replace("_", "-") if flag.startswith("--") else flag
        if is_secret_flag(flag):
            i += 1 if inline else 2
            continue
        if norm == "--config":
            config_file_present = True
            i += 1 if inline else 2
            continue
        if norm in ("--cpu-offload-params", "--offload-params"):
            items: list[str] = []
            if inline:
                if val.strip():
                    items.append(val.strip())
                i += 1
            else:
                i += 1
                while i < len(cmd) and not cmd[i].startswith("-"):
                    token = cmd[i].strip()
                    if token and len(items) < MAX_OFFLOAD_PARAMS:
                        items.append(token)
                    i += 1
            if items:
                if norm == "--cpu-offload-params":
                    cpu_offload_params = items[:MAX_OFFLOAD_PARAMS]
                else:
                    offload_params = items[:MAX_OFFLOAD_PARAMS]
            continue
        if norm in ("--offload-backend", "--cpu-offload-gb", "--offload-group-size",
                    "--offload-num-in-group", "--offload-prefetch-step",
                    "--kv-offloading-size", "--kv-offloading-backend", "--swap-space"):
            if not inline:
                if i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
                    val = cmd[i + 1]
                    i += 2
                else:
                    val = None
                    i += 1
            else:
                i += 1
            if norm == "--offload-backend":
                if val and val.strip():
                    offload_backend = val.strip().lower()
            elif norm == "--cpu-offload-gb":
                parsed = _parse_nonneg_float(val)
                if parsed is not None:
                    cpu_offload_gb = parsed
            elif norm == "--offload-group-size":
                parsed = _parse_nonneg_int(val)
                if parsed is not None:
                    offload_group_size = parsed
            elif norm == "--offload-num-in-group":
                parsed = _parse_nonneg_int(val)
                if parsed is not None and parsed >= 1:
                    offload_num_in_group = parsed
            elif norm == "--offload-prefetch-step":
                parsed = _parse_nonneg_int(val)
                if parsed is not None:
                    offload_prefetch_step = parsed
            elif norm == "--kv-offloading-size":
                parsed = _parse_nonneg_float(val)
                if parsed is not None:
                    kv_offloading_size_gib = parsed
            elif norm == "--kv-offloading-backend":
                if val and val.strip():
                    kv_offloading_backend = val.strip().lower()
            elif norm == "--swap-space":
                parsed = _parse_nonneg_float(val)
                if parsed is not None:
                    swap_space_gib = parsed
            continue
        i += 1

    has_offload = any((
        offload_backend is not None,
        cpu_offload_gb is not None,
        bool(cpu_offload_params),
        offload_group_size is not None,
        offload_num_in_group is not None,
        offload_prefetch_step is not None,
        bool(offload_params),
        kv_offloading_size_gib is not None,
        kv_offloading_backend is not None,
        swap_space_gib is not None,
    ))
    if not has_offload:
        return None
    return OffloadSettings(
        runtime="vllm",
        source=source,
        offload_backend=offload_backend,
        cpu_offload_gb=cpu_offload_gb,
        cpu_offload_params=cpu_offload_params,
        offload_group_size=offload_group_size,
        offload_num_in_group=offload_num_in_group,
        offload_prefetch_step=offload_prefetch_step,
        offload_params=offload_params,
        kv_offloading_size_gib=kv_offloading_size_gib,
        kv_offloading_backend=kv_offloading_backend,
        swap_space_gib=swap_space_gib,
        config_file_present=config_file_present,
    )


def offload_dict(offload: OffloadSettings | None) -> dict | None:
    """Serialize OffloadSettings to JSON with runtime-specific keys and explicit provenance."""
    if offload is None:
        return None
    base: dict = {
        "runtime": offload.runtime,
        "source": offload.source,
        "provenance": "runtime-configured",
    }
    if offload.runtime == "llama.cpp":
        base.update({
            "n_gpu_layers": offload.n_gpu_layers,
            "kv_offload": offload.kv_offload,
            "cpu_moe": offload.cpu_moe,
            "n_cpu_moe": offload.n_cpu_moe,
            "n_cpu_ffn": offload.n_cpu_ffn,
            "moe_cache_mib": offload.moe_cache_mib,
            "moe_cache_fit": offload.moe_cache_fit,
            "tensor_overrides": [
                {"pattern": o.pattern, "buffer_type": o.buffer_type, "tier": o.tier}
                for o in offload.tensor_overrides
            ],
            "tensor_overrides_truncated": offload.tensor_overrides_truncated,
        })
        return base
    base.update({
        "offload_backend": offload.offload_backend,
        "cpu_offload_gb": offload.cpu_offload_gb,
        "cpu_offload_params": list(offload.cpu_offload_params),
        "offload_group_size": offload.offload_group_size,
        "offload_num_in_group": offload.offload_num_in_group,
        "offload_prefetch_step": offload.offload_prefetch_step,
        "offload_params": list(offload.offload_params),
        "kv_offloading_size_gib": offload.kv_offloading_size_gib,
        "kv_offloading_backend": offload.kv_offloading_backend,
        "swap_space_gib": offload.swap_space_gib,
        "config_file_present": offload.config_file_present,
    })
    return base


def offload_text(offload: OffloadSettings | None) -> str | None:
    """One runtime-configured offload summary line, or None when no offload settings are configured."""
    if offload is None:
        return None
    parts: list[str] = []
    if offload.runtime == "llama.cpp":
        if offload.n_gpu_layers is not None:
            parts.append("all GPU layers" if offload.n_gpu_layers < 0 else f"{offload.n_gpu_layers} GPU layers")
        if offload.cpu_moe:
            parts.append("MoE experts on CPU (all)")
        if offload.n_cpu_moe is not None:
            parts.append(f"first {offload.n_cpu_moe} layers MoE experts on CPU")
        if offload.n_cpu_ffn is not None:
            parts.append(f"first {offload.n_cpu_ffn} layers dense FFN on CPU")
        if offload.moe_cache_mib is not None:
            parts.append(f"MoE GPU cache {offload.moe_cache_mib} MiB")
        if offload.moe_cache_fit:
            parts.append("MoE cache auto-fit")
        if offload.kv_offload is False:
            parts.append("KV cache on CPU (--no-kv-offload)")
        elif offload.kv_offload is True:
            parts.append("KV offload enabled")
        if offload.tensor_overrides:
            shown = ", ".join(f"{o.pattern}={o.buffer_type} [{o.tier}]" for o in offload.tensor_overrides[:4])
            more = len(offload.tensor_overrides) - 4
            if more > 0 or offload.tensor_overrides_truncated:
                shown += f" (+{more} more)" if more > 0 and not offload.tensor_overrides_truncated else " (+more)"
            parts.append(f"overrides {shown}")
    else:
        if offload.offload_backend:
            parts.append(f"backend {offload.offload_backend}")
        if offload.cpu_offload_gb is not None:
            detail = f" (params: {', '.join(offload.cpu_offload_params)})" if offload.cpu_offload_params else ""
            parts.append(f"CPU weight offload {_fmt_number(offload.cpu_offload_gb)} GiB/GPU{detail}")
        elif offload.cpu_offload_params:
            parts.append(f"UVA offload params {', '.join(offload.cpu_offload_params)}")
        if offload.offload_group_size is not None:
            details = []
            if offload.offload_num_in_group is not None:
                details.append(f"{offload.offload_num_in_group}/group")
            if offload.offload_prefetch_step is not None:
                details.append(f"prefetch {offload.offload_prefetch_step}")
            if offload.offload_params:
                details.append(f"params: {', '.join(offload.offload_params)}")
            suffix = f" ({', '.join(details)})" if details else ""
            parts.append(f"prefetch group {offload.offload_group_size} layers{suffix}")
        elif offload.offload_num_in_group is not None or offload.offload_prefetch_step is not None or offload.offload_params:
            details = []
            if offload.offload_num_in_group is not None:
                details.append(f"{offload.offload_num_in_group}/group")
            if offload.offload_prefetch_step is not None:
                details.append(f"prefetch {offload.offload_prefetch_step}")
            if offload.offload_params:
                details.append(f"params: {', '.join(offload.offload_params)}")
            parts.append(f"prefetch offload ({', '.join(details)})")
        if offload.kv_offloading_size_gib is not None:
            backend = f" ({offload.kv_offloading_backend})" if offload.kv_offloading_backend else ""
            parts.append(f"KV offload {_fmt_number(offload.kv_offloading_size_gib)} GiB total{backend}")
        elif offload.kv_offloading_backend:
            parts.append(f"KV offload backend {offload.kv_offloading_backend}")
        if offload.swap_space_gib is not None:
            parts.append(f"KV swap space {_fmt_number(offload.swap_space_gib)} GiB/GPU")
        if offload.config_file_present:
            parts.append("--config file not read")
    if not parts:
        return None
    where = "parent process launch flags" if offload.source == "parent" else "launch flags"
    return f"Offload settings (runtime-configured, {where}; not measured residency): {', '.join(parts)}"


@dataclass
class Segment:
    label: str
    bytes: int
    kind: str  # weights | kv | compute | runtime | unknown
    exact: bool = False


@dataclass
class VllmStageMemory:
    """One stage engine of a multi-stage server. None is unknown, not 0."""

    stage: int
    replica: int
    weights_bytes: int | None = None
    kv_allocated_bytes: int | None = None
    kv_pool_usage_ratio: float | None = None
    kv_pool_occupied_bytes: int | None = None
    running_requests: int | None = None
    waiting_requests: int | None = None


def vllm_stage_text(stage: VllmStageMemory) -> str:
    def size(value):
        return "N/A" if value is None else gb(value)

    usage = "N/A" if stage.kv_pool_usage_ratio is None else f"{stage.kv_pool_usage_ratio * 100:.1f}%"
    running, waiting = ("N/A" if v is None else str(v) for v in (stage.running_requests, stage.waiting_requests))
    return (f"Stage {stage.stage} replica {stage.replica}: weights {size(stage.weights_bytes)} · "
            f"KV {size(stage.kv_allocated_bytes)} · KV usage {usage} · running/waiting {running}/{waiting}")


def vllm_partial_text(reported: int | None, total: int | None) -> str:
    """Suffix for a server total that covers only some stages; empty when it covers all of them."""
    if total is None or reported is None or reported in (0, total):
        return ""
    return f"  ({reported} of {total} stages reported)"


@dataclass
class VllmMemoryBreakdown:
    """Strategy B (NVML + vLLM /metrics + startup init log) structured GPU memory breakdown.

    Every metric tracks provenance in data_sources, measurement_timestamps, and measurement_confidence
    ('measured' | 'init_profile' | 'derived' | 'unavailable'). Unmeasurable quantities stay None.
    """

    gpu_id: str | None = None
    endpoint_url: str | None = None
    endpoint_name: str | None = None
    match_source: str | None = None
    model_names: list[str] = field(default_factory=list)
    weights_bytes: int | None = None
    kv_allocated_bytes: int | None = None
    other_runtime_bytes: int | None = None
    activation_peak_bytes: int | None = None
    activation_current_bytes: int | None = None
    cuda_graph_bytes: int | None = None
    kv_pool_usage_ratio: float | None = None
    kv_pool_occupied_bytes: int | None = None
    kv_pool_available_bytes: int | None = None
    kv_active_request_bytes: int | None = None
    kv_cache_size_tokens: int | None = None
    kv_block_size: int | None = None
    kv_num_gpu_blocks: int | None = None
    kv_cache_dtype: str | None = None
    prefix_caching_enabled: bool | None = None
    total_vram_used_bytes: int | None = None
    device_vram_used_bytes: int | None = None
    total_vram_capacity_bytes: int | None = None
    running_requests: int | None = None
    waiting_requests: int | None = None
    prompt_tok_s: float | None = None
    gen_tok_s: float | None = None
    data_sources: dict[str, str] = field(default_factory=dict)
    measurement_timestamps: dict[str, str | None] = field(default_factory=dict)
    measurement_confidence: dict[str, str] = field(default_factory=dict)
    stale: bool = False
    stale_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    # Multi-stage servers only; a single engine leaves the list empty and the counts None.
    stages: list[VllmStageMemory] = field(default_factory=list)
    stages_total: int | None = None
    weights_stages_reported: int | None = None
    kv_stages_reported: int | None = None
    # PIDs whose measured VRAM was summed for a configured server, each confirmed by its cgroup.
    container_pids: list[int] = field(default_factory=list)

    @property
    def kv_pool_absent(self) -> bool:
        return _vllm_no_kv_pool(self.kv_num_gpu_blocks, self.stages)


VLLM_NO_KV_POOL = "the engine created no KV pool"


def _vllm_no_kv_pool(num_gpu_blocks: int | None, stages: list) -> bool:
    """Without a KV cache vLLM still reports one block, the null block its pool always holds."""
    return not stages and num_gpu_blocks is not None and num_gpu_blocks <= 1


def _build_vllm_stages(init_profile: VllmInitProfile | None, server: ServerInfo | None,
                       stale: bool) -> list[VllmStageMemory]:
    """Stages seen in the log or in /metrics; empty unless there are two or more."""
    logged = {(s.stage, s.replica): s for s in init_profile.stages} if init_profile else {}
    gauges = {(s.stage, s.replica): s for s in server.stages} if server else {}
    units = sorted(logged.keys() | gauges.keys())
    if len(units) < 2:
        return []
    stages = []
    for unit in units:
        log, gauge = logged.get(unit), gauges.get(unit)
        allocated = log.kv_allocated_bytes if log else None
        usage = gauge.kv_cache_usage if gauge else None
        occupied = None
        if allocated is not None and usage is not None and not stale:
            occupied = max(0, min(allocated, round(allocated * usage)))
        stages.append(VllmStageMemory(
            *unit,
            weights_bytes=log.weights_bytes if log else None,
            kv_allocated_bytes=allocated,
            kv_pool_usage_ratio=usage,
            kv_pool_occupied_bytes=occupied,
            running_requests=gauge.requests_running if gauge else None,
            waiting_requests=gauge.requests_waiting if gauge else None,
        ))
    return stages


def _vllm_stage_occupancy(stages: list[VllmStageMemory]) -> tuple[int | None, int]:
    """(occupied KV bytes over all stages or None, allocation of the stages that reported one).

    A stage without a known allocation counts only when its usage is 0; its usage is never applied to
    another stage's allocation.
    """
    allocated = [s for s in stages if s.kv_allocated_bytes is not None]
    total = sum(s.kv_allocated_bytes for s in allocated)
    if (not total or any(s.kv_pool_occupied_bytes is None for s in allocated)
            or any(s.kv_pool_usage_ratio != 0 for s in stages if s.kv_allocated_bytes is None)):
        return None, total
    return sum(s.kv_pool_occupied_bytes for s in allocated), total


@dataclass
class LlmView:
    models: list[GgufInfo] = field(default_factory=list)
    files: list[MappedModel] = field(default_factory=list)  # evidence for models[i] (same order)
    # the files whose evidence files[i] combines: one, or the parts of a split model the process was seen using
    source_files: list[list[str]] = field(default_factory=list)
    other_files: list[MappedModel] = field(default_factory=list)
    flags: dict = field(default_factory=dict)
    offload: OffloadSettings | None = None
    server: ServerInfo | None = None
    host: ServerInfo | None = None  # managing front-end (Ollama / LM Studio) when the runner has its own server
    server_source: str | None = None  # process | parent | config; an API report, not proof of worker residency
    log_source: str | None = None
    log: list[LoggedBuffer] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    kv_per_token: int | None = None
    kv_type: str = "f16"
    n_ctx: int | None = None
    vllm_breakdown: VllmMemoryBreakdown | None = None
    spread: bool = False  # process holds measured VRAM on other discrete GPUs; segments show this GPU's share
    placement_unknown: bool = False  # single-device launch, but no match to a GPU counter

    def label(self, i: int) -> str:
        """Best human name for models[i]: model-store name, else GGUF basename/name."""
        f = self.files[i] if i < len(self.files) else None
        g = self.models[i]
        if f and f.kind_hint:
            return f.store_name or os.path.basename(f.path)
        base = g.metadata.get("general.basename")
        return (f.store_name if f and f.store_name else None) or (base if isinstance(base, str) and base else None) or g.name

    def kind_label(self, i: int) -> str:
        f = self.files[i] if i < len(self.files) else None
        g = self.models[i]
        if f and f.kind_hint:
            return f.kind_label
        return g.kind + (f" ({g.decision_type})" if g.decision_type else "")

    def observed_files(self, i: int) -> list[str]:
        """The files models[i]'s evidence was seen on. A split model is named by its first part, which the
        process need not have been seen using."""
        if i < len(self.source_files):
            return self.source_files[i]
        return [self.files[i].path] if i < len(self.files) else [self.models[i].path]

    def file_label(self, i: int) -> str:
        paths = self.observed_files(i)
        more = len(paths) - 1
        return os.path.basename(paths[0]) + (f" +{more} part{'s' if more > 1 else ''}" if more else "")


def gb(n: float) -> str:
    if abs(n) >= 1023.5 * MiB:  # .0f rounds the tie to 1024 MB
        return f"{n / (1 << 30):.2f} GB"
    return f"{n / MiB:.0f} MB"


# A GPU with less free VRAM than this share of its total is under high VRAM utilization, where shared
# memory is highlighted as a warning (the counter alone cannot distinguish fallback from pinned buffers).
VRAM_PRESSURE_FREE_FRACTION = 0.10


def under_vram_pressure(free: float | None, total: float | None) -> bool:
    """Whether free VRAM is below the warning threshold (or unknown) for highlighting shared GPU memory."""
    return free is None or not total or free < total * VRAM_PRESSURE_FREE_FRACTION


LOG_HISTORY_LABEL ="Load-log history (runtime-reported; not current residency or allocation)"


def log_buffer_text(record: LoggedBuffer, process_start: float) -> str:
    when = record.timestamp or "timestamp unavailable"
    if record.timestamp_issue == "timezone-unknown":
        when += " (has no timezone)"
    elif record.timestamp_issue == "unrepresentable":
        when += " (cannot be converted on this platform)"
    elif record.timestamp_issue == "unparseable":
        when += " (unparseable timestamp)"
    elif record.timestamp_epoch is not None:
        if process_start <= 0:
            when += " (process start time unknown)"
        elif record.timestamp_epoch < process_start - 5:
            when += " (predates this process)"
    size = f"{record.bytes / MiB:.2f}".rstrip("0").rstrip(".") + " MiB" if record.bytes >= MiB else f"{record.bytes} B"
    return f"[{record.tier}] {record.device} {record.kind}: {size} at {when}"


# Files loaded beside a model; the PLE table is an input embedding that llama.cpp keeps on the CPU.
SIDE_KINDS = ("vision projector", "LoRA adapter", "per-layer embeddings")


def _merge_api(files: list[MappedModel], server: ServerInfo | None, host: ServerInfo | None,
               pid: int | None = None) -> list[dict]:
    """Mark files a runtime API also reports; return the API entries that matched this process."""
    matched: list[dict] = []
    # llama-server reports -m as it was typed, so a relative path belongs to the server's cwd, not ours.
    # A sleeping server still reports its model_path, but has unloaded the model: that is not residency evidence.
    path = target_path(pid, server.model_path) if server and server.kind == "llama-server" and server.model_path \
        and not server.sleeping else None
    if path and server.url.startswith("unix:") and file_key(f"/proc/{pid}/root{path}") != file_key(path):
        path = None  # the server is in a container, where this path is another file than here
    if path:
        key = file_key(path)
        hit = next((f for f in files if file_key(f.path) == key), None)
        if hit:
            hit.add_source("api")
        elif os.path.isfile(path):  # loaded without mmap or via the router: API-only evidence
            files.insert(0, make_model(path, os.path.getsize(path), None, is_gguf(path), "api"))
    for front in (s for s in (server, host) if s and s.kind == "ollama"):
        for f in files:
            if not f.has_model_evidence:
                continue
            if not f.store_name:
                continue
            names = set(f.store_name.split(", "))
            for om in front.models:
                if om["name"] and om["name"] in names:
                    f.add_source("api")
                    matched.append(om)
    return matched


def _iso_utc(epoch: float | None) -> str | None:
    if epoch is None or not math.isfinite(epoch) or epoch <= 0:
        return None
    try:
        return datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def _build_vllm_breakdown(
    d: ProcDetail,
    server: ServerInfo | None,
    server_source: str | None,
    init_profile: VllmInitProfile | None,
    process_vram: float,
    vram_measured: bool,
    gpu_id: str | None,
    device_vram_used: int | None,
    device_vram_total: int | None,
    endpoint_url: str | None,
    endpoint_name: str | None,
    sample_time: float | None,
    extra_notes: list[str] | None,
) -> VllmMemoryBreakdown:
    vllm_server = server if server and server.kind == "vllm" else None
    stale = bool(init_profile and init_profile.stale)
    stale_reason = init_profile.stale_reason if stale and init_profile else None
    stages = _build_vllm_stages(init_profile, vllm_server, stale)
    # A cache_config_info sample describes one engine, never the whole multi-stage server.
    cache_cfg = vllm_server.cache_config if vllm_server and not stages else None
    # When /metrics shows only one of the logged stages, its gauges and rates are that stage's alone.
    server_wide = vllm_server if vllm_server and (not stages or vllm_server.stages) else None

    nvml_ts = _iso_utc(sample_time)
    metrics_ts = _iso_utc(vllm_server.probed_at) if vllm_server else None
    init_ts = (init_profile.timestamp or _iso_utc(init_profile.file_mtime)) if init_profile else None

    data_sources: dict[str, str] = {}
    measurement_timestamps: dict[str, str | None] = {}
    measurement_confidence: dict[str, str] = {}
    notes: list[str] = list(extra_notes or [])

    def _record(key: str, source: str, ts: str | None, confidence: str) -> None:
        data_sources[key] = source
        measurement_timestamps[key] = ts
        measurement_confidence[key] = confidence

    total_vram_used = int(process_vram) if vram_measured else None
    if total_vram_used is not None:
        _record("total_vram_used_bytes", "NVML", nvml_ts, "measured")
    else:
        _record("total_vram_used_bytes", "unavailable", None, "unavailable")

    dev_used = int(device_vram_used) if device_vram_used is not None else None
    if dev_used is not None:
        _record("device_vram_used_bytes", "NVML", nvml_ts, "measured")
    else:
        _record("device_vram_used_bytes", "unavailable", None, "unavailable")

    dev_cap = int(device_vram_total) if device_vram_total is not None and device_vram_total > 0 else None
    if dev_cap is not None:
        _record("total_vram_capacity_bytes", "NVML", nvml_ts, "measured")
    else:
        _record("total_vram_capacity_bytes", "unavailable", None, "unavailable")

    weights = init_profile.weights_bytes if init_profile else None
    if weights is not None and init_profile is not None:
        _record("weights_bytes", f"init_log:{init_profile.path}", init_ts, "init_profile")
    else:
        _record("weights_bytes", "unavailable", None, "unavailable")

    kv_blocks = (
        cache_cfg.get("num_gpu_blocks")
        if cache_cfg and cache_cfg.get("num_gpu_blocks") is not None
        else (init_profile.num_gpu_blocks if init_profile else None)
    )
    no_kv_pool = _vllm_no_kv_pool(kv_blocks, stages)

    kv_alloc: int | None = None
    kv_alloc_from_init = False
    if no_kv_pool:
        # The configured or logged size is what the engine was given, not an allocation.
        budget = init_profile.kv_allocated_bytes if init_profile else None
        if budget is None and cache_cfg:
            budget = cache_cfg.get("kv_cache_memory_bytes")
        if budget is not None:
            notes.append(f"KV cache size from the engine settings or startup log ({gb(budget)}) is not counted: "
                         f"{VLLM_NO_KV_POOL} (num_gpu_blocks={kv_blocks}).")
        _record("kv_allocated_bytes", "unavailable", None, "unavailable")
    elif init_profile is not None and init_profile.kv_allocated_bytes is not None:
        kv_alloc = init_profile.kv_allocated_bytes
        kv_alloc_from_init = True
        _record("kv_allocated_bytes", f"init_log:{init_profile.path}", init_ts, "init_profile")
    elif cache_cfg and cache_cfg.get("kv_cache_memory_bytes") is not None:
        kv_alloc = cache_cfg["kv_cache_memory_bytes"]
        _record("kv_allocated_bytes", "vllm:/metrics:cache_config_info", metrics_ts, "init_profile")
    else:
        _record("kv_allocated_bytes", "unavailable", None, "unavailable")

    act_peak = init_profile.activation_peak_bytes if init_profile else None
    if act_peak is not None and init_profile is not None:
        _record("activation_peak_bytes", f"init_log:{init_profile.path}", init_ts, "init_profile")
        notes.append("Activation Peak is from vLLM startup profiling (NOT current live activation memory).")
    else:
        _record("activation_peak_bytes", "unavailable", None, "unavailable")

    # Strategy B cannot measure live per-step activations without invasive worker instrumentation.
    _record("activation_current_bytes", "unavailable", None, "unavailable")

    cuda_graph = init_profile.cuda_graph_bytes if init_profile else None
    if cuda_graph is not None and init_profile is not None:
        _record("cuda_graph_bytes", f"init_log:{init_profile.path}", init_ts, "init_profile")
    else:
        _record("cuda_graph_bytes", "unavailable", None, "unavailable")

    kv_alloc_stale = stale and kv_alloc_from_init
    kv_occ: int | None = None
    if stages:
        kv_occ, known_allocation = _vllm_stage_occupancy(stages)
        kv_ratio = None if kv_occ is None else kv_occ / known_allocation
        ratio_source = "vllm:/metrics:per-stage kv_cache_usage_perc weighted by kv_allocated"
        ratio_confidence = "derived"
        occupied_source = "derived:sum(stage kv_allocated*kv_cache_usage_perc)"
    else:
        kv_ratio = vllm_server.kv_cache_usage if vllm_server and not no_kv_pool else None
        if kv_alloc is not None and kv_ratio is not None and not kv_alloc_stale:
            kv_occ = max(0, min(kv_alloc, round(kv_alloc * kv_ratio)))
        ratio_source, ratio_confidence = "vllm:/metrics:kv_cache_usage_perc", "measured"
        occupied_source = "derived:kv_allocated*kv_cache_usage_perc"
    if kv_ratio is not None:
        _record("kv_pool_usage_ratio", ratio_source, metrics_ts, ratio_confidence)
    else:
        _record("kv_pool_usage_ratio", "unavailable", None, "unavailable")

    if kv_occ is not None:
        kv_avail = kv_alloc - kv_occ
        _record("kv_pool_occupied_bytes", occupied_source, metrics_ts, "derived")
        _record("kv_pool_available_bytes", "derived:kv_allocated-kv_pool_occupied", metrics_ts, "derived")
    else:
        kv_avail = None
        _record("kv_pool_occupied_bytes", "unavailable", None, "unavailable")
        _record("kv_pool_available_bytes", "unavailable", None, "unavailable")

    # vllm:kv_cache_usage_perc includes prefix-cached blocks, not exclusively active requests.
    _record("kv_active_request_bytes", "unavailable", None, "unavailable")
    if kv_ratio is not None:
        notes.append("KV Pool Occupied includes prefix-cached blocks; Active Requests KV requires vLLM instrumentation.")

    # An engine that made no KV pool holds none of it, so the rest of its VRAM is still known.
    kv_held = 0 if no_kv_pool else kv_alloc
    if (total_vram_used is not None and weights is not None and kv_held is not None and not stale):
        diff = total_vram_used - weights - kv_held
        if diff >= 0:
            other_runtime: int | None = diff
            _record("other_runtime_bytes",
                    "derived:nvml_used-weights" + ("" if no_kv_pool else "-kv_allocated"), nvml_ts, "derived")
        else:
            other_runtime = None
            _record("other_runtime_bytes", "unavailable", None, "unavailable")
            notes.append(
                f"Reconciliation mismatch: init weights ({gb(weights)}) + KV pool ({gb(kv_held)}) "
                f"exceeds measured process VRAM ({gb(total_vram_used)}); Other/Unattributed requires reconciliation."
            )
    else:
        other_runtime = None
        _record("other_runtime_bytes", "unavailable", None, "unavailable")

    if stale and stale_reason:
        notes.append(f"Init log is stale ({stale_reason}); init-profile values are excluded from VRAM segments and derived totals.")
    if total_vram_used is None and dev_used is not None:
        notes.append("Per-process VRAM is not uniquely attributed; device-wide NVML VRAM is reported separately.")

    kv_tokens = (
        init_profile.kv_cache_size_tokens
        if init_profile and init_profile.kv_cache_size_tokens is not None
        else (cache_cfg.get("kv_cache_size_tokens") if cache_cfg else None)
    )
    match_source = (
        server_source if vllm_server
        else "config" if endpoint_url
        else "init_log" if init_profile
        else "signature" if d.vllm_role
        else None
    )

    return VllmMemoryBreakdown(
        gpu_id=gpu_id,
        endpoint_url=vllm_server.url if vllm_server else endpoint_url,
        endpoint_name=endpoint_name,
        match_source=match_source,
        model_names=[m["name"] for m in vllm_server.models if m.get("name")] if vllm_server else [],
        weights_bytes=weights,
        kv_allocated_bytes=kv_alloc,
        other_runtime_bytes=other_runtime,
        activation_peak_bytes=act_peak,
        activation_current_bytes=None,
        cuda_graph_bytes=cuda_graph,
        kv_pool_usage_ratio=kv_ratio,
        kv_pool_occupied_bytes=kv_occ,
        kv_pool_available_bytes=kv_avail,
        kv_active_request_bytes=None,
        kv_cache_size_tokens=kv_tokens,
        kv_block_size=cache_cfg.get("block_size") if cache_cfg else None,
        kv_num_gpu_blocks=kv_blocks,
        kv_cache_dtype=cache_cfg.get("cache_dtype") if cache_cfg else None,
        prefix_caching_enabled=cache_cfg.get("enable_prefix_caching") if cache_cfg else None,
        total_vram_used_bytes=total_vram_used,
        device_vram_used_bytes=dev_used,
        total_vram_capacity_bytes=dev_cap,
        running_requests=server_wide.requests_running if server_wide else None,
        waiting_requests=server_wide.requests_waiting if server_wide else None,
        prompt_tok_s=server_wide.prompt_tok_s if server_wide else None,
        gen_tok_s=server_wide.gen_tok_s if server_wide else None,
        data_sources=data_sources,
        measurement_timestamps=measurement_timestamps,
        measurement_confidence=measurement_confidence,
        stale=stale,
        stale_reason=stale_reason,
        notes=notes,
        stages=stages,
        stages_total=len(stages) if stages else None,
        weights_stages_reported=sum(s.weights_bytes is not None for s in stages) if stages else None,
        kv_stages_reported=sum(s.kv_allocated_bytes is not None for s in stages) if stages else None,
    )


def _match_lmstudio(v: LlmView, server: ServerInfo | None, host: ServerInfo | None) -> list[dict]:
    """LM Studio keys don't map to paths; only pair a complete one-to-one listing. A split model is one model."""
    lms = host if host and host.kind == "lmstudio" else (server if server and server.kind == "lmstudio" else None)
    if not lms or not lms.models_complete or len(lms.models) != 1:
        return []
    primary = [f for g, f in zip(v.models, v.files) if g.kind not in SIDE_KINDS]
    primary += [f for f in v.other_files if f.has_model_evidence and f.kind not in SIDE_KINDS]
    if len(primary) != 1:
        return []
    primary[0].add_source("api")
    return [lms.models[0]]


def build_view(d: ProcDetail, vram: float, shared: float, server: ServerInfo | None,
               log_path: str | None = None, host: ServerInfo | None = None, attributed: bool = True,
               server_source: str | None = None, other_gpu_vram: float = 0, other_gpus: int = 0,
               unread_gpus: int = 0, unknown_gpus: int = 0, vram_free: float | None = None,
               vram_total: float | None = None, parent_cmdline: list[str] | None = None, *,
               vllm_init_profile: VllmInitProfile | None = None,
               vllm_endpoint_url: str | None = None,
               vllm_endpoint_name: str | None = None,
               gpu_id: str | None = None,
               device_vram_used: int | None = None,
               device_vram_total: int | None = None,
               vram_measured: bool | None = None,
               sample_time: float | None = None,
               vllm_notes: list[str] | None = None) -> LlmView:
    """The breakdown of `vram`, this process's memory on one GPU. `other_gpu_vram` is what the same process
    holds (measured) on `other_gpus` other GPUs: a model split across GPUs is compared with all of it.
    `unread_gpus` other GPUs were not read, and on `unknown_gpus` others the process is listed with VRAM
    that is not measured, so what the process holds there is unknown.
    `vram_free` and `vram_total` describe the GPU; unknown free VRAM keeps shared memory flagged."""
    role = d.vllm_role
    # Workers can inherit the launcher's arguments. They aren't worker-local llama.cpp settings.
    if role.is_worker:
        flags, log_path = {}, None
    else:
        flags = parse_flags(d.cmdline)
    breakdown = None
    is_vllm = bool(
        (server and server.kind == "vllm")
        or d.vllm_role
        or vllm_init_profile is not None
        or vllm_endpoint_url is not None
        or vllm_endpoint_name is not None
    )
    effective_vram_measured = attributed if vram_measured is None else bool(vram_measured)
    if is_vllm:
        breakdown = _build_vllm_breakdown(
            d=d,
            server=server,
            server_source=(server_source or "process") if server else None,
            init_profile=vllm_init_profile,
            process_vram=vram,
            vram_measured=effective_vram_measured,
            gpu_id=gpu_id,
            device_vram_used=device_vram_used,
            device_vram_total=device_vram_total,
            endpoint_url=vllm_endpoint_url,
            endpoint_name=vllm_endpoint_name,
            sample_time=sample_time if sample_time is not None else time.time(),
            extra_notes=vllm_notes,
        )
        if breakdown.stages and server and server.kind == "vllm":
            server = dataclasses.replace(server, kv_cache_usage=breakdown.kv_pool_usage_ratio)
    v = LlmView(flags=flags, server=server, host=host,
                server_source=(server_source or "process") if server else None, vllm_breakdown=breakdown)
    if server and server.kind == "llama-server" and (note := sleep_note(server)):
        v.notes.append(note)
    if server and server.kind == "vllm":
        source = {
            "parent": "parent process",
            "config": "configured endpoint",
        }.get(v.server_source, "process's own listener")
        v.notes.append(f"vLLM API reported via {source}; model IDs do not prove this process's "
                       "model residency, weights, KV cache or GPU placement.")
        if server_gauge_text(server):
            v.notes.append("vLLM /metrics gauges describe the API server's engine as a whole, not this process "
                           "or one GPU; KV-cache pool usage is a share of vLLM's own KV-cache allocation, "
                           "not of GPU memory.")
        if vllm_rate_text(server):
            v.notes.append("vLLM token rates are derived from two /metrics counter readings for the API server's "
                           "engine, not this process or one GPU. vllm:prompt_tokens_total counts prompt tokens per "
                           "sequence (n parallel samples count n times) and includes prefix-cache hits, so the "
                           "prompt rate is neither submitted nor computed prefill tokens.")
    elif server and server.kind == "llama-server" and server_gauge_text(server):
        v.notes.append("llama-server gauges are runtime-reported for the server as a whole, not one GPU; "
                       "KV-cache pool usage is a share of the server's KV-cache allocation, not of GPU memory. "
                       "Running requests fall back to busy /slots when no valid processing gauge is available.")
    elif server and server.kind == "foundry-local":
        v.notes.append("Foundry Local API reports loaded model IDs from this process's own listener, "
                       "not per-model GPU placement, weights or KV-cache bytes. "
                       "The loaded list can include CPU and NPU models.")
    elif role is VllmRole.PIPELINE_WORKER and not server:
        v.notes.append(VLLM_PIPELINE_NOTE)
    elif role is not VllmRole.NONE and not server:
        v.notes.append("vLLM process signature only; no unambiguous local API association was established.")
    elif d.foundry_local and not server:
        v.notes.append("Foundry Local daemon signature only; no unambiguous loaded-model API report is available.")
    files = [dataclasses.replace(m, sources=list(m.sources)) for m in d.models]  # cached details stay untouched
    matched = _merge_api(files, server, host, d.pid)
    split_models: dict[object, int] = {}  # first part's file key -> index in v.models
    for m in files:
        if not m.has_model_evidence:
            v.other_files.append(m)
            continue
        g = read_gguf(m.path) if m.gguf else None
        if g is not None and g.error:
            v.notes.append(f"{os.path.basename(m.path)}: the GGUF header could not be read ({g.error}); "
                           "it adds no weights or KV-cache estimate.")
        first = split_key(g) if g is not None else None
        if first is not None:
            key = file_key(first)
            if key in split_models:  # another part of a model already listed: its evidence counts for the model
                i = split_models[key]
                for source in m.sources:
                    v.files[i].add_source(source)
                v.source_files[i].append(m.path)
                continue
            split_models[key] = len(v.models)
            g = merge_split(g)  # one entry for the whole model, whichever of its part files this is
        if g is not None and not g.error:
            v.models.append(g)
            v.files.append(m)
            v.source_files.append([m.path])
        else:
            v.other_files.append(m)
    matched += _match_lmstudio(v, server, host)
    for i, g in enumerate(v.models):
        if g.split_parts:  # the parts the process was seen using, in part order (the numbers are zero-padded)
            v.source_files[i].sort(key=os.path.basename)
        if g.split_part and not g.split_complete:
            details = []
            if g.split_unreadable:
                bad = [os.path.basename(p) for p in g.split_unreadable]
                details.append(f"{', '.join(bad)} could not be read")
            if g.split_mismatched:
                names = [os.path.basename(p) for p in g.split_mismatched]
                details.append(f"{', '.join(names)} {'is' if len(names) == 1 else 'are'} left out because "
                               f"{'its' if len(names) == 1 else 'their'} split.no or split.count does not match")
            if g.split_first_missing:
                details.append("part 1 was not read, so model metadata (architecture, layer count, quant, "
                               "context length, and KV-cache estimate) is unavailable")
            extra = "; " + "; ".join(details) if details else ""
            v.notes.append(f"Split GGUF: {max(len(g.split_parts), 1)} of {g.split_count} part files found next to "
                           f"{os.path.basename(g.path)}{extra}; model size and weights cover only the parts found.")

    if not log_path and v.flags.get("log_file"):
        log_path = target_path(d.pid, v.flags["log_file"])  # --log-file is relative to the server's cwd
    if log_path:
        v.log = parse_load_log(log_path)
        v.log_source = log_path if v.log else None

    main = next((g for g in v.models if g.kind == "LLM" and g.n_layers), None)  # only causal LLMs grow a KV cache
    if role is VllmRole.SERVER or (role is VllmRole.NONE and server and server.kind == "vllm"):
        v.offload = parse_vllm_offload(d.cmdline, source="process")
    elif role is VllmRole.WORKER and parent_cmdline:
        v.offload = parse_vllm_offload(parent_cmdline, source="parent")
    elif role is VllmRole.NONE:
        v.offload = parse_llama_offload(d.cmdline, total_layers=main.n_layers if main and main.n_layers else None)
    if v.offload and v.offload.runtime == "vllm":
        if v.offload.source == "parent":
            v.notes.append("vLLM offload settings come from the verified parent server's launch flags, "
                           "not per-worker or measured memory placement.")
        if v.offload.config_file_present:
            v.notes.append("vLLM launch includes --config; additional offload settings inside that file are not read.")
    elif v.offload and v.offload.runtime == "llama.cpp":
        if (v.offload.cpu_moe or v.offload.n_cpu_moe or v.offload.n_cpu_ffn
                or any(o.tier == "host" for o in v.offload.tensor_overrides)):
            v.notes.append("Launch flags place some weights or MoE experts on host memory (runtime-configured); "
                           "GGUF GPU weight estimates may overstate VRAM used.")
    ctk = str(v.flags.get("ctk", "f16")).lower()
    ctv = str(v.flags.get("ctv", "f16")).lower()
    v.kv_type = ctk if ctk == ctv else f"K {ctk}/V {ctv}"
    if main:
        kv_bytes = main.kv_bytes_per_token(KV_TYPE_BYTES.get(ctk, 2), KV_TYPE_BYTES.get(ctv, 2))
        if kv_bytes:
            v.kv_per_token = kv_bytes
    v.n_ctx = v.flags.get("ctx") or (server.n_ctx if server and server.kind == "llama-server" else None)
    if main:
        for om in matched or (server.models if server and server.kind == "ollama" else []):
            if om.get("ctx"):
                v.n_ctx = v.n_ctx or om["ctx"]
    primaries = [g for g in v.models if g.kind not in SIDE_KINDS]
    no_kv = bool(primaries) and all(not g.causal for g in primaries)

    total = int(vram) if (attributed and (not is_vllm or effective_vram_measured)) else None
    vllm_segmented = False
    if (v.vllm_breakdown is not None and not v.models and total is not None
            and effective_vram_measured and not v.vllm_breakdown.stale):
        w_bytes = v.vllm_breakdown.weights_bytes
        kv_bytes = v.vllm_breakdown.kv_allocated_bytes
        if (w_bytes is not None or kv_bytes is not None) and (w_bytes or 0) + (kv_bytes or 0) <= total:
            if w_bytes:
                v.segments.append(Segment("weights (init)", w_bytes, "weights"))
            if kv_bytes:
                v.segments.append(Segment("KV pool (init)", kv_bytes, "kv"))
            rem = total - (w_bytes or 0) - (kv_bytes or 0)
            if rem > 0:
                bd = v.vllm_breakdown
                complete = (w_bytes is not None and (kv_bytes is not None or bd.kv_pool_absent)
                            and bd.stages_total == bd.weights_stages_reported == bd.kv_stages_reported)
                rem_kind = "runtime" if complete else "unknown"
                v.segments.append(Segment("other / unattributed", rem, rem_kind))
            vllm_segmented = True

    ngl = v.flags.get("ngl") if len(v.models) == 1 else None
    weights = sum(g.gpu_weight_bytes(ngl) for g in v.models if g.kind != "LoRA adapter")
    weights += sum(g.tensor_bytes for g in v.models if g.kind == "LoRA adapter")
    held = total + int(other_gpu_vram) if total is not None and other_gpus else total
    measured_peers = other_gpus > 0 and int(other_gpu_vram) > 0
    device = v.flags.get("device")
    one_device = (v.flags.get("split_mode") == "none"
                  or bool(device and device != "none" and not device.startswith("-") and "," not in device))
    v.placement_unknown = (bool(v.models) and d.name.lower() in ("llama-server", "llama-server.exe")
                           and one_device and bool(measured_peers or unread_gpus or unknown_gpus))
    v.spread = total is not None and measured_peers and not v.placement_unknown
    if v.spread or (v.placement_unknown and measured_peers):
        peers = f"This process also holds {gb(other_gpu_vram)} of VRAM on {other_gpus} other GPU"
        peers += "s" if other_gpus > 1 else ""
        if v.spread:
            peers += ("; model weights are compared with its VRAM on all of them. How weights and KV cache "
                      "divide between the GPUs is not measured: the segments estimate this GPU's share in "
                      "proportion to the process's VRAM on each GPU")
        v.notes.append(peers + ".")
    if v.placement_unknown:
        v.notes.append("This llama-server launch selects one device for its main model, but that device cannot "
                       "be matched to the OS GPU rows; per-GPU weights and KV estimates are omitted.")
    short = not v.placement_unknown and held is not None and weights > held * 1.03 and held > 0
    if short:
        where = f" on {other_gpus + 1} GPUs" if held != total else ""
        v.notes.append(f"Weights need ~{gb(weights)} but the process holds {gb(held)} of VRAM{where}: "
                       "partial offload, paging, or placement on another GPU may explain the gap.")
    left_out = ""
    if not v.placement_unknown:
        left_out = (", and the weights check and this GPU's share leave it out" if v.spread
                    else ", and the weights check leaves it out")
    if unread_gpus and (short or v.spread or v.placement_unknown):
        v.notes.append(f"This process's VRAM on {unread_gpus} other GPU{'s' if unread_gpus > 1 else ''} is not "
                       f"read while this GPU is shown, so it is unknown, not zero{left_out}.")
    if unknown_gpus and (short or v.spread or v.placement_unknown):
        v.notes.append(f"This process's VRAM on {unknown_gpus} other GPU{'s' if unknown_gpus > 1 else ''} is not "
                       f"measured (the driver hides it, or its owner is not proven), so it is unknown, not zero{left_out}.")
    kv_on_cpu = bool(v.offload and v.offload.runtime == "llama.cpp" and v.offload.kv_offload is False)
    kv = 0 if kv_on_cpu else (v.kv_per_token * v.n_ctx if (v.kv_per_token and v.n_ctx and v.n_ctx > 0) else 0)
    if kv_on_cpu:
        v.notes.append("KV cache offload disabled (--no-kv-offload): KV cache is configured for host/CPU memory, "
                       "so it is left out of this GPU's VRAM estimate.")
    share = ", this GPU's share" if v.spread else ""
    if v.placement_unknown:
        weights = kv = 0
    elif v.spread and held:  # layers, and the KV cache of each layer, are divided between the GPUs
        weights, kv = weights * total // held, kv * total // held
    if total is not None and weights > total:
        weights = total  # the segments describe this GPU's VRAM only
    if weights:
        label = "weights" if len(v.models) == 1 else f"weights ({len(v.models)} files)"
        v.segments.append(Segment(label + (f"{share} (est.)" if v.spread else ""), weights, "weights"))
    rest = total - weights if total is not None else None
    if vllm_segmented:
        pass
    elif rest is None:
        if kv:
            v.segments.append(Segment(f"KV cache ({v.n_ctx:,} ctx, {v.kv_type}) est.", kv, "kv"))
        note = ("This process's VRAM total is unknown (WSL charges it to the VM on the Windows host, "
                "container ownership is inferred, or the driver hides per-process memory)")
        v.notes.append(note + ("." if v.placement_unknown else
                               "; segments are estimates from the model file and launch flags."))
    elif v.placement_unknown and rest > 0:
        v.segments.append(Segment("VRAM breakdown unknown", rest, "unknown"))
    elif kv and kv <= rest:
        swa = main.sliding_window if main else None
        v.segments.append(Segment(f"KV cache ({v.n_ctx:,} ctx, {v.kv_type}) est.{' max' if swa else ''}{share}",
                                  kv, "kv"))
        if swa:
            v.notes.append(f"Sliding-window attention ({swa} tokens): most layers keep a short KV window, "
                           "so the real KV cache is smaller than this estimate.")
        rest -= kv
        if rest > 0:
            v.segments.append(Segment("compute buffers + runtime", rest, "runtime"))
    elif rest > 0 and no_kv:
        v.segments.append(Segment("compute buffers + runtime", rest, "runtime"))
    elif rest > 0 and kv_on_cpu:
        v.segments.append(Segment("compute + runtime (KV offload off)", rest, "unknown"))
    elif rest > 0:
        v.segments.append(Segment("KV cache + compute + runtime", rest, "unknown"))

    if not v.models and total:
        v.notes.append("No GGUF mapped. Model may be loaded with --no-mmap or via another format.")
    if no_kv:
        kinds = ", ".join(sorted({f"{g.decision_type} {g.kind}" if g.decision_type else g.kind for g in primaries}))
        v.notes.append(f"Non-causal encoder ({kinds}): no KV cache grows with use; VRAM is weights + compute.")
    if main and v.kv_per_token:
        v.notes.append(f"KV cost {v.kv_per_token / 1024:.0f} KB/token ({v.kv_type}): "
                       f"4k ctx = {gb(v.kv_per_token * 4096)}, 32k ctx = {gb(v.kv_per_token * 32768)}.")
        recurrent = main.recurrent_layers
        if recurrent and any(recurrent):
            attn = recurrent.count(False)
            v.notes.append(f"Hybrid model: the KV estimate counts the {attn} attention layer{'s' if attn != 1 else ''}"
                           f" only; the other {sum(recurrent)} are recurrent and keep a fixed-size state per "
                           "sequence, not a per-token KV cache.")
    if shared > 256 * MiB and not under_vram_pressure(vram_free, vram_total):
        v.notes.append(f"{gb(shared)} is in shared GPU memory (system RAM) while {gb(vram_free)} of VRAM is free on "
                       "this GPU. This may be pinned or host-visible buffers, or VRAM fallback (for example an "
                       "allocation that did not fit in free VRAM); counters cannot tell them apart.")
    elif shared > 256 * MiB and vram_free is not None:
        v.notes.append(f"! {gb(shared)} is in SHARED GPU memory (system RAM over PCIe) with {gb(vram_free)} of "
                       "VRAM free on this GPU. Counters cannot tell pinned or host-visible buffers apart from "
                       "VRAM fallback; under VRAM pressure, fallback can slow inference.")
    elif shared > 256 * MiB:
        v.notes.append(f"! {gb(shared)} is in SHARED GPU memory (system RAM over PCIe). "
                       "Counters cannot tell pinned or host-visible buffers apart from VRAM fallback; "
                       "under VRAM pressure, fallback can slow inference.")
    if total is not None and total < 64 * MiB and v.models:
        v.notes.append("Model is mapped but almost nothing is in VRAM: CPU inference, or another GPU.")
    for front in (s for s in (server, host) if s and s.kind == "ollama"):
        mine = [om for om in front.models if om in matched]
        for om in mine or front.models:  # unmatched: show everything Ollama has loaded
            size = _runtime_int(om.get("size"))
            if size:
                size_vram = _runtime_int(om.get("size_vram"))
                pct = f"{100 * size_vram / size:.0f}%" if size_vram is not None else "n/a"
                v.notes.append(f"Ollama{'' if mine else ' (not matched to this runner)'}: {om['name']} "
                               f"{gb(size)} total, {pct} on GPU, ctx {om.get('ctx') or '?'}.")
    if host and host.kind == "lmstudio":
        for m in host.models[:4]:
            v.notes.append(f"LM Studio: {m['name']} {m.get('type') or ''} {m.get('quant') or ''} "
                           f"ctx {m.get('ctx') or '?'}.")
    return v
