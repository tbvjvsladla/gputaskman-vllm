"""Plain-text / JSON snapshot output (no TUI) - handy for scripts, agents and bug reports."""

from __future__ import annotations

import dataclasses
import json
import os

from .collector import ProcRow, Snapshot
from .llm import (LOG_HISTORY_LABEL, VLLM_NO_KV_POOL, VllmMemoryBreakdown, gb, log_buffer_text, offload_dict, offload_text,
                  server_gauge_text, vllm_rate_text,
                  vllm_partial_text, vllm_stage_text)
from .nvml import format_metric
from .pdh import ProcGpu
from .procinfo import VLLM_PIPELINE_NOTE
from .tcc import TccAdapter


WSL_HOST_NOTE = ("WSL + Windows host counters: 'WSL VM' VRAM, when available, is the exact total across all Linux distros. "
                 "Linux rows get their size by matching the VM's GPU contexts (* matched, ? guess). "
                 "W: rows are Windows processes.")


def wsl_note(s: Snapshot) -> str:
    if s.host_data:
        return WSL_HOST_NOTE
    status = f" Windows host counters: {s.host_status}." if s.host_status else ""
    return WSL_NOTE + status


WSL_EMPTY = ("No Linux process in this distro has the GPU open (other WSL distros and Docker Desktop "
             "are not visible from here).")
WSL_NOTE = ("WSL: VRAM and engine load are device-wide. The Windows host charges every Linux process's "
            "VRAM to the VM, so rows below are processes using the GPU, not their share of it.")


def has_wddm_counters(s: Snapshot, row: ProcRow) -> bool:
    return s.backend == "wddm" or row.origin == "windows"


def has_shared_counters(s: Snapshot, row: ProcRow) -> bool:
    """Per-process GPU memory in system RAM: WDDM's non-local usage, or a DRM client's GTT (amdgpu) or
    system0 (Intel) bytes on Linux."""
    return (has_wddm_counters(s, row) or (s.backend == "drm" and not row.host)) and "shared" in row.gpu.available


def has_engine_counters(s: Snapshot, row: ProcRow) -> bool:
    return (s.backend != "wsl" or row.origin == "windows") and "engine" in row.gpu.available


def vram_mark(inferred_by: object) -> str:
    """'*' / '?' for an inferred owner; anything else (including a malformed recorded value) is unmarked."""
    return {"order": "?", "consistent": "*"}.get(inferred_by, "") if isinstance(inferred_by, str) else ""


def vram_label(g: ProcGpu) -> str:
    """Measured size; '*' / '?' when the size is exact but which local process owns it is inferred;
    '~' before an estimate (CPU-mapped DRM bytes where the driver has no fdinfo)."""
    if g.shown_vram is None:
        return "~" + gb(g.mapped_estimate) if g.mapped_estimate is not None else "n/a"
    return gb(g.shown_vram) + vram_mark(g.inferred_by)


# Platform GPUs (unified system memory, no PCIe bus): PCIe, video/memory clocks, P-states, power limits and a
# separate "shared" bucket don't exist, so those fields are left out instead of shown as N/A.
PLATFORM_SOURCES = ("Asahi DRM", "Mali DRM")


def unified_platform(s: Snapshot) -> bool:
    return s.backend == "drm" and s.nv is not None and s.nv.source in PLATFORM_SOURCES


MAPPED_NOTE = ("~ estimate: the GPU buffers this process has mapped for CPU access (/proc/<pid>/maps), because the "
               "driver publishes no per-process memory. Unmapped buffers are missing and shared buffers can appear "
               "under several processes, so these are never added up.")


def wddm_fallback_note(g: ProcGpu) -> str:
    parts = []
    if g.wddm_dedicated_usage is not None:
        parts.append(f"Dedicated Usage {gb(g.wddm_dedicated_usage)}")
    if g.wddm_shared_usage is not None:
        parts.append(f"Shared Usage {gb(g.wddm_shared_usage)}")
    if not parts:
        return ""
    return ("Windows fallback " + ", ".join(parts) + ": may include surfaces shared across processes; "
            "not attributed bytes and not added to totals or used for Paged.")


INFERRED_NOTE = ("* matched: the size is exact (Windows' counter for a WSL VM GPU context, or NVML for a host PID "
                 "seen from a container); which local process owns it is inferred, and only one explanation fits "
                 "(or every one that fits gives the same size).")
ORDER_NOTE = ("? order guess: the size is exact but several owners fit, so newer processes are paired with newer "
              "GPU contexts / PIDs and outside ones are assumed oldest. Cached foreign-size hints only rank extra "
              "candidates; they never prove ownership. WSL may promote to * when its context tracker uniquely "
              "identifies an owner or every viable context gives the same bytes. Container process/NVML start "
              "correlation only keeps a pair stable; it does not prove ownership. Container guesses are not added "
              "to measured totals; measured VRAM and engines remain on H: host-PID rows with unresolved local ownership.")


DRM_NOTES = {
    "legacy": ("VRAM n/a: this driver's fdinfo has missing or unparseable drm-shared-* stats (older amdgpu kernels, "
               "Intel integrated GPUs, xe), so resident memory may include buffers imported from other processes "
               "and would be counted once per importer."),
    "client_id": ("VRAM and GPU% n/a: this driver's fdinfo has no usable drm-client-id, so duplicate descriptors "
                  "or another process holding the same DRM client can't be ruled out."),
    "shared_client": ("VRAM and GPU% n/a: this process holds a DRM client other processes hold too (fd passing, "
                      "fork). fdinfo counts the client once and doesn't say which of them uses it."),
    "shared_buffers": ("VRAM n/a: this process's DRM client shares buffers with other clients (dma-buf, e.g. "
                       "windows and video frames). fdinfo counts shared buffers by where they prefer to live, not "
                       "where they are, so its private part can't be measured."),
    "primary": ("VRAM n/a: this process opened the GPU through /dev/dri/card*, which root-owned services such as "
                "logind may also hold where a normal user can't see them; run as root to check."),
    "incomplete": "VRAM and GPU% n/a: some of this process's file descriptors or fdinfo couldn't be read.",
    "no_fdinfo": ("GPU% n/a and memory not measured: this process holds the GPU, but its driver (asahi) publishes "
                  "no DRM fdinfo, so its memory and engine time can't be read."),
    "partial_scan": ("VRAM and GPU% n/a this refresh: the scan budget ran out before every process's fds were "
                     "listed, so another holder of this DRM client can't be ruled out."),
}
DRM_RESIDENT_NOTE = ("Resident: every buffer the process can reach, shared ones included. The same buffer can "
                     "appear under several processes, so these are not added up.")


def drm_note(g: ProcGpu) -> str:
    return DRM_NOTES.get(g.drm_reason, "")


def inferred_note(g) -> str:
    return ORDER_NOTE if g.inferred_by == "order" else INFERRED_NOTE


METAL_NOTE = ("macOS: unified memory, so GPU memory is part of system RAM. Rows show each process's graphics "
              "footprint (dirty bytes). Paged is footprint's swapped bytes for those same graphics categories, "
              "compressed memory, not a Windows commit estimate. Other users' processes (WindowServer, daemons) "
              "show GPU% only, since reading their memory needs root.")
INTEL_MEMORY_NOTE = ("Intel: used is a sum over inspectable processes (no device counter); "
                     "total is the PCI window size, an estimate. Free is not shown.")
WDDM_DEVICE_NOTE = "Windows does not report temperature, power, clocks or PCIe for this GPU."


def macos_memory_label(s: Snapshot) -> str:
    vendor_id = s.adapter.vendor_id if s.adapter else 0
    return {0x1002: "VRAM", 0x8086: "shared system memory", 0x106B: "unified memory"}.get(
        vendor_id, "GPU memory")


def macos_note(s: Snapshot) -> str:
    vendor_id = s.adapter.vendor_id if s.adapter else 0
    if vendor_id == 0x1002:
        return ("macOS AMD GPU: device VRAM is reported by IOAccelerator when available. Per-process VRAM is unknown; "
                "footprint reports CPU-side graphics memory, not discrete VRAM.")
    if vendor_id == 0x8086:
        return ("macOS Intel integrated GPU: device usage is driver-reported shared system memory. Per-process graphics "
                "footprint is partial; other users' processes show GPU% only unless run as root.")
    if vendor_id == 0x106B:
        return METAL_NOTE
    return "macOS GPU memory counters are unavailable for this adapter; per-process GPU memory is unknown."


def intel_memory_note(s: Snapshot) -> str:
    """Intel's device VRAM used is a sum over visible DRM clients and its total a PCI window size: neither is a
    device counter, so the output says so whenever it shows either."""
    return INTEL_MEMORY_NOTE if (s.backend == "drm" and s.nv and s.nv.source == "Intel sysfs"
                                 and (s.vram_used is not None or s.vram_total)) else ""


def vram_total_label(s: Snapshot) -> str:
    """A total of 0 means unknown (an Intel iGPU, or a card whose memory window can't be read), not 0 bytes."""
    return gb(s.vram_total) if s.vram_total else "N/A"


def numa_note(s: Snapshot) -> str:
    note = "GPU-reachable CPU RAM includes ordinary process memory. /proc/PID/numa_maps cannot show GPU access."
    if s.c2c and s.c2c.hbm_status == "online":
        note += " Mapped HBM may overlap NVML VRAM."
    return note


def _numa_size(size: int | None) -> str:
    if size is None:
        return "n/a"
    return "<1 MB" if 0 < size < 1 << 20 else gb(size)


def _node_sizes(nodes: dict[int, int] | None) -> str:
    return ", ".join(f"N{i} {_numa_size(n)}" for i, n in sorted((nodes or {}).items())) or "n/a"


def c2c_line(s: Snapshot) -> str:
    c = s.c2c
    if c is None:
        return ""
    hbm = (f"HBM on NUMA node N{c.hbm_node}" if c.hbm_node is not None else
           "HBM not visible as a NUMA node" if c.hbm_status == "not_exposed" else "HBM NUMA node unknown")
    reason = f" ({c.reason})" if c.reason else ""
    return f"C2C   CPU capacity {_node_sizes(c.cpu_total_bytes)}   {hbm}{reason}"


def numa_line(s: Snapshot, row: ProcRow) -> str:
    n = row.numa
    if s.c2c is None or row.host or n is None:
        return ""
    line = f"NUMA resident mappings   CPU RAM {_node_sizes(n.cpu_bytes)}"
    if s.c2c.hbm_status == "online":
        line += f"   mapped HBM {_numa_size(n.hbm_bytes)}"
    if n.reason:
        line += f" ({n.reason})"
    if n.sampled_at is not None and s.taken > n.sampled_at:
        line += f" (cached {s.taken - n.sampled_at:.1f}s ago)"
    return line


def row_vram_label(p: ProcRow) -> str:
    """The VRAM table cell. A configured server's row shows its container's measured sum marked "Σ": the
    same bytes are already in those processes' rows, so the row itself holds none and totals skip it."""
    bd = p.llm.vllm_breakdown if p.llm else None
    if p.origin == "config" and bd and bd.container_pids and bd.total_vram_used_bytes is not None:
        return "Σ " + gb(bd.total_vram_used_bytes)
    return vram_label(p.gpu)


def _server_dict(server) -> dict:
    """ServerInfo as JSON, without internal fields marked json=False (such as rate baselines)."""
    out = dataclasses.asdict(server)
    for f in dataclasses.fields(server):
        if f.metadata.get("json", True) is False:
            out.pop(f.name, None)
    return out


def _short_ts(ts: str | None) -> str | None:
    if not ts:
        return None
    s = ts.strip()
    if not s:
        return None
    if "." in s:
        head, _, tail = s.partition(".")
        tz_pos = next((i for i, ch in enumerate(tail) if ch in "Z+-"), None)
        s = head + (tail[tz_pos:] if tz_pos is not None else "")
    return s


def _vllm_breakdown_text(bd: VllmMemoryBreakdown, seen_notes: set[str]) -> list[str]:
    """Plain-text Strategy B vLLM breakdown summary (never emits 'vLLM /metrics', 'KV-cache pool', or 'token rates')."""
    lines: list[str] = []
    header = "   vLLM Memory Breakdown"
    if bd.endpoint_name and bd.endpoint_url:
        header += f"  {bd.endpoint_name} ({bd.endpoint_url})"
    elif bd.endpoint_name or bd.endpoint_url:
        header += f"  {bd.endpoint_name or bd.endpoint_url}"
    if bd.match_source:
        header += f"  [{bd.match_source}]"
    if bd.stale:
        header += "  [STALE]"
    lines.append(header)

    if bd.total_vram_used_bytes is not None:
        vram = gb(bd.total_vram_used_bytes)
        if bd.total_vram_capacity_bytes:
            vram += f" / {gb(bd.total_vram_capacity_bytes)}"
        extra = (f"  (device {gb(bd.device_vram_used_bytes)})"
                 if bd.device_vram_used_bytes is not None and bd.device_vram_used_bytes != bd.total_vram_used_bytes
                 else "")
        lines.append(f"     GPU Used: {vram}  [NVML]{extra}")
    else:
        lines.append("     GPU Used: N/A  [unattributed]")
        if bd.device_vram_used_bytes is not None:
            dev = gb(bd.device_vram_used_bytes)
            if bd.total_vram_capacity_bytes:
                dev += f" / {gb(bd.total_vram_capacity_bytes)}"
            lines.append(f"     Device VRAM: {dev}  [NVML device-wide]")

    if bd.weights_bytes is not None:
        w_tag = "[Init profile, STALE]" if bd.stale else "[Init profile]"
        lines.append(f"     Weights: {gb(bd.weights_bytes)}  {w_tag}"
                     f"{vllm_partial_text(bd.weights_stages_reported, bd.stages_total)}")
    else:
        lines.append("     Weights: N/A  [init log unavailable]")

    if bd.activation_peak_bytes is not None:
        act_tag = "[Init peak, NOT current, STALE]" if bd.stale else "[Init peak, NOT current]"
        lines.append(f"     Activation Peak: {gb(bd.activation_peak_bytes)}  {act_tag}")
    else:
        lines.append("     Activation Peak: N/A  [init DEBUG log unavailable]")

    if bd.activation_current_bytes is not None:
        act_conf = bd.measurement_confidence.get("activation_current_bytes", "measured")
        lines.append(f"     Activation Current: {gb(bd.activation_current_bytes)}  [{act_conf}]")
    else:
        lines.append("     Activation Current: N/A  [requires instrumentation]")

    if bd.cuda_graph_bytes is not None:
        cg_tag = "[Init profile, STALE]" if bd.stale else "[Init profile]"
        lines.append(f"     CUDA Graph: {gb(bd.cuda_graph_bytes)}  {cg_tag}")

    kv_src = bd.data_sources.get("kv_allocated_bytes", "")
    kv_from_init = kv_src.startswith("init_log:")
    if bd.kv_allocated_bytes is not None:
        if kv_from_init:
            kv_tag = "[Init profile, STALE]" if bd.stale else "[Init profile]"
        elif "cache_config_info" in kv_src:
            kv_tag = "[Engine config]"
        else:
            kv_tag = f"[{bd.measurement_confidence.get('kv_allocated_bytes', 'init_profile')}]"
        lines.append(f"     KV Cache Allocated: {gb(bd.kv_allocated_bytes)}  {kv_tag}"
                     f"{vllm_partial_text(bd.kv_stages_reported, bd.stages_total)}")
    else:
        reason = VLLM_NO_KV_POOL if bd.kv_pool_absent else "init log / engine config unavailable"
        lines.append(f"     KV Cache Allocated: N/A  [{reason}]")

    if bd.kv_pool_occupied_bytes is not None and bd.kv_pool_usage_ratio is not None:
        lines.append(f"     KV Pool Occupied: {gb(bd.kv_pool_occupied_bytes)} "
                     f"({bd.kv_pool_usage_ratio * 100:.1f}%)  [derived; includes prefix cache]")
    elif bd.kv_pool_absent:
        lines.append(f"     KV Pool Occupied: N/A  [{VLLM_NO_KV_POOL}]")
    elif bd.kv_pool_usage_ratio is not None:
        lines.append(f"     KV Pool Occupied: N/A ({bd.kv_pool_usage_ratio * 100:.1f}% of unknown pool)  "
                     "[metrics ratio only]")
    elif bd.stages:
        lines.append("     KV Pool Occupied: N/A  [a stage's KV allocation or usage is unknown]")
    else:
        lines.append("     KV Pool Occupied: N/A  [metrics unavailable]")

    if bd.kv_pool_available_bytes is not None:
        lines.append(f"     KV Pool Available: {gb(bd.kv_pool_available_bytes)}  [derived]")
    else:
        reason = f"  [{VLLM_NO_KV_POOL}]" if bd.kv_pool_absent else ""
        lines.append(f"     KV Pool Available: N/A{reason}")

    if bd.kv_active_request_bytes is not None:
        lines.append(f"     Active Requests KV: {gb(bd.kv_active_request_bytes)}")
    else:
        lines.append("     Active Requests KV: N/A  [requires instrumentation]")

    if bd.other_runtime_bytes is not None:
        lines.append(f"     Other/Unattributed: {gb(bd.other_runtime_bytes)}  [NVML diff, derived]")
    else:
        lines.append("     Other/Unattributed: N/A  [requires reconciliation]")

    run_s = str(bd.running_requests) if bd.running_requests is not None else "N/A"
    wait_s = str(bd.waiting_requests) if bd.waiting_requests is not None else "N/A"
    lines.append(f"     Running / Waiting: {run_s} / {wait_s}")
    lines.extend(f"     {vllm_stage_text(stage)}" for stage in bd.stages)

    meta_parts: list[str] = []
    if bd.kv_num_gpu_blocks is not None:
        meta_parts.append(f"blocks {bd.kv_num_gpu_blocks:,}")
    if bd.kv_block_size is not None:
        meta_parts.append(f"block_size {bd.kv_block_size}")
    if bd.kv_cache_size_tokens is not None:
        meta_parts.append(f"capacity {bd.kv_cache_size_tokens:,} tokens")
    if bd.kv_cache_dtype is not None:
        meta_parts.append(f"dtype {bd.kv_cache_dtype}")
    if bd.prefix_caching_enabled is not None:
        meta_parts.append(f"prefix_cache {'on' if bd.prefix_caching_enabled else 'off'}")
    if meta_parts:
        lines.append("     KV config: " + " · ".join(meta_parts))

    valid_sources = [
        src for k, src in bd.data_sources.items()
        if src and src != "unavailable" and bd.measurement_confidence.get(k) != "unavailable"
    ]
    active_sources: list[str] = []
    if any(src == "NVML" for src in valid_sources):
        active_sources.append("NVML")
    if any(src.startswith("init_log:") for src in valid_sources):
        active_sources.append("Init Profile (stale)" if bd.stale else "Init Profile")
    if any(src.startswith("vllm:/metrics") for src in valid_sources) or (
        bd.running_requests is not None or bd.waiting_requests is not None
    ):
        active_sources.append("Metrics")
    sources_text = ", ".join(active_sources) if active_sources else "none (unavailable)"
    lines.append(f"     Sources: {sources_text}")

    ts_parts: list[str] = []
    nvml_ts = _short_ts(
        bd.measurement_timestamps.get("total_vram_used_bytes")
        or bd.measurement_timestamps.get("device_vram_used_bytes")
    )
    if nvml_ts:
        ts_parts.append(f"NVML {nvml_ts}")
    init_ts_raw = None
    for key in ("weights_bytes", "kv_allocated_bytes", "activation_peak_bytes", "cuda_graph_bytes"):
        if bd.data_sources.get(key, "").startswith("init_log:") and bd.measurement_timestamps.get(key):
            init_ts_raw = bd.measurement_timestamps[key]
            break
    init_ts = _short_ts(init_ts_raw)
    if init_ts:
        ts_parts.append(f"Init {init_ts}")
    metrics_ts_raw = bd.measurement_timestamps.get("kv_pool_usage_ratio")
    if not metrics_ts_raw and bd.data_sources.get("kv_allocated_bytes", "").startswith("vllm:/metrics"):
        metrics_ts_raw = bd.measurement_timestamps.get("kv_allocated_bytes")
    metrics_ts = _short_ts(metrics_ts_raw)
    if metrics_ts:
        ts_parts.append(f"Metrics {metrics_ts}")
    if ts_parts:
        lines.append("     Timestamps: " + " · ".join(ts_parts))

    if bd.stale:
        reason = bd.stale_reason or "init log does not match current process"
        lines.append(f"     ! STALE init log: {reason}")

    for note in bd.notes:
        if note and note not in seen_notes:
            seen_notes.add(note)
            lines.append(f"   - {note}")
    return lines


def to_dict(s: Snapshot) -> dict:
    nv = dataclasses.asdict(s.nv) if s.nv else None
    adapter = dataclasses.asdict(s.adapter) if s.adapter else None
    if adapter is not None and s.backend == "drm" and s.nv and s.nv.driver_model == "radeon":
        adapter["dedicated_vram"] = None
        adapter["shared_system"] = None
    if s.backend == "wddm" and s.adapter and s.adapter.pci_location:
        adapter["pci_domain"], adapter["pci_address"] = s.adapter.pci_location
    procs = []
    for p in s.procs:
        wddm = has_wddm_counters(s, p)
        pdh = wddm and (s.mcdm_pdh or not isinstance(s.adapter, TccAdapter))
        engines = has_engine_counters(s, p)
        item = {
            "pid": p.pid, "host": p.origin if p.host else None, "name": p.name, "kind": p.kind, "runtimes": p.detail.runtimes,
            "started_at": round(p.detail.create_time, 3) or None,  # unknown (protected process, WSL host row) is null
            "vram_attributed": p.gpu.attributed and "dedicated" in p.gpu.available, "vram_inferred_bytes": p.gpu.inferred,
            "vram_inferred_by": p.gpu.inferred_by or None,
            "vram_bytes": int(p.gpu.dedicated) if p.gpu.attributed and "dedicated" in p.gpu.available else None,
            "vram_resident_bytes": (int(p.gpu.resident_vram) if s.backend == "drm" and not p.host
                                    and p.gpu.resident_vram is not None else None),
            "gtt_resident_bytes": (int(p.gpu.resident_gtt) if s.backend == "drm" and not p.host
                                   and p.gpu.resident_gtt is not None else None),
            "vram_unattributed_reason": p.gpu.drm_reason or None if s.backend == "drm" and not p.host else None,
            # An estimate, not attributed bytes: never summed (see MAPPED_NOTE).
            "vram_mapped_estimate_bytes": (int(p.gpu.mapped_estimate) if s.backend == "drm" and not p.host
                                           and p.gpu.mapped_estimate is not None else None),
            "shared_bytes": int(p.gpu.shared) if has_shared_counters(s, p) else None,
            "wddm_dedicated_usage_bytes": (int(p.gpu.wddm_dedicated_usage)
                                           if p.gpu.wddm_dedicated_usage is not None else None),
            "wddm_shared_usage_bytes": (int(p.gpu.wddm_shared_usage)
                                        if p.gpu.wddm_shared_usage is not None else None),
            "vram_counter_source": ("Dedicated Usage" if p.gpu.wddm_dedicated_usage is not None else
                                    "Local Usage" if pdh and "dedicated" in p.gpu.available else None),
            "shared_counter_source": ("Shared Usage" if p.gpu.wddm_shared_usage is not None else
                                      "Non Local Usage" if pdh and "shared" in p.gpu.available else None),
            "committed_bytes": int(p.gpu.committed) if wddm and "committed" in p.gpu.available else None,
            "paged_out_bytes": int(p.gpu.paged_out) if wddm and p.gpu.paged_available else None,
            "graphics_swapped_bytes": (int(p.gpu.graphics_swapped) if s.backend == "metal" and p.gpu.attributed
                                       and p.gpu.graphics_swapped is not None else None),
            "gpu_pct": round(p.gpu.gpu_pct, 1) if engines else None,
            "engines": {k: round(v, 1) for k, v in p.gpu.engines.items() if v} if engines else None,
            "engine_unavailable_reason": p.gpu.engine_reason or None,
            "ports": p.detail.ports, "inside": p.inside,
            "model_files": [dataclasses.asdict(m) for m in p.detail.models],
            "installed_models": [dataclasses.asdict(m) for m in p.detail.candidates],
        }
        if s.c2c and not p.host and p.numa is not None:
            item["numa"] = dataclasses.asdict(p.numa)
        if p.detail.mlx_arg:
            item["mlx_model"] = p.detail.mlx_arg
        if p.detail.torch_arg:
            item["torch_model"] = p.detail.torch_arg
        if not p.llm and p.detail.vllm_pipeline_worker:
            item["vllm_note"] = VLLM_PIPELINE_NOTE
        if p.handy:
            item["handy"] = dataclasses.asdict(p.handy)
        if p.llm:
            server = _server_dict(p.llm.server) if p.llm.server else None
            llm_dict = {
                "models": [{"path": g.path, "name": g.name, "label": p.llm.label(i), "arch": g.arch, "kind": g.kind,
                            "kind_label": p.llm.kind_label(i),
                            "kind_hint": p.llm.files[i].kind_hint if i < len(p.llm.files) else "",
                            "decision_type": g.decision_type, "params": g.n_params,
                            "quant": g.quant, "layers": g.n_layers, "ctx_train": g.ctx_train,
                            "gpu_weight_bytes": g.gpu_weight_bytes(),
                            "sources": p.llm.files[i].sources if i < len(p.llm.files) else [],
                            "source_files": p.llm.observed_files(i),
                            "store_name": p.llm.files[i].store_name if i < len(p.llm.files) else None}
                           for i, g in enumerate(p.llm.models)],
                "segments": [dataclasses.asdict(x) for x in p.llm.segments],
                "kv_bytes_per_token": p.llm.kv_per_token, "n_ctx": p.llm.n_ctx, "flags": p.llm.flags,
                "offload": offload_dict(p.llm.offload),
                "server": server,
                "server_source": p.llm.server_source,
                "log_source": p.llm.log_source,
                "log_history": [{"device": record.device, "tier": record.tier, "kind": record.kind, "bytes": record.bytes,
                                 "timestamp": record.timestamp, "timestamp_issue": record.timestamp_issue}
                                for record in p.llm.log],
                "notes": p.llm.notes,
            }
            if p.llm.vllm_breakdown is not None:
                llm_dict["vllm_memory"] = dataclasses.asdict(p.llm.vllm_breakdown)
            item["llm"] = llm_dict
        procs.append(item)
    data = {
        "taken": s.taken, "gpu": s.adapter.name if s.adapter else None, "driver": s.driver, "cuda": s.cuda,
        "adapter": adapter,
        "vram_total": s.vram_total or None, "vram_used": s.vram_used, "shared_used": s.shared_used,
        "attributed": s.attributed, "backend": s.backend, "shared_is_spill": s.shared_is_spill,
        "host_status": s.host_status or None,
        "process_status": s.process_status or None,
        "memory_note": intel_memory_note(s) or s.c2c_note or None, "c2c_enabled": s.c2c_enabled,
        "counter_status": s.counter_status or None, "counter_adapter_matched": s.counter_adapter_matched,
        "wsl_split": s.wsl_split or None, "device": nv, "processes": procs,
    }
    if s.c2c is not None:
        data["c2c"] = dataclasses.asdict(s.c2c)
    if s.vllm_endpoints:
        data["vllm_endpoints"] = [
            {"host_pid": reading.host_pid, "endpoint": reading.endpoint, "association": "user-supplied",
             "unavailable_reason": reading.unavailable_reason,
             "server": _server_dict(reading.server) if reading.server is not None else None}
            for reading in s.vllm_endpoints
        ]
    return data


def platform_device_line(nv) -> str:
    """GPU load, temperature, power and clock: the fields a platform GPU has, unknown ones as N/A."""
    clock = f"{format_metric(nv.sm_clock)}/{format_metric(nv.sm_clock_max)} MHz"
    if nv.sm_clock is None and nv.sm_clock_max is not None:
        clock = f"max {nv.sm_clock_max} MHz"
    return (f"GPU {format_metric(nv.util_gpu, unit='%')}  {format_metric(nv.temp, '.0f', unit='C')}  "
            f"{format_metric(nv.power_w, '.1f')} W  clock {clock}")


def to_text(s: Snapshot, limit: int = 30) -> str:
    out = []
    nv = s.nv
    name = s.adapter.name if s.adapter else "GPU"
    if s.backend == "metal":
        used = gb(s.vram_used) if s.vram_used is not None else "N/A"
        out.append(f"{name}  {s.driver}  Metal")
        label = macos_memory_label(s)
        out.append(f"{label} {used} allocated / {vram_total_label(s)}")
        out.append(macos_note(s))
        if nv:
            out.append(f"GPU {format_metric(nv.util_gpu, unit='%')}")
    else:
        info = f"  driver {s.driver}" if s.driver else ""
        if s.cuda:
            info += f"  CUDA {s.cuda}"
        out.append(f"{name}{info}  {nv.driver_model if nv else ''}")
        used = gb(s.vram_used) if s.vram_used is not None else "N/A"
        shared = gb(s.shared_used) if s.shared_used is not None else "N/A"
        memory = f"{'GPU mem' if unified_platform(s) else 'VRAM'} {used} / {vram_total_label(s)}"
        if (s.backend in ("wddm", "drm") or s.host_data) and not unified_platform(s):
            memory += f"   shared (in system RAM) {shared}"
        out.append(memory)
    if s.backend == "wsl":
        out.append(wsl_note(s))
    if line := c2c_line(s):
        out.extend((line, numa_note(s)))
    if intel_memory_note(s):
        out.append(intel_memory_note(s))
    if s.counter_status:
        out.append(s.counter_status)
    if s.c2c_note:
        out.append(s.c2c_note)
    if nv and nv.source == "Windows WDDM":
        out.append(f"GPU {format_metric(nv.util_gpu, unit='%')}  ({WDDM_DEVICE_NOTE})")
    elif nv and unified_platform(s):
        out.append(platform_device_line(nv))
    elif nv and s.backend != "metal":
        rx = nv.pcie_rx_kbs / 1024 if nv.pcie_rx_kbs is not None else None
        tx = nv.pcie_tx_kbs / 1024 if nv.pcie_tx_kbs is not None else None
        pstate = f"P{nv.pstate}" if nv.pstate is not None else "P N/A"
        is_intel = nv.source == "Intel sysfs"
        label = "AMD gfx" if nv.source.startswith("AMD ") else ("Intel GT" if is_intel else "GPU")
        clock = (f"gfx {format_metric(nv.gfx_clock)}" if nv.source.startswith("AMD ") else
                 f"GT {format_metric(nv.sm_clock)}" if is_intel else
                 f"SM {format_metric(nv.sm_clock)}")
        power_kind = f" ({nv.power_kind})" if nv.power_kind else ""
        temp_label = f" ({nv.temp_kind})" if nv.temp_kind else ""
        out.append(f"{label} {format_metric(nv.util_gpu, unit='%')}  mem-bandwidth {format_metric(nv.util_mem, unit='%')}  "
                   f"{format_metric(nv.temp, unit='C')}{temp_label}  {format_metric(nv.power_w, '.0f')}/"
                   f"{format_metric(nv.power_limit_w, '.0f')} W{power_kind}  {pstate}  "
                   f"{clock} MHz  "
                   f"video {format_metric(nv.video_clock)} MHz  "
                   f"PCIe rx {format_metric(rx, '.0f')} MB/s "
                   f"tx {format_metric(tx, '.0f')} MB/s")
    out.append("")
    shown = s.procs[:limit]
    vram_w = max([9] + [len(row_vram_label(p)) for p in shown])  # "Σ 12.44 GB" is wider than 9
    w = max([7] + [len(p.pid_label) for p in shown])  # host PIDs like W:120880 are wider
    out.append(f"{'PID':>{w}}  {'PROCESS':<24} {'KIND':<10} {'RUNTIME':<24} {'VRAM':>{vram_w}} {'SHARED':>8} {'PAGED':>8} {'GPU%':>5}  INSIDE")
    for p in shown:
        wddm = has_wddm_counters(s, p)
        shared = gb(p.gpu.shared) if has_shared_counters(s, p) and p.gpu.shared >= 1 << 20 else ""
        paged = gb(p.gpu.paged_out) if wddm and p.gpu.paged_out >= 1 << 20 else ""
        if (wddm or (s.backend == "drm" and not p.host)) and "shared" not in p.gpu.available and not unified_platform(s):
            shared = "N/A"
        if wddm and not p.gpu.paged_available:
            paged = "N/A"
        if s.backend == "metal":
            paged = "N/A" if not p.gpu.attributed or p.gpu.graphics_swapped is None else gb(p.gpu.graphics_swapped)
        pid = p.pid_label
        pct = f"{p.gpu.gpu_pct:.0f}" if has_engine_counters(s, p) else "n/a"
        out.append(f"{pid:>{w}}  {p.name[:24]:<24} {p.kind:<10} {p.runtime[:24]:<24} {row_vram_label(p):>{vram_w}} {shared:>8} "
                   f"{paged:>8} {pct:>5}  {p.inside}")
        if line := numa_line(s, p):
            out.append(" " * (w + 2) + line)
    if any(p.gpu.inferred_by == "consistent" for p in shown):
        out.append(INFERRED_NOTE)
    if any(p.gpu.mapped_estimate is not None and p.gpu.shown_vram is None for p in shown):
        out.append(MAPPED_NOTE)
    if any(p.gpu.inferred_by == "order" for p in shown):
        out.append(ORDER_NOTE)
    if s.backend == "nvml":
        out.extend(dict.fromkeys(p.gpu.engine_reason for p in shown if p.gpu.engine_reason))
    for p in shown:
        note = wddm_fallback_note(p.gpu)
        if note:
            out.append(f"{p.name} ({p.pid_label}): {note}")
    if s.backend == "drm":
        for note in dict.fromkeys(drm_note(p.gpu) for p in shown if not p.host):
            if note:
                out.append(note)
    if s.process_status:
        out.append(f"DRM process scan: {s.process_status}.")
    if s.backend == "wsl" and s.wsl_split and any(not p.host and not p.gpu.attributed and p.gpu.inferred is None
                                                  for p in s.procs):
        out.append(f"Linux VRAM split: {s.wsl_split}")
    if s.backend == "wsl" and not any(not p.host for p in s.procs):
        out.append(f"{'':>{w}}  {WSL_EMPTY}")
    for p in s.procs:
        if p.handy:
            out.append("")
            if p.handy.selected_model:
                out.append(f"== {p.name} ({p.pid}) Handy selected (settings, not load proof): {p.handy.selected_model}")
            if p.handy.last_event:
                out.append(f"   last Handy event: {p.handy.last_event} {p.handy.last_model or ''} "
                           f"at {p.handy.last_event_local} (runtime-reported history, not current GPU residency)")
        if not p.llm:
            path_args = [m for m in p.detail.models if "path-arg" in m.sources]
            labels = p.detail.launch_labels()
            if path_args or labels or p.detail.vllm_pipeline_worker:
                out.append("")
                out.append(f"== {p.name} ({p.pid_label})  VRAM {row_vram_label(p)}")
                if p.detail.vllm_pipeline_worker:
                    out.append(f"   {VLLM_PIPELINE_NOTE}")
                for m in path_args:
                    out.append(f"   file: {m.store_name or m.path}  ({gb(m.size)})  evidence: {m.evidence}")
                for label in labels:
                    out.append(f"   launch arg: {label}")
            continue
        out.append("")
        out.append(f"== {p.name} ({p.pid_label})  VRAM {row_vram_label(p)}")
        for i, g in enumerate(p.llm.models):
            kind = p.llm.kind_label(i)
            ev = p.llm.files[i].evidence if i < len(p.llm.files) else ""
            out.append(f"   {kind}: {p.llm.label(i)}  [{g.arch}, {g.params_label} params, {g.quant}, {g.n_layers} layers, "
                       f"ctx_train {g.ctx_train}]  {p.llm.file_label(i)}  evidence: {ev}")
        for f in p.llm.other_files:
            kind = f", {f.kind_label}" if f.kind_label else ""
            out.append(f"   file: {f.store_name or f.path}  ({gb(f.size)}{kind})  evidence: {f.evidence}")
        for label in p.detail.launch_labels():
            out.append(f"   launch arg: {label}")
        for seg in p.llm.segments:
            out.append(f"   {gb(seg.bytes):>9}  {seg.label}{'' if seg.exact else ''}")
        if p.llm.server:
            sv = p.llm.server
            busy = "n/a" if sv.slots_busy is None else str(sv.slots_busy)
            total_slots = "n/a" if sv.slots_total is None else str(sv.slots_total)
            out.append(f"   server: {sv.kind} {sv.url} ctx={sv.n_ctx} slots={busy}/{total_slots}"
                       + (f" gen={sv.gen_tok_s:.1f} tok/s" if sv.gen_tok_s is not None and sv.kind != "vllm" else "")
                       + (" sleeping (runtime-reported)" if sv.sleeping else ""))
            if p.llm.server_source == "parent":
                out.append("   server source: parent process (API report, not worker residency)")
            if sv.kind in ("vllm", "foundry-local"):
                for m in sv.models:
                    out.append(f"   API-reported model ID: {m['name']}")
            if gauges := server_gauge_text(sv):
                out.append(f"   {gauges}")
            if rates := vllm_rate_text(sv):
                out.append(f"   {rates}")
        if offload_line := offload_text(p.llm.offload):
            out.append(f"   {offload_line}")
        if p.llm.log:
            out.append(f"   {LOG_HISTORY_LABEL}: {p.llm.log_source}")
            out.extend(f"     {log_buffer_text(record, p.detail.create_time)}" for record in p.llm.log)
        for n in p.llm.notes:
            out.append(f"   - {n}")
        if p.llm.vllm_breakdown is not None:
            out.extend(_vllm_breakdown_text(p.llm.vllm_breakdown, set(p.llm.notes)))
    out.extend(reading.text() for reading in s.vllm_endpoints)
    return "\n".join(out)


def to_json_dict(s: Snapshot, system=None, system_error: str | None = None) -> dict:
    """The --json object: to_dict plus the optional OS-reported "system" section (or why it is missing)."""
    from . import host as hostmod

    d = to_dict(s)
    if system is not None:
        d["system"] = hostmod.to_dict(system)
    elif system_error:
        d["system"] = {"error": system_error}
    return d


def dump(s: Snapshot, as_json: bool, system=None, system_error: str | None = None) -> str:
    """system: an optional host.HostSample (OS-reported system RAM/CPU); system_error: why it is missing."""
    from . import host as hostmod

    if as_json:
        return json.dumps(to_json_dict(s, system, system_error), indent=2, default=str)
    text = to_text(s)
    if system is not None:
        return text + "\n\n" + hostmod.to_text(system)
    return text + (f"\n\nSystem RAM/CPU unavailable: {system_error}" if system_error else "")
