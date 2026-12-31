"""The htop-style Textual UI."""

from __future__ import annotations

import functools
import os
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import AppConfig

from rich.console import Group
from rich.markup import escape
from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import DataTable, Footer, Markdown, Select, Static
from textual.worker import get_current_worker

from . import __version__
from .collector import BACKEND, Collector, ProcRow, Snapshot, enumerate_adapters, ordered_adapters
from .host import HostSample, HostSampler
from .grace import NumaCache
from .llm import (
    VLLM_NO_KV_POOL,
    LOG_HISTORY_LABEL,
    LlmView,
    VllmMemoryBreakdown,
    gb,
    offload_text,
    log_buffer_text,
    redact_cmdline,
    server_gauge_text,
    vllm_rate_text,
    vllm_partial_text,
    vllm_stage_text,
)
from .nvml import NvDevice, format_metric
from .procinfo import VLLM_PIPELINE_NOTE
from .recovery import LiveCollectors
from .vllm_endpoints import EndpointSampler
from .report import (DRM_RESIDENT_NOTE, MAPPED_NOTE, platform_device_line, unified_platform, WDDM_DEVICE_NOTE, WSL_EMPTY, drm_note, has_engine_counters, has_shared_counters, has_wddm_counters,
                     c2c_line, inferred_note, intel_memory_note, macos_memory_label, macos_note, numa_line, numa_note,
                     row_vram_label, vram_total_label, wddm_fallback_note, wsl_note)

# Width of the " used / total" label on the VRAM line; " 999.99 GB / 999.99 GB" is 22, so labels up to 1 TB line up.
USED_LABEL_WIDTH = 22
# Widths of the free and shared(RAM) columns after it, at their widest, so a reading going from 9 to 11 GB doesn't
# move the bar.
FREE_SLOT_WIDTH = len("   free 999.99 GB")
SHARED_SLOT_WIDTH = len("   shared(RAM) 999.99 GB")


@dataclass(frozen=True)
class VramLayout:
    """How the VRAM lines of the GPUs on screen line up (#159): the same prefix width and room for the widest tail
    any of them has, so the bar, used/total, free and shared(RAM) start in the same columns on every GPU. One GPU on
    its own gets only the room it needs."""
    prefix: int = len("VRAM ")
    free_slot: bool = False  # some GPU shows free: one without it leaves the slot blank before shared(RAM)
    tail: int = 0


def vram_prefix(s: Snapshot) -> str:
    return ("GPU mem " if unified_platform(s) or (s.backend == "metal" and macos_memory_label(s) != "VRAM")
            else "VRAM ")


def vram_tail(s: Snapshot) -> tuple[float | None, float | None]:
    """free and shared(RAM) for the end of the VRAM line; None for one that isn't shown."""
    free = s.vram_free if s.shared_is_spill or s.c2c_enabled else None
    shared = s.shared_used if s.shared_used is not None and s.shared_used > 64 << 20 else None
    return free, shared


KIND_STYLE = {
    "LLM": "bold magenta", "decision": "bold orchid", "decision?": "orchid",
    "embedding": "plum2", "speech": "light_sky_blue1", "diffusion": "orchid",
    "AI": "medium_purple1", "AI+video": "medium_purple1", "compute": "orange3", "3D/game": "green3",
    "video": "yellow", "browser": "dodger_blue2", "app": "cyan", "compositor": "grey50",
    "kernel": "grey50", "system": "grey50", "wsl-vm": "bold spring_green2", "external": "grey50",
}
SEG_STYLE = {"weights": "magenta", "kv": "dark_orange", "compute": "yellow", "runtime": "grey58", "unknown": "grey42"}


def kind_label(kind: str) -> Text:
    parts = kind.split("+")
    if len(parts) > 1 and all(p in KIND_STYLE for p in parts):
        text = Text()
        for i, p in enumerate(parts):
            if i:
                text.append("+", "grey62")
            text.append(p, KIND_STYLE[p])
        return text
    return Text(kind, style=KIND_STYLE.get(kind, ""))
SPARK = "▁▂▃▄▅▆▇█"

EXPLAIN = {
    "wsl-vm": "The WSL virtual machine as Windows sees it. Windows charges all GPU memory used by Linux processes "
              "in every WSL distro (and WSLg) to vmwp.exe, so measured VRAM is the exact total. The split across "
              "Linux processes is not exposed.",
    "compositor": "Desktop Window Manager: its own back buffers and the composed image for each monitor. "
                  "Windows' 'Dedicated Usage' counter shows dwm as huge (it counts every app surface it can see); "
                  "this tool prefers Local Usage for attribution. The adapter counter is the total; "
                  "per-process samples can overlap or differ in timing.",
    "kernel": "Driver/kernel-owned allocations: paging buffers, display scan-out, firmware, scheduler state.",
    "system": "Session/system process holding display and cursor surfaces.",
    "browser": "Chromium GPU process: page tiles, images, video frames, canvas, WebGL/WebGPU buffers. "
               "Deeper: edge://gpu, or DevTools > Performance with the GPU track.",
    "3D/game": "Textures, meshes, render targets and descriptor heaps. Windows only sees opaque allocations; "
               "per-resource names need a graphics debugger (PIX on Windows, NVIDIA Nsight Graphics).",
    "video": "Decoded/encoded video frames and codec surfaces (NVIDIA NVDEC/ENC)",
    "compute": "Compute allocations are opaque to the OS. Runtime-specific profilers can provide more detail (CUDA: cudaMalloc with Nsight Systems).",
    "diffusion": "Model components are identified from launch arguments; GPU allocations cannot be split by component.",
    "AI": "ML runtime allocations (tensors, workspaces). PyTorch: torch.cuda.memory_summary(); "
          "ONNX Runtime/DirectML pools are opaque from outside.",
    "AI+video": "Loads an ML runtime and is decoding or encoding video right now (for example a call app's "
                "background blur). Memory holds both ML allocations and video frames; they cannot be split from outside.",
    "app": "UI surfaces: swap chains, window back-buffers, cached bitmaps/glyphs.",
}

# Linux and macOS compositors: the EXPLAIN wording above describes Windows counters (dwm, Dedicated/Local Usage, PIX).
EXPLAIN_NON_WINDOWS = {
    "compositor": "Display compositor: its own back buffers and the composed image for each monitor. "
                  "App windows reach it as shared buffers, so its numbers and the apps' can overlap or be unknown.",
    "3D/game": "Textures, meshes and render targets. The OS only sees opaque buffers; "
               "per-resource names need a graphics debugger (RenderDoc, or Xcode's Metal debugger on macOS).",
}


def explain(r: ProcRow) -> str:
    """The kind's one-paragraph explanation, in the wording that fits the OS the process runs on."""
    if r.detail.vllm_pipeline_worker:
        return VLLM_PIPELINE_NOTE
    on_windows = BACKEND == "wddm" or r.origin == "windows"
    if not on_windows and r.kind in EXPLAIN_NON_WINDOWS:
        return EXPLAIN_NON_WINDOWS[r.kind]
    return EXPLAIN.get(r.kind, "")


HELP_MD = """\
# What can be known about GPU memory?

Press **m** (or click **Slim/Full** in the footer) to switch between full diagnostics
and slim monitoring. Slim hides hardware identifiers and secondary telemetry details;
live readings, charts, processes, inspection, and provenance/availability warnings stay visible.
This display-only choice applies to all GPUs and resets to full when the app restarts.

| Layer | Source | Works for |
|---|---|---|
| **Device** telemetry | NVML, AMD ADL, optional AMD SMI, Intel WDDM activity on Windows; amdgpu or Intel (i915) sysfs on Linux | availability varies by GPU and driver |
| **Per-process** VRAM, shared RAM, per-engine load | Windows GPU counters (dxgkrnl); DRM fdinfo for amdgpu or Intel (i915) on Linux | workloads visible to WDDM, matched MCDM or DRM |
| **Which runtime** (CUDA, HIP, Vulkan, D3D12, ggml, ONNX, PyTorch...) | DLLs mapped in the process | everything |
| **Which model file** | memory-mapped files + command line | llama.cpp, stable-diffusion.cpp, LM Studio, Ollama |
| **Model name & kind** (LLM, decision, embedding, speech) | GGUF header, Ollama/LM Studio/Hugging Face stores, local server APIs | GGUF family |
| **Weights / KV cache / compute** split | GGUF header math, llama.cpp/Ollama logs, local server APIs | GGUF/llama.cpp family |
| Per-texture / per-buffer names | needs a debugger (PIX, Nsight) attached to the app | games, 3D apps |

**Evidence** shows how a model was identified: `api` (the runtime says it is loaded), `mapped`
(Windows shows the file mapped into the process right now), `cmdline` (a recognized model flag),
`path-arg` (a model-like file passed at launch; not proven loaded), `installed` (an app-folder candidate).
Two of `api`, `mapped`, and `cmdline`, including `api` or `mapped`, are shown as *confirmed*.
`path-arg` alone does not identify a runtime or produce weights/KV estimates.

**Local workloads only:** inference, decision models, vision, speech, training, graphics and video.
Cloud-hosted models are outside this monitor's scope. DLLs identify runtimes, not models or tasks.
`decision?` / *likely decision model (name)* is a filename or model-folder hint when a specific
GGUF kind is missing. It does not confirm the kind, GPU residency, or execution. Installed
candidates remain unproven; engine activity is measured per process, not per model.

**Linux / WSL:** on native Linux, per-process VRAM and SM/encoder/decoder load come from NVML
(no shared-memory or commit counters exist there, so those columns stay blank). On **Grace Hopper
and Grace Blackwell** systems where NVML confirms NVLink-C2C, the device panel shows CPU NUMA
capacities (and the selected GPU's HBM NUMA node when online in sysfs), and the inspector shows
each local process's resident `/proc/<pid>/numa_maps` placement without adding CPU RAM or mapped
HBM to VRAM or spill. **AMD GPUs on Linux**
(`amdgpu`) use sysfs for the device and DRM fdinfo (`/proc/<pid>/fdinfo`) per process: VRAM,
GTT (GPU memory in system RAM, shown as Shared), and gfx/compute/video engine time (`n/a` for a new client's
first sample and for ROCm/HIP processes: their compute runs on `/dev/kfd` queues the kernel doesn't time per
process). VRAM and Shared are charged to a process only when its DRM clients are provably private: one holder,
opened through a render node, and no shared buffers. Otherwise they show `n/a` and the bytes stay unattributed;
the inspector still shows the resident bytes it can reach (shared buffers included, so not added up). **Intel GPUs
on Linux** (`i915`) take the same path: sysfs for the device (actual GT clock, throttle reasons), fdinfo for engine load and, on a discrete Arc, local-memory
VRAM. On an integrated GPU a provably private client's system memory is its GPU memory in the VRAM column (Shared stays
`N/A`: system memory is its memory there); shared clients show `n/a`, with the resident bytes still in the inspector.
`xe` cards are detected but their per-process fdinfo isn't
decoded yet (rows show `n/a`). With no device-wide memory counter, an Intel card's VRAM used is a sum over the processes
it can inspect (local memory on a discrete card, system memory on an integrated GPU; shared buffers can be counted twice; kernel-owned memory and uninspectable processes are missing), its total is
the size of the card's local-memory PCI window (an estimate; unknown on an integrated GPU), and free memory is not shown.
**ARM Mali** (`panfrost`/`panthor`) uses DRM fdinfo too: provably private resident system RAM is shown in
the VRAM column, not dedicated VRAM; Shared/Paged and device-wide memory/load stay unavailable.
Engine timing requires kernel support and administrator-enabled profiling; the monitor never enables it.
Proprietary `/dev/mali*` and `lima` drivers are not supported. Mali hardware is not yet validated.
**Apple silicon on Asahi Linux** (`asahi`) is detected, and processes holding the GPU are listed, but the driver
publishes no DRM fdinfo: per-process GPU% and device-wide memory/load stay unavailable, and memory is a `~`
estimate of the GPU buffers each process has mapped (never summed). Clock shows the devicetree maximum;
temperature and power need the SMC's GPU sensors in the devicetree.
Only processes you can inspect are
listed, and the header says how many it couldn't; run with `sudo` to see other users'. Under **WSL**, Windows
charges all Linux GPU memory to the VM (`vmwp.exe`), so VRAM and load are device-wide only; rows
are Linux processes with `/dev/dxg` open and show `n/a` rather than a made-up share. When WSL
interop is enabled, the Windows host's counters are read through `powershell.exe`: **WSL VM**
(`vmwp.exe`) shows the exact total of Linux GPU memory when its VRAM counter is available, and
Windows apps appear as `W:<pid>` rows. `--no-host` turns this off. Linux rows get their VRAM by
matching the VM's GPU contexts (newest first) to Linux processes: `*` when candidates agree on the
size, `?` for a heuristic owner.
Cached foreign sizes only help rank guesses; they never prove ownership across runs.

**Why does nvidia-smi say N/A?** GeForce cards on Windows run in *WDDM* mode: Windows, not the
NVIDIA driver, owns video memory, so NVML can't attribute it to processes. The Windows counters can.

**dwm.exe looks huge elsewhere?** Windows' per-process "Dedicated Usage" counts every surface a
process can *see*, so dwm can show nearly the whole card. VRAM here is what's charged to each
process ("Local Usage" when available). The adapter counter is the total, not the sum of rows.

**Shared** = GPU-accessible system RAM. This can include pinned host buffers or intentional
allocations, not just overflow. Large usage under VRAM pressure can indicate fallback;
the counter alone does not prove it. An LLM's Shared turns red only when its GPU has less
than 10% of its VRAM free, or free VRAM is unknown. On Windows and WSL2, confirmed NVLink-C2C
suppresses this warning. Shared CPU RAM stays separate from local VRAM.

**PAGED** on Windows is max(Total Committed - Local Usage - Non Local Usage, 0), an estimate of
non-resident committed memory, not a measured eviction count or proof of pagefile activity.
On macOS the same column is footprint's swapped bytes in graphics categories: compressed graphics
memory, measured on its own and kept out of the VRAM column.

**Inside** labels are inferred from runtimes and files. Log sizes describe allocated buffers,
not necessarily current residency. A game's textures cannot be enumerated here.

**GPU%** = busiest engine (like Task Manager). On GeForce/WDDM, CUDA kernels are usually reported
on the **3D** engine. AMD device GPU charts show graphics-engine activity, which is not
necessarily equivalent to NVML GPU utilization. Vulkan does not expose another process's HIP internals.

**System panel, RAM and CPU% columns** are reported by the OS (`NtQuerySystemInformation` on Windows,
psutil elsewhere), not by the GPU. RAM is a process's working set, shared pages included, so rows can add up
to more than the machine uses; CPU% is its share of the whole machine, like Task Manager. This is system memory:
it is never GPU bytes and never added to a GPU total. `n/a` means the OS wouldn't say (or it is a Windows-side
row seen from WSL); `…` means one more sample is needed. Inside WSL they describe the Linux VM.
`--no-system` hides them.

Keys: `↑/↓` select · `s` sort or click a column label to sort and reverse · `c` chart · `a` show all · `m` slim/full · `l` layout · `p` pause · `?` this help · `q` quit

Press **l** (or click **Layout** in the footer) to cycle the vertical order of the three main panels
(`1` Dashboard, `2` Process list, `3` Inspector) across four layouts:
`(1,2,3) → (1,3,2) → (3,1,2) → (3,2,1) → (1,2,3)`. The footer stays pinned at the bottom and the
current selection and focus are preserved.

**vLLM Memory Breakdown (Inspector):** The unified VRAM bar shows non-overlapping composition
(`Model Weights [Init profile]`, `Activation Peak Budget`, `KV Cache Used`, `KV Cache Unused`,
and `Other/Unattributed [NVML diff, derived]`); `Activation Peak` (`[Init peak, NOT current]`)
is labeled separately from live activations and `Activation Current` stays
`N/A [requires instrumentation]`, while `Active Requests KV` stays `N/A [requires instrumentation]`.
Stale init logs are flagged and withheld from the VRAM bar.

All eight trend charts are visible by default. They stack in narrow terminals and
share rows when there is room. Click the **Charts** dropdown to show all charts or
one metric; `c` cycles the same choices. A blank sample means no reading; zero is
drawn at the baseline. Percentage charts use 0–100%, temperature uses 0–120°C,
and the power and clock scales are shown below the charts. In short terminals,
scroll the dashboard or inspector without losing the process list.
"""


def spark(values, width: int = 30, top: float = 100.0) -> str:
    vals = list(values)[-width:]
    return "".join(
        SPARK[min(max(int(v / top * (len(SPARK) - 1) + 0.5), 0), len(SPARK) - 1)]
        if v is not None else " "
        for v in vals
    )


def stacked_bar(parts: list[tuple[float, str]], total: float, width: int) -> Text:
    t = Text()
    used = 0
    for value, style in parts:
        n = int(round(value / total * width)) if total else 0
        n = min(n, width - used)
        if n > 0:
            t.append("█" * n, style=style)
            used += n
    t.append("░" * (width - used), style="grey27")
    return t


class HelpScreen(ModalScreen):
    BINDINGS = [Binding("escape,q,question_mark", "app.pop_screen", "Close")]
    DEFAULT_CSS = """
    HelpScreen { align: center middle; }
    HelpScreen > VerticalScroll { width: 140; max-width: 95%; height: 85%; border: thick $accent; background: $surface; padding: 1 2; }
    """

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Markdown(HELP_MD)


METAL_CHARTS = ("GPU", "VRAM")

PANE_LAYOUTS: tuple[tuple[str, str, str], ...] = (
    ("dashboard", "procs", "inspector"),
    ("dashboard", "inspector", "procs"),
    ("inspector", "dashboard", "procs"),
    ("inspector", "procs", "dashboard"),
)
PANE_LAYOUT_LABELS: tuple[str, ...] = ("1,2,3", "1,3,2", "3,1,2", "3,2,1")


def _short_ts(ts: str | None) -> str | None:
    if not ts:
        return None
    s = ts.replace("+00:00", "Z")
    if "." in s and ("Z" in s or "+" in s or "-" in s[10:]):
        head, _, tail = s.partition(".")
        tz_pos = next((i for i, ch in enumerate(tail) if ch in "Z+-"), None)
        s = head + (tail[tz_pos:] if tz_pos is not None else "")
    return s


def _unified_ram_total(snap: Snapshot, host: HostSample | None = None) -> int | None:
    """Return OS unified RAM capacity when device VRAM total is unsupported (e.g. NVIDIA GB10)."""
    if snap.vram_total:
        return None
    if host is not None and host.ram_total > 0:
        return int(host.ram_total)
    return None


def _compact_inside(text: str) -> str:
    """Keep process-table 'What's inside' concise so long model IDs stay visible."""
    if text.startswith("reported (config API): "):
        return "config: " + text[len("reported (config API): "):]
    if text.startswith("reported (API): "):
        return "API: " + text[len("reported (API): "):]
    return text


def render_vllm_breakdown(
    bd: VllmMemoryBreakdown,
    v: LlmView,
    width: int,
    *,
    unified_ram_total: int | None = None,
) -> list[Text]:
    """Render Strategy B vLLM Memory Breakdown as Rich Text lines."""
    lines: list[Text] = []

    # Header
    header = Text("vLLM Memory Breakdown", style="bold magenta")
    if bd.endpoint_name and bd.endpoint_url:
        header.append(f"  {bd.endpoint_name} ({bd.endpoint_url})", style="cyan")
    elif bd.endpoint_name or bd.endpoint_url:
        header.append(f"  {bd.endpoint_name or bd.endpoint_url}", style="cyan")
    if bd.match_source:
        header.append(f"  [{bd.match_source}]", style="grey62")
    if bd.stale:
        header.append("  [STALE]", style="bold yellow")
    lines.append(header)

    # Process / Device VRAM total line
    if bd.total_vram_used_bytes is not None:
        vram_line = Text("Process VRAM           ", style="bold")
        if bd.total_vram_capacity_bytes:
            vram_line.append(f"{gb(bd.total_vram_used_bytes)} / {gb(bd.total_vram_capacity_bytes)}", style="bold")
            vram_line.append("  [NVML]", style="grey62")
        elif unified_ram_total:
            vram_line.append(f"{gb(bd.total_vram_used_bytes)} / {gb(unified_ram_total)}", style="bold")
            vram_line.append("  [NVML / OS unified RAM]", style="grey62")
        else:
            vram_line.append(gb(bd.total_vram_used_bytes), style="bold")
            vram_line.append("  [NVML]", style="grey62")
        if bd.device_vram_used_bytes is not None and bd.device_vram_used_bytes != bd.total_vram_used_bytes:
            vram_line.append(f"  (device {gb(bd.device_vram_used_bytes)})", style="grey62")
        lines.append(vram_line)
    else:
        vram_line = Text("Process VRAM           ", style="bold")
        vram_line.append("N/A", style="grey62")
        vram_line.append("  [unattributed]", style="grey62")
        lines.append(vram_line)
        if bd.device_vram_used_bytes is not None:
            dev_line = Text("Device VRAM            ", style="grey70")
            if bd.total_vram_capacity_bytes:
                dev_line.append(f"{gb(bd.device_vram_used_bytes)} / {gb(bd.total_vram_capacity_bytes)}")
            else:
                dev_line.append(gb(bd.device_vram_used_bytes))
            dev_line.append("  [NVML device-wide]", style="grey62")
            lines.append(dev_line)

    # Bar 1: Full-diagnostics-style visual stacked VRAM bar
    # Splits KV Allocated into KV Used + KV Unused (sum == KV Allocated, zero double-counting).
    # Renders from init profile + /metrics even when per-process VRAM is unattributed (e.g., WSL2).
    bar1_width = max(min(width - 28, 76), 16)
    if bd.stale:
        lines.append(Text("VRAM Composition: withheld (init log stale; excluded from VRAM segments)", style="yellow"))
    else:
        bar1_parts: list[tuple[int, str, str]] = []
        if bd.weights_bytes:
            bar1_parts.append((bd.weights_bytes, "dodger_blue2", "Model Weights"))
        if bd.activation_peak_bytes:
            bar1_parts.append((bd.activation_peak_bytes, "#60afff", "Activation Peak Budget"))
        if bd.kv_allocated_bytes:
            if bd.kv_pool_occupied_bytes is not None and bd.kv_pool_available_bytes is not None:
                if bd.kv_pool_occupied_bytes > 0:
                    bar1_parts.append((bd.kv_pool_occupied_bytes, "spring_green3", "KV Cache Used"))
                if bd.kv_pool_available_bytes > 0:
                    bar1_parts.append((bd.kv_pool_available_bytes, "#8e6202", "KV Cache Unused"))
            else:
                bar1_parts.append((bd.kv_allocated_bytes, "#8e6202", "KV Cache Pool"))
        if bd.other_runtime_bytes is not None:
            # Subtract activation_peak from NVML diff only for visual non-overlap in the stacked bar
            other_vis = max(0, bd.other_runtime_bytes - (bd.activation_peak_bytes or 0))
            if other_vis > 0:
                complete = bd.stages_total == bd.weights_stages_reported == bd.kv_stages_reported
                bar1_parts.append((other_vis, "grey58", "Other / Runtime" if complete else "Other / Unattributed"))
        elif bd.cuda_graph_bytes:
            bar1_parts.append((bd.cuda_graph_bytes, "grey58", "CUDA Graph"))

        if bar1_parts:
            profile_sum = sum(size for size, _, _ in bar1_parts)
            if bd.total_vram_used_bytes is not None and bd.total_vram_used_bytes > 0:
                bar1_total = max(bd.total_vram_used_bytes, profile_sum, 1)
                if bd.total_vram_capacity_bytes:
                    bar1_suffix = f" {gb(bd.total_vram_used_bytes)} / {gb(bd.total_vram_capacity_bytes)}"
                elif unified_ram_total:
                    bar1_suffix = f" {gb(bd.total_vram_used_bytes)} / {gb(unified_ram_total)} (unified)"
                else:
                    bar1_suffix = f" {gb(bd.total_vram_used_bytes)}"
            elif bd.total_vram_capacity_bytes and bd.total_vram_capacity_bytes > 0:
                bar1_total = max(bd.total_vram_capacity_bytes, profile_sum, 1)
                dev_note = f"  (device {gb(bd.device_vram_used_bytes)})" if bd.device_vram_used_bytes is not None else ""
                bar1_suffix = f" {gb(profile_sum)} profile / {gb(bd.total_vram_capacity_bytes)} GPU{dev_note}"
            else:
                bar1_total = max(profile_sum, 1)
                bar1_suffix = f" {gb(profile_sum)} profile"
            bar1 = Text("VRAM ")
            bar1.append_text(stacked_bar([(size, style) for size, style, _ in bar1_parts], bar1_total, bar1_width))
            bar1.append(bar1_suffix, style="bold")
            lines.append(bar1)
            legend = Text("     ")
            for size, style, lbl in bar1_parts:
                legend.append("■ ", style=style)
                legend.append(f"{lbl} {gb(size)}  ")
            lines.append(legend)
        else:
            non_overlap = [x for x in v.segments if x.kind in ("weights", "kv", "runtime", "unknown")]
            if non_overlap:
                seg_sum = sum(x.bytes for x in non_overlap)
                used_val = bd.total_vram_used_bytes or seg_sum
                cap_val = bd.total_vram_capacity_bytes or unified_ram_total
                bar1_total = max(cap_val or 0, used_val, seg_sum, 1)
                fb_styles = [
                    "medium_purple3" if x.kind == "unknown" else SEG_STYLE[x.kind]
                    for x in non_overlap
                ]
                bar1 = Text("VRAM ")
                bar1.append_text(stacked_bar(
                    [(x.bytes, st) for x, st in zip(non_overlap, fb_styles)],
                    bar1_total,
                    bar1_width,
                ))
                if bd.total_vram_capacity_bytes:
                    bar1.append(f" {gb(used_val)} / {gb(bd.total_vram_capacity_bytes)}", style="bold")
                elif unified_ram_total:
                    bar1.append(f" {gb(used_val)} / {gb(unified_ram_total)} (unified)", style="bold")
                else:
                    bar1.append(f" {gb(used_val)}", style="bold")
                lines.append(bar1)
                legend = Text("     ")
                for x, st in zip(non_overlap, fb_styles):
                    legend.append("■ ", style=st)
                    legend.append(f"{x.label} {gb(x.bytes)}", style="bold" if x.exact else "")
                    legend.append("  ")
                lines.append(legend)
            else:
                lines.append(Text("VRAM Composition: N/A  [init log / process VRAM unavailable]", style="grey62"))

    # Bar 1 breakdown rows (color-swatched to match the stacked bar above)
    w_line = Text()
    w_line.append("  ■ ", style="dodger_blue2" if bd.weights_bytes is not None and not bd.stale else "grey50")
    w_line.append("Model Weights          ")
    if bd.weights_bytes is not None:
        tag = "[Init profile, STALE]" if bd.stale else "[Init profile]"
        w_line.append(f"{gb(bd.weights_bytes):>10}", style="yellow" if bd.stale else "bold dodger_blue2")
        w_line.append(f"  {tag}", style="yellow" if bd.stale else "grey62")
        w_line.append(vllm_partial_text(bd.weights_stages_reported, bd.stages_total), style="yellow")
    else:
        w_line.append(f"{'N/A':>10}", style="grey62")
        w_line.append("  [init log unavailable]", style="grey62")
    lines.append(w_line)

    act_peak_line = Text()
    act_peak_line.append("  ■ ", style="#60afff" if bd.activation_peak_bytes is not None and not bd.stale else "grey50")
    act_peak_line.append("Activation Peak        ")
    if bd.activation_peak_bytes is not None:
        act_tag = "[Init peak, NOT current, STALE]" if bd.stale else "[Init peak, NOT current]"
        act_peak_line.append(f"{gb(bd.activation_peak_bytes):>10}", style="yellow" if bd.stale else "bold #60afff")
        act_peak_line.append(f"  {act_tag}", style="yellow" if bd.stale else "grey62")
    else:
        act_peak_line.append(f"{'N/A':>10}", style="grey62")
        act_peak_line.append("  [init DEBUG log unavailable]", style="grey62")
    lines.append(act_peak_line)

    kv_used_line = Text()
    kv_used_line.append("  ■ ", style="spring_green3" if bd.kv_pool_occupied_bytes is not None else "grey50")
    kv_used_line.append("KV Cache Used          ")
    if bd.kv_pool_occupied_bytes is not None and bd.kv_pool_usage_ratio is not None:
        kv_used_line.append(f"{gb(bd.kv_pool_occupied_bytes):>10}", style="bold spring_green3")
        kv_used_line.append(f"  ({bd.kv_pool_usage_ratio * 100:.1f}%)  [derived; includes prefix cache]", style="grey62")
    elif bd.kv_pool_usage_ratio is not None:
        kv_used_line.append(f"{'N/A':>10}", style="grey62")
        kv_used_line.append(f"  ({bd.kv_pool_usage_ratio * 100:.1f}% of unknown pool)  [metrics ratio only]", style="grey62")
    else:
        kv_used_line.append(f"{'N/A':>10}", style="grey62")
        reason = "a stage's KV allocation or usage is unknown" if bd.stages else "metrics unavailable"
        if bd.kv_pool_absent:
            reason = VLLM_NO_KV_POOL
        kv_used_line.append(f"  [{reason}]", style="grey62")
    lines.append(kv_used_line)

    kv_unused_line = Text()
    kv_unused_line.append("  ■ ", style="#8e6202" if bd.kv_pool_available_bytes is not None else "grey50")
    kv_unused_line.append("KV Cache Unused        ")
    if bd.kv_pool_available_bytes is not None:
        kv_unused_line.append(f"{gb(bd.kv_pool_available_bytes):>10}", style="bold #8e6202")
        kv_unused_line.append("  [derived]", style="grey62")
    else:
        kv_unused_line.append(f"{'N/A':>10}", style="grey62")
        reason = VLLM_NO_KV_POOL if bd.kv_pool_absent else "init log / metrics unavailable"
        kv_unused_line.append(f"  [{reason}]", style="grey62")
    lines.append(kv_unused_line)

    kv_src = bd.data_sources.get("kv_allocated_bytes", "")
    kv_from_init = kv_src.startswith("init_log:")
    kv_line = Text("    KV Cache Allocated     ")
    if bd.kv_allocated_bytes is not None:
        if kv_from_init:
            kv_tag = "[Init profile, STALE]" if bd.stale else "[Init profile]"
        elif "cache_config_info" in kv_src:
            kv_tag = "[Engine config]"
        else:
            kv_tag = f"[{bd.measurement_confidence.get('kv_allocated_bytes', 'init_profile')}]"
        kv_stale = bd.stale and kv_from_init
        kv_line.append(f"{gb(bd.kv_allocated_bytes):>10}", style="yellow" if kv_stale else "bold")
        kv_line.append(f"  {kv_tag}", style="yellow" if kv_stale else "grey62")
        kv_line.append(vllm_partial_text(bd.kv_stages_reported, bd.stages_total), style="yellow")
    else:
        kv_line.append(f"{'N/A':>10}", style="grey62")
        reason = VLLM_NO_KV_POOL if bd.kv_pool_absent else "init log / engine config unavailable"
        kv_line.append(f"  [{reason}]", style="grey62")
    lines.append(kv_line)

    oth_line = Text()
    oth_line.append("  ■ ", style="grey58" if (bd.other_runtime_bytes is not None or bd.cuda_graph_bytes is not None) else "grey50")
    oth_line.append("Other/Unattributed     ")
    if bd.other_runtime_bytes is not None:
        oth_line.append(f"{gb(bd.other_runtime_bytes):>10}", style="grey70")
        oth_line.append("  [NVML diff, derived]", style="grey62")
    else:
        oth_line.append(f"{'N/A':>10}", style="grey62")
        oth_line.append("  [requires reconciliation]", style="grey62")
    lines.append(oth_line)

    if bd.cuda_graph_bytes is not None:
        cg_line = Text("    CUDA Graph             ")
        cg_tag = "[Init profile, STALE]" if bd.stale else "[Init profile]"
        cg_line.append(f"{gb(bd.cuda_graph_bytes):>10}", style="yellow" if bd.stale else "grey70")
        cg_line.append(f"  {cg_tag}", style="yellow" if bd.stale else "grey62")
        lines.append(cg_line)

    act_cur_line = Text("    Activation Current     ")
    if bd.activation_current_bytes is not None:
        act_cur_line.append(f"{gb(bd.activation_current_bytes):>10}", style="yellow")
        act_cur_line.append(f"  [{bd.measurement_confidence.get('activation_current_bytes', 'measured')}]", style="grey62")
    else:
        act_cur_line.append(f"{'N/A':>10}", style="grey62")
        act_cur_line.append("  [requires instrumentation]", style="grey62")
    lines.append(act_cur_line)

    kv_act_line = Text("  Active Requests KV     ")
    if bd.kv_active_request_bytes is not None:
        kv_act_line.append(f"{gb(bd.kv_active_request_bytes):>10}", style="spring_green3")
    else:
        kv_act_line.append(f"{'N/A':>10}", style="grey62")
        kv_act_line.append("  [requires instrumentation]", style="grey62")
    lines.append(kv_act_line)

    run_s = str(bd.running_requests) if bd.running_requests is not None else "N/A"
    wait_s = str(bd.waiting_requests) if bd.waiting_requests is not None else "N/A"
    rw_line = Text("  Running / Waiting      ")
    rw_line.append(f"{f'{run_s} / {wait_s}':>10}", style="bold" if (bd.running_requests is not None or bd.waiting_requests is not None) else "grey62")
    lines.append(rw_line)
    lines.extend(Text(f"    {vllm_stage_text(stage)}", style="grey70") for stage in bd.stages)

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
        lines.append(Text("  KV config: " + " · ".join(meta_parts), style="grey62"))

    # Provenance: active sources & timestamps (never emits literal "vLLM /metrics")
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
    sources_text = " + ".join(active_sources) if active_sources else "none (unavailable)"
    lines.append(Text(f"Sources: {sources_text}", style="grey62"))

    ts_parts: list[str] = []
    nvml_ts = _short_ts(bd.measurement_timestamps.get("total_vram_used_bytes") or bd.measurement_timestamps.get("device_vram_used_bytes"))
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
        lines.append(Text("Timestamps: " + " · ".join(ts_parts), style="grey50"))

    if bd.stale:
        reason = bd.stale_reason or "init log does not match current process"
        lines.append(Text(f"! STALE init log: {reason}", style="bold yellow"))

    seen_notes = set(v.notes)
    for note in bd.notes:
        if note and note not in seen_notes:
            seen_notes.add(note)
            style = "yellow" if ("mismatch" in note.lower() or "stale" in note.lower()) else "grey70"
            lines.append(Text(f"• {note}", style=style))

    return lines


def _text_sort(value: str, row: ProcRow) -> tuple[bool, str, str, int]:
    """Case-insensitive text order; blank/unknown text stays last, like unknown counters."""
    text = value.strip().casefold()
    return (not text, text, row.name.casefold(), row.pid)


def _counter_sort(value: float | None) -> tuple[bool, float]:
    return (value is None, -value if value is not None else 0)


def _paged_sort(row: ProcRow, snap: Snapshot) -> tuple[bool, float]:
    if snap.backend == "metal":
        return _counter_sort(row.gpu.graphics_swapped if row.gpu.attributed else None)
    known = has_wddm_counters(snap, row) and row.gpu.paged_available
    return _counter_sort(row.gpu.paged_out if known else None)


def _engine_sort(row: ProcRow, snap: Snapshot, *names: str) -> tuple[bool, float, str, int]:
    """Descending engine load; rows without engine counters rank last, never as a measured zero."""
    if snap.backend == "metal" or not has_engine_counters(snap, row):
        return (True, 0.0, row.name.casefold(), row.pid)
    load = sum(row.gpu.engines.get(name, 0.0) for name in names)
    return (False, -load, row.name.casefold(), row.pid)


class GpuTaskManager(App):
    TITLE = "gputaskman"
    CSS = """
    Screen { layout: vertical; }
    #dashboard { height: auto; max-height: 45%; }
    #system { height: auto; border: round $success; padding: 0 1; }
    #device { height: auto; border: round $accent; padding: 0 1; }
    #history { height: auto; border: round $secondary; padding: 0 1; }
    #chart-controls { height: 1; }
    #chart-label { width: 8; text-style: bold; }
    #chart-mode { width: 24; }
    #chart-mode SelectOverlay { border: solid $accent; padding: 0 1; }
    #chart-hint { width: 1fr; color: $text-muted; }
    #charts { height: auto; }
    #chart-note { height: auto; color: $text-muted; }
    #procs { height: 1fr; min-height: 4; }
    #inspector { height: auto; max-height: 36%; overflow-y: auto; border: round $secondary; padding: 0 1; }
    """
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("s", "cycle_sort", "Sort"),
        Binding("c", "cycle_chart", "Chart"),
        Binding("a", "toggle_all", "All/Top"),
        Binding("m", "toggle_monitoring", "Slim/Full"),
        Binding("l", "cycle_layout", "Layout"),
        Binding("p", "pause", "Pause"),
        Binding("question_mark", "help", "Explain"),
    ]
    # Starting at VRAM, left to right across the table's columns, wrapping back to PID then VRAM.
    # The first item of each key marks missing readings independently of sort direction.
    SORTS = [("VRAM", lambda r, s=None: _counter_sort(r.gpu.shown_vram)),
             ("Shared", lambda r, s: _counter_sort(r.gpu.shared if has_shared_counters(s, r) else None)),
             ("paged", _paged_sort),
             ("GPU%", lambda r, s: _counter_sort(r.gpu.gpu_pct if has_engine_counters(s, r) else None)),
             ("3D", lambda r, s: _engine_sort(r, s, "3d", "compute")),
             ("Copy", lambda r, s: _engine_sort(r, s, "copy")),
             ("Video", lambda r, s: _engine_sort(r, s, "decode", "encode", "video")),
             ("RAM", lambda r, s: _counter_sort(r.ram)),
             ("CPU%", lambda r, s: _counter_sort(r.cpu)),
             ("inside", lambda r, s: _text_sort(r.inside, r)),
             ("GPU", lambda r, s: (r.gpu_index is None or (s.backend == "wsl" and not r.host),
                                   r.gpu_index, r.name.casefold(), r.pid)),
             ("PID", lambda r, s: (False, r.pid, r.kind.casefold(), r.name.casefold())),
             ("name", lambda r, s: _text_sort(r.name, r)),
             ("Kind", lambda r, s: _text_sort(r.kind, r)),
             ("Runtime", lambda r, s: _text_sort(" ".join(r.detail.runtimes[:3]), r))]
    # Which column each sort key orders (the sort lambdas above already set the direction).
    SORT_COLUMNS = {"VRAM": "VRAM", "Shared": "Shared", "paged": "Paged", "GPU%": "GPU%",
                    "3D": "3D", "Copy": "Copy", "Video": "Video", "RAM": "RAM", "CPU%": "CPU%",
                    "inside": "What's inside", "GPU": "GPU", "PID": "PID", "name": "Process",
                    "Kind": "Kind", "Runtime": "Runtime"}
    CHART_COLORS = {
        "GPU": "#4ade80",
        "SM clock": "#fb923c",
        "VRAM": "#60a5fa",
        "Mem activity": "#a78bfa",
        "Temperature": "#ef4444",
        "Power": "#facc15",
        "Encoder": "#e2e8f0",
        "Decoder": "#22d3ee",
    }
    CHARTS = tuple(CHART_COLORS)

    def __init__(self, gpu_index: int | None = None, interval: float = 1.0, host: bool = True,
                 system: bool = True, config: AppConfig | None = None,
                 vllm_endpoints: EndpointSampler | None = None) -> None:
        super().__init__()
        self.config = config
        self.system = system
        self.vllm_endpoints = vllm_endpoints
        self.host_sample: HostSample | None = None
        self.host_error: str | None = None
        self._sampler: HostSampler | None = None
        self.hist_cpu: deque = deque(maxlen=60)
        self.hist_ram: deque = deque(maxlen=60)
        self.gpu_index = gpu_index
        self.interval = interval
        self.host = host
        self.snap: Snapshot | None = None
        self.snapshots: list[Snapshot] = []
        self.sorts = self._visible_sorts()
        self._histories: dict[int, dict[str, deque]] = {}
        self._row_snapshots: dict[str, Snapshot] = {}
        self.selected_key: str | None = None  # ProcRow.key: Linux and Windows host PIDs can collide
        self.sort_idx = 0
        self.sort_reverse = False
        self._shown_sort: str | None = None
        self.show_all = False
        self.paused = False
        self.monitoring = False
        self.layout_idx = 0
        self.hist_util: deque = deque(maxlen=60)
        self.hist_clock: deque = deque(maxlen=60)
        self.hist_bw: deque = deque(maxlen=60)
        self.hist_vram: deque = deque(maxlen=60)
        self.hist_temp: deque = deque(maxlen=60)
        self.hist_power: deque = deque(maxlen=60)
        self.hist_enc: deque = deque(maxlen=60)
        self.hist_dec: deque = deque(maxlen=60)
        self.chart_idx = -1
        self._auto_selected = False

    @property
    def selected_pid(self) -> int | None:
        """PID of the selected local process; None for Windows (W:) and host-PID (H:) rows."""
        key = self.selected_key
        pid = key.rsplit(":", 1)[-1] if key else ""
        return int(pid) if pid.isdigit() else None

    @selected_pid.setter
    def selected_pid(self, pid: int | None) -> None:
        self.selected_key = None if pid is None else str(pid)

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="dashboard"):
            yield Static("Sampling GPU counters...", id="device")
            if self.system:
                yield Static("Sampling RAM and CPU...", id="system")
            with Vertical(id="history"):
                with Horizontal(id="chart-controls"):
                    yield Static("Charts", id="chart-label")
                    yield Select(
                        [("All charts", -1), *((self.CHARTS[index], index) for index in self.available_charts)],
                        value=-1, allow_blank=False, compact=True, id="chart-mode",
                    )
                    yield Static("Click to choose · c cycles", id="chart-hint")
                yield Static(id="charts")
                yield Static(id="chart-note")
        table = DataTable(id="procs", cursor_type="row", zebra_stripes=True)
        yield table
        yield Static("", id="inspector")
        yield Footer()

    def on_mount(self) -> None:
        t = self.query_one("#procs", DataTable)
        self._set_columns(t, self.sorts[self.sort_idx][0])
        self.query_one("#device", Static).border_subtitle = f"v{__version__}"
        self.query_one("#inspector", Static).border_subtitle = f"layout: {self.layout_label} (l)"
        t.focus()
        self.poll()

    def _table_columns(self) -> list[str]:
        cols = ["PID", "Process", "Kind", "Runtime", "VRAM", "Shared", "Paged", "GPU%", "3D", "Copy", "Video"]
        if self.system:
            cols += ["RAM", "CPU%"]
        cols.append("What's inside")
        if len(self.snapshots) > 1:
            cols.append("GPU")
        return cols

    def _visible_sorts(self):
        columns = self._table_columns()
        return [pair for pair in self.SORTS if self.SORT_COLUMNS[pair[0]] in columns]

    def _set_columns(self, t: DataTable, sort_name: str) -> None:
        """(Re)build headers, underlining the sorted column's label."""
        active = self.SORT_COLUMNS.get(sort_name)
        t.clear(columns=True)
        for col in self._table_columns():
            label = Text(col, style="underline") if col == active else Text(col)
            t.add_column(label, key=col)
        self._shown_sort = sort_name

    def _mark_sort_column(self, t: DataTable, sort_name: str) -> None:
        """Move the underline to the sorted column without rebuilding the table's columns."""
        active = self.SORT_COLUMNS.get(sort_name)
        for key, column in t.columns.items():
            title = str(key.value)
            column.label = Text(title, style="underline") if title == active else Text(title)

    def _scroll_sort_into_view(self) -> None:
        """Keep the sorted column's header visible when cycling with s on a narrow terminal."""
        name = self.SORT_COLUMNS.get(self.sorts[self.sort_idx][0])
        t = next(iter(self.query("#procs")), None)
        if name is None or not isinstance(t, DataTable):
            return
        key = next((key for key in t.columns if str(key.value) == name), None)
        if key is None:
            return
        viewport = t.scrollable_content_region.width
        if viewport <= 0:
            return
        region = t._get_column_region(t.get_column_index(key))
        left = float(t.scroll_x)
        right = left + viewport
        target = left
        if region.x < left:
            target = float(region.x)
        elif region.x + region.width > right:
            target = float(region.x + region.width - viewport)
        target = max(0.0, min(target, float(t.max_scroll_x)))
        if target != left:
            t.scroll_to(x=target, y=None, animate=False, force=True)

    @work(thread=True, exclusive=True)
    def poll(self) -> None:
        worker = get_current_worker()
        self._sample_host()  # the first reading only primes the CPU rates
        if BACKEND == "wddm":
            factory = Collector if self.config is None else functools.partial(Collector, config=self.config)
            live = LiveCollectors(self.gpu_index, collector_factory=factory, discover=enumerate_adapters)
            try:
                worker.cancelled_event.wait(0.5)
                while not worker.is_cancelled:
                    if not self.paused:
                        snapshots = live.sample()
                        if self.vllm_endpoints:
                            readings = self.vllm_endpoints.sample()
                            for snapshot in snapshots:
                                snapshot.vllm_endpoints = readings
                        host = self._sample_host()
                        if not worker.is_cancelled:
                            self.call_from_thread(self.apply_all, snapshots, host)
                    worker.cancelled_event.wait(self.interval)
            finally:
                live.close()
            return
        indices = ([self.gpu_index] if self.gpu_index is not None else
                   list(range(len(ordered_adapters(enumerate_adapters())))) or [0])
        with ExitStack() as stack:
            collectors = []
            numa_cache = NumaCache()
            for index in indices:
                collector_kwargs: dict[str, object] = {
                    "numa_cache": numa_cache,
                    "scan_budget": Collector.SCAN_BUDGET / len(indices),
                    "host": self.host and not (BACKEND == "wsl" and len(indices) > 1),
                }
                if self.config is not None:
                    collector_kwargs["config"] = self.config
                collector = Collector(index, **collector_kwargs)
                if BACKEND == "wsl" and len(indices) > 1 and self.host:
                    collector.host_status = "off (multi-GPU WSL host matching is not validated; use --gpu N)"
                stack.callback(collector.close)
                collectors.append(collector)
            worker.cancelled_event.wait(0.5)
            while not worker.is_cancelled:
                if not self.paused:
                    snapshots = [collector.sample() for collector in collectors]
                    if self.vllm_endpoints:
                        readings = self.vllm_endpoints.sample()
                        for snapshot in snapshots:
                            snapshot.vllm_endpoints = readings
                    host = self._sample_host()
                    if not worker.is_cancelled:
                        self.call_from_thread(self.apply_all, snapshots, host)
                worker.cancelled_event.wait(self.interval)

    def _sample_host(self) -> HostSample | None:
        """The RAM/CPU panel is optional: a failed OS query shows its reason and never stops GPU sampling."""
        if not self.system:
            return None
        try:
            if self._sampler is None:
                self._sampler = HostSampler()
            host = self._sampler.sample()
        except Exception as error:
            self.host_error = f"{type(error).__name__}: {error}"
            return None
        self.host_error = None
        return host

    # ------------------------------------------------------------------ rendering

    def apply(self, snap: Snapshot) -> None:
        self.apply_all([snap])

    def apply_all(self, snapshots: list[Snapshot], host: HostSample | None = None) -> None:
        if not self.is_running:
            return  # A worker may finish sampling after shutdown has removed the widgets.
        self.host_sample = host  # None after a failed sample: a stale reading is not shown as current
        self.hist_cpu.append(host.cpu_pct if host else None)
        self.hist_ram.append(100 * host.ram_used / host.ram_total if host and host.ram_total else None)
        for snap in snapshots:
            for row in snap.procs:  # Windows (W:) / host-PID (H:) rows have no local pid: RAM/CPU stay unknown
                hp = host.proc(row.pid, row.detail.create_time) if host and not row.host else None
                row.ram, row.cpu = (hp.rss, hp.cpu_pct) if hp else (None, None)
        multi = len(snapshots) > 1
        columns_changed = multi != (len(self.snapshots) > 1)
        if self.snapshots and columns_changed and self.selected_key is not None:
            if multi:
                self.selected_key = f"0:{self.selected_key}"
            else:
                self.selected_key = self.selected_key[2:] if self.selected_key.startswith("0:") else None
        self.snapshots = snapshots
        if columns_changed:
            active = self.sorts[self.sort_idx]
            self.sorts = self._visible_sorts()
            if active in self.sorts:
                self.sort_idx = self.sorts.index(active)
            else:
                self.sort_idx = 0
                self.sort_reverse = False
        self._row_snapshots = {}
        for index, snap in enumerate(snapshots):
            for row in snap.procs:
                row.gpu_index = index if multi else None
                self._row_snapshots[row.key] = snap
            self._use_history(index)
            self._record_sample(snap)
        self._use_history(0)
        self.snap = snapshots[0]
        if not self._auto_selected:
            llm = next((r for r in sorted(
                (r for s in snapshots for r in s.procs), key=self.SORTS[0][1]) if r.llm), None)
            if llm:
                self.selected_key = llm.key
            self._auto_selected = True
        self.render_dashboard()
        self.render_table(self.snap)
        self.render_inspector()

    def _use_history(self, index: int) -> None:
        names = ("util", "clock", "bw", "vram", "temp", "power", "enc", "dec")
        if index not in self._histories:
            self._histories[index] = {name: deque(maxlen=60) for name in names}
        for name, history in self._histories[index].items():
            setattr(self, f"hist_{name}", history)

    def _record_sample(self, snap: Snapshot) -> None:
        self.snap = snap
        nv = snap.nv
        amd = bool(snap.adapter and snap.adapter.vendor_id == 0x1002)
        if nv:
            self.hist_util.append(nv.util_gpu)
            self.hist_clock.append(nv.gfx_clock if amd else nv.sm_clock)
            self.hist_bw.append(nv.util_mem)
            self.hist_temp.append(nv.temp)
            self.hist_power.append(nv.power_w)
            self.hist_enc.append(nv.enc)
            self.hist_dec.append(nv.dec)
        else:
            for history in (self.hist_util, self.hist_clock, self.hist_bw, self.hist_temp,
                            self.hist_power, self.hist_enc, self.hist_dec):
                history.append(None)
        if snap.vram_total and snap.vram_used is not None:
            self.hist_vram.append(100 * snap.vram_used / snap.vram_total)
        else:
            unified_total = _unified_ram_total(snap, self.host_sample)
            if unified_total and snap.attributed is not None and snap.attributed > 0:
                self.hist_vram.append(min(100.0, 100 * snap.attributed / unified_total))
            else:
                self.hist_vram.append(None)

    @staticmethod
    def _clock_kind(snap: Snapshot) -> str:
        if snap.adapter and snap.adapter.vendor_id == 0x1002:
            return "GFX"
        if snap.nv and snap.nv.source == "Intel sysfs":
            return "GT"
        return "SM"

    def render_dashboard(self) -> None:
        clock_kinds = {self._clock_kind(snap) for snap in self.snapshots}
        if len(self.snapshots) > 1:
            clock_label = ("/".join(kind for kind in ("SM", "GFX", "GT") if kind in clock_kinds) + " clock"
                           if "GT" in clock_kinds else "SM/GFX clock")
        else:
            clock_label = f"{self._clock_kind(self.snapshots[0])} clock"
        if getattr(self, "_clock_label", None) != clock_label:
            self._clock_label = clock_label
            selector = self.query_one("#chart-mode", Select)
            selected = selector.value
            selector.set_options([("All charts", -1), *(
                (clock_label if self.CHARTS[index] == "SM clock" else self.CHARTS[index], index)
                for index in self.available_charts)])
            selector.value = selected
        self._clock_chart_label = self._clock_kind(self.snapshots[0])
        devices = []
        layout = self.vram_layout(self.snapshots)
        for index, snap in enumerate(self.snapshots):
            if len(self.snapshots) > 1:
                devices.append(Text(f"GPU {index}", style="bold"))
            devices.append(self.render_device(snap, layout))
        if self.system:
            system = self.query_one("#system", Static)
            system.border_title = "System (WSL VM, OS-reported)" if BACKEND == "wsl" else "System (OS-reported)"
            if self.host_sample:
                system.update(self.render_system(self.host_sample))
            elif self.host_error:
                system.update(Text(f"RAM/CPU unavailable: {self.host_error}", style="yellow"))
        device = self.query_one("#device", Static)
        device.border_title = "Slim monitoring" if self.monitoring else "Full diagnostics"
        device.update(
            Group(*devices) if len(self.snapshots) > 1 else devices[0])
        self.render_charts()

    def render_system(self, h: HostSample) -> Group:
        """System RAM and CPU as the OS reports them: system memory, never GPU bytes and never in a GPU total."""
        min_bar = 8
        room = self.size.width - 12  # what a line has left once the label, panel border, padding and scrollbar are counted

        def line(text: str = "") -> Text:
            return Text(text, no_wrap=True, overflow="ellipsis")  # never wraps onto a second row

        ram_pct = 100 * h.ram_used / h.ram_total if h.ram_total else 0
        ram_tail = line()
        ram_tail.append(f" {gb(h.ram_used)} / {gb(h.ram_total)}", style="bold")
        ram_tail.append(f"  {ram_pct:.0f}%", style="grey62")
        optional = [(f"  free {gb(h.ram_available)}", "grey62")]
        if h.swap_total:
            optional.append((f"  {'pagefile' if os.name == 'nt' else 'swap'} {gb(h.swap_used)}/{gb(h.swap_total)}",
                             "yellow" if h.swap_used > h.swap_total / 4 else "grey62"))
        for extra, style in optional:  # detail is dropped, not wrapped, in a narrow window
            if ram_tail.cell_len + len(extra) + min_bar <= room:
                ram_tail.append(extra, style=style)
        cpu_tail = line()
        cpu_tail.append(f" {h.cpu_pct:4.0f}%", style="bold")
        threads = f"  {h.logical} threads" + (f"/{h.physical} cores" if h.physical else "")
        if not self.monitoring and cpu_tail.cell_len + len(threads) + min_bar <= room:
            cpu_tail.append(threads, style="grey62")
        # Both bars share one width, sized so the longer line still fits on a single row.
        width = max(min_bar, min(60, room - max(ram_tail.cell_len, cpu_tail.cell_len)))
        ram = line("RAM  ")
        ram.append_text(stacked_bar([(h.ram_used, "dodger_blue2")], h.ram_total, width))
        ram.append_text(ram_tail)
        cpu = line("CPU  ")
        cpu.append_text(stacked_bar([(h.cpu_pct, "green3")], 100, width))
        cpu.append_text(cpu_tail)
        if self.monitoring:
            return Group(ram, cpu)
        cores = line("     ")
        for v in h.per_core:
            cores.append(SPARK[min(int(v / 100 * (len(SPARK) - 1) + 0.5), len(SPARK) - 1)],
                         style="red" if v >= 90 else "yellow" if v >= 60 else "green3")
        cores.append("  per-thread", style="grey50")
        history = max(8, min(30, (room - 18) // 2))  # each sparkline's width: two of them plus their labels share a row
        hist = line("     ")
        hist.append(spark(self.hist_cpu, history), style="green3")
        hist.append(" CPU 60s   ", style="grey50")
        hist.append(spark(self.hist_ram, history), style="dodger_blue2")
        hist.append(" RAM 60s", style="grey50")
        top_ram = line()
        top_ram.append("     top RAM: ", style="grey62")
        top_ram.append("  ".join(f"{p.name} {gb(p.rss)}" for p in h.top("rss", 5)))
        top_cpu = line()
        top_cpu.append("     top CPU: ", style="grey62")
        rated = h.top("cpu_pct", 5)
        busy = [p for p in rated if p.cpu_pct >= 0.5]
        # "…" until some process has a CPU reading: no reading yet is not the same as idle
        top_cpu.append("  ".join(f"{p.name} {p.cpu_pct:.0f}%" for p in busy) if busy else "idle" if rated else "…")
        return Group(ram, cpu, cores, hist, top_ram, top_cpu)

    def vram_layout(self, snaps: list[Snapshot]) -> VramLayout:
        tails = [vram_tail(s) for s in snaps]
        free_slot = any(free is not None for free, _ in tails)

        def room(free: float | None, shared: float | None) -> int:
            return ((FREE_SLOT_WIDTH if free is not None or (shared is not None and free_slot) else 0)
                    + (SHARED_SLOT_WIDTH if shared is not None else 0))

        return VramLayout(prefix=max((len(vram_prefix(s)) for s in snaps), default=len("VRAM ")),
                          free_slot=free_slot, tail=max((room(*t) for t in tails), default=0))

    def render_device(self, s: Snapshot, layout: VramLayout | None = None) -> Group:
        nv = s.nv
        name = s.adapter.name if s.adapter else (nv.name if nv else "GPU")
        if self.monitoring:
            head = Text(name, style="bold")
        elif s.backend == "metal":
            head = Text.assemble((name, "bold"), f"   {s.driver}  ", ("Metal", "bold yellow"),
                                 f"  {macos_memory_label(s)}")
        else:
            info = (f"   driver {s.driver}" if s.driver else "") + (f"  CUDA {s.cuda}" if s.cuda else "")
            head = Text.assemble((name, "bold"), info + "  ",
                                 (nv.driver_model if nv else "", "bold yellow"), f"  {nv.pci_bus if nv else ''}")
        if self.paused:
            head.append("   [PAUSED]", style="bold red")

        # Fit category proportions to the adapter total; row samples need not sum exactly.
        by_kind: dict[str, float] = {}
        for r in s.procs:
            if r.gpu.attributed and "dedicated" in r.gpu.available:
                by_kind[r.kind] = by_kind.get(r.kind, 0) + r.gpu.dedicated
        attributed = sum(by_kind.values())
        unified_total = _unified_ram_total(s, self.host_sample)
        unified_mode = s.vram_used is None and bool(unified_total) and attributed > 0
        if unified_mode:
            assert unified_total is not None
            scale = min(1.0, unified_total / attributed)
            order = sorted(by_kind.items(), key=lambda kv: -kv[1])
            parts = [(v * scale, KIND_STYLE.get(k, "white")) for k, v in order]
            other = 0.0
            width = max(min(self.size.width - 40, 90), 20)
            vram = Text("Unified ")
            vram.append_text(stacked_bar(parts, unified_total, width))
            vram.append(f" {gb(attributed)} / {gb(unified_total)}", style="bold")
            vram.append("  [NVML proc / OS RAM]", style="grey62")
        else:
            scale = min(1.0, s.vram_used / attributed) if attributed and s.vram_used is not None else 1.0
            order = sorted(by_kind.items(), key=lambda kv: -kv[1])
            parts = [(v * scale, KIND_STYLE.get(k, "white")) for k, v in order] if s.vram_used is not None else []
            other = max(s.vram_used - attributed * scale, 0) if s.vram_used is not None else 0
            parts.append((other, "grey35"))
            # free and shared(RAM) go at the end of the VRAM line, after a fixed-width used/total label; the layout
            # shared by all GPUs on screen puts them in the same column on every GPU (#159).
            layout = layout or self.vram_layout([s])
            free, shared = vram_tail(s)
            tail = Text()
            if free is not None:
                tail.append(f"   free {gb(free)}".ljust(FREE_SLOT_WIDTH) if shared is not None else f"   free {gb(free)}",
                            style="grey62")
            elif shared is not None and layout.free_slot:
                tail.append(" " * FREE_SLOT_WIDTH)  # another GPU shows free here: keep shared(RAM) in its column
            if shared is not None:
                tail.append(f"   shared(RAM) {gb(shared)}", style="yellow")
            used_label = gb(s.vram_used) if s.vram_used is not None else "N/A"
            used_text = f" {used_label} / {vram_total_label(s)}"
            if layout.tail:
                used_text = used_text.ljust(USED_LABEL_WIDTH)
            # Same for every GPU on screen: it depends on the terminal and the widest tail, not on this GPU's own.
            width = max(min(self.size.width - 40 - (layout.prefix - len("VRAM ")) - layout.tail, 90), 20)
            # In a narrow terminal the line is cut with an ellipsis instead of wrapping onto a second row.
            vram = Text(vram_prefix(s).ljust(layout.prefix), no_wrap=True, overflow="ellipsis")
            vram.append_text(stacked_bar(parts, s.vram_total, width))
            vram.append(used_text, style="bold")
            vram.append_text(tail)
        legend = Text("     ")
        for k, v in order[:7]:
            legend.append("■ ", style=KIND_STYLE.get(k, "white"))
            legend.append(f"{k} {gb(v)}  ")
        if other > 32 << 20:
            legend.append("■ ", style="grey35")
            legend.append(f"unattributed {gb(other)}  ")
        if scale < 1.0:
            legend.append("   [bar normalized; labels are raw]", style="grey62")
        if s.backend == "wsl":
            legend.append("\n     " + wsl_note(s), style="grey62")
        if s.backend == "metal":
            legend.append("\n     " + macos_note(s), style="grey62")
        if line := c2c_line(s):
            legend.append("\n     " + line, style="grey62")
        if intel_memory_note(s):
            legend.append("\n     " + intel_memory_note(s), style="grey62")
        if s.counter_status:
            legend.append("\n     " + s.counter_status, style="grey62")
        if s.c2c_note:
            legend.append("\n     " + s.c2c_note, style="grey62")
        if s.process_status:
            legend.append(f"\n     DRM process scan: {s.process_status}.", style="grey62")

        lines = [head, vram, legend]
        if nv and s.backend == "metal":
            lines.append(Text(f"GPU {format_metric(nv.util_gpu, unit='%')}",
                              style=f"bold {self.CHART_COLORS['GPU']}"))
        elif nv and nv.source == "Windows WDDM":
            lines.append(Text(f"GPU {format_metric(nv.util_gpu, unit='%')}",
                              style=f"bold {self.CHART_COLORS['GPU']}"))
            lines.append(Text(WDDM_DEVICE_NOTE, style="grey70"))
        elif nv and unified_platform(s):
            line = platform_device_line(nv)
            gpu, _, rest = line.partition("  ")
            lines.append(Text.assemble((gpu, f"bold {self.CHART_COLORS['GPU']}"), ("  " + rest, "grey70")))
        elif nv:
            rx = nv.pcie_rx_kbs / 1024 if nv.pcie_rx_kbs is not None else None
            tx = nv.pcie_tx_kbs / 1024 if nv.pcie_tx_kbs is not None else None
            pstate = f"P{nv.pstate}" if nv.pstate is not None else "P N/A"
            is_amd = nv.source.startswith("AMD ")
            is_intel = nv.source == "Intel sysfs"
            m = Text()
            label = "AMD gfx" if is_amd else ("Intel GT" if is_intel else "GPU")
            m.append(f"{label} {format_metric(nv.util_gpu, unit='%')}", style=f"bold {self.CHART_COLORS['GPU']}")
            m.append(f"  Mem activity {format_metric(nv.util_mem, unit='%')}", style=self.CHART_COLORS["Mem activity"])
            m.append(f"  PCIe↓{format_metric(rx, '.0f'):>5} ↑{format_metric(tx, '.0f'):>4} MB/s")
            if nv.enc or nv.dec:
                m.append(f"  enc {format_metric(nv.enc, unit='%')} dec {format_metric(nv.dec, unit='%')}")
            if nv.video is not None:
                m.append(f"  video {format_metric(nv.video, unit='%')}")
            lines.append(m)
            clock_label = (f"gfx {format_metric(nv.gfx_clock)} MHz" if is_amd else
                           f"GT {format_metric(nv.sm_clock)}/{format_metric(nv.sm_clock_max)} MHz" if is_intel else
                           f"SM {format_metric(nv.sm_clock)}/{format_metric(nv.sm_clock_max)} MHz")
            power_kind = f" {nv.power_kind}" if nv.power_kind else ""
            temp_kind = f" ({nv.temp_kind})" if nv.temp_kind else ""
            if self.monitoring:
                clock = nv.gfx_clock if is_amd else nv.sm_clock
                label = "gfx" if is_amd else ("GT" if is_intel else "SM")
                st = Text(f"{format_metric(nv.temp, unit='°C')}{temp_kind}  "
                          f"{format_metric(nv.power_w, '.0f')} W{power_kind}  "
                          f"{label} {format_metric(clock)} MHz", style="grey70")
            else:
                st = Text(f"{format_metric(nv.temp, unit='°C')}{temp_kind}  {format_metric(nv.power_w, '.0f')}/"
                          f"{format_metric(nv.power_limit_w, '.0f')} W{power_kind}  {pstate}  "
                          f"{clock_label}  "
                          f"mem {format_metric(nv.mem_clock)} MHz  video {format_metric(nv.video_clock)} MHz  "
                          f"PCIe gen{format_metric(nv.pcie_gen)} x{format_metric(nv.pcie_width)}  "
                          + (f"CC {nv.compute_cap or 'N/A'}" if nv.source == "NVML" else nv.source), style="grey70")
            if nv.throttle:
                st.append("  throttle: " + ",".join(nv.throttle), style="yellow")
            lines.append(st)
        lines.extend(Text(reading.text()) for reading in s.vllm_endpoints)
        return Group(*lines)

    def chart_series(self, index: int, nv: NvDevice | None) -> tuple[deque, float, str, str]:
        chart = self.CHARTS[index]
        color = self.CHART_COLORS[chart]
        if chart == "GPU":
            return self.hist_util, 100, "%", color
        if chart == "SM clock":
            values = [value for value in self.hist_clock if value is not None]
            scale = max((nv.sm_clock_max if nv else None) or 0, max(values, default=0), 1)
            return self.hist_clock, scale, " MHz", color
        if chart == "VRAM":
            return self.hist_vram, 100, "%", color
        if chart == "Mem activity":
            return self.hist_bw, 100, "%", color
        if chart == "Temperature":
            return self.hist_temp, 120, "°C", color
        if chart == "Power":
            values = [value for value in self.hist_power if value is not None]
            scale = max((nv.power_limit_w if nv else None) or 0, max(values, default=0), 1)
            return self.hist_power, scale, " W", color
        if chart == "Encoder":
            return self.hist_enc, 100, "%", color
        return self.hist_dec, 100, "%", color

    def render_charts(self) -> None:
        if len(self.snapshots) > 1:
            charts = []
            notes = []
            for index, snap in enumerate(self.snapshots):
                self.snap = snap
                self._use_history(index)
                self._clock_chart_label = self._clock_kind(snap)
                grid, note = self._chart_content()
                charts.extend([Text(f"GPU {index}", style="bold"), grid])
                notes.append(f"GPU {index}: {note}")
            self.query_one("#charts", Static).update(Group(*charts))
            self.query_one("#chart-note", Static).update("\n".join(notes))
            self.snap = self.snapshots[0]
            self._use_history(0)
            self._amd_chart_labels = bool(self.snap.adapter and self.snap.adapter.vendor_id == 0x1002)
            return
        if self.snap is not None:
            grid, note = self._chart_content()
            self.query_one("#charts", Static).update(grid)
            self.query_one("#chart-note", Static).update(note)

    def _chart_content(self) -> tuple[Table, str]:
        # Reserve the border, padding, and scrollbar even before child resize events arrive.
        width = max(1, self.size.width - 6)
        indices = list(self.available_charts) if self.chart_idx == -1 else [self.chart_idx]
        columns = min(len(indices), 3, max(1, (width + 2) // 46))
        cell_width = max(1, (width - 2 * (columns - 1)) // columns)
        grid = Table.grid(padding=(0, 2), pad_edge=False, expand=True)
        for _ in range(columns):
            grid.add_column(width=cell_width, no_wrap=True, overflow="crop")
        cells = []
        for index in indices:
            values, scale, unit, style = self.chart_series(index, self.snap.nv)
            current = values[-1] if values else None
            name = self.CHARTS[index]
            if name == "SM clock":
                name = f"{self._clock_chart_label} clock"
            cell = Text(f"{name:<12} ", style=style)
            cell.append(f"{format_metric(current, '.0f', unit):>8} ", style="bold")
            cell.append(spark(values, max(1, cell_width - 22), scale))
            cells.append(cell)
        for start in range(0, len(cells), columns):
            grid.add_row(*cells[start:start + columns])
        _, power_scale, _, _ = self.chart_series(self.CHARTS.index("Power"), self.snap.nv)
        _, clock_scale, _, _ = self.chart_series(self.CHARTS.index("SM clock"), self.snap.nv)
        note = (
            "Recent samples · blank = no reading" if self.snap.backend == "metal" else
            f"Recent samples · blank = no reading · power 0–{power_scale:.0f} W · "
            f"{self._clock_chart_label} clock 0–{clock_scale:.0f} MHz"
        )
        return grid, note

    def on_resize(self) -> None:
        if self.is_mounted and self.snap is not None:
            self.call_after_refresh(self.render_dashboard)
            self.call_after_refresh(self.render_inspector)  # its bar is sized to the window too

    def _sorted_rows(self, rows: list[ProcRow], s: Snapshot) -> list[ProcRow]:
        _, sort = self.sorts[self.sort_idx]

        def key(row: ProcRow):
            missing, *values = sort(row, self._row_snapshots.get(row.key, s))
            # Reverse the values, not the placement of missing readings.
            return (not missing if self.sort_reverse else missing, *values)

        return sorted(rows, key=key, reverse=self.sort_reverse)

    def visible_rows(self, s: Snapshot) -> list[ProcRow]:
        rows = s.procs
        if not self.show_all:
            rows = [r for r in rows if not r.gpu.attributed or r.gpu.dedicated >= 32 << 20 or r.gpu.gpu_pct >= 1 or r.gpu.shared >= 64 << 20
                    or (r.gpu.wddm_dedicated_usage or 0) >= 32 << 20 or (r.gpu.wddm_shared_usage or 0) >= 64 << 20
                    or r.gpu.paged_out >= 128 << 20 or (r.gpu.graphics_swapped or 0) >= 128 << 20 or r.llm]
        rows = self._sorted_rows(rows, s)
        vm = next((i for i, r in enumerate(rows) if r.kind == "wsl-vm"), None)
        if vm is not None and self.sorts[self.sort_idx][0] == "VRAM":
            # Linux rows share the WSL VM row's total: keep them under it, ordered by their inferred sizes.
            linux = [r for r in rows if not r.gpu.attributed and not r.host]
            rest = [r for r in rows if r not in linux]
            vm = rest.index(rows[vm])
            rows = rest[:vm + 1] + linux + rest[vm + 1:]
        return rows

    def summary_rows(self, s: Snapshot) -> list[tuple[str, int | None, str]]:
        """Rows that explain VRAM missing from the list: (name, measured bytes, note). Never a guessed owner."""
        out = []
        if not self.show_all:
            shown = {r.key for r in self.visible_rows(s)}
            hidden = [r for r in s.procs if r.key not in shown]
            if hidden:
                measured = all(r.gpu.attributed and "dedicated" in r.gpu.available for r in hidden)
                total = sum(r.gpu.dedicated for r in hidden) if measured else None
                out.append((f"{len(hidden)} small process{'es' if len(hidden) != 1 else ''} (hidden)",
                            total, "press a to show all processes"))
        attributed = s.attributed
        if s.vram_used is not None and attributed is not None and s.vram_used - attributed > 32 << 20:
            out.append(("unattributed (no owner)", s.vram_used - attributed,
                        "VRAM used minus measured process memory; the counters name no process for it"))
        return out

    def render_table(self, s: Snapshot) -> None:
        t = self.query_one("#procs", DataTable)
        saved_scroll_x = float(t.scroll_x)
        rows = [r for snap in self.snapshots for r in self.visible_rows(snap)] if len(self.snapshots) > 1 else self.visible_rows(s)
        if len(self.snapshots) > 1:
            rows = [r for r in rows if not (
                self._row_snapshots[r.key].backend == "wsl" and not r.host and r.gpu_index != 0)]
        if len(self.snapshots) > 1 and (self.sorts[self.sort_idx][0] != "VRAM"
                                       or not any(snap.backend == "wsl" for snap in self.snapshots)):
            rows = self._sorted_rows(rows, s)
        keep = self.selected_key
        sort_name = self.sorts[self.sort_idx][0]
        if [str(key.value) for key in t.columns] != self._table_columns():
            self._set_columns(t, sort_name)  # GPU column appeared or disappeared
        elif sort_name != self._shown_sort:
            self._mark_sort_column(t, sort_name)
        self._shown_sort = sort_name
        t.clear()

        def pct(v: float | None) -> Text:
            if v is None:
                return Text("n/a", justify="right", style="grey62")
            return Text(f"{v:.0f}" if v >= 0.5 else "", justify="right", style="bold" if v >= 20 else "")

        for r in rows:
            s = self._row_snapshots.get(r.key, s)
            e = r.gpu.engines
            wddm = has_wddm_counters(s, r)
            engines = has_engine_counters(s, r)
            split = engines and s.backend != "metal"  # Metal reports one GPU time, no per-engine split
            shared = Text(gb(r.gpu.shared) if has_shared_counters(s, r) and r.gpu.shared >= 1 << 20 else "", justify="right",
                         style="bold red" if r.gpu.shared >= 256 << 20 and r.kind in ("LLM", "AI", "AI+video") and s.shared_is_spill
                         and s.vram_pressure
                         else "yellow")
            paged = Text(gb(r.gpu.paged_out) if wddm and r.gpu.paged_out >= 1 << 20 else "", justify="right", style="grey62")
            if ((wddm or (s.backend == "drm" and not r.host)) and "shared" not in r.gpu.available
                    and not unified_platform(s)):
                shared = Text("n/a", justify="right", style="grey62")
            if wddm and not r.gpu.paged_available:
                paged = Text("n/a", justify="right", style="grey62")
            if s.backend == "metal":
                paged = Text("n/a" if not r.gpu.attributed or r.gpu.graphics_swapped is None else gb(r.gpu.graphics_swapped),
                             justify="right", style="grey62")
            system_cells = []
            if self.system:
                known = r.ram is not None  # "…": readable, CPU% needs one more sample; "n/a": the OS wouldn't say
                system_cells = [Text(gb(r.ram) if known else "n/a", justify="right", style="" if known else "grey62"),
                                Text("…", justify="right", style="grey62") if known and r.cpu is None else pct(r.cpu)]
            t.add_row(
                Text(r.pid_label, justify="right", style="grey62" if r.host else ""),
                Text(r.name),
                kind_label(r.kind),
                Text(" ".join(r.detail.runtimes[:3]), style="grey70"),
                Text(row_vram_label(r), justify="right", style="bold" if r.gpu.attributed else "grey62"), shared, paged,
                pct(r.gpu.gpu_pct if engines else None),
                pct(e.get("3d", 0) + e.get("compute", 0) if split else None),
                pct(e.get("copy", 0) if split else None),
                pct(e.get("decode", 0) + e.get("encode", 0) + e.get("video", 0) if split else None),
                *system_cells,
                Text(_compact_inside(r.inside), style="magenta" if r.llm else "grey62", overflow="ellipsis", no_wrap=True),
                *([Text("?" if s.backend == "wsl" and not r.host else str(r.gpu_index))]
                  if len(self.snapshots) > 1 else []),
                key=r.key,
            )
        multi = len(self.snapshots) > 1
        for index, snap in enumerate(self.snapshots if multi else [s]):
            for n, (name, size, note) in enumerate(self.summary_rows(snap)):
                t.add_row(
                    Text(""), Text(name, style="grey62"), Text(""), Text(""),
                    Text(gb(size) if size is not None else "N/A", justify="right", style="grey62"), *[Text("")] * 6,
                    *([Text("")] * 2 if self.system else []),
                    Text(note, style="grey50", overflow="ellipsis", no_wrap=True),
                    *([Text(str(index))] if multi else []),
                    key=f"~summary-{index}-{n}",  # no ":" so selected_pid never reads a PID from it
                )
        if keep is not None:
            try:
                t.move_cursor(row=t.get_row_index(keep), animate=False, scroll=False)
            except Exception:
                pass
        if saved_scroll_x:
            # DataTable.clear() resets the horizontal scroll; keep a narrow/zoomed view in place.
            t.scroll_to(x=min(saved_scroll_x, float(t.max_scroll_x)), y=None, animate=False, force=True)
        t.border_subtitle = f"sort: {self.sorts[self.sort_idx][0]}  ·  {'all' if self.show_all else 'top'} processes"
        if s.backend == "wsl" and not any(not r.host for r in s.procs):
            t.border_subtitle = WSL_EMPTY

    def render_inspector(self) -> None:
        # A queued RowHighlighted can arrive while the screen is being torn down, after the
        # inspector is gone. Nothing is left to render then, so ignore it instead of raising.
        panel = next(iter(self.query("#inspector")), None)
        if panel is None:
            return
        s = self._row_snapshots.get(self.selected_key, self.snap)
        r = next((x for x in s.procs if x.key == self.selected_key), None) if s else None
        if r is None:
            panel.update(Text("Select a process (↑/↓) to see what's inside its GPU memory.  Press ? to learn what's knowable.", style="grey62"))
            return
        where = {"windows": "Windows PID ", "outside": "host PID ", "nvml": "host PID ", "config": "config endpoint #"}.get(r.origin, "") if r.host else ""
        title = f"{r.name} ({where}{r.pid}) - {r.kind}"
        if r.gpu_index is not None:
            title += " - GPU unknown" if s.backend == "wsl" and not r.host else f" - GPU {r.gpu_index}"
        panel.border_title = escape(title)
        out: list = []
        e = r.gpu.engines
        wddm = has_wddm_counters(s, r)
        engines = " ".join(f"{k} {v:.0f}%" for k, v in e.items() if v >= 0.5) or "idle"
        if s.backend == "metal":
            swapped = "n/a" if not r.gpu.attributed or r.gpu.graphics_swapped is None else gb(r.gpu.graphics_swapped)
            paged_text = ("   compressed ", swapped)
        else:
            paged_text = ("   paged(est) ", gb(r.gpu.paged_out) if wddm and r.gpu.paged_available else "n/a")
        if unified_platform(s):  # unified memory: no separate shared or paged bucket exists
            hdr = Text.assemble(("GPU mem ", "bold"), (row_vram_label(r), "bold"),
                                "   engines ", engines if has_engine_counters(s, r) else "n/a")
        else:
            hdr = Text.assemble(("VRAM ", "bold"), (row_vram_label(r), "bold"), "   shared(RAM) ",
                                (gb(r.gpu.shared) if has_shared_counters(s, r) else "n/a",
                                 "bold red" if r.gpu.shared > 256 << 20 and s.shared_is_spill and s.vram_pressure
                                 else ""),
                                paged_text[0], paged_text[1],
                                "   engines ", engines if has_engine_counters(s, r) else "n/a")
        if r.detail.runtimes:
            hdr.append("   runtime ", style="grey62")
            hdr.append(" ".join(r.detail.runtimes), style="cyan")
        out.append(hdr)
        diag_notes: list = []
        if line := numa_line(s, r):
            out.append(Text(line))
            out.append(Text(numa_note(s), style="grey62"))
        if s.backend == "nvml" and r.gpu.engine_reason:
            diag_notes.append(Text(r.gpu.engine_reason, style="grey62"))
        if wddm_fallback_note(r.gpu):
            diag_notes.append(Text(wddm_fallback_note(r.gpu), style="grey62"))
        if not r.host and r.gpu.attributed and r.gpu.inferred_by:
            diag_notes.append(Text(inferred_note(r.gpu), style="grey62"))
        if not r.host and not r.gpu.attributed:
            if r.gpu.inferred is not None:
                diag_notes.append(Text(inferred_note(r.gpu), style="grey62"))
            elif s.backend == "drm" and r.gpu.mapped_estimate is not None:
                diag_notes.append(Text(drm_note(r.gpu), style="grey62"))
                diag_notes.append(Text(MAPPED_NOTE, style="grey62"))
            elif s.wsl_split:
                diag_notes.append(Text(f"No per-process VRAM: {s.wsl_split}.", style="grey62"))
            elif s.backend == "drm":
                diag_notes.append(Text(drm_note(r.gpu), style="grey62"))
            elif s.backend == "metal":
                reason = ("per-process GPU memory isn't measured for this adapter." if
                          not s.adapter or s.adapter.vendor_id not in (0x106B, 0x8086) else
                          "footprint can't read other users' processes without root or hasn't measured this one yet.")
                diag_notes.append(Text(f"GPU memory n/a: {reason} GPU% comes from IOKit per-process GPU time. "
                                       "Compressed graphics memory is n/a for the same reason.",
                                       style="grey62"))
        if s.backend == "metal" and r.gpu.attributed:
            diag_notes.append(Text("Compressed is footprint's swapped bytes in graphics categories. "
                                   "It is not added to VRAM, and it is not the Windows paged estimate.",
                                   style="grey62"))
        if s.backend == "drm" and not r.host and (r.gpu.resident_vram is not None or r.gpu.resident_gtt is not None):
            def size(v): return gb(v) if v is not None else "n/a"
            diag_notes.append(Text(f"Resident VRAM {size(r.gpu.resident_vram)}, GTT {size(r.gpu.resident_gtt)}. "
                                   + DRM_RESIDENT_NOTE, style="grey62"))
        if s.backend == "drm" and r.gpu.kfd:
            diag_notes.append(Text("Engines n/a: this process uses ROCm/HIP (/dev/kfd), whose compute queues the kernel doesn't "
                                   "time per process. The device's AMD gfx load includes its work.", style="grey62"))
        if wddm and r.gpu.paged_out >= 64 << 20:
            diag_notes.append(Text(f"{gb(r.gpu.paged_out)} of {gb(r.gpu.committed)} committed is not accounted for by local/non-local "
                                   "usage. Estimated non-residency, not proof of eviction or disk paging.",
                                   style="yellow"))

        v = r.llm
        defer_diag = bool(v and v.vllm_breakdown is not None and not v.models)
        if not defer_diag:
            out.extend(diag_notes)

        if r.handy:
            if r.handy.selected_model:
                out.append(Text(f"Handy selected (settings; not load proof): {r.handy.selected_model}", style="grey70"))
            if r.handy.last_event:
                out.append(Text(f"Handy last event: {r.handy.last_event} {r.handy.last_model or ''} "
                                f"at {r.handy.last_event_local} (runtime-reported history, not current GPU residency)",
                                style="green"))

        if v:
            if r.gpu_index is not None:
                out.append(Text("Model files, launch flags and runtime buffer logs can span GPUs. "
                                "The breakdown below is not a measured per-device model placement.", style="grey70"))
            width = max(min(self.size.width - 8, 100), 20)
            if v.vllm_breakdown is not None and not v.models:
                out.extend(render_vllm_breakdown(
                    v.vllm_breakdown, v, width, unified_ram_total=_unified_ram_total(s, self.host_sample),
                ))
            else:
                budget = 0 if s.backend == "nvml" and r.gpu.inferred_by else (r.gpu.shown_vram or 0)
                total = max(budget, sum(x.bytes for x in v.segments), 1)
                out.append(stacked_bar([(x.bytes, SEG_STYLE[x.kind]) for x in v.segments], total, width))
                legend = Text()
                for x in v.segments:
                    legend.append("■ ", style=SEG_STYLE[x.kind])
                    legend.append(f"{x.label} {gb(x.bytes)}", style="bold" if x.exact else "")
                    legend.append("  ")
                out.append(legend)
            if offload_line := offload_text(v.offload):
                out.append(Text(offload_line, style="cyan"))
            if v.log:
                out.append(Text(LOG_HISTORY_LABEL, style="green"))
                out.append(Text("\n".join(log_buffer_text(record, r.detail.create_time) for record in v.log)))
            if v.models:
                mt = Table(box=None, padding=(0, 1), show_edge=False, header_style="bold grey70")
                weight_col = ("model estimate" if v.placement_unknown else
                              "all GPUs (est)" if v.spread else "on GPU (est)")
                for col in ("", "model", "arch", "params", "quant", "layers", "train ctx", weight_col, "evidence", "file"):
                    mt.add_column(col)
                for i, g in enumerate(v.models):
                    f = v.files[i] if i < len(v.files) else None
                    mt.add_row(Text(v.kind_label(i), style="magenta"), Text(str(v.label(i))), Text(g.arch),
                               Text(g.params_label), Text(g.quant),
                               str(g.n_layers or ""), f"{g.ctx_train:,}" if g.ctx_train else "",
                               gb(g.gpu_weight_bytes()), Text(f.evidence if f else "", style="green"),
                               Text(v.file_label(i), style="grey50", overflow="ellipsis"))
                out.append(mt)
            for f in v.other_files:
                kind = f", {f.kind_label}" if f.kind_label else ""
                out.append(Text(f"file: {f.store_name or f.path}  ({gb(f.size)}, {f.evidence}{kind})", style="grey62"))
            for label in r.detail.launch_labels():
                out.append(Text(f"launch arg: {label}", style="grey62"))
            if v.server:
                sv = v.server
                st = Text.assemble(("server ", "bold"), (f"{sv.kind} {sv.url}", "cyan"))
                if v.server_source == "parent":
                    st.append(" (parent process; API report, not worker residency)")
                elif v.server_source == "config":
                    st.append(" (configured endpoint; API report, not worker residency)")
                if sv.n_ctx:
                    st.append(f"  ctx {sv.n_ctx:,}")
                if sv.sleeping:
                    st.append("  sleeping", style="bold yellow")
                if sv.slots_total is not None:
                    busy = "n/a" if sv.slots_busy is None else str(sv.slots_busy)
                    st.append(f"  slots busy {busy}/{sv.slots_total}")
                if sv.gen_tok_s and sv.kind != "vllm":  # vLLM rates are derived; shown on their own line
                    st.append(f"  gen {sv.gen_tok_s:.1f} tok/s", style="bold green")
                if sv.prompt_tok_s and sv.kind != "vllm":
                    st.append(f"  prompt {sv.prompt_tok_s:.0f} tok/s")
                for m in sv.models[:4]:
                    if sv.kind == "lmstudio":
                        st.append(f"\n  loaded: {m['name']} {m.get('type') or ''} {m.get('quant') or ''} ctx {m.get('ctx') or '?'}")
                    elif sv.kind in ("vllm", "foundry-local"):
                        st.append(f"\n  API-reported model ID: {m['name']}")
                if gauges := server_gauge_text(sv):
                    st.append(f"\n  {gauges}")
                if rates := vllm_rate_text(sv):
                    st.append(f"\n  {rates}")
                out.append(st)
            if defer_diag and diag_notes:
                out.extend(diag_notes)
            for n in v.notes:
                out.append(Text("• " + n, style="bold red" if n.startswith("!") else "grey70"))
        else:
            out.append(Text(explain(r), style="grey70"))
            for m in r.detail.models:
                kind = f", {m.kind_label}" if m.kind_label else ""
                out.append(Text(f"file: {m.store_name or m.path}  ({gb(m.size)}, {m.evidence}{kind})", style="magenta"))
            for label in r.detail.launch_labels():
                out.append(Text(f"launch arg: {label}", style="grey62"))
            if r.detail.candidates:
                out.append(Text("No mapped model file was observed. Some runtimes read then close model files. "
                                "Installed candidates (not proven loaded):", style="grey70"))
                for m in r.detail.candidates:
                    kind = f", {m.kind_label}" if m.kind_label else ""
                    out.append(Text(f"  {m.store_name or m.path}  ({gb(m.size)}{kind})", style="grey62"))
        if r.detail.ports:
            out.append(Text("listening: " + ", ".join(map(str, r.detail.ports[:8])), style="grey50"))
        if r.detail.cmdline:
            out.append(Text(" ".join(redact_cmdline(r.detail.cmdline))[:400], style="grey42", overflow="ellipsis"))
        elif r.detail.access_denied:
            out.append(Text("(protected process - run elevated for runtime/file details)", style="grey42"))
        panel.update(Group(*out))

    # ------------------------------------------------------------------ events/actions

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if self.is_running and event.row_key is not None and event.row_key.value is not None:
            self.selected_key = str(event.row_key.value)
            self.render_inspector()

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        """Clicking a column label sorts by that column."""
        column = str(event.column_key.value)
        sort_name = next((name for name, col in self.SORT_COLUMNS.items() if col == column), None)
        names = [name for name, _ in self.sorts]
        if sort_name is None or sort_name not in names:
            return
        index = names.index(sort_name)
        if index == self.sort_idx:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_idx = index
            self.sort_reverse = False
        if self.snap:
            self.render_table(self.snap)

    def action_cycle_sort(self) -> None:
        self.sort_idx = (self.sort_idx + 1) % len(self.sorts)
        self.sort_reverse = False
        if self.snap:
            self.render_table(self.snap)
            self._scroll_sort_into_view()

    @property
    def available_charts(self) -> list[int]:
        """Chart indices this backend has data for: IOKit (macOS) has no clocks, power, temperature or codecs."""
        if BACKEND == "metal":
            return [i for i, name in enumerate(self.CHARTS) if name in METAL_CHARTS]
        return list(range(len(self.CHARTS)))

    def action_cycle_chart(self) -> None:
        order = [-1, *self.available_charts]
        nxt = order[(order.index(self.chart_idx) + 1) % len(order)] if self.chart_idx in order else -1
        self.query_one("#chart-mode", Select).value = nxt

    def on_select_changed(self, event: Select.Changed) -> None:
        if self.is_running and event.select.id == "chart-mode" and isinstance(event.value, int):
            self.chart_idx = event.value
            self.render_charts()

    def action_toggle_all(self) -> None:
        self.show_all = not self.show_all
        if self.snap:
            self.render_table(self.snap)

    def action_pause(self) -> None:
        self.paused = not self.paused
        if self.snap:
            self.render_dashboard()

    def action_toggle_monitoring(self) -> None:
        self.monitoring = not self.monitoring
        if self.snap:
            self.render_dashboard()

    @property
    def layout_order(self) -> tuple[str, str, str]:
        return PANE_LAYOUTS[self.layout_idx]

    @property
    def layout_label(self) -> str:
        return PANE_LAYOUT_LABELS[self.layout_idx]

    def _apply_layout(self) -> None:
        panes = {
            "dashboard": next(iter(self.query("#dashboard")), None),
            "procs": next(iter(self.query("#procs")), None),
            "inspector": next(iter(self.query("#inspector")), None),
        }
        if any(widget is None for widget in panes.values()):
            return
        footer = next(iter(self.query(Footer)), None)
        w0, w1, w2 = (panes[name] for name in self.layout_order)
        screen = self.screen
        screen.move_child(w0, before=0)
        screen.move_child(w1, after=w0)
        screen.move_child(w2, after=w1)
        if footer is not None:
            screen.move_child(footer, after=w2)
        inspector = panes["inspector"]
        inspector.border_subtitle = f"layout: {self.layout_label} (l)"

    def action_cycle_layout(self) -> None:
        focused = self.focused
        keep_key = self.selected_key
        self.layout_idx = (self.layout_idx + 1) % len(PANE_LAYOUTS)
        self._apply_layout()
        if keep_key is not None:
            self.selected_key = keep_key
        if focused is not None and focused.is_mounted:
            focused.focus()
        if self.snap is not None:
            self.render_inspector()

    def action_help(self) -> None:
        self.push_screen(HelpScreen())
