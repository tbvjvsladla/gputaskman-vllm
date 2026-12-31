# gputaskman deep dive

[Back to the quick start](UPSTREAM_README.md)

| I want to… | Start here |
|---|---|
| Set up the monitor | [PyPI](#install-from-pypi) · [Homebrew](#homebrew-macos-and-linux) · [Portable Windows](#portable-windows-download) · [Source](#clone-and-run) · [Browser](#run-the-tui-in-a-browser) · [NixOS](#nixos) |
| Check my hardware | [Windows](#windows-hardware-and-drivers) · [Linux and WSL](#linux-and-wsl) · [macOS](#macos-apple-silicon-and-intel) · [Multiple GPUs](#multiple-gpus) |
| Find a Linux driver or environment | [NVIDIA](#nvidia-on-linux) · [Grace](#grace-hopper-and-grace-blackwell) · [Containers](#containers) · [Radeon](#radeon) · [Mali](#arm-mali) · [Asahi](#asahi-linux) · [AMDGPU](#amdgpu) · [Intel](#intel-i915-and-xe) · [WSL](#wsl-host-counters) |
| Read the dashboard | [Screenshots](#screenshots) · [Keys and commands](#usage) · [System RAM and CPU](#system-ram-and-cpu) · [Windows memory](#dwm-spill-and-paged-read-these-carefully) · [WSL matching](#how-wsl-per-process-vram-is-matched) |
| Investigate a spike | [Compare snapshots](#comparing-snapshots) · [Record](#recording-a-session) · [Summarize](#summarizing-a-recording) · [Compare runs](#comparing-runs) · [Replay](#replaying-a-recording) |
| Understand a model reading | [Evidence and limits](#how-can-it-know-whats-inside) · [Runtime support](#llm-and-model-support) · [Model identification](#how-models-are-identified) · [Server metrics](#server-metrics) · [llama.cpp checks](#spot-checks-against-llamacpp) |
| Troubleshoot or contribute | [Privacy and troubleshooting](#privacy-and-troubleshooting) · [Probe costs](#probe-costs) · [Development](#development) · [Portable builds](#building-portable-releases) · [Next](#next) |

## Scope

**An `htop` for what's inside your GPU, not just how full it is.**

Windows with NVIDIA/AMD telemetry and Intel WDDM activity, plus Linux and WSL support (NVIDIA
everywhere, AMD, Intel, ARM Mali, and Apple silicon under Asahi Linux on native Linux; see
[Linux and WSL](#linux-and-wsl)) and macOS on Apple Silicon and Intel (see
[macOS](#macos-apple-silicon-and-intel)). A terminal UI
that connects per-process GPU memory and engine activity with loaded runtimes, model files, and
LLM buffer breakdowns.

Task Manager says "15 GB used." This tries to answer: *by what? Model weights? KV cache?
Your browser? The desktop compositor? And why is so much GPU memory in system RAM?*

**Scope: local GPU workloads, not cloud services.** Decision models, vision, speech, LLM inference,
training/fine-tuning (including Unsloth), graphics, and video all belong here. Visibility varies:
process memory and engine activity are measured; identifying individual models and their work
requires supporting evidence. A PyTorch/CUDA DLL alone cannot identify a model or prove training,
and a mapped file does not prove that model is resident on the GPU or being exercised.
CPU-only, NPU-only, and cloud workloads are out of scope.

![Live GPU overview with an LLM's weights, KV cache, and compute buffer breakdown](screenshots/overview.png)

> Early, experimental software. Device and process counters are measurements; classifications
> and GGUF-derived breakdowns are estimates. This does not dump VRAM or enumerate a game's textures.

## Install from PyPI

[gputaskman is on PyPI](https://pypi.org/project/gputaskman/). No repository clone is needed:

```powershell
uv tool install gputaskman
gputaskman
```

Or, with [pipx](https://pipx.pypa.io/):

```powershell
pipx install gputaskman
gputaskman
```

Works on Windows, Linux/WSL, and macOS with Python 3.11+ and the supported GPU/driver
configuration described below. Both installers keep the app in an isolated environment.
The shorter `gtm` command is also available. Upgrade with `uv tool upgrade gputaskman`
or `pipx upgrade gputaskman`; `gputaskman --version` shows what you have, and the TUI shows it
under the GPU panel. Each [release](https://github.com/shanselman/gputaskman/releases) lists what
changed. For Windows without Python, use the portable download below.

## Homebrew (macOS and Linux)

The Homebrew formula uses an isolated Python environment and works with Homebrew on macOS and Linux,
including Linuxbrew under WSL2:

```sh
brew tap shanselman/gputaskman https://github.com/shanselman/gputaskman
brew install shanselman/gputaskman/gputaskman
```

Upgrade with `brew upgrade gputaskman`. The formula follows tagged PyPI releases; Homebrew still
requires the supported GPU driver for device telemetry.

## Run the TUI in a browser

Textual can serve the same terminal UI through xterm.js, without a separate web interface:

```sh
uvx --from textual-dev --with gputaskman textual serve --host 127.0.0.1 gputaskman
```

Open the localhost URL printed by the command. This is Textual's experimental browser runner, not a
gputaskman web server; bind to localhost unless you have separately secured access.

## Portable Windows download

The [Releases page](https://github.com/shanselman/gputaskman/releases) is where tagged builds
publish two portable ZIPs: `gputaskman-VERSION-windows-x64.zip` for Intel/AMD Windows PCs, and
`gputaskman-VERSION-windows-arm64.zip` for native Windows ARM64. These are separate native builds,
not a universal executable.

Extract the **entire ZIP**, keeping `_internal` beside `gputaskman.exe`. Open Windows Terminal
or PowerShell in the extracted folder:

```powershell
.\gputaskman.exe
.\gputaskman.exe --once
.\gputaskman.exe --json
```

No Python, uv, CUDA Toolkit, model download, or installation is needed. A supported GPU with a
current Windows WDDM driver is required. Release builds of `gputaskman.exe` are code-signed with
Azure Trusted Signing; check with `Get-AuthenticodeSignature .\gputaskman.exe` (releases before
v0.5.0 are unsigned). There is no installer. Each ZIP includes licenses and a `.zip.sha256`
companion file is published for integrity checks.

## Windows hardware and drivers

Use **64-bit Windows 10/11** with a current WDDM driver and a terminal
(Windows Terminal is recommended). Live workload checks have included an RTX 4080 SUPER and an
RTX Spark N1X on Windows ARM64. CUDA workloads are supported on ARM64 with a compatible NVIDIA
driver and ARM64 CUDA runtime.

AMD live check: Radeon 860M Graphics on Windows 11 Enterprise build 26300, AMD driver 32.0.22050.1003.
During desktop/browser activity, WDDM reported per-process VRAM and AMD ADL reported GPU utilization,
clocks, and ASIC power; temperature, memory activity, and PCIe readings were unavailable. Vulkan/ROCm
workloads were not tested on this machine.

Windows 10 live check, reported by a contributor and not repeated by the maintainer: Windows 10 Pro 22H2
(build 19045, Korean display language), GeForce RTX 2080 SUPER (Turing, WDDM), NVIDIA driver 610.74,
gputaskman 0.4.5 from PyPI. Every process row used `Local Usage` / `Non Local Usage`; no fallback counter
was selected. A D3D12 test process holding four committed 256 MiB default-heap buffers appeared as a new
1.01 GB row; `diff` reported dedicated +1.02 GB and attributed +1.03 GB, `nvidia-smi` rose by 1036 MiB, and
both returned to baseline after the process exited. `nvidia-smi` listed every process's memory as `[N/A]`.
In the same session, DWM's `Dedicated Usage` read 1.34 GiB against 275 MiB of `Local Usage`.
The interactive TUI was not exercised.

Intel and Qualcomm adapters on Windows can use WDDM's per-process memory and engine counters. When those
counters are available, device GPU activity is the busiest WDDM engine after combining its process counters.
An Intel or Qualcomm adapter reporting at most 512 MiB of dedicated memory and more shared system memory is
treated as integrated: per-process local usage is shown as Shared RAM, not VRAM, while device dedicated and
shared counters remain separate. This is a DXGI-capacity heuristic. Qualcomm GPU activity uses the WDDM
adapter counter; temperature, power, clocks, and memory activity are not currently available on Windows.
Arc B580 behavior is covered by mocked counters but has not been validated on Intel hardware.
When a Windows telemetry provider does not supply a version, gputaskman reads the selected adapter's
`DriverVersion` from its exact PnP device's driver registry key. If that value is unavailable, the
driver remains unknown.

## Clone and run

Install [Git for Windows](https://git-scm.com/downloads/win) and
[uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. With WinGet:

```powershell
winget install --id Git.Git --exact
winget install --id astral-sh.uv --exact
```

Open a new PowerShell window so those tools are on `PATH`, then:

```powershell
git clone https://github.com/shanselman/gputaskman.git
cd gputaskman
uv run --locked gputaskman
```

**That's it.** uv obtains the pinned Python version if needed, creates `.venv`, and installs
the locked dependencies. The first run needs internet access. There is no CUDA Toolkit,
Visual Studio, administrator session, API key, or model download required to monitor the GPU.
NVML ships with the NVIDIA driver; AMD ADL is supplied by supported AMD Windows drivers.

Already have Python 3.11+ and prefer pip?

```powershell
git clone https://github.com/shanselman/gputaskman.git
cd gputaskman
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\gputaskman.exe
```

No PowerShell activation script or execution-policy change is needed. The pip route resolves
compatible dependencies; the uv route uses the checked-in lockfile.

If an alternate package index makes `--locked` report a stale lockfile on an unchanged checkout,
`uv run --frozen gputaskman` uses the checked-in lockfile without re-resolving it. `--frozen`
skips the consistency check, so do not use it after changing dependencies.

## Linux and WSL

Tagged releases include portable Linux builds: `gputaskman-VERSION-linux-x64.tar.gz` and
`gputaskman-VERSION-linux-arm64.tar.gz`. They need glibc 2.35 or newer (Ubuntu 22.04, Debian 12,
or newer) and an NVIDIA driver (or, on native Linux, an AMD GPU on the `amdgpu` driver, an Intel GPU on `i915`,
an older AMD GPU on `radeon` (temperature and clock only), an ARM Mali GPU on `panfrost`/`panthor`,
an Apple silicon GPU on Asahi Linux's `asahi` driver,
or a Huawei Ascend 310P with `npu-smi`). NVIDIA works natively, in containers, and in WSL:

```bash
tar -xzf gputaskman-VERSION-linux-x64.tar.gz
cd gputaskman-VERSION-linux-x64
./gputaskman
```

Or clone and run from source, in a Linux or WSL shell:

```bash
git clone https://github.com/shanselman/gputaskman.git
cd gputaskman
uv run --locked gputaskman
```

What can be measured depends on where it runs, and the UI says which mode it is in.

On native Linux, Ascend chips are listed individually. Their device memory and per-process memory
come from `npu-smi`; AI-core and memory-bandwidth activity come from its watch stream, not
per-process engine counters. Memory refreshes every 10 seconds, and a failed refresh or stale watch
is reported as unavailable. The contributor reported testing an Atlas 300I Duo with a vLLM
workload; driver version and these subsequent fixes have not been independently validated on hardware.
Ascend container and PID-namespace behavior is not validated.

| | Native Linux | WSL, interop on (default) | WSL, interop off or `--no-host` |
|---|---|---|---|
| Device totals, load, temperature, power, clocks | NVML / DRM | NVML / AMD SMI | NVML / AMD SMI |
| Per-process VRAM | NVML, measured by host PID; in a container, local-owner guesses are separate (`?`) | Matched from the Windows host, marked `*` or `?` | `n/a` |
| Per-process GPU load | NVML (SM, encoder, decoder) | `n/a` for Linux processes | `n/a` |
| NUMA placement on NVIDIA C2C | Local process mappings by CPU node and, when visible, the selected GPU's HBM node | — | — |
| Spill / Paged | Not available (blank) | Windows rows only | Not available |
| WSL VM total, Windows apps | — | Windows host counters | — |
| Runtimes, model files, LLM breakdown | `/proc/<pid>/maps`, command line | Same | Same |

### NVIDIA on Linux

On NVIDIA, device VRAM uses NVML's v2 memory reading when available, consistent with the device telemetry
reading. If v2 is unavailable, the legacy reading is used and reported as such; it may include
driver-reserved memory, and `device.mem_reserved` is `null` because the legacy API does not provide it.
The TUI's free memory is NVML's own free reading (`device.mem_free` in JSON),
not total minus used; it is omitted when unavailable. Windows WDDM uses a different adapter counter,
so its value need not match NVML.

**Native Linux** reads per-process memory from NVML's running compute and graphics process lists
and per-process SM, encoder, and decoder load from NVML utilization samples. Linux has no
equivalent of WDDM's shared-memory or commit counters, so Spill and Paged stay blank rather than
showing zero. Only processes you can inspect are listed; other users' processes need `sudo`.

JSON uses `null` for unavailable counters, not a measured zero: spill/commit/paged values on
native Linux, and per-process engine load for WSL Linux rows. If either NVML process list hides a
process's VRAM, that row and the native Linux attributed total are unknown (`null`). Other measured
rows, device-wide memory, and independently available engine readings are unaffected. Windows host
rows retain their measured counters.

### Grace Hopper and Grace Blackwell

**Grace Hopper and Grace Blackwell.** On native Linux, when NVML confirms NVLink-C2C for
the selected GPU, the device panel shows CPU memory capacity per NUMA node. Select a process
to see its resident mappings in the inspector, or run `gputaskman --once`. For example,

```text
C2C   CPU capacity N0 478.57 GB   HBM on NUMA node N1
NUMA resident mappings   CPU RAM N0 298 MB   mapped HBM 256 MB
```

CPU RAM is GPU-reachable. It includes ordinary process memory. Linux's `/proc/<pid>/numa_maps`
shows where pages reside but cannot tell which ones the GPU accessed or which hold weights,
KV cache or experts. Shared pages can appear in several mappings. Mapped HBM can overlap
NVML's VRAM reading. These counts never increase attributed VRAM or trigger spill warnings.

A contributor checked native Linux arm64 with Pythia-160M on GH200 (R580 and R620),
GB200 (R595) and GB300 (R620). Touching another 8 GiB of CPU RAM changed the mappings
while attributed VRAM stayed flat. Only the R620 GH200 exposed HBM as a NUMA node in
these runs. Binding 256 MiB there changed mapped HBM from zero to 256 MiB while NVML
still reported 730 MiB for that process. On a two-GPU GB200 system the checks covered
adapter selection, rendering and scan rotation. Multi-GPU systems with visible HBM nodes and
models with hundreds of GiB of resident CPU memory remain **unvalidated**.

In `--json` and recordings, `c2c.cpu_total_bytes` gives each CPU node's capacity from sysfs.
`c2c.hbm_status` is `online` when NVML identifies a visible memory-only node for this GPU
(`hbm_node`), `not_exposed` when no HBM node is visible, or `unknown` when the pairing is
uncertain. The driver can still report VRAM in all three cases.

Only local process rows have `numa.cpu_bytes` by node and `numa.hbm_bytes` for the selected GPU.
Zero means a successful scan counted no pages there. An unavailable count is `null`.
`numa.sampled_at` records the scan time in Unix seconds. A deferred or interrupted scan
keeps the last verified placement and its age. Five consecutive timeouts when first in line
clear that placement.
The TUI and recorder scan the top 25 local rows and rows at or above 2% GPU usage.
A walk cut short by an earlier one gets priority next time. Other expired readings rotate
by last attempt. The TUI divides the 150 ms scan budget
among the GPUs shown. Budgeted scans use a 1 KiB read buffer to limit read-ahead between
deadline checks, but a single kernel read can still block. A large process can exceed the remaining time on every attempt
and never show a reading. Use `--once` or `--json` for all local rows without a deadline.
`reason` explains failed or deferred readings. `gputaskman diff` and `gputaskman replay` show
recorded C2C and per-process NUMA placement separately from measured VRAM. Unresolved host PIDs
never supply a local `/proc` path. Systems without confirmed C2C omit both sections.

### Containers

**Containers** (Docker, Kubernetes, rented GPU boxes) need one more step: NVML reports *host*
PIDs, which mean nothing in the container's `/proc`, and the container cannot see the host PID of
its own processes. gputaskman pairs NVML's unresolved PIDs with the container's processes that
have `libcuda.so` mapped (NVML-only tools such as `nvidia-smi` open the same device files but
never load libcuda). Both PID namespaces number processes in creation order, so the pairing is by
order: `?` marks an order guess, even when candidate counts match or a new NVML PID and local
candidate appear together while gputaskman runs. Those starts keep a pairing stable, but do not prove
ownership. A device handle and mapped `libcuda.so` do not prove that a process owns a live NVML context,
and another container may have the same number of GPU processes. `*` is reserved for a unique ownership
explanation or when all viable matches give exactly the same bytes.

Some drivers report the container's own PIDs instead. On 15 hosts measured in Docker containers with their own PID
namespace (Vast.ai, drivers 535–620, x86, GB10, GB200, GB300), every host on NVIDIA's open kernel module listed
container PIDs and every proprietary-module host listed host PIDs; the same driver version (595.91) went both ways.
The flavor is read from `/proc/driver/nvidia/version`. NVML PIDs are trusted as local only on the open module, and
only when every NVML PID is a local process holding an NVIDIA device (and every compute PID also maps `libcuda.so`);
then the rows are measured local rows as on bare metal. On the proprietary module, when the flavor is unknown, or when
one PID does not resolve, the whole sample takes the host-PID path below. Not yet validated: Kubernetes, Podman, `--pid=host`.

Guessed local rows carry `vram_attributed: false`, `vram_bytes: null` and the candidate's bytes in
`vram_inferred_bytes` with `vram_inferred_by: "order"`. They are display hints, not measured process
peaks in `summary` or a budget for a model breakdown. Local GPU% and engines are `null` with an
`engine_unavailable_reason`: the host's engine readings do not establish which local process did the work.
Independently evidenced model files still supply metadata and model/flag-based estimates, with an
explicitly unknown process VRAM total; neither those estimates nor the mapped file prove GPU ownership.
Recognized LLM runtime names/signatures can still query their own exclusive listeners for API evidence
without a mapped model file; a generic process's path-argument or installed-model hints cannot enable a probe.
Every NVML host PID is retained as `H:<pid>` / `(unresolved host PID)` (`host: "nvml"` in JSON), never
looked up locally. Those rows preserve measured memory and engine counters under the driver's actual
PID. Only their measured bytes enter the attributed total, once, not again through a local guess.
Hidden host memory leaves that total unknown. These host processes may be local to this container,
in another container, or on the host; an unmatched PID is not proof that it is outside this container.
If PID-namespace detection fails, the same conservative split applies: an existing local PID with the
same number does not prove that it is NVML's host process.

Live check, on a Vast.ai Docker container (Ubuntu 22.04, RTX 3060 Ti, driver 580.82.09): two
PyTorch jobs already running at startup, a third started while watching, and one killed, were all
matched to the right container PIDs with their NVML sizes (1.12, 2.52 and 1.59 GB) and live GPU%.
The startup matches are order guesses; this check does not validate the ambiguous equal-count,
cross-container case. A process started while watching remains an order guess; its pair is merely
kept stable by the observed start. The earlier live GPU% values followed guessed matches; they are now
retained only under the measured host PID. The revised dual-row presentation is covered by synthetic
tests, not a new hardware validation.
An Ollama `qwen3:0.6b` runner was detected and named from Ollama's store with `api+mapped+cmdline`
evidence, its weights / KV-cache / compute split shown, and the TUI rendered.

Live check, bare-metal Linux (CachyOS, kernel 7.3.3, same PID namespace, no matching needed) on a
laptop with an RTX 4050 Laptop GPU (driver 620.70.06) and an AMD Phoenix iGPU: every per-process size
matched `nvidia-smi` (a llama-server with Qwen2.5-1.5B Q4_K_M at `-ngl 99 -c 4096` showed 1.19 GB
against 1218 MiB, and `gputaskman diff` put the device change at +1.20 GB, against +1224 MiB from
`nvidia-smi`). The model was identified with `api+mapped+cmdline` evidence, and with
`-lv 4 --log-file` the runtime-reported CUDA0 load-time sizes (935 MB weights, 112 MB KV cache)
matched the GGUF-based estimates; these log events are history, not current allocation measurements.
During generation the TUI showed the server at 96% GPU% against 95% from
`nvidia-smi pmon`.

### Radeon

**Older AMD GPUs on the Linux `radeon` driver** are listed by name and can report the card-local
hwmon temperature and GPU clock when the kernel exposes them. The driver does not provide usable
device or per-process memory and GPU-load counters to gputaskman, so those counters remain unavailable
rather than being guessed. Processes holding a DRM device may still be listed, but their GPU memory
and load are unknown. This path is fixture-tested, not yet validated on Radeon hardware.

### ARM Mali

**ARM Mali GPUs on native Linux** are detected with the upstream `panfrost` and `panthor` DRM
drivers, including render-only devices. This does not support proprietary `/dev/mali*` drivers or
older Mali GPUs using `lima`. ARM64 CPU support alone does not imply support for its GPU.
No vendor library or extra package is needed.

Mali uses unified system RAM, not dedicated VRAM. A client's `drm-resident-memory` bytes appear
in the VRAM column only when its `drm-shared-memory` (and every other reported shared region)
is zero, it has one visible holder, and it was opened through a render node. Otherwise VRAM is
`n/a`; reachable system bytes remain available as `gtt_resident_bytes` in JSON and in the inspector,
never summed. Missing or malformed counters are unknown, not zero. Device-wide used/total memory,
free memory, and GPU load remain unavailable rather than treating system RAM as GPU capacity or
summing clients. Shared and Paged stay unavailable.

Per-process load uses `drm-engine-*` nanosecond deltas when supplied by the kernel. Older kernels
or disabled profiling may provide no timing counters, so load stays `n/a` independently of memory.
Profiling is administrator-managed; gputaskman never writes sysfs settings or enables it.
Panfrost's kernel timings include CPU scheduling/interrupt latency, not just hardware execution time.
Platform GPUs have no PCI address: processes are paired through the exact device's DRM nodes,
not the driver name or GPU index. GPU model names remain generic when the driver exposes no model.
Interfaces: [DRM fdinfo](https://docs.kernel.org/gpu/drm-usage-stats.html),
[Panfrost](https://docs.kernel.org/gpu/panfrost.html), and
[Panthor](https://docs.kernel.org/gpu/panthor.html).

**Not validated on Mali hardware.** Tests use synthetic sysfs/fdinfo fixtures based on upstream
kernel interfaces. To validate a board, include its GPU/SoC, distribution, kernel and driver,
`gputaskman --list-gpus`, and `--json` output while idle and during a known graphics workload.
Review process names and paths before sharing output. Compare the process counters with its
`/proc/<pid>/fdinfo/<fd>`; unavailable counters are expected on older/vendor kernels.

### Asahi Linux

**Apple silicon GPUs on Asahi Linux** (the `asahi` DRM driver) are detected as platform devices,
like Mali, and named from the devicetree (for example `Apple M2 GPU (G14G, asahi)`). The display
controller (`apple-drm`) is a separate DRM device and is not listed as a GPU. No vendor library is needed.

The `asahi` driver publishes no DRM fdinfo today: `/proc/<pid>/fdinfo/<fd>` for its render node has
no `drm-*` fields. So gputaskman lists every inspectable process that holds the GPU's nodes with
the reason `no_fdinfo` (`vram_unattributed_reason` and `engine_unavailable_reason` in JSON). Their
GPU% is `n/a`. Their memory column shows a `~` **estimate**: the size of the GPU's DRM node mappings
in `/proc/<pid>/maps` (buffers the process mapped for CPU access; JSON `vram_mapped_estimate_bytes`).
Unmapped buffers are missing and shared buffers can appear under several processes, so the estimate
is never summed, sorted on or used for model budgets, and a process with nothing mapped shows `n/a`.
Device-wide memory and load are unknown; the GPU shares system RAM, which is not counted as GPU capacity.
The clock line shows the maximum from the devicetree's operating points (a static value; the current
clock is not exposed). Temperature and power are read from `macsmc_hwmon` sensors labelled
`GPU Temperature*` / `GPU Power` when the devicetree exports them (stock kernels don't yet).
For platform GPUs (Asahi and Mali), PCIe, video/memory clocks, P-states, power limits and the
separate Shared/Paged columns don't apply and are left out instead of shown as N/A.
If a future kernel prints the standard `drm-resident-memory`/`drm-shared-memory`/`drm-engine-*`
fields, they replace the estimate and are read the same way as Mali's (covered by synthetic tests only).

Validated on an Apple MacBook Air (M2, 2022; AGX G14G, `apple,agx-t8112`) running kernel
`7.2.15+2-asahi_1` with the niri compositor: `--list-gpus` shows the GPU, the processes listed match
the holders of `/dev/dri/renderD128` and `/dev/dri/card1` found in `/proc/*/fd`, and a process that
opens the render node appears with `no_fdinfo` and disappears after closing it. On the same machine the
contributor saw `~` estimates (niri ~14 MB, a Chromium GPU process ~94 MB, holders with nothing mapped as `n/a`)
and `clock max 1398 MHz`; there is no per-process ground truth to check the estimate against. That machine's
devicetree exports no SMC GPU sensors, so temperature and power read N/A there: the `macsmc_hwmon` lookup is
covered by synthetic tests only. The scan budget and per-process cache for the `maps` reads were added after
that run and are not yet re-validated on hardware. Other Apple SoCs (M1, M1/M2 Pro/Max/Ultra) are not validated.

### AMDGPU

**AMD GPUs on native Linux** (the `amdgpu` driver) need no ROCm, AMD SMI, or extra package: the
kernel already exposes what's needed.

| | Source |
|---|---|
| Device VRAM, GTT, load, temperature, power, clocks, fan, PCIe link | `/sys/class/drm/card*/device` and its `hwmon` |
| Per-process VRAM and GTT | `drm-resident-vram` / `drm-resident-gtt` (older kernels: `drm-memory-*`) and `drm-shared-*` in `/proc/<pid>/fdinfo/<fd>` |
| Per-process engine load (gfx, compute, video) | `drm-engine-*` busy time, sampled twice (`n/a` until a new client has two samples); `n/a` for ROCm/HIP processes (see below) |

GTT is GPU-accessible system RAM, so it fills the Shared column (and `shared (in system RAM)` for
the device), like WDDM's non-local usage. On an APU (an integrated GPU, detected by amdgpu not
reporting a VRAM vendor, a heuristic validated on one APU) GTT is the GPU's normal memory and "VRAM"
is only a RAM carve-out, so GTT is still shown but never flagged as spill, and an LLM's memory is its
VRAM plus GTT. The SDMA engine (`dma`) fills the COPY column. Paged stays blank: there is no commit
counter. VRAM and Shared are charged to a process only when nothing else can hold its bytes: each of
its DRM clients has a usable `drm-client-id` and exactly one visible holder, was opened through a
render node (`/dev/dri/renderD*`), and reports zero bytes in every `drm-shared-*` region.
Then its resident VRAM and GTT are its own and add
up without double counting. Otherwise the process shows VRAM and Shared as `n/a` (`null` in JSON, with
`vram_unattributed_reason`) and its bytes stay in *unattributed*:

- **Missing client identity**: fdinfo has no usable `drm-client-id`. Duplicate descriptors or
  another holder of the same client can't be ruled out, so GPU% is `n/a` too
  (`engine_unavailable_reason: "client_id"` in JSON).
- **Shared client** (fd passing, fork; 1Password and its crash handler on the test desktop): one set of
  counters, and nothing says which process uses it. GPU% is `n/a` too.
- **Shared buffers** (a window a compositor imports, video frames): `drm-shared-*` counts a buffer by
  where it *prefers* to live, resident or not, while `drm-resident-*` counts where buffers *are*, so
  resident minus shared is not private memory and is never computed.
- **Primary node** (`/dev/dri/card*`, typically a compositor): root-owned logind keeps a copy of that
  fd, which a normal user can't see, so a single holder can't be proven.
- **Legacy**: older kernels whose amdgpu fdinfo lacks `drm-shared-vram`/`drm-shared-gtt`, or any DRM
  client without the recognized residency and sharing counters needed to prove private memory.
- **Incomplete**: some of the process's fds or fdinfo could not be read (GPU% is `n/a` too).
- **Partial scan**: the TUI's 50 ms listing budget ran out this refresh, so a process it skipped might
  hold the same client (GPU% is `n/a` too). Expected to be rare on a desktop (~9 ms for ~8,000 fds,
  not yet re-measured with this rule); one-shot output always scans fully.

The inspector and JSON (`vram_resident_bytes`, `gtt_resident_bytes`) still show every buffer the
process can reach, shared ones included; the same buffer can appear under several processes, so these
are a reference and are never summed. Unparseable or missing values are unknown (`null`), not 0. amdgpu has no device-wide
video engine counter, so the device's encode/decode load stays N/A; per-process video load is
measured. On VCN 4 and later (RDNA3 and newer, including the RX 9070) decode and encode share one
ring, so it is reported as `video` rather than split. Only processes you can inspect are listed; the header and JSON (`process_status`) say how many could not be, and `sudo` includes other users'. `--gpu 1`
selects the next card, such as an APU's integrated GPU next to a discrete one. A ROCm/HIP process
(tagged `HIP`) has its VRAM in fdinfo like any other. Its GPU% is not: HIP submits compute through user-mode queues on `/dev/kfd`, which the kernel
does not time per process, so a process holding `/dev/kfd` shows engines as `n/a` (`null` in JSON)
rather than a measured-looking 0. The device's `AMD gfx` load does include that work.
This path is native-Linux only; under WSL the GPU is `/dev/dxg`, with no DRM driver involved.

Live check, bare-metal Arch-based Linux (kernel 7.2.15, `amdgpu`), Radeon RX 9070-series (Navi 48)
plus a Radeon 610M iGPU: both cards were found, named, and read; VAAPI HEVC encode and decode with `ffmpeg`
each showed as a `video` row at ~95-100% video load (on the RX 9070 both were charged to amdgpu's
unified `enc` ring, hence `video`); desktop processes' VRAM summed
to less than the card's used VRAM, with the compositor's imported windows listed as shared.
llama.cpp's ROCm server image (`ghcr.io/ggml-org/llama.cpp:server-rocm`, Qwen3-4B-Instruct-2507
Q4_K_M, `-ngl 99 -c 8192`, next to a running game) showed as an `LLM` row with `llama.cpp+ggml+HIP`
and 3.95 GB of VRAM, matching the 2.49 GB of weights plus 1.21 GB of f16 KV cache plus compute
buffers, and the 4.11 GB KFD reports for the process in `/sys/class/kfd/kfd/proc/<pid>/vram_*`.
While it generated at 103 tok/s the device read 99% gfx and 339 W, but fdinfo had no engine lines
for it, which is why ROCm rows show engines as `n/a`. PyTorch-ROCm has not been run on this path.
That check predates the stricter attribution above (no subtraction of shared bytes; render-node,
single-holder and complete-scan requirements; per-client timestamps; PID-reuse checks), which is
covered by unit tests only and **not yet validated on AMD hardware**.

### Intel i915 and Xe

**Intel GPUs on native Linux** (the `i915` driver) use the same DRM fdinfo path, with these differences:

| | Source |
|---|---|
| Device temperature, power, GT clock, throttle, load and video | `hwmon`, `gt/gt0`, the i915 performance counters and RAPL's uncore zone. Power is the rate of the cumulative energy counter between two refreshes, so it is `n/a` on the first: the hwmon counter on a discrete card, the uncore RAPL zone on an integrated GPU (root-only). Without a GPU temperature sensor, an integrated GPU falls back to the CPU package sensor (`coretemp`), labelled as shared with the CPU. The GT clock is the actual frequency (`rps_act_freq_mhz`, the requested one as fallback); throttle reasons come from `throttle_reason_*`. GPU % is the busiest engine's busy share from the performance counters and video is the video engine's share (unified decode+encode, so `enc`/`dec` stay unset); both need root (`perf_event_paranoid=2` here blocks normal users), otherwise `N/A` with a reason |
| Device VRAM total | The size of the local-memory PCI window (`resource2`), an **estimate**: kernel-owned memory is missing from the sysfs view, resizable BAR rounds to a power of two, and a partial window can be smaller than the card, so the total can differ from the card's memory. A window under 1 GiB (an integrated GPU, or a discrete card without resizable BAR) shows `N/A` (`null` in JSON). Free memory is never shown for Intel |
| Device VRAM used | The sum of its clients' resident memory: i915 has no device-wide counter, so buffers shared between processes can be counted twice, and kernel-owned memory and processes gputaskman can't inspect are missing. Local memory on a discrete card, system memory on an integrated GPU. The UI, `--once`, `--json` (`memory_note`) and `gputaskman diff` all say so. `n/a` when any client's memory is unknown |
| Integrated or discrete | An iGPU has no `local0`, so a card with a local-memory window of 1 GiB or more is discrete, and so is any card whose fdinfo reports local memory, even when its window is smaller |
| Per-process VRAM and Shared | `drm-resident-local0` and `drm-resident-system0`, plus their `stolen-` regions (the firmware-reserved part of each), under the same private-client rules as AMD. On an integrated GPU there is no local memory: a provably private client's `system0` bytes are its GPU memory in the VRAM column, and Shared stays `N/A` (system memory is its memory, not spill). On a discrete card `system0` is memory the GPU's buffers currently sit in, including buffers placed there on purpose, so Shared there (like AMD's GTT) is where they are, not proof they were pushed out of VRAM. The shared gate needs only the regions the device has, so a discrete card with a missing `drm-shared-local0` still shows `n/a` (`legacy`), while an integrated client with shared buffers shows `n/a` (`shared_buffers`). A region value that can't be parsed makes that figure `n/a`, not a smaller number |
| Per-process engine load (3d, compute, copy, video) | `drm-engine-render`, `-compute`, `-copy`, `-video`, `-video-enhance` busy time, sampled twice. `n/a` where the driver reports none (before Gen 8). A class with several identical engines (`drm-engine-capacity-*`, such as video on an Arc) is not divided by its capacity, so one busy engine reads 100% |

Device memory bandwidth and the PCIe link are `n/a`: i915 has no device-wide bandwidth counter, and its
sysfs link fields can report the power-on default instead of the live link. Device GPU load and video load
come from the i915 performance counters and need root; power comes from RAPL's uncore zone on an integrated
GPU and needs root too.
The load readings sample every exposed `*-busy` engine instance, including compute and additional
video/copy engines, and use the busiest instance rather than averaging across idle engines. Discrete
PMUs are matched by PCI address (`i915_<PCI BDF>`); the legacy `i915` PMU is used only for an integrated
card. If multiple cards resolve to the same PMU, their load stays `N/A` with an attribution reason.
Each collector opens device counters only for its selected GPU and owns those handles and baselines;
closing one does not reset another collector's readings.
Xe primary-GT clocks use the [kernel's documented frequency sysfs interface](https://docs.kernel.org/6.18/gpu/xe/xe_gt_freq.html)
under the selected PCI device's `tile0/gt0/freq0`: `act_freq` is actual, `cur_freq` is requested,
and `rp0_freq` is the reported hardware maximum. A measured actual frequency of zero is retained
when the GT sleeps, even if the minimum/requested frequency is 400 MHz; the request is used only
when the actual reading is unavailable. This reads the primary GT only, not the media GT or other
tiles, and writes no frequency/limit settings.

For Xe throttling, prefer the aggregate `freq0/throttle/reasons` snapshot when available. Older
kernels use the separate `reason_*` files; active reasons remain reportable, but failed reads prevent
claiming idle. An unavailable reading remains unknown. i915 retains its existing paths and behavior.
Live check: Arc Pro B65 (`8086:e222`), xe, Linux 7.0.0-43-generic, 2026-11-15: minimum/requested
400 MHz, reported maximum 2400 MHz, and a readable idle throttle snapshot. No workload was started
or throttling induced. Active throttle reasons and missing-node handling are fixture-tested;
other Xe cards, integrated Xe, multiple tiles and active hardware throttling are not validated.

Intel GPU temperature lookup also recognizes GPU-owned `pkg` and `gpu` hwmon labels before
`edge` and the legacy `temp1_input` fallback. This does not borrow CPU or another GPU's sensors.
A contributor's ASUS Arc Pro B70 (`8086:e223`, subsystem `1043:8020`) on `xe`, Linux
7.0.0-43-generic, exposed `temp2_label=pkg` with no `temp1_input`; the previous lookup returned
`N/A` despite that readable sensor. On 2026-11-19, 71 captured device samples after this fix were
within 1°C of the same driver sensor read immediately afterward. This validates the sensor
handoff, not absolute temperature accuracy. The capture included a planned 60-second, 2 GiB
Vulkan memory check at unchanged 400–2800 MHz requests and a pre-existing 310 W cap: no reported
memory errors, new kernel entries or PCIe AER increments. It was not the tool's standard
five-minute run or a full-VRAM stability test. The same run observed 2800 MHz in 59/60 load
samples and private process VRAM of 2,174,844,928 bytes, agreeing with that process's Xe fdinfo.

**Intel `xe` per-process counters** use the same ownership and sharing rules. Resident `vram*` regions
supply local memory and `gtt` supplies GPU-accessible system memory; CPU-only `system` memory and the
distinct `stolen` region are not charged. Every reported region must have a valid zero `drm-shared-*`
counter before memory can be charged privately. On an integrated GPU, private GTT is its GPU memory,
not spill. Device-wide memory remains a labelled client sum / PCI-window estimate, not a device counter;
this path adds no new device-wide load or sensor probes.

Xe engine load uses deltas of paired `drm-cycles-*` and `drm-total-cycles-*` GPU ticks, not CPU wall time.
GPU% is the busiest engine with a valid interval this refresh; a stalled, reset or newly seen engine
does not hide another engine that advanced. Omitted engines are unknown, so a partial reading can
understate the process's busiest engine; if none has a valid interval, GPU% is `n/a`. As with i915,
engine-class capacity is not divided out.

Contributor check, not repeated by the maintainer: B65 (`8086:e222`), `xe`, Linux 7.0.0-43-generic.
Thirty read-only scans of nine existing GPU processes produced 270 process-load readings (0-3.119%),
with median scan time 13.196 ms and maximum 17.044 ms. No workload was started. Rates under controlled
load and the sharing gate against a known shared buffer have **not been validated on hardware**.

Live check, reported by the contributor and not repeated by the maintainer: Linux 6.12, an Arc A770 (discrete, 16 GiB
BAR) and a UHD 730 (integrated) on `i915`. Both cards were found, named, and selectable with `--gpu`; the Arc showed
per-process VRAM and engine load, and the TUI rendered both. The fdinfo formats of both drivers, taken from the kernel
sources, are covered by unit tests. **Not validated by the maintainer on hardware:** `xe`, Arc cards without resizable BAR, and
multi-GPU systems other than that pair.

Live check on an integrated GPU (ASUS Vivobook 14 X1404VA, Intel Core 3 100U Xe-LP, `i915`, kernel 7.3.1, Mesa 26.2.5):
the card is found and named, the header shows the actual GT clock (`GT 300/1250 MHz`) with no throttle reasons active,
and a headless `vkmark` run shows as a 3D/game Vulkan row at 82% GPU. Per-process memory stays `n/a`
(`shared_buffers`): the compositor imports every window, so no client is provably private. The `gtt_resident_bytes`
reference and the engine percentages are still measured.

Live check of the root-only readings on the same machine (`intel_gpu_top` from intel-gpu-tools as reference,
`perf_event_paranoid=2`): under `vkmark` load the header's GPU % reads 48-95% against `intel_gpu_top` Render
51-92% across scenes, and power reads 0.4 W idle against its 0.4 W (under load 9.0 W against 6.5-6.8 W in a
nearby window; scenes vary, and uncore is approximate while the CPU is active). A VA-API `ffmpeg` decode loop
drives the video engine to 99.9% on both (`intel_gpu_top` Video 99.4-99.9%). Without root the three stay `N/A`
with a reason, while the GT clock, throttle and per-process rows keep working.
Per-PCI PMU selection and compute/secondary-engine coverage are regression-tested with synthetic
counters, **not yet validated on hardware**; the live check above covers only the Vivobook's exercised engines.

### WSL host counters

**WSL** is different, because Windows owns the GPU. Linux cannot see how much VRAM its own
processes use: `nvidia-smi` lists no processes, NVML's per-process samples carry *Windows* PIDs
(never looked up in Linux's `/proc`), and Windows charges all Linux GPU memory to the VM worker
process, `vmwp.exe`. When WSL interop is enabled (`/proc/sys/fs/binfmt_misc/WSLInterop` reads
`enabled`), gputaskman starts one long-lived `powershell.exe` that reads the Windows GPU counters
through the same PDH array API as the Windows backend and streams them back once a second:

- **WSL VM (`vmwp.exe`)** reports the exact total of Linux GPU memory, across every distro, WSLg,
  and Docker Desktop, when the host provides its Local Usage counter.
- **Windows apps** appear as `W:<pid>` rows with their VRAM, shared system memory, paged, and engine load.
  Windows and Linux PIDs are separate namespaces, so the prefix keeps them apart.
- **Linux rows** get a size by matching `vmwp.exe`'s GPU contexts to Linux processes (below).

One-shot `--once` / `--json` waits up to 15 s for a host adapter memory reading. When host data is
incomplete or unmatched, `attributed` is `null`, not zero, and `host_status` / `counter_status` explain why.

Each host counter is tracked separately: missing readings are `null` in JSON and `n/a` or blank on
screen, not measured zeros. Engine load can still be available when memory is unknown. Paged is an
estimate shown only when Local Usage, Non Local Usage, and Total Committed were all observed.

The first host sample takes about 2.5 s; the TUI shows `starting` until then, and `--once` waits
for it. The host adapter is paired with the NVML or AMD SMI device by memory usage, because WSL's adapter
LUIDs differ from the host's. An ambiguous pairing, or a zero or unavailable device memory reading
that cannot establish a match, shows `unmatched` instead of guessing. With other
Hyper-V VMs or Windows Sandbox running, the row is labeled `VM worker` because it cannot be tied
to WSL alone. `--no-host` turns the host stream off; without interop you get device-wide numbers
and a list of the Linux processes that hold `/dev/dxg`, with VRAM shown as `n/a`. On AMD GPUs in WSL,
device discovery and telemetry use ROCm's `amdsmi` Python bindings (`/opt/rocm-wsl/share/amd_smi` or
`/opt/rocm/share/amd_smi`), reading VRAM via `amdsmi_get_gpu_memory_total` / `amdsmi_get_gpu_memory_usage`
(the contributor observed uninitialized `vram_used` from `amdsmi_get_gpu_vram_usage` in their
`rocm-wsl` build). That fallback is never used in WSL, even when its bytes happen to fit.
Missing or out-of-range usage stays `null`/`N/A`, not a cached value or a clamped zero.
The existing per-refresh `/dev/dxg` holder scan also records whether the monitor holds a context;
host attribution reuses it rather than scanning every process's file descriptors again.

#### AMD on WSL

**AMD WSL prerequisites are user-managed.** Native Linux ROCm/AMD SMI packages alone do not provide
the WSL bridge. Check AMD's supported GPU and Windows-driver matrix, then follow the official
[ROCDXG instructions](https://github.com/ROCm/librocdxg#readme) for matching `rocdxg-amd-smi-lib`
and `rocdxg-roct` packages. An AMD CPU alone does not establish support. gputaskman does not install
packages, change drivers, enable WSL, or modify loader configuration. `--list-gpus` prints a
discovery failure and recommendation to stderr; the TUI and one-shot reports expose it as
`counter_status` (JSON: a string, or `null` when there is no warning). Missing bindings/libraries,
initialization failures, no usable device, and a wrapper/library major-version mismatch are
distinguished. The wrapper loads its own library; gputaskman never preloads a replacement.

AMD SMI sessions are shared across discovery and live collectors, so constructing or closing one
does not shut down another's library session. An edge-temperature critical limit of zero means
unsupported, following AMD's CLI; a measured current temperature of zero with a supported limit
remains zero. Unsigned unknown power-cap sentinels are not watts. Windows host process counters
can overlap on some drivers: if their sum exceeds device capacity, WSL's JSON `attributed` is
`null` with a warning. Raw per-process readings are retained; the adapter reading remains the
device total, and inferred Linux children are never added to their VM row.

Contributor-reported AMD WSL check: Windows 11, Ubuntu 24.04 under WSL2 kernel
6.6.87.2-microsoft-standard-WSL2, Radeon RX 7900 XTX 24 GB, Adrenalin 26.20.15.07 and
amd-smi 1.2.2 under `/opt/rocm-wsl`, with three llama-server instances and PyTorch/HIP.
The contributor reported device telemetry and host VM/context matching; those workloads have not
been independently repeated.

Maintainer read-only check on the revised code (2026-11-13): Windows 11 build 26300, Radeon 860M
(`1002:1114`), Windows driver 32.0.22050.1003; Ubuntu 26.04 under WSL2, native x86_64 Python 3.14,
matching WSL AMD SMI wrapper/library 1.2.2 and ROCDXG 1.2.2. `--list-gpus`, `--once`, and JSON
identified the adapter; host pairing succeeded. Thirty device samples had no failures (median
6.27 ms, max 9.09 ms); first discovery was 71.87 ms. Unsupported edge temperature and power cap
stayed unknown; zero memory activity stayed zero. Creating and closing a second collector for
the same adapter did not break the first. No new GPU workload was launched: real multi-adapter
hardware, model-load/context attribution, and AMD SMI on Windows remain unvalidated (the Windows
smoke check used ADL). The raw driver readings can exceed physical VRAM or overlap across host
processes; these checks do not establish that the driver reports uniquely attributed bytes.

### How WSL per-process VRAM is matched

`vmwp.exe` exposes one GPU-memory instance per guest GPU context, all with the same name: sizes
without owners. Measured on WSL2 with driver 610.88, every Linux process that opens `/dev/dxg`
gets exactly one context (an NVML-only process too, at 0 bytes), and Windows lists them **newest
first**, keeping that order as contexts come and go. Contexts from outside this distro (WSLg, other
distros, Docker, services you cannot inspect) are interleaved by their own age.

gputaskman follows the contexts from sample to sample and labels them with evidence:

| Marker | Meaning | Established by |
|---|---|---|
| `*` matched | Windows' exact size; the owner is inferred, and only one explanation fits (or every one that fits gives the same size) | A new Linux GPU process and a new context appearing together; elimination; this monitor's own context being the only zero-byte candidate at startup; candidate contexts that are exactly the same size |
| `?` guess | Heuristic owner for processes that were already running | Newer process ↔ newer context, outside contexts assumed oldest; cached foreign sizes can rank extra candidates but never establish ownership |
| `n/a` | No context could be assigned | For example, a process that has not created its GPU context yet |

A guess is recomputed every refresh and never counts as evidence for itself. An exited process's
context is held aside until it disappears, so it is not handed to a newcomer, and a context that
grows by gigabytes between refreshes (weights uploading) keeps an established owner. Multiple
zero-byte contexts at startup do not pin the monitor to an arbitrary one that might later grow.
Foreign sizes observed while only the monitor is running are cached per WSL boot in
`~/.cache/gputaskman/`, but remain hints: a process may exit while the monitor is off and a local
process may reuse its size. Observed foreign-context exits and idle samples clear obsolete hints.

The matched size also feeds VRAM sorting, initial model selection, the bounded model-file scan
priority, and the LLM weights / KV-cache breakdown. Inferred Linux rows remain below the VM total
and are never added to it again. The inspector and `--json` (`vram_inferred_by`) say which kind
of match each row has.

In one live check, a 2 GB and a 5 GB PyTorch allocation were matched to the right PIDs at
2.119 GiB and 4.914 GiB: the allocator's own figure plus about 0.26 GiB of CUDA context.
That is one machine and driver, not a guarantee. A process that started long before it first used
the GPU can break the start-order guess, and processes started in the same refresh are ordered by
guess unless their sizes match.

### NixOS

With flakes enabled, run the published flake or a checkout:

```bash
nix run github:shanselman/gputaskman
nix run github:shanselman/gputaskman -- --list-gpus
nix run path:. -- --once
nix run path:. -- --json
```

Build both `gputaskman` and its `gtm` alias with `nix build path:.` (executables are in
`result/bin/`). The flake provides packages for `x86_64-linux` and `aarch64-linux`; `flake.lock`
pins nixpkgs. Dependencies come from nixpkgs, independently of `uv.lock`. No pip installation,
virtual environment, CUDA Toolkit, or ROCm installation is needed. GPU drivers remain supplied by
the host, never bundled with the package. NVIDIA's nixpkgs Python binding finds NVML through
`/run/opengl-driver/lib`; AMD and Intel use kernel sysfs and DRM fdinfo interfaces directly. On WSL2 the
host driver lives in `/usr/lib/wsl/lib` instead, and the wrappers add that directory to
`LD_LIBRARY_PATH` (it is ignored when absent, so NixOS is unaffected).

For source development and tests:

```bash
nix develop path:.
python -m gputaskman --once
python -m unittest discover -s tests -q
```

`nix flake check path:.` builds the package and runs the same hardware-independent tests.
For a flake-based NixOS configuration, add this repository as a `gputaskman` input, then include
`inputs.gputaskman.packages.${pkgs.stdenv.hostPlatform.system}.default` in
`environment.systemPackages`. Enable your GPU's normal NixOS driver configuration first.
The flake was contributed and checked on x86_64 NixOS 26.05; CI does not build it, and ARM64 has
not been validated.

## macOS (Apple Silicon and Intel)

Run from a clone (`uv run gputaskman`); there is no portable macOS download yet. Apple Silicon and
Intel integrated GPUs share system memory with the CPU. Intel Macs with an AMD discrete GPU have
separate VRAM. What macOS exposes without root:

| Column | Source | Who |
|---|---|---|
| GPU memory (header) | IOAccelerator `PerformanceStatistics`: `Alloc system memory` on Apple Silicon (out of physical RAM), GART usage on Intel integrated graphics, or `inUseVidMemoryBytes` on AMD discrete graphics. The Intel GART total is `gartSizeBytes`, when available; the AMD total comes from the matching PCI device when exposed | device |
| GPU% (header) | IOAccelerator `PerformanceStatistics`: `Device Utilization %` (or `GPU Activity(%)` when that is the driver's key) | device |
| GPU% | Apple Silicon Metal clients (`AGXDeviceUserClient`) or Intel Mac submitters (`IOAccelSubmitter2`) report cumulative `accumulatedGPUTime`; the rate is measured per client (a closed client never hides the others' work) | every process, when the driver exposes it |
| VRAM | `footprint`: dirty bytes of the categories macOS charges to graphics (the `(graphics)` categories: Metal buffers, textures) | your own processes on Apple Silicon / Intel integrated graphics |
| Paged | `footprint` `swapped` bytes of those same graphics categories (compressed graphics memory) | your own processes on Apple Silicon / Intel integrated graphics |
| Runtime, model files | Mapped files from `proc_pidinfo` region walks (psutil has no memory maps on macOS): `libggml*.dylib`, `libllama*.dylib`, `libmlx*.dylib`, `libtorch_cpu.dylib`, the Metal driver bundle | your own processes |

Other users' processes (WindowServer, system daemons) show GPU% with memory `n/a`: `footprint` needs
root for them. Idle ones are left out of the table, except WindowServer. Run with `sudo` to measure
every process's memory. The attributed total is unknown whenever a Metal client's footprint is
unmeasured, even if its row is hidden. Device allocation and per-process GPU time remain independent.
`footprint` takes ~70 ms per process, so it runs in a background thread:
busy processes and new ones every pass (~2 s), idle ones every 30 s. A new process shows `n/a` for a
second or two until its first measurement; a single failed measurement keeps the last size, and three
in a row back off for a minute. Measurements are tied to the process's start time, so a reused PID
never shows the previous process's numbers.

If the Metal client query fails or times out, per-process GPU readings are unavailable for that
refresh. JSON reports `attributed: null` with a reason in `counter_status`; a successful empty
query still reports `attributed: 0`. Device readings are independent and still appear if available.
The next successful query resumes GPU rates from the last successful sample.

Metal reports one GPU time per process, with no 3D/compute/copy/video split, so those columns show
`n/a`; a Metal process above 10% GPU is classified `3D/game` unless something more specific applies
(AI runtime, browser, compositor). Spill, clocks, power, and temperature are not available, so
the chart picker offers only GPU and GPU memory. Paged is footprint's swapped graphics bytes, including
a measured 0, and is `n/a` when footprint did not report `swapped` or could not read the process. It is
not added to the VRAM column and it is not the Windows commit estimate.

Intel Macs: device and process counters have not yet been validated on Intel Mac hardware; dual-GPU
switching and eGPUs are not validated. AMD discrete per-process VRAM is unknown: `footprint` only
reports CPU-side graphics memory, not GPU-only allocations. Other unrecognized GPU memory counters
remain unknown. Adapters are matched to readings by IOKit registry identity, not enumeration order.
When multiple accelerators are present, process data is unavailable because their clients cannot yet
be reliably paired to an individual GPU. Restart after GPU topology changes to rediscover adapters.
A device without a usable identity or memory total is not guessed.

Handy's log is read from
`~/Library/Logs/com.pais.handy/handy.log`.

Live check on an M4 Mac mini (macOS 26.3.1): a PyTorch MPS job with a 2 GiB buffer and a matmul loop
showed `Python  AI  PyTorch+Metal  3.06 GB  99%`, with device utilization at 99% and allocated GPU
memory rising by the same amount.

**Apple Foundation Models (Apple Intelligence's on-device model) does not show up, because it is not GPU
work.** An app that calls `FoundationModels` hands the request to `TGOnDeviceInferenceProviderService`, run
by the `_modelmanagerd` user. That process opens Neural Engine clients (`H1xANELoadBalancerDirectPathClient`)
and no Metal clients, so it has no GPU time or graphics memory to show. macOS exposes no per-process or
device-wide Neural Engine utilization without root (`powermetrics`), so gputaskman does not guess one.
Live check on an M5 Pro (macOS 27.2.1, 24 GB): a Swift loop of `LanguageModelSession.respond` calls,
each about 2,000 characters in 10-20 s, alternated three times with idle windows of 10 s. Device
utilization was 0% in all three AFM windows, the per-process Metal GPU time totaled 9-10% in AFM windows
and 6-12% in idle ones, and neither the calling process nor the AFM worker gained a Metal client.

Scans skip other apps' sandbox containers (`~/Library/Containers`, `~/Library/Group Containers`) and
system files without opening them: opening a file in a protected container blocks while macOS waits
for a privacy consent prompt.

## What you get

- **Device view:** VRAM usage, GPU activity, memory activity, PCIe traffic, temperature, power,
  video-engine clock, and responsive history charts with an all-charts or single-metric view.
- **Process view:** local GPU memory, GPU-accessible system RAM, estimated non-resident commit,
  engine activity, and detected runtimes such as CUDA, HIP, Vulkan, Direct3D, ggml and ONNX Runtime.
- **System RAM and CPU:** a panel plus RAM and CPU% columns, as the OS reports them: machine memory
  and load, never GPU memory (see [System RAM and CPU](#system-ram-and-cpu)).
- **Model inspector:** which model each process holds (LLM, decision, embedding, speech, or diffusion), how
  it was identified, architecture, quantization, layer count, weights, estimated KV cost, and
  timestamped load-log history. Log sizes describe allocations at load time, not current residency.
- **Live server hints:** context size, busy slots, throughput when available, and friendly Ollama
  or LM Studio model names.
- **Scriptable output:** one-shot text and JSON, using the same collector as the TUI.

### Screenshots

These are captures of real local workloads through Textual's screenshot renderer, not mock data.
Full filesystem paths and command lines were omitted in the capture copy. Measurements vary
with the workload; the examples are not benchmarks.

**The compositor, without treating all shared surfaces as its private VRAM**

![Compositor selected, showing local memory and the explanation of shared-surface accounting](screenshots/compositor.png)

**GPU-accessible system RAM, sorted by the Shared column**

![Processes sorted by system-memory usage, alongside the selected process's memory explanation](screenshots/system-memory.png)

**An explanation of what is measured, inferred, and unavailable**

![Built-in help explaining GPU counters and the limits of memory introspection](screenshots/help.png)

## Usage

The examples use `uv run --locked` from a checkout. If you installed the app, start each
command at `gputaskman` or `gtm` instead.

```powershell
uv run --locked gputaskman              # live TUI
uv run --locked gtm                     # shorter alias
uv run --locked gputaskman -i 2         # sample every two seconds
uv run --locked gputaskman --once       # one text snapshot
uv run --locked gputaskman --json       # one JSON snapshot; implies --once
uv run --locked gputaskman diff before.json after.json   # compare two --json snapshots
uv run --locked gputaskman record -o session.jsonl --duration 300   # append one --json snapshot per second for 5 minutes
uv run --locked gputaskman replay session.jsonl                     # play that recording back, offline
uv run --locked gputaskman summary session.jsonl   # average and peak readings and top processes of a recording
uv run --locked gputaskman summary session.jsonl --vram-growth   # also list processes whose measured VRAM kept rising
uv run --locked gputaskman compare before.jsonl after.jsonl   # offline: did the later run use more GPU memory?
uv run --locked gputaskman --no-host    # WSL: don't read Windows host counters through interop
uv run --locked gputaskman --no-system  # don't sample system RAM/CPU: no panel, columns, or JSON section
uv run --locked gputaskman --help
```

| Key | Action |
|---|---|
| Up / Down | Select a process and inspect it |
| `s` or click a column label | Sort by that column. `s` cycles through visible columns: VRAM, Shared, Paged, GPU%, 3D, Copy, Video, RAM and CPU% (unless `--no-system`), What's inside, GPU (multiple GPUs only), PID, Process, Kind, Runtime. The active header is underlined and scrolls into view. Click it again to reverse the order; unknowns stay last within each group. If the active GPU column disappears, sorting returns to VRAM |
| `c` | Cycle all charts or a single metric (also available in the **Charts** dropdown) |
| `a` | Switch between top and all collected processes |
| `m` | Toggle full diagnostics / slim monitoring |
| `p` | Pause / resume collection |
| `?` | Explain the counters and their limits |
| Escape | Close help |
| `q` | Quit |

A wide terminal (roughly 140 columns or more) makes the full table easier to read.
Grey rows at the bottom of the list account for VRAM that has no row of its own: the small processes the top
view hides (their measured bytes added together; press `a` to list them) and **unattributed (no owner)**, the
VRAM used reading minus all measured process memory, which the counters charge to no process. A process that
loads an ML runtime shows as `AI`, or `AI+video` while it is also decoding or encoding video (a call app with
background blur, for example).
The TUI starts in **Full diagnostics** mode. Press `m` (or click **Slim/Full** in the
footer) for **Slim monitoring**: each GPU header hides driver/CUDA versions, PCI bus
address, driver model, PCIe generation/width, compute capability, power/clock limits,
performance state, and secondary memory/video clocks. GPU identity, memory bars and
provenance/availability warnings, utilization, PCIe throughput, temperature, current power
and SM/GFX clock, throttling alerts, charts, processes, and process inspection remain.
The header border names the active mode; press `m` again to restore the full details.
This is a session-only display toggle, applies to every GPU, and does not change collection
or one-shot text/JSON output.
The TUI color scheme is one of [Textual's built-in
themes](https://textual.textualize.io/guide/design/), chosen at startup by the `TEXTUAL_THEME`
environment variable (default: `textual-dark`). For example, `TEXTUAL_THEME=ansi-dark gputaskman`
(PowerShell: `$env:TEXTUAL_THEME = "ansi-dark"`) renders with the terminal's own colors instead:
its default background and foreground and its ANSI palette, so the monitor blends into a custom
terminal theme; `ansi-light` and named themes such as `nord` or `gruvbox` are also available.
Set the variable in your shell profile to keep the choice across sessions; gputaskman stores no
configuration itself. The theme affects the live TUI only, not one-shot text or JSON output.
Chart series colors and the process-kind colors are explicit and do not follow the terminal palette.
All eight history charts are shown by default: GPU, SM clock (GFX on AMD, GT on Intel), VRAM, memory activity,
temperature, power, encoder, and decoder. They stack in narrow terminals and share rows as
the window widens. Click the **Charts** dropdown to focus on one metric or return to **All charts**.
A blank sample means no reading; zero is drawn at the baseline. Percentages use a 0–100%
scale, temperature uses 0–120°C, and the power and clock scales are displayed below the charts.
The dashboard and inspector scroll independently in short terminals so the process list stays usable.
Model/runtime discovery is throttled, so newly loaded models may take about 15 seconds to appear.

### Multiple GPUs

On multi-GPU systems, the TUI stacks a header and trend charts for each GPU and adds a **GPU**
column to the combined process list. A process using two GPUs has a separate row for each;
selecting a row inspects its memory on that GPU. Single-GPU layouts are unchanged.
Memory totals and histories stay separate per device; model files and runtime buffer logs
can span devices and do not prove per-device model placement. Discovery's 150 ms scan budget
is divided across GPUs, though each GPU has its own counter and telemetry queries.
When one process holds measured VRAM on several discrete GPUs (llama.cpp `--tensor-split`), its
model weights are compared with its VRAM on all of them. On each GPU, the inspector shows an
estimated share of the weights and KV cache, in proportion to the process's VRAM on that GPU: not a
measured placement. If llama-server selects one device (`--split-mode none` or a single `--device`)
and another GPU holds memory for the process or cannot be ruled out, the OS counters do not identify
the selected runtime device. The inspector and JSON keep the measured VRAM but omit per-GPU weights
and KV estimates rather than assigning a share to a GPU that may only hold a runtime context. An
integrated GPU takes no part on either side: its memory is system RAM.
When another discrete GPU's processes are not read by the shown collector (for example AMD or Intel
DRM cards while an NVIDIA GPU is shown on native Linux, or a TCC GPU beside a WDDM GPU on Windows),
a note says the process's VRAM on them is unknown whenever the check or the share depends on it. The
same goes for another GPU where the process is listed but its VRAM is not measured (the driver hides
it, or its owner is inferred): unknown, not zero, and left out.
Live check on a mixed-vendor Linux laptop (RTX 4050 Laptop GPU through NVML, AMD Phoenix iGPU
through DRM; CachyOS, kernel 7.3.3): both GPUs got their own header and charts, and the compositor
had a separate row on each GPU (measured on the NVIDIA one, `n/a` on the iGPU, where it opened
`/dev/dri/card*` and root-owned holders can't be ruled out without root).
Live check on Windows, reported by a contributor and not repeated by the maintainer: Windows 11 with
two Radeon AI PRO R9700 GPUs (driver 32.0.23033.1002) plus an Intel UHD 770, and one llama.cpp
b12966 server split across both Radeons with `--tensor-split 50,50`. Each GPU got its own header,
and the server had a row with measured VRAM on each Radeon (27.07 and 23.62 GB). Its 25.76 GB of
weights were compared with the 50.69 GB it held on both, so no "Weights need" note appeared, and the
inspector's estimated shares were 13.76 and 12.00 GB. Outside the specific checks documented here,
two discrete GPUs on Linux and two NVIDIA GPUs on Windows remain **unvalidated**.
That includes splitting a single model across either pair.
On Windows, the live TUI checks DXGI adapter topology every five seconds in the existing
sampling worker (or on the next sample with a longer interval). Removed adapters retain their
session GPU number with unavailable readings; surviving adapters keep their collectors and
histories, and newly discovered adapters are appended. Re-enabling an adapter rebuilds its
providers. LUIDs identify adapters; if a LUID changes, only a unique PCI location **and**
matching vendor/description can reconnect the old slot. Without that evidence, the old slot
remains unavailable rather than transferring its history or process ownership to another GPU.
`--gpu N` pins the adapter selected at startup, not whichever adapter later occupies index N;
it does not start monitoring other newly discovered devices. Session GPU numbers therefore
need not match a fresh `--list-gpus` after a topology change.
NVML handles are reacquired at the same low-frequency cadence; missing counters, lost telemetry
or sampling errors trigger provider reconstruction at the next successful discovery. Persistent
failures back off to at most one reconstruction per minute; a reappearing or changed adapter retries immediately.
Discovery errors retain the last known topology with a warning, not invented zero usage.
Pausing suspends discovery as well as sampling; resume performs an overdue check.
This recovery is covered by mocks, **not validated with hardware disable/re-enable** on the
reporter's hybrid AMD/NVIDIA laptop. On a three-GPU desktop (RTX 5060 Ti, RTX 3060, AMD iGPU;
Windows 11 build 26200, NVIDIA driver 610.88), disabling and re-enabling the RTX 3060 recovered
its slot, history, VRAM and processes, but NVML reads for that GPU then faulted inside `nvml.dll`
and `nvmlShutdown()` hung on exit. A fresh process read it normally. gputaskman therefore stops
reading NVML for a GPU whose reads fault, shows "restart gputaskman to restore it", and skips
`nvmlShutdown()` once an NVIDIA adapter has gone away (process exit releases the session). That
mitigation is covered by mocks and not yet validated on that hardware. It is not a claim of
physical hot-swap support.
Other backends and one-shot output retain startup-only discovery.
Under multi-GPU WSL, host attribution is disabled with a reason rather than risking matching
two devices by memory usage; Linux processes are listed once with GPU `?`, because `/dev/dxg`
does not identify their GPU. `--gpu N` retains the existing single-device host matching.

### Selecting a GPU and checking sensors

`--list-gpus` lists selectable non-software DXGI adapters on Windows, or hardware adapters on
other platforms, with their vendor and adapter key. Virtual display adapters (`ROOT\DISPLAY`, see
[device identity](#windows-device-identity-and-telemetry)) are hidden: they have no GPU memory or
engines of their own.
"Microsoft Basic Render Driver" (WARP, Windows' CPU rasterizer) is hidden even when Windows lists it
without the software flag in place of a display adapter whose driver is missing or disabled; it has no
GPU memory or engines to show. `--list-gpus` names hidden adapters on stderr. `--gpu N` selects
one of these adapters: NVIDIA adapters are listed first, followed by other vendors, with each
group ordered by dedicated memory. An out-of-range
index is rejected rather than silently selecting another device. Compute-only devices such as an
NPU are not graphics adapters and are not listed; NVIDIA GPUs in TCC or MCDM mode are exceptions
(below). AMD and NVIDIA hardware coverage is described below; configurations
with multiple GPUs and mixed vendors need further hardware validation. `--once` and `--json`
still default to GPU 0; use `--gpu N` to collect another device without changing the snapshot format.

`gputaskman --sensors [--gpu N]` prints JSON for bug reports. It shows the temperature gputaskman
displays for that GPU, along with what each source behind it returned: every `temp*` file in the
card's sysfs `hwmon` directories and CPU sensors (`k10temp`, `zenpower`, `coretemp`) on Linux, and
for AMD GPUs the raw AMD SMI temperature metrics and AMD ADL readings (all supported PMLog sensors
and the OverdriveN edge reading). Read errors are kept rather than dropped; exception messages and
local paths are omitted. It is read-only, uses only read APIs gputaskman's collectors already use,
and includes no process names or serial numbers. Sysfs input/critical files are in milli-C; AMD
SMI and ADL PMLog edge (8) and GFX (28) temperatures are in C; ADL OverdriveN is in milli-C.
A Windows 11 Radeon `1002:13c0` capture (driver 32.0.21045.26001) reported GFX at 49 C and
SoC at 55 C with no edge sensor. The fallback was tested against that capture, not live hardware.
Device telemetry is matched to WDDM adapters by PCI location, not display name or enumeration order.
If a unique match cannot be established, telemetry is unavailable; buffer logs can still span devices,
so model-buffer attribution across GPUs is not yet reliable. This conservative matching also applies
to NVIDIA and may suppress telemetry when Windows does not expose a usable PCI address.

### Windows compute adapters and NVLink-C2C

An NVIDIA GPU in **TCC** mode (a datacenter card, or a mining card such as the P102-100) has no
display driver, so Windows lists no adapter for it and publishes no GPU counters. On Windows,
gputaskman asks NVML, once when it starts, for TCC and MCDM devices that DXGI did not list and adds them
**after** the listed adapters, so no existing GPU number moves. `--list-gpus` marks them
`TCC compute-only` or `MCDM compute-only` with their PCI address (including the PCI domain when
nonzero), and `--gpu N` selects one. In TCC mode, adapter VRAM and each process's VRAM come from
NVML. NVML documents per-process memory as always unavailable under WDDM
(Windows manages it, not the NVIDIA driver), so a TCC GPU is where it should be reported; a process
whose memory the driver does not report is `n/a`, never 0. Engine load, shared memory and commit are
`n/a`, and no model breakdown is attempted because it needs the shared memory counter too. A TCC/MCDM GPU
added or removed while gputaskman runs needs a restart to be noticed. This is covered by mocks, and
`--list-gpus` reports whether NVML found no TCC/MCDM GPU or could not complete its probe; raw driver
exception details are not printed. To validate a real TCC card, run `gputaskman --list-gpus`, then
`gputaskman --once --gpu N` for the TCC index and compare device and per-process VRAM with
`nvidia-smi` under the same workload. Record the GPU, driver and workload. The same code path was run
against a WDDM GPU (RTX 4080 SUPER, NVIDIA 630.20: adapter VRAM matched
`nvidia-smi` to the MiB with and without a 1 GiB CUDA allocation, and every per-process number stayed
`n/a`, as NVML documents for WDDM).

Live check, reported by the contributor and not repeated by the maintainer: Windows, an NVIDIA
P102-100 in TCC mode (driver 582.78, CUDA 13.0) beside two adapters Windows lists, gputaskman v0.4.2.
The card appeared as GPU 2 (NVML index 1) with device telemetry. With `llama-server.exe` loaded,
`nvidia-smi` and `--gpu 2 --once`, read at the same time, agreed on its per-process VRAM: 9652 MiB
and 9.43 GB (GiB). Engine load, shared and paged memory were `n/a`, as expected.
([#14](https://github.com/shanselman/gputaskman/issues/14))

For **MCDM**, Windows can publish GPU counters even when DXGI omits the adapter. gputaskman asks
[`D3DKMTEnumAdapters3`](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/ns-d3dkmthk-_d3dkmt_enumadapters3)
to include compute-only adapters on 64-bit Windows. A unique match to the NVML MCDM device by PCI domain, bus, device
and function supplies the Windows LUID shown in `--list-gpus`. Windows PDH then supplies adapter
usage, charged `Local Usage` and `Non Local Usage`, commit and per-process engine counters where
available. NVML still supplies device telemetry. If any instance of a process or adapter
memory counter is invalid, its sum stays unknown. Other counters remain independent.
If PDH lacks adapter VRAM, the device's NVML reading can supply it. If no unique LUID or no matching
PDH sample is available, the NVML-only path above applies. A partial KMT lookup keeps unique
matches. If a refresh cannot query a device, it keeps that device's last verified LUID.

Windows JSON separates `adapter.pci_domain` from `adapter.pci_address` (bus, device, function) for
both display and compute adapters with a known PCI location. Some systems put the domain above the
low eight bus bits. `diff`, `summary`, `replay` and `compare` recognize older recordings with that packed bus.

On **Windows and WSL2**, `c2c_enabled` is the selected NVIDIA GPU's NVML NVLink-C2C mode
(`true`, `false` or `null` if unknown). When enabled, `shared_is_spill` is false and the display
and JSON `memory_note` explain the fast CPU memory link. This suppresses spill warnings. Shared RAM
does not increase free HBM, attributed VRAM or a model's local memory budget. Residency cannot
establish what the GPU accessed. WSL2 still matches Windows host counters by dedicated usage with
`--gpu N`. Non-local bytes stay with the Windows VM worker. Guest rows never receive the VM's
measured counters, and there is no guest NUMA scan.

Contributor check on Windows 11 ARM64 and WSL2 with a GB300 (MCDM) and RTX PRO 6000 (WDDM),
driver 621.21. A CUDA process held 1 GiB of device memory and 384 MiB of pinned host memory,
first inside WSL2 and then natively. Windows showed about 1.61 GiB local and 522 MiB non-local
on the VM worker, then 1.53 GiB and 522 MiB on the native process, including overhead. Both
matched independent PDH readings. NVML reported C2C enabled only on the GB300. Process engines
sometimes read 0% while NVML showed device activity. PDH also returned an invalid engine array
on some samples. A separate mixed workload produced nonzero process engine readings in both
gputaskman and the independent PDH capture. The sampling intervals differed.

Earlier NVML-only check: Windows ARM64, NVIDIA GB300, driver 621.01, MCDM, PCI 00000009:06:00.0,
alongside an RTX PRO 4000. Discovery, device memory, utilization, temperature, power,
and existing compute-process enumeration worked. Per-process VRAM was unavailable.
No controlled workload was launched, and the interactive UI was not visually validated.

### Windows device identity and telemetry

On Windows, each exact DXGI LUID is also resolved through `DisplayConfigGetDeviceInfo` to its
PnP device interface, including inactive displays, then read through SetupAPI. A `ROOT\DISPLAY`
instance is a virtual display adapter (for example SudoMaker, Parsec, StarDesk or spacedesk, used
for streaming, remote desktop or extra monitors). Windows renders its frames on a real GPU and hands
them over, so the adapter has no memory, engines or processes of its own; that work already shows on
the real GPU. Such adapters are hidden like Basic Render: they are not selectable, not shown in the
TUI, and `--list-gpus` names them on stderr under its PnP friendly name (device description as
fallback), rather than the physical GPU's DXGI name. Only the `ROOT\DISPLAY` instance hides an
adapter; a name or missing counters never does, because a real GPU can also lack counters. A failed
identity lookup keeps the adapter visible, retaining the DXGI description with a reason in the list,
text, TUI and JSON `counter_status`. JSON `adapter.device_instance_id` records the resolved instance
(empty if unknown); `adapter.identity_status` records lookup limitations. Physical adapter names and
ordering are unchanged, but a GPU listed after a virtual display moves down one index (#238).
StarDesk (#42) and SudoMaker (#238) reports both showed no Windows GPU counters for the virtual
adapter. Hiding it is covered by mocked API regressions and **not yet validated with a virtual
display installed**. Read-only live checks on Windows 11 build 28000, NVIDIA RTX Spark N1X,
driver 32.0.16.2114 confirmed its physical PCI identity and unchanged display name; no display
configuration or drivers were changed.

AMD adapters can be selected and use the existing Windows GPU process counters; HIP runtime DLLs
are recognized as runtime evidence. On supported drivers, the AMD Display Library supplied by the
Windows driver can provide graphics activity, clocks, temperature, board or ASIC power, fan
and PCIe lane count. When PMLog has no usable edge temperature, gputaskman shows the graphics
temperature labeled `GFX` (`device.temp_kind` in JSON), never the SoC or CPU temperature.
An optional AMD SMI Python installation is a fallback and may provide graphics
activity, edge temperature and socket power. Both require a PCI match to the selected WDDM adapter.
The SMI library and its native dependencies must be available to the Python environment; it is not
bundled in the portable build. The RX 9060 XT HIP workload and ADL telemetry have been observed on
this machine; AMD SMI telemetry and Vulkan workloads remain unvalidated.
A loaded DLL does not prove GPU execution.

Unavailable utilization, temperature, power, clock and PCIe readings are displayed as `N/A` in
text and the TUI and as `null` in JSON. For example, a missing NVML power limit means that the
driver did not expose that reading; it does not by itself indicate a hardware fault.
Missing per-process memory or engine samples likewise show `N/A`/`null`; the paged estimate is
unavailable when any of its input counters is missing.

On GPU-paravirtualized VMs, including Windows Sandbox, Windows may expose GPU counter LUIDs that
do not match the selected DXGI adapter. When that happens, the counters cannot safely be assigned
to the adapter: the process list and usage are unavailable, not zero. The text and TUI explain
the mismatch; JSON reports it in `counter_status` and sets `counter_adapter_matched` to `false`
(`null` when the check does not apply).
GPU-PV guests may also omit adapter memory counters. Counter values that are actually reported as
zero remain zero; a zero alone does not establish that a counter is unavailable.

Live check: Windows Sandbox on Windows 11 build 26100, hosted by an RTX 4080 SUPER with NVIDIA
driver 630.20. `D3DKMTEnumAdapters2/3` exposed the PDH LUID `0x4BF1` as a software adapter with a
different adapter/render GUID from DXGI's `0x4BB7`; it was not a proven alias for the NVIDIA GPU.
The portable build's `--once` explanation and `--json` unmatched status were verified in the guest.
Other Hyper-V GPU-PV configurations have not been validated.

### System RAM and CPU

A **System** panel under the GPU header, and **RAM** and **CPU%** columns in the process table, show what
each process costs the *machine*, as the OS reports it. The numbers come from psutil; on Windows the process
list comes from `NtQuerySystemInformation`, because psutil's per-process calls take about 6 s per pass for
~1,000 processes there. `s` sorts by them, unknown values last. Full diagnostics also shows a per-thread strip, 60-sample CPU and
RAM histories, and the top processes by RAM and CPU; slim monitoring keeps two lines (the RAM and CPU bars).
`--no-system` removes the panel, the columns and the sampling.

These are system-memory figures, never GPU bytes. They are not added to any GPU total or to the attributed VRAM:

- **RAM** is the process's working set (Linux: resident set), which includes pages shared with other processes,
  so it will not match Task Manager's default *Memory (active private working set)* column. `PRIVATE` in
  `--once` (`private` in `--json`) is the Windows commit charged to the process; it is `n/a` (`null`) elsewhere.
- **CPU%** is a share of the whole machine, like Task Manager: one busy thread on a 32-thread machine is about
  3%. It is a rate between two samples, so a new process (or one whose PID was reused) shows `…` for one
  refresh. Below 0.5% it is blank.
- **`n/a`** means the OS would not say (a protected process), the PID now belongs to a different process than the
  one the GPU row describes (compared by creation time when both are known), or the row is a Windows process
  listed from WSL, whose PID is not a Linux PID.
- Inside WSL the panel describes the Linux VM, and its border says so.
- When the numbers cannot be read, the panel, `--once` and `--json` say why, and the GPU view is unaffected.
  That covers 32-bit Python on Windows and a Windows build whose process-list layout does not match: the layout
  is checked against psutil for gputaskman's own process at startup instead of being trusted.

`--json` adds a `system` section: `cpu`, `ram` (with swap or pagefile), the top 10 processes machine-wide by
`rss` and by `cpu_pct`, `denied` (processes the OS would not describe) and `cost_ms`. Unknown values are `null`;
if sampling failed the section is `{"error": "<reason>"}`. `--once` and `--json` take their CPU readings inside
the second they already wait for GPU engine rates. `gputaskman diff` compares GPU memory only and ignores this
section.

Live checks: Windows 11 on the RTX 4080 SUPER machine with 995 processes (the process list matched psutil for the
same process; the TUI and `--json` ran), and Linux under WSL2 on the same machine (totals matched `/proc/meminfo`,
gputaskman's own resident size matched `VmRSS` within 1%, and a single busy thread read 3.12% of the machine
against the expected 100/32 = 3.1%). **Not validated on hardware:** macOS, Windows on ARM64, and bare-metal Linux.

### Comparing snapshots

To see which memory bucket actually grew when you load a model or change the context length, save
a JSON snapshot before and after and compare them:

```powershell
uv run --locked gputaskman --json > before.json
# load the model, or restart the server with a different -c, then send it one request
uv run --locked gputaskman --json > after.json
uv run --locked gputaskman diff before.json after.json          # add --json for machine-readable output
```

The device and process tables compare **measured** counters only. Runtime-reported segments
(llama.cpp buffer logs) and estimates (KV cache from GGUF metadata and `-c`) are listed separately
under each process and are never added to measured totals. A model file that appears in a process
is listed as evidence that the process opened or named it, not as GPU growth. The `system` section
(machine RAM and CPU) is not compared.

Processes are paired by PID, then by name and listening ports, then by a unique name, because a
model reload often restarts the server under a new PID. A process missing from one snapshot shows
`not listed`, not zero: it was not running or used too little GPU to be listed. Small numeric
changes below 16 MB don't make a process appear in the text output on their own. If a measured or
inferred process memory counter becomes known or unknown, the text shows both readings and `N/A`
for the change rather than subtracting from zero. If any segment of a kind has an invalid byte count,
that kind's total for the snapshot is unknown, not zero or a partial sum. `--json` includes all processes
and uses `null` for unknown readings and deltas that can't be calculated.

A PID is not an identity, because both Windows and Linux reuse them. Each process in `--json` carries
`started_at` (its creation time in Unix seconds, taken from data the monitor already reads). The same
PID with start times more than 2 seconds apart is a different process, so no rule pairs it: the old
one shows as `gone`, the new one as `new`, and the device totals still compare normally. A missing or
`null` `started_at` (a protected process, a WSL host row, or a snapshot from an older version) never
counts as a conflict, so those rows are paired as described above. Linux derives start times from the
boot time in whole seconds, hence the 2-second allowance; a larger clock step can make one live
process look reused, which shows as `gone` plus `new` and never as a wrong change.

Two cards of one model share a name, so `diff` also compares the adapter each snapshot recorded.
It refuses a pair whose vendor ID, PCI address or (off Windows) adapter key conflicts. A Windows
adapter key changes at boot and when an adapter is re-enabled, so there it only produces a warning.
`adapter_check` in `--json` says what was compared: `pci`, `key` or `name-only`. `name-only` means
the snapshots (older ones, for example) do not both say which adapter they came from, so they were
matched by GPU name and backend alone, and the text output warns. These identifiers tell GPUs apart
within one machine; they do not prove two snapshots came from the same computer.

Take the "after" snapshot once the model has answered one request: CUDA and Vulkan can allocate
lazily, and allocators keep freed memory cached, so shrinkage may appear late. On an RTX 4080 SUPER
with Docker Model Runner's llama-server (Vulkan) and gemma-3-270m, changing `-c 4096` to `-c 32768`
estimated +504 MB of KV cache, but the server's measured dedicated memory grew by only +83 MB.
Gemma 3 uses sliding-window attention, so the estimate is an upper bound. The comparison makes
that gap visible instead of hiding it.

### Recording a session

To keep what a long run did to the GPU (a training job, an overnight server, a game session),
`record` appends one `--json` snapshot per interval to a file:

```powershell
uv run --locked gputaskman record -o session.jsonl                    # until Ctrl+C
uv run --locked gputaskman record --gpu 0 --interval 5 --duration 300 -o session.jsonl
```

Each line is one complete `--json` snapshot: the same fields, the same `null` for anything that could
not be measured, the same measured, inferred, and estimated labels. `taken` is the sample time in Unix
seconds. The file is only ever appended to, so recording again continues it (a last line cut short by
a crash is closed first). Every line is flushed to the operating system as it is written, so Ctrl+C
or killing the process keeps every sample taken so far; a power loss can still lose the last few
seconds, and a reader should skip a final line that does not parse. A full disk stops the recording
with an error and leaves the lines already written.

Recording samples the way the live TUI does, with no extra probes. Scanning is budgeted per sample, so
model details can appear a sample or two after a process starts; on WSL the first sample comes a few
seconds late while the Windows host counters warm up. On Windows, a GPU that is disabled and re-enabled
stays in the recording: the samples in between carry `null` measurements and the reason, then resume
when the adapter returns. The first version records one GPU (`--gpu`, default 0).

A snapshot of 52 processes is about 27 KB, so one second between samples is roughly 100 MB an hour; use
`--interval 5` or more for long runs. The lines carry the same paths, command-line flags, model names, and
local ports as `--json` (see [Privacy](#privacy-and-troubleshooting)), so review a recording before you share it.

To keep only the neighbourhood of a spike, wait until device VRAM used is strictly above a threshold, then
write one capture that existing `replay` and `summary` can read:

```powershell
uv run --locked gputaskman record --vram-above-gib 14 --before 60 --after 30 -o spike.jsonl
uv run --locked gtm replay spike.jsonl
uv run --locked gtm summary spike.jsonl
```

`--vram-above-gib` opts in. The threshold is a finite number of GiB, zero or greater, including fractions.
`--before` defaults to 60 seconds and `--after` to 30. Both accept zero. `--before` or `--after` without the
threshold is refused, including an explicit zero. A reading equal to the threshold does not trigger. The first
sample can trigger. One GiB is 1,073,741,824 bytes; the comparison uses the unrounded recorded `vram_used`.
Missing, `null`, negative, boolean, and non-finite readings cannot trigger. A measured zero is a valid reading.
Process rows, inferred owners, and estimates are not used.

Until a match, completed samples stay in memory. History older than `--before` is dropped. The retained JSON
is also capped at 64 MiB; if that cap drops older samples, `record` warns once on stderr. `--before 0` keeps
no history. On the first match the kept history is written oldest first, then the triggering sample once, then
later samples through the trigger time plus `--after`, inclusive. A later high reading does not restart or
extend that window. `--after 0` finishes immediately after the trigger. The capture uses the recorder's
monotonic clock, so a wall-clock correction does not stretch or shrink it.

The output file is not created, appended, or repaired until a match. If `--duration` ends first, `record` exits
successfully, prints that nothing rose above the threshold, and leaves a missing destination absent and an
existing file byte-for-byte unchanged, including a cut last line. Ctrl+C while waiting discards the buffer
and says it stopped before any sample rose above the threshold.
`--duration` is the whole time limit, including the wait. The run stops at the earlier of that limit and the
post-trigger deadline, and it does not sleep past either one just to take another sample. If the run ends after
a trigger but before the post-window finishes, the lines already written stay and stderr says the capture was
shortened. A missing parent folder, a parent that is not a folder, a destination that is a folder, an empty
output path, an existing destination that is not a regular file, such as a named pipe, or a Windows pipe path
such as `\\.\pipe\NAME` or `\\?\pipe\NAME` is refused before sampling, with the same `cannot write` error
style as ordinary `record`. Other write failures may still be discovered at trigger time. Sampling can miss a spike that
rises and falls between polls. The capture is context around a high reading; it does not show what caused it.
The lines still carry the same paths, command-line flags, model names, and local ports as `--json`, so review a
capture before you share it.

Any line of the file is a normal snapshot, so two of them can go to `diff`:

```powershell
Get-Content session.jsonl -TotalCount 1 | Set-Content first.json
Get-Content session.jsonl -Tail 1 | Set-Content last.json
uv run --locked gputaskman diff first.json last.json
```

On Linux, WSL, and macOS use `head -n 1 session.jsonl > first.json` and `tail -n 1 session.jsonl > last.json`.

### Summarizing a recording

`summary` reads a whole recording and, like `diff`, collects nothing:

```powershell
uv run --locked gputaskman summary session.jsonl          # add --json for machine-readable output
uv run --locked gputaskman summary session.jsonl --run 2  # summarize only run 2 from an appended file
uv run --locked gputaskman summary session.jsonl --top 20 # show up to 20 processes per run (0 omits the table)
uv run --locked gputaskman summary session.jsonl --vram-growth
uv run --locked gtm summary session.jsonl --vram-growth --json
uv run --locked gtm summary session.jsonl --run 2 --vram-growth --top 5
```

`--run N` selects one run, numbered from 1. An out-of-range number lists the available runs.
`--top N` limits each run's process list and growth findings separately in text (default 10).
`--top 0` hides both lists but keeps the metrics and growth status or count. JSON always includes
all processes and findings for the selected runs. Skipped lines are counted across the whole file.

It prints the GPU, the number of samples and the time span, then the average and peak of VRAM used,
shared memory, GPU load, temperature and power (from the `device` section), plus system RAM and CPU
when the file has a `system` section. Values are shown exactly as recorded, never capped: Windows can
report a process's engine above 100% for one interval when work spills into the next. A non-finite,
negative, or above-1000% Windows process-engine counter is instead unavailable (`gpu_pct` and
`engines` are `null`, with `engine_unavailable_reason`); device load derived from those counters is
also unavailable for that adapter. A `null` is
skipped, not counted as 0, and the `READINGS` column says how many samples had a value; a metric
with no readings is left out. When VRAM used has a peak, the text and `peak_at` in `--json` give the
recorded `taken` of the earliest sample at that peak. The time is not part of the byte count. The top
processes are ranked by the larger of peak VRAM and peak
compressed graphics; the two are not added. VRAM uses only the measured `vram_bytes` (rows with the
same name are added together within each sample; WSL host rows stay separate), then peak GPU load.
A process with no measured peak shows `n/a`. When a recording includes `graphics_swapped_bytes`,
those rows show that peak too (macOS footprint swapped). A run with no such readings leaves the
column out. Lines that do not parse, such as a last line cut short, are skipped and counted.

Because `record` appends, one file can hold several recordings, and `summary` reports each run on its own.
A new run starts when the GPU or backend changes, when `taken` goes backwards (a clock change), or when
two samples are further apart than ten times the file's median interval or 60 seconds, whichever is longer.
A snapshot that conflicts with a known adapter identity from earlier in the run starts a new run,
even if the GPUs share a name and some intervening snapshots have no adapter identity.
A slow sample or two stays inside its run; recording again tomorrow into the same file is a second run.

`--vram-growth` keeps that ordinary summary and adds one section per run. Without the flag, the text
and JSON stay as they were. The extra work is offline: it reads the same recording, never samples the
GPU, and a growth finding still exits 0. Use it to see which process grew, during which continuous
stretch, by how many measured bytes, and how steadily. Caching, model loading, and allocator behaviour
can all produce a sustained rise. The report is an observed trend, not a diagnosis of a leak, a cause,
or a time until memory is exhausted.

The ordinary process list adds rows that share a name, so two `python` workers can hide each other:
one can rise while the other falls and the combined peak stays flat. Growth tracks a process by host
namespace, positive integer PID, and a finite positive `started_at`. Local, Windows host, and NVML
host PIDs stay distinct. A name is only a label. There is no name or port fallback. Older recordings
and protected processes that lack a usable creation time are left out of this section. A segment
can keep readings only while the full range of its start times stays within two seconds; a wider
range, or a conflicting time, ends the previous segment. Duplicate rows for one host and PID in a
snapshot make that observation ambiguous.

Only measured `processes[].vram_bytes` count. A measured 0 stays 0. An older row that has no
`vram_attributed` flag still counts when those bytes are a measured reading; only an explicit false
marks the row unattributed. A missing process, a null or inferred-only row, an explicitly
unattributed row, a malformed reading, a non-increasing `taken`, or a line that does not parse
between two valid frames breaks that segment. Nothing is filled with zero or interpolated. Each run
is analysed on its own.

A segment is eligible once identity and continuity hold, it lasts at least 60 seconds, and each of
three equal time intervals has at least three readings. An exact internal boundary belongs to the
later interval, and the last reading is included. Each interval is represented by the lower median of
its measured bytes, which is an actual reading. The same lower median of timestamps is taken
independently for the early and late intervals. A finding needs late minus early of at least 1 MiB,
and each successive increase must be at least 20% of that total. That rule ignores a flat trace, a
short spike, a one-step plateau, and a jump followed by tiny drift. Eligible flat or falling segments
are counted and are not findings. If no segment is eligible, the text says there were insufficient
continuous measurements. If some were eligible and none grew, it says no sustained growth was
detected.

`--json` adds `vram_growth` on each run: `eligible_segments`, `status`, `findings`, and
`untracked_rows` counts of `missing_started_at`, `missing_measured_bytes`, and `malformed_identity`.
Each finding keeps host, PID, name, `started_at`, observed start and end, sample count, the three
median byte readings, the early and late representative timestamps, `growth_bytes`, and
`bytes_per_hour`. Bytes are raw measured integers. The hourly rate is derived as
`(late_bytes - early_bytes) * 3600 / (late_at - early_at)` and is `null` when that span cannot be
used. Text uses the same size and time formatters as the rest of `summary`, labels the rate as
derived, and shows `n/a` when the rate is unavailable. When rows lack a usable creation time, the
text also reports how many such rows were skipped. Findings are ranked by unrounded growth, then
host, PID, and segment start. Text lists the same top count as the process table; `--json` lists
every finding.

The whole continuous segment is evaluated once. A short rise inside a much longer stable segment can
go undetected. This version does not search a sliding window.

### Comparing runs

`compare` reads two recordings, or two runs of one file, and collects nothing. It does not need a GPU.

```powershell
uv run --locked gputaskman compare baseline.jsonl candidate.jsonl
uv run --locked gputaskman compare baseline.jsonl candidate.jsonl --vram-above-gib 8
uv run --locked gputaskman compare sessions.jsonl sessions.jsonl --baseline-run 1 --candidate-run 2
```

`gtm compare` is the same command. Run numbers are 1-based. A file with one run uses that run. A file with several runs and no selector lists each run's GPU and time span and names the flag that picks one (`--baseline-run` or `--candidate-run`). The two runs have to be the same GPU and backend. Adapter identity follows `diff`: a PCI or vendor conflict stops the comparison, and a weak match (no PCI address, or a Windows adapter key that changed) warns and continues.

The table has Baseline, Candidate, and Change. Each change is the candidate minus the baseline, from the unrounded readings. Peak and sample-average device VRAM come from recorded `vram_used`. A `null` is skipped, not counted as 0, and a measured 0 stays 0. The sample-average is the mean of the samples that had a reading, not a time-weighted mean. `--json` prints one object: the selected runs, these metrics, the process groups, and any warnings. Bytes and seconds are raw numbers, and an unknown value is `null`. A higher candidate is a normal result; the command still exits 0.

`--vram-above-gib` adds two rows. The threshold is a finite number of GiB, zero or greater. Estimated time above it, and usable VRAM coverage, come from the timestamps in the selected run. Each interval is one sample to the next sample. It counts only when both samples have a finite `taken` and a device `vram_used`, and the clock moves forward. The whole duration is charged to the earlier reading, so a spike that is already over by the next sample still counts for the time between them. A reading exactly at the threshold does not count. A sample with no device reading is a break: the samples before and after it are not joined into one longer interval. The last sample adds no time after itself. A gap that split the file into two runs is outside the selected run. If at least one interval qualifies and none of the earlier readings are over the line, the estimate is 0. If no interval qualifies, the estimate is unavailable and the coverage is 0. This is a step hold of the recorded samples, not a measurement of the moments between them.

Process groups use the same identity as `summary`: host and process name, with WSL host rows kept apart. Rows that share that identity in one sample are added together, then the peak is the largest of those sums. Only measured `vram_bytes` count. Inferred memory and compressed graphics stay out. Groups are matched across the two runs by that identity, so a restarted process can have a new PID. Comparable groups are ordered by the absolute peak change, then by name. A group seen on only one side is labeled, and its change is left unknown. Those peaks can fall at different samples, so the group changes are not pieces of the device change.

### Replaying a recording

`replay` reads a file from `record` and shows it in the terminal. It does not sample the GPU, probe APIs, or write the file.

```powershell
uv run --locked gputaskman record -o session.jsonl --duration 60
uv run --locked gputaskman replay session.jsonl
```

Playback starts paused on the first snapshot.

| Key | Action |
|---|---|
| Space | Play / pause |
| Right / Left | Next / previous snapshot |
| Home / End | First / last snapshot |
| `p` | Peak GPU memory: jump to that frame in this run and pause |
| `b` | Pin the current frame as the baseline; press again to replace it |
| `d` | Toggle between normal replay and the comparison with the baseline |
| `c` | Clear the baseline and return to normal replay |
| `+` / `-` | Faster / slower: 0.5×, 1×, 2×, 4× (starts at 1×) |
| `r` | Restart from the first snapshot and play |
| `q` | Quit |

To compare a VRAM spike with an earlier frame, run `uv run --locked gtm replay spike.jsonl`, move to a frame before the spike, and press `b` → `p` → `d`. This pins that frame, jumps to the peak, and shows the comparison. If a worker grew from 1 GiB to 5 GiB, it shows +4.00 GB, while a steady 9 GiB process shows no change. Press Right to see whether the worker released memory afterward. Every step compares the current frame with the same baseline, including when you move to a frame before the baseline.

The change is the current measured value minus the baseline value: a positive change means memory increased, and a negative change means it decreased. Processes are paired as in `diff`, and rows are ordered by the largest absolute measured VRAM change; a process listed in only one frame ranks by its measured VRAM there, so a server that restarted under a new PID stays near the top, while its change stays `N/A`. The `Match` column shows how each process was paired. The baseline lasts until you replace it, clear it, or exit replay, including across a restart with `r`. Pinning, toggling, and clearing do not move the playhead or change whether replay is playing.

A change is `N/A` when either frame lacks a measured reading for that process or device. A process listed in only one frame is marked `new` or `gone`, and its missing side shows `not listed`. This also applies to a reused PID or an ambiguous match between processes. A measured zero shows `0 MB`. Inferred memory, compressed graphics, model estimates, and runtime reports are not used for these measured VRAM changes. The comparison uses the same adapter checks and warnings as `diff`. If two frames cannot be compared, the view shows the reason and recovers when you move to a compatible frame.

The file is JSON Lines: each line is one `--json` snapshot, and `taken` is the sample time in Unix seconds. The screen shows that Unix time and, beside it, the same instant on this computer. When every snapshot has a finite `taken` and those times increase, play waits the recorded gap divided by the speed. The file does not store `--interval`. If a timestamp is missing or the times do not increase, play waits one second per snapshot at 1× and the screen says that interval is not recorded time. Play pauses on the last snapshot and does not loop. A long gap in `taken` (a recording that was stopped and later appended) is waited out; the arrow keys skip it.

A last line cut short by a crash is skipped. Any other line that is not a snapshot is skipped and reported, and is not turned into a frame. An empty file, a missing file, or a file with no complete snapshot is an error. `null` device fields stay `N/A`. Process memory uses the recorded measured bytes, or the inferred bytes with the same `*` / `?` marks as the live view. Inferred rows are not added into the device total.

`record` stores one GPU per snapshot. A file can still hold more than one when recordings were appended; the screen follows the snapshot on show and says how many GPUs the file contains. Replay does not draw the live history charts or the process inspector. It shows the file as it was when replay opened it, so samples appended later are not picked up until replay is started again. `gputaskman summary` reports the averages and peaks of a whole recording.

## How can it know what's inside?

It combines evidence rather than reading arbitrary GPU memory. Windows' graphics kernel supplies
per-process memory and engine counters, while NVML or AMD ADL/SMI supplies device metrics. Process DLLs suggest
the runtime, and mapped files or command-line arguments identify candidate models. GGUF metadata
and tensor offsets let it estimate weights and KV-cache costs; compatible runtime logs and local
server APIs add allocated buffer sizes and live state. That can explain a llama.cpp process well,
but a runtime DLL or filename alone does not prove which allocation contains which object.
A model split into `-00001-of-0000N.gguf` parts is one model: metadata from the first part, tensors
from every part, found by name as llama.cpp finds them. A file at a part's path whose `split.no` or
`split.count` says it is another part, or no part, is left out and named in a note. The model is
named by its first part; JSON `llm.models[].source_files` lists the part files the process was seen
using, and `sources` combines their evidence. Input tables (`token_embd`,
`per_layer_token_embd`) are not counted as GPU weights, because llama.cpp keeps them on the CPU.

| Question | Evidence | Confidence / limitation |
|---|---|---|
| How full and busy is the card? | WDDM adapter counters and NVML or AMD ADL/SMI | Measured; driver support varies by metric |
| Which process uses GPU memory? | Windows process counters for WDDM and matched MCDM, NVML on Linux and for TCC or MCDM fallback | Measured accounting, not a resource ownership graph |
| Which WSL process uses GPU memory? | Windows host counters for `vmwp.exe`, matched to Linux processes | Exact VM total; per-process owner inferred (`*`) or guessed (`?`) |
| Which engines are active? | WDDM engine counters | CUDA can appear on the **3D** engine |
| Which runtime is loaded? | Mapped DLL names | Detection, not proof that every library is doing GPU work |
| Which model file is present? | Mapped files, CLI flags, GGUF magic/header | A file mapping does not prove GPU placement |
| Weights / KV / compute sizes? | Load logs, GGUF math, server state | Log-reported allocations or estimates, not a VRAM scan |
| Which texture, tensor, or kernel is this? | Not available here | Use PIX, Nsight, or runtime-specific instrumentation |

### Why not just `nvidia-smi`?

On GeForce under **WDDM**, Windows manages GPU memory and NVML may report per-process memory as
`N/A`. Windows GPU counters can still attribute memory and activity across Direct3D, Vulkan,
OpenGL, and CUDA. NVML remains useful for device-level readings. Under WSL, `nvidia-smi` lists
no processes at all; see [Linux and WSL](#linux-and-wsl).

### DWM, Spill, and Paged: read these carefully

**DWM is not everything.** Windows' per-process `Dedicated Usage` includes resources shared
between processes. The same surface may appear against its application, `csrss.exe`, and
`dwm.exe`. Adding those rows double-counts memory. This tool prefers `Local Usage` and
`Non Local Usage`; it falls back to `Dedicated Usage` / `Shared Usage` when the preferred
counters cannot be added. The adapter total remains the reference. See Microsoft's
[GPU accounting explanation](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/).
Fallback readings are shown separately in the process inspector and one-shot text, named
`Dedicated Usage` or `Shared Usage`; they can overlap and are not charged bytes. JSON exposes
them as `wddm_dedicated_usage_bytes` and `wddm_shared_usage_bytes`, with
`vram_counter_source` and `shared_counter_source` identifying the selected counter for each
row. The corresponding charged `vram_bytes` or `shared_bytes` is `null`, and attributed VRAM
is unknown when the dedicated fallback is selected, even if no process row is visible.
If neither dedicated process counter can be added, attributed VRAM is also unknown and the
counter status explains why. If neither shared process counter can be added, shared memory and
Paged are unknown, with a reason; measured dedicated attribution remains available.
Preferred counters continue to be reported as `Local Usage` and `Non Local Usage`.
Replay shows recorded fallback readings in the process note.
Fallback-counter behavior has not been validated on hardware where the preferred counters are unavailable.

In one live sample, DWM's older counter read about 15.3 GiB while `Local Usage` was about
1.4 GiB. The latter reduced the inflated process sum substantially. This is an observed
improvement, not a guarantee that every driver's process counters add up exactly.
When the row sum exceeds the adapter total, the category bar is normalized to fit;
legend values remain raw, and the UI labels the normalization.

**Spill means GPU-accessible system RAM, not proven overflow.** It can include intentionally
allocated or pinned host buffers. Large usage alongside a nearly full GPU can indicate
fallback and slower inference, but the counter alone cannot establish why it was allocated.

**Paged is an estimate:** `max(Total Committed - Local Usage - Non Local Usage, 0)`.
It is not an eviction trace, a pagefile measurement, or proof that Windows just moved
those bytes out of VRAM. It is unavailable if either process memory counter uses a fallback.

Memory labels currently use `GB` / `MB` for binary units (GiB / MiB). The `Mem activity`
reading is NVML's memory-activity percentage, **not measured bandwidth in GB/s**.

## LLM and model support

| Runtime | Current support |
|---|---|
| llama.cpp / llama-server | GGUF discovery, CLI settings, buffer logs, `/props` + `/v1/models` state, slots, and throughput; exercised live. New `/metrics` request and KV-cache pool gauges are runtime-reported and fixture-tested, **not validated live** |
| Ollama | Bundled runners, mapped GGUF blobs named from Ollama manifests (`qwen3:14b`), parent `/api/ps`, compatible `server.log`; exercised live |
| LM Studio | Mapped files named from its models folder, `/api/v1/models` (falls back to `/api/v0/models`); tested with fixture responses, not yet end to end |
| vLLM | Recognized launch/worker signatures; `/v1/models` identifiers from an own listener or a verified parent, labelled API-reported, never worker residency or memory placement. Running/waiting requests and KV-cache pool usage from `/metrics`, labelled runtime-reported for the server's engine, not per worker, per GPU or GPU memory. Prompt and generation token rates derived from two `/metrics` counter readings (null until then). Explicit offload launch flags (`--offload-backend`, `--cpu-offload-gb`, `--cpu-offload-params`, `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`, `--offload-params`, `--kv-offloading-size`, `--kv-offloading-backend`, `--swap-space`) from the server or a verified unambiguous parent, labelled runtime-configured (`--config` files are never opened). Fixture-tested, including a real lightweight child process and HTTP listener; live Linux single-GPU and TP hardware **not validated** |
| Foundry Local | Recognized `foundrylocald` daemon; `/models/loaded` IDs from its own listener, labelled API-reported. No catalog-as-loaded fallback, model byte estimates or per-GPU placement claim. Live-checked with Foundry Local 0.14 on Snapdragon; see below |
| stable-diffusion.cpp (`--diffusion-model`) | Diffusion, text-encoder and VAE files from launch arguments; no LLM memory breakdown |
| Hugging Face cache | `models--org--repo` snapshot paths are named `org/repo`. A blob is named the same way when a snapshot symlink lists it as `model.safetensors`, `pytorch_model.bin`, or a numbered shard of either; the blob file is not read |
| PyTorch | With `libtorch` loaded, a mapped `model.safetensors` or `pytorch_model.bin` (including a numbered shard, or a cache blob named as above) is named from its folder or that repo. On a PyTorch process, or a `torchrun` / `accelerate` command, the last `--model_name_or_path`, `--pretrained_model_name_or_path`, or `--model` that is a repo id or a real path is `cmdline` evidence only for a mapped file it matches. Any other value of that flag is the launch argument alone (`torch_model` in JSON, no size). On a process that is not PyTorch, the name-or-path flags stay path arguments. Live on an M2 Ultra (macOS 26.7.1, torch 2.15.0): a process that mapped `Tiny/model.safetensors` and copied one tensor to MPS had 33,718,272 bytes of measured Metal memory; the 4,194,380-byte file was shown as Tiny, with sources `mapped` and `cmdline`. Repo-id and `torchrun` paths are fixture-tested |
| MLX | With `libmlx` loaded, or an `mlx_lm` / `mlx_vlm` command, the last `--model` is a launch argument (`mlx_model` in JSON, no size). A mapped `model.safetensors` (including a numbered shard or a cache blob named as above) is named from its folder or that repo, and a matching `--model` is `cmdline` evidence for that file. Live on an M2 Ultra (macOS 26.7.1, mlx 0.32.5, mlx-lm 0.32.2): `mlx_lm.server --model mlx-community/SmolLM-135M-Instruct-4bit` reported 79,331,328 GPU bytes and the launch argument, with `model_files` empty. The mapped-file path is fixture-tested |
| Other AI runtimes | DLL detection, plus model files installed with the app (marked *not proven loaded*) |
| Unknown apps / custom server flags | Validated model-like file paths in launch arguments, marked `path-arg` (*not proven loaded*); no runtime tag required |
| Handy | Reads selected model from settings and bounded load/start/preview/unload events from `handy.log`; selection is not load evidence and log events are historical, not proof of current residency |
| WinML / local helper processes | GPU-backed execution is in scope; generic process counters and runtime detection only. No WinML-specific model/session or client-to-helper attribution yet |
| Windows Studio Effects | Only any observable GPU portion is in scope. NPU inference is out of scope; do not interpret GPU camera/render activity as proof of model execution |

WinML can select different execution backends; a local helper/service is still **local**, not
cloud-hosted. The GPU counters belong to whichever process holds/uses the GPU resources.
Parent-PID lookup currently helps find Ollama/LM Studio and local vLLM APIs; it is not a general cross-process
ownership graph for shared Windows services.

### vLLM servers and workers

For vLLM, `vllm serve`, `python -m vllm.entrypoints.openai.api_server`, `VLLM::EngineCore`,
`VLLM::Worker` and `VLLM::Worker_TP<n>` are detection hints, not loading evidence. Without a worker
title, the launch command can still identify a server. An exact worker title takes precedence:
inherited arguments do not confirm mapped files, select models, set llama.cpp context sizes or
trigger log reads. The worker's own mapped files remain visible.

Worker discovery checks at most two live ancestors, their creation times and their signatures
once per sample. One verified server can supply launch settings even without a usable API.
Only one exclusively owned listening port on one recognized
server is accepted; shared/multiple listeners, unrelated or inaccessible ancestry and explicit
distributed/data-parallel options give no API association. There is no port scanning or matching by
model name. Processes outside the visible PID namespace are not linked to local servers.

An exact `VLLM::Worker_PP<n>` or `VLLM::Worker_PP<n>_TP<m>` process name or `argv[0]` marks a
pipeline-parallel worker as `LLM`. The title gives no evidence of model residency. For these
titles the monitor skips automatic API discovery and parent settings even when the launch command omits the
pipeline size. JSON explains this in `llm.notes` when independent evidence supports a
breakdown and in `vllm_note` otherwise. Process identity is cached, so a title set after
the first sample may require a fresh run. The [rank order](https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/v1/executor/multiproc_executor.py#L1307-L1321)
was tested with fixtures. Live pipeline-parallel workloads are **not validated**.

Source-grounded fixtures follow upstream vLLM commit
[`499a3d1`](https://github.com/vllm-project/vllm/tree/499a3d1e1e338e3e866c0719cfe1f429e2b0b762):
the default single-API launcher keeps its command line, starts EngineCore, and EngineCore starts
TP workers. `VLLM::APIServer_<index>` belongs to the separate multi-API path and is not supported.

The table, inspector and text label these identifiers as API-reported, with **parent process**
when applicable. JSON has `llm.server_source` (`"process"`, `"parent"`, or `null`) alongside
`llm.server.models[].name`. A reported ID is not a model file or evidence that a worker holds
that model; it adds no weights, KV-cache, context-size or GPU-placement estimate. Measured memory
and attributed totals are unchanged.

### Foundry Local and WinML

Foundry Local discovery requires the exact daemon name (`foundrylocald.exe` or `foundrylocald`),
a known process creation time and one exclusively owned listening port. Only that process's
`GET /models/loaded` is queried; parent processes, shared/multiple listeners and redirects are
not followed. `/v1/models` lists the catalog, not loaded models, so it is never used as loading
evidence. The table, inspector, text and JSON label returned IDs as API-reported, even when no
model file is mapped or GPU memory counters are unavailable. CPU/NPU models may also be loaded;
the list does not prove which GPU holds an individual model. No model files, weight sizes or
KV-cache estimates are invented from these IDs.

Live identification check: Windows 11 ARM64 build 28000.3231 on a Snapdragon X2 Elite with
Qualcomm Adreno X2-85, driver 32.0.163.2 (WDDM 3.2), Foundry Local 0.14.0. The running daemon's
own loaded-model endpoint returned `Phi-3.5-mini-instruct-generic-gpu:2`, matching
`foundry model list --loaded --output json` (WebGPU execution provider). gputaskman displayed the
same ID with `server_source: "process"` and unknown model sizes/context left `null`.
This was a read-only check of an already-loaded model, not an inference or active-engine test.
The same machine's WDDM adapter counters reported 128 MiB of dedicated capacity, 0 dedicated bytes in use,
and 48.5 GB of shared system memory while Phi Mini was loaded. The Foundry process's local-usage counter
is therefore displayed as shared RAM, not added to dedicated VRAM; its bytes are not added again to the
adapter total. gputaskman and Task Manager both showed the workload's GPU memory use growing, though their
samples can differ in timing. This memory behavior has been validated only on the Snapdragon X2 Elite;
other Snapdragon Elite models are not yet validated.

GPU-backed WinML and Studio Effects paths have **not been validated on a Copilot+ PC**. A future
hardware check should compare idle versus active workload samples, record the actual GPU adapter
and resource-owning PID (including helpers), and verify the execution provider using runtime
diagnostics. Match any reported model/session to that PID before claiming attribution. If execution
is CPU/NPU-only, record it as out of scope rather than a missing GPU model. No NPU collector is planned.

### How models are identified

Every model row shows its **evidence**, strongest first:

| Evidence | Meaning |
|---|---|
| `api` | The runtime's local API reports the model as loaded |
| `mapped` | Windows shows the file memory-mapped into the process right now |
| `cmdline` | The file was passed under a recognized model flag (`-m model.gguf`) |
| `path-arg` | A model-like file was passed at launch under another flag or positionally; not proven loaded |
| `installed` | Found in the app's install or data folder; nothing proves it is loaded |
| Handy settings / log | Settings show selection; timestamped log events show what Handy reported, not current residency |

Two of `api`, `mapped`, and `cmdline`, including `api` or `mapped`, show as **confirmed**.
`path-arg` does not count as corroboration. Runtime logs can report model events,
but are displayed as timestamped history and do not prove current residency. Model-store folders
only supply a friendly name. The authoritative model *kind* comes from GGUF header keys: `decision.type` marks a
decision model (for example [Laya](https://huggingface.co/ggml-org/Laya-GGUF)), `pooling_type`
an embedding model or reranker, `stt.*` a speech model, and a causal model with layers and a
trained context an LLM. llama-server's `/v1/models` `output_modalities` (`text`, `decisions`)
confirms it. Non-causal encoders such as Laya allocate no KV cache, so none is estimated.

For an unknown server, both `--native C:\models\model.gguf` and
`--native=C:\models\model.gguf` can identify a **path argument**, as can a positional model path.
Existing `--model` handling remains `cmdline` evidence. The automatic fallback considers
`.gguf`, `.ggml`, `.safetensors`, `.onnx`, `.pt`, `.pth`, `.bin`, `.engine`, `.plan`, `.tflite`
and `.ckpt` files. It requires a regular file: GGUF must have the four-byte `GGUF` magic;
`.bin`, `.pt`, `.pth` and `.ckpt` need at least 64 MiB or a recognized model store; the other
formats need at least 4 MiB. These checks identify plausible files, not proof of model loading.

The fallback examines at most 256 argument tokens after the executable and attempts at most
16 distinct model-extension paths per scan, including unsuccessful attempts. It does not walk
directories or expand shell expressions. Relative paths use the target process's current working
directory, never the monitor's; unavailable cwd means relative paths are skipped. A process may
have changed cwd since launch, so this is not proof of the original file selection. Special and
privacy-protected paths are skipped, as are API-key and key-file arguments. Only the GGUF magic
is read from fallback model files; full headers and weights are not read. Existing cached store
metadata may supply a friendly name.

A `path-arg`-only match changes neither process classification nor API probing and supplies no
weights, KV-cache or GPU-placement estimate. JSON preserves it in `model_files[].sources`;
unobserved file RAM residency is `resident: null`, not zero. Mapped, recognized-flag or exact API
file-identity evidence can support the existing richer analysis; store-name similarity alone
cannot upgrade a path argument. Installed-folder discovery still requires a recognized AI runtime.
This fallback is fixture-tested; the original unknown-server/GPU workload is **not hardware-validated**.

When a file lacks specific kind metadata, known local decision-model names (`openjev`, `laya`,
`julia-1`, `lev`, `kev`) supply a **likely decision model (name)** hint. Matching uses delimited
names in the filename, immediate model folder, or resolved store model name, not arbitrary path
substrings, publishers, or Ollama tags. The process category is `decision?`; specific GGUF kinds
take precedence. Hints do not change loading evidence, causal/KV calculations, or installed-candidate
status. JSON preserves the header-derived `kind` separately from `kind_hint` and `kind_label`.

For example, [ggml-org/OpenJev-GGUF](https://huggingface.co/ggml-org/OpenJev-GGUF) includes
`qwen35.decision.type=openjev`; the inspected community
[openjev/openjev-GGUF](https://huggingface.co/openjev/openjev-GGUF) Q4_K_M header lacks that key and
uses the generic internal name `Snapshot_Cfg`, so its filename or store name supplies only a hint.
Neither a type hint nor an API/file match proves which model produced the process's GPU activity.

Some runtimes (ONNX Runtime, whisper.cpp) read a model into memory and close the file. Windows then
has no record of which file is loaded, so the app's installed models are listed as candidates only.
For Handy, gputaskman reads the configured `selected_model` and only model-load, streaming-start,
preview, and unload events from its local log. Settings prove selection; a fresh log event proves
Handy reported that event after the current process started. Neither proves continuous GPU residency.
The process table shows the model name tagged `(log)` or `(selected)`; the inspector shows the event
and its time.
Log parsing is bounded to the last 512 KiB, cached until the file changes, and ignores transcription
content. Handy's selected Hugging Face model can live outside its Roaming `models` folder. Handy
logs in UTC; JSON keeps that UTC timestamp and the TUI/text output show local time.

**Other speech and vision apps.** Handy is the first *app adapter*: a read-only recipe for where an
app keeps its settings and which log lines mark a model load or unload. Most whisper-style apps
(whisper.cpp, faster-whisper, sherpa-onnx, ONNX Runtime) read a model and close the file, so the OS
keeps no record of it. Adapters give exact names when an app logs them, but each app needs its own
recipe, and a log-format change can break it. The runtime-agnostic answer is to see the file being
opened during the load: Windows kernel file-I/O ETW events record which process opened which model
file. Combined with that process's VRAM jump, this identifies the model without app-specific code.
It needs elevation and must already be running when the load happens, so it is planned as an
opt-in mode. Until then, unknown apps show their observable runtime DLLs, VRAM, engine activity and
validated path arguments; recognized AI runtimes can also show installed candidates.
Reading model names out of another process's memory is deliberately not done.

### Probe costs

Identification is designed to stay cheap. Unless specified, timings are from one Windows machine.

| Probe | Cost | Used |
|---|---|---|
| Process list, command line, listening ports | under 1 ms | Once per process / every 5 s |
| Windows adapter discovery (DXGI + exact-LUID PnP identity + PCI location, no telemetry sample) | ~0.86 ms median, 2.60 ms max in 30 warm reads, 26.1 ms first/cold call (Windows 11 build 28000, RTX Spark N1X, driver 32.0.16.2114); same machine without the PnP probe: ~0.36 ms median | Once at startup; TUI rediscovery every 5 s. PnP uses fixed buffers, one interface lookup per adapter and at most two name-property reads, no path/device enumeration or retries. Synchronous OS calls are not a hard latency bound. Other drivers, virtual displays and multi-GPU laptops unmeasured; provider reconstruction has additional driver-dependent cost |
| Windows display-interface identity fallback (`GUID_DISPLAY_DEVICE_ARRIVAL` scan + D3DKMT open/close per interface) | First scan 1.29 ms; 0.54 ms median, 0.83 ms max in 30 uncached rescans; 0.17 ms for an unmatched LUID; cached lookup ~0.0001 ms (Windows 11 build 26340, RTX 4080 SUPER, NVIDIA 32.0.16.3020; one display interface. Run directly, since DisplayConfig resolves this desktop) | Only when DisplayConfig has no path for an adapter's LUID (for example a render-only laptop GPU); at most once per LUID per process, hits and misses cached, at most 256 interfaces. Hybrid laptops and machines with many display interfaces unmeasured |
| Windows PnP driver-version lookup | 0.016 ms median, 0.019 ms max in 30 reads; first query 0.044 ms (Windows 11 ARM64 build 28000.3231, Snapdragon X2 Elite / Adreno X2-85, driver 32.0.163.2) | Once when a collector is created; reads the selected adapter's exact PnP `Driver` and `DriverVersion` registry values. Missing values stay unknown; other systems unmeasured |
| Windows NVML handle reacquisition (no telemetry sample) | ~8.7 ms median, 9.3 ms max in 30 reads (Windows 11 build 26340, RTX 4080 SUPER, NVIDIA 630.20) | Every 5 s per active collector; retries initialization after NVML session-loss errors. Other drivers unmeasured |
| Windows TCC/MCDM discovery (NVML init, device count, one driver-model read per GPU, shutdown) | First call in 15 fresh processes on the same machine, one WDDM GPU: median 37.6 ms, 27.8-43.8 ms. About 15 ms of that is the first `nvmlInit` (it loads `nvml.dll`), which NVML readings pay anyway; the added cost is one extra init-to-shutdown cycle, median 20.7 ms (13.3-30.3 ms). Later calls are cached (about 3 µs). A TCC GPU adds PCI, name and memory reads, which are unmeasured (no TCC hardware here) | Once per process on Windows, including `--list-gpus`; never repeated while running |
| Windows MCDM discovery and counters | GB300 plus RTX PRO 6000, Windows 11 ARM64, driver 621.21. KMT enumeration, type, PCI and close took 1.18 ms first, 0.064 ms median over 30 warm reads. PDH open, prime and close took 1.15 ms median and sampling took 4.65 ms median | KMT only when NVML finds a missing MCDM adapter, at discovery and every 5 s in the TUI. One PDH query per matched collector, sampled each refresh |
| NVML C2C mode | Same GB300 and driver, 30 warm reads. Median 0.013 ms on Windows and 0.006 ms in WSL2 | Once per refresh for the selected NVIDIA GPU with matched telemetry on Windows or WSL2 |
| Memory-map scan (DLLs + mapped files) | 1-50 ms per process | New processes, a 64 MiB / 10% memory change, or every 2 min; at most 150 ms per refresh |
| Linux C2C detection | Without C2C (RTX 5080, R620): 0.36 ms first call, 0.004 ms median in 30 warm calls. With C2C and sysfs discovery: 1.54–4.04 ms first call, 0.37–1.17 ms warm median (1.38 ms max in 30 reads per system across GH200 9–18 sysfs nodes on R580/R620, GB200 34 nodes on R595, GB300 34 nodes on R620) | Once per native Linux NVIDIA collector |
| Linux C2C `numa_maps` and PID check | Per-process medians of 0.48–5.90 ms with Pythia-160M split across CPU and GPU, 1.91–5.87 ms with another 8 GiB of touched CPU RAM. Max 23.95 ms across 88 reads (11 per case on GH200 R580 and R620, GB200 R595, GB300 R620). Synthetic Linux x86-64 stress test on a Threadripper PRO 7975WX with 4 KiB pages, mapping the same 128 MiB region 1,024 times. Walking the 128 GiB of mappings took 700 ms median across three reads. These shared pages do not represent a 128 GiB model. | Cached for 5 s by PID and start time across GPUs in the TUI. The TUI and recorder share the 150 ms scan budget with process inspection. Partial walks are discarded. When the first walk times out, retries back off from 5 s to 60 s. A blocking kernel read can overrun the deadline. |
| Model-path argument fallback | 0.14 ms median / 0.20 ms max for 256 non-model arguments; 5.51 / 6.58 ms for 16 local GGUF paths; 0.18 / 0.62 ms for 16 missing paths (30 warm reads, Windows 11 build 26340, x64, Python 3.13.17; synthetic files, no GPU workload). First 16-file call: 7.74 ms | Same cached scan cadence as memory maps; at most 256 tokens and 16 candidate paths, no directory walk or full GGUF headers. Counts bound work, not synchronous filesystem latency; other platforms and network filesystems unmeasured |
| GGUF header, model-store manifests | ms, cached. A split model's parts are joined once per refresh from cached headers, and the joined model is cached until a part changes: `build_view` takes 0.30-0.39 ms (median) with 2 parts and 2.4-2.8 ms with 16 parts, all mapped (synthetic files, three series of 200 runs; Windows 11, Python 3.13) | Once per file / every 60 s |
| Local API probes | ms, local only | llama-server `/v1/models` only when its model path changes |
| Unix socket lookup on Linux (`/proc/<pid>/net/unix` and the process's fds) | 0.09 ms median, 0.63 ms max in 200 runs for a container with 2 sockets; 0.75 / 1.32 ms for a desktop process that sees 1,756; 1.92 / 6.06 ms with 1,000 more open files (Debian forky/sid) | Every 5 s per process, only for a likely LLM process without a port whose `--host` names a `.sock`; skipped when no socket at that path exists |
| vLLM `/v1/models` | 1.32 ms median, 21.36 ms max in 30 loopback fixture GETs; cached lookup ~0.0004 ms (Windows 11 build 28000, ARM64; no vLLM runtime/GPU workload) | One GET, 0.5 s timeout and 4 MiB response cap; success cached 3 s, misses/401 cached 30 s. No redirects; actual Linux/vLLM latency unmeasured |
| vLLM `/metrics` gauges and token counters | Whole probe (`/v1/models` + `/metrics` + both parses) 1.80 ms median, 1.92 ms max in 30 loopback runs; `/metrics` GET alone 0.48 ms median; on a constructed 49 KB, 511-line exposition (all counters, 16 histograms), the gauge parse is 0.41 ms and the token-counter parse 0.40 ms median (Fedora Linux 45, i7-10850H, Python 3.13.18; no vLLM runtime/GPU workload) | One extra keyless GET inside the same cached probe, only after `/v1/models` succeeds; same timeout, cap, no redirects. Token rates add no request. Real vLLM payload size and latency unmeasured |
| Configured container: `/proc/<pid>/cgroup` of each GPU process | 0.029 ms median, 0.039 ms max for 6 processes together (200 runs, DGX Spark GB10, Linux 7.0.0-1019-nvidia); 0.009 / 0.024 ms for 2 (RTX 4090, Linux 7.0.0-48-generic) | Every refresh, only when a configured endpoint names a `docker_container` that docker can resolve |
| Configured container: `docker inspect` | 10.4 ms median, 12.5 ms max in 30 runs (GB10, Docker 29.6.2); 6.7 / 9.0 ms (RTX 4090, Docker 29.10.2); cached lookup ~0.001 ms | Once per container for its ID, cached 5 s (10 s after a failure), 2 s timeout. The startup-log reader makes its own call on the same schedule |
| Configured container: startup log (`docker inspect` + `docker logs --since <start>` + parse) | 34-85 ms median, 95 ms max across 5 containers with 0.06-1.24 MiB of logs (GB10); 25-83 ms median, 85 ms max across 2 (RTX 4090); 10 runs each, vLLM 0.36 | Once per container start when the API server has started; until then again every 5 s for up to an hour. 3 s timeout |
| User-supplied vLLM endpoint | 0.50 ms median, 7.07 ms max over 30 fresh loopback fixture samples (macOS arm64, Python 3.13.18; no vLLM runtime/GPU workload) | Opt-in, per mapping. Checks process identity, then up to two keyless GETs with 0.5 s timeout each. Successful readings cached for 3 s and unavailable endpoints for 30 s; the process is still checked on cache hits |
| Foundry Local `/models/loaded` | 7.37 ms median, 15.93 ms max in 10 warm reads; first read 9.04 ms (Windows 11 ARM64 build 28000.3231, Snapdragon X2 Elite / Adreno X2-85, driver 32.0.163.2, Foundry Local 0.14.0 with Phi-3.5-mini loaded) | One GET to the daemon's own listener, 0.5 s timeout and 4 MiB response cap; success cached 3 s, misses/401 cached 30 s. No redirects, catalog requests or inference |
| `psutil.open_files()` | 0.6-2.5 s per process | Never |
| AMD, Intel, and Mali on Linux: DRM fdinfo scan (`readlink` every fd, read fdinfo of `/dev/dri` ones) | ~9 ms for ~8,000 fds (AMD, Linux desktop; Intel and Mali not measured) | Every refresh, only when a DRM card is shown; listing fds is bounded to 50 ms in the TUI and resumes next refresh, known GPU fds are still read |
| Asahi on Linux: `/proc/<pid>/maps` of GPU holders (mapped-memory estimate) | 3.5 ms per refresh for 6 GPU-holding processes, ~3,100 map lines (M2 MacBook Air, kernel 7.2.15+2-asahi_1, 20 reads; measured before the budget was added) | Only for processes holding the Asahi GPU's DRM nodes while the driver has no fdinfo; reads map metadata, never process memory. Bounded to 20 ms per refresh in the TUI (never-read and longest-unread processes first; a process not re-read keeps its last estimate while its pid and start time match); one-shot output reads every holder |
| Asahi on Linux: SMC GPU temperature/power (`macsmc_hwmon` labels) | 2.2 ms per refresh (same machine, 50 reads; its devicetree exports no GPU sensors, so this is the lookup that finds none) | Every refresh while the Asahi GPU is shown; label lookup only |
| AMD on WSL: AMD SMI discovery and device telemetry | Radeon 860M, WSL AMD SMI/ROCDXG 1.2.2, Windows driver 32.0.22050.1003: 71.87 ms first discovery; 30 warm device samples, median 6.27 ms, max 9.09 ms, no failures | Startup discovery and per-refresh telemetry; host attribution reuses the current `/dev/dxg` holder scan. Shared sessions keep later discovery/collectors from shutting down live handles; multiple physical adapters unmeasured |
| Ascend on Linux: `npu-smi` | Contributor reports ~0.5 s per command on an Atlas 300I Duo; not independently measured | Discovery is cached for 120 s. Each selected chip runs one `info` and one `proc-mem` command every 10 s and owns a watch process; multiple selected chips add their synchronous command costs |
| Xe primary-GT frequency/throttle | B65, Linux 7.0.0-43-generic, 2026-11-15, 100 successful reads: 0.037 ms median / 0.383 ms max; whole `read_device`: 0.194 / 0.533 ms | Selected card per refresh; three frequency reads plus aggregate throttle snapshot. Idle hardware check; legacy per-flag fallback and active reasons have fixture coverage only |
| Intel GPU hwmon temperature | ASUS B70, Linux 7.0.0-43-generic, 2026-11-19, 100 successful reads: 0.129 ms median / 0.324 ms max | Selected GPU's existing hwmon directory per refresh; label-priority lookup only, no new vendor library or privilege requirement |
| Linux `radeon` hwmon temperature and clock | Windows synthetic warm files, 500 full reads: 0.724 ms median / 1.685 ms max; Linux hardware not timed | Reads `temp1_input` and `freq1_input` without a subprocess or additional library; the existing DRM fd scan still runs. Radeon hardware validation is pending |
| Intel on Linux: performance counters + RAPL uncore (root only) | ~0.04 ms for the counters, ~0.11 ms for RAPL per refresh on the Vivobook (30 reads each) | Every refresh, only when an Intel card is shown and the counters opened; first refresh arms the baselines |
| macOS: `ioreg` device stats + Metal clients | ~10 ms | Every refresh |
| macOS: AMD PCI registry tree (`ioreg`) | Not measured on Intel Mac hardware | At adapter discovery and once per collector when AMD is present; 5 s command timeout, no per-refresh tree scan |
| macOS: memory-map scan (`proc_pidinfo` region walk) | ~4 ms per process | Same policy as the memory-map scan above |
| macOS: `footprint` GPU memory | ~70 ms per process, background thread | Busy and new processes every ~2 s, idle ones every 30 s (54 runs in 40 s with 27 GPU processes, M4 Mac mini) |
| System RAM/CPU: process list + psutil totals | Windows (`NtQuerySystemInformation`): ~28 ms median for 995 processes (Windows 11, RTX 4080 SUPER machine, 32 threads); the contributor measured ~6 ms for ~480 processes (Windows 11, i9-13900K). Linux under WSL2 (psutil): ~3.4 ms median for 44 processes, ~9.5 ms for the first sample of 123; the per-pid reuse check (`is_running()`) adds ~0.3 ms for 44 processes, about 7 µs each | Every refresh; `--no-system` turns it off. psutil's per-process `memory_info`/`cpu_times` took ~6 s per pass for 995 processes on Windows, so it is only the non-Windows path. macOS unmeasured |
| `record`: build and write one `--json` line | ~0.4 ms to build the object plus ~0.1 ms to serialize it, median of 30 for a 52-process, 27 KB line (Windows 11, RTX 4080 SUPER machine). A recorded sample is otherwise a normal refresh: 283 ms wall time for the first, ~90 ms from the fifth | Once per `--interval`, only while recording; no extra probes. Other platforms unmeasured |

With two llama-servers running, a steady refresh costs roughly 15-30 ms of CPU (about 340 ms before
process details were cached).

### llama-server logs and local API probes

For log-reported buffer sizes, start your own llama-server with logging enabled:

```powershell
llama-server.exe -m .\model.gguf -ngl 99 -c 8192 --metrics --log-file server.log -lv 4
```

Use a real model you already have. This is an example workload, **not a prerequisite for
running gputaskman**. Verbosity 4 was needed to capture the buffer-size lines in the tested
llama.cpp build. Prefer an absolute log path if the server and monitor use different
working directories.

The collector probes existing local listening ports with GET requests to `/props`, `/slots`,
`/metrics`, `/v1/models`, `/api/ps`, `/api/v1/models`, and `/api/v0/models`. Endpoints may be
absent, disabled, or authenticated; other evidence is still useful. Probes never follow redirects,
even without an API key. The collector does not launch `ollama`, `lms`, or send an inference request.
Throughput may update only after a request completes.

On Linux, a llama-server that listens on a Unix socket instead of a port (`--host /path/name.sock`) gets the
same requests there, also when it runs in a container and the monitor on the host. Only the socket named by
`--host` is used, and only when the process itself holds it. This needs the same user as
the server, or `sudo`, and an absolute path of at most about 90 bytes. In a container, the path must not go
through an absolute symlink: use `/run/llm.sock`, not `/var/run/llm.sock`. Checked live with llama.cpp b13235
in a Docker container with `--network none` (Debian forky/sid, RTX 3070, driver 620.70.10).

If llama-server was started with `--api-key`, the probe sends that key as a bearer token only to that
server's own port or socket. The key is never stored, printed, or written to JSON, and the inspector shows it
as `***`. A key in `--api-key-file` or `LLAMA_API_KEY` is not used:
gputaskman does not open a path taken from another process's command line, and an environment variable
can't be seen from outside the process. In that case the probe stops at the first 401, so the server logs
one rejected request every 30 seconds, and the inspector says why server details are missing.

For llama-server, the existing `/metrics` request also reads `llamacpp:kv_cache_usage_ratio`,
`llamacpp:requests_processing`, and `llamacpp:requests_deferred`. The text report and inspector label
them runtime-reported for the server, not GPU-memory measurements. Running requests fall back to busy
`/slots` when no valid processing gauge is available; `slots_busy` remains separately available.
The new gauges have only been tested with fixture responses, not a live llama-server.

llama-server can unload its model after `--sleep-idle-seconds` of inactivity, and it counts every
`/slots` request as activity. While a llama-server reports `"is_sleeping": true` in `/props`, the probe
sends only `/props` (plus `/v1/models` until the model is known), because `/slots` would reload the
model; JSON shows `"sleeping": true` and the slot and gauge fields stay `null`. A sleeping server
still reports its `model_path`, but that path is not used as `api` model evidence, because the model
is unloaded. In router mode, gputaskman never adds `?model=` to a request, so the router answers
`/slots` and `/metrics` with an error instead of autoloading a model. When the server's own
command line sets `--sleep-idle-seconds` to 0 or more, `/slots` is never polled, so the idle timer can
run out; `/metrics` is still read on llama.cpp b10519 and later (the build where it stopped counting as
activity) and skipped on older builds or when `/props` reports no `build_info`. The inspector says
which readings were skipped and why. A sleep timeout set through `LLAMA_ARG_SLEEP_IDLE_SECONDS` or a
router preset can't be seen from outside the process, so those servers are still polled as before.
`sleeping` is runtime-reported, and `null` when the server doesn't report it. This behavior has been
tested with fixture responses based on llama.cpp's server code, not a live llama-server.

### Server metrics

The following `processes[].llm.server` JSON fields are shared by llama-server and vLLM, including in
recordings. They are never added to measured memory totals:

| Field | Meaning |
|---|---|
| `requests_running` | Runtime-reported nonnegative integer; llama-server may use the `/slots` fallback described above |
| `requests_waiting` | Runtime-reported nonnegative integer from `/metrics` |
| `kv_cache_usage` | Fraction from 0 to 1 of the runtime's KV-cache pool, **not GPU memory** |

Unavailable or invalid gauges stay `null` (apart from the documented running-request fallback);
a reported zero stays `0`. The pool fraction is displayed as a percentage.

vLLM uses `/v1/models`, with the same request bounds and cache intervals. Only after that succeeds,
the same probe sends one `GET /metrics`, **never with a key**, and reads three gauges:
`vllm:num_requests_running`, `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc` (a 0-1
fraction of vLLM's own KV-cache pool, shown as a percent; not GPU memory). They are accepted only
when every sample names one `engine` and one `model_name`, and that name is one of the `/v1/models`
IDs: vLLM labels metrics with the first `--served-model-name`, while `/v1/models` lists every alias.
A reported 0 stays 0; a missing, duplicated, malformed or out-of-range value, or a refused or
unreadable `/metrics`, stays unknown (`null`) without affecting the model IDs.

For vLLM containers with host-published ports, run the monitor on the host and give one
`--vllm-endpoint HOST_PID=http://127.0.0.1:PORT` per instance. Use the vLLM process's host
PID and its published loopback port. The option works in the TUI, with `--once` or `--json`,
and after `gputaskman record`. For example:

```sh
gputaskman --vllm-endpoint 1234=http://127.0.0.1:8000 --vllm-endpoint 5678=http://127.0.0.1:8001
```

These are **user-supplied associations**. A container runtime can forward the published
port, so the specified PID need not own the host listening socket. You provide the PID-to-port
mapping explicitly. Automatic discovery never uses this mapping to infer socket ownership.
The monitor checks that the host PID is live and
that `/v1/models` advertises the model before reading `/metrics`. It uses keyless loopback
GETs and requires a distinct PID and port for each mapping. The readings appear separately
in the TUI and under `vllm_endpoints` in JSON and recordings. They describe the server's
runtime and do not contribute to GPU memory totals. An unavailable process, reused PID, or
failed endpoint has an explicit reason and unknown metrics. Update the mapping and restart
after a PID changes. Containerized vLLM on GPU hardware has not been validated for this path.

The same response also gives `vllm:prompt_tokens_total` and `vllm:generation_tokens_total`, with the
same identity rules. Token rates (`prompt_tok_s`, `gen_tok_s`) are derived between two fresh probes of
the same cached probe identity (port, own/parent origin and process creation times), using monotonic
elapsed time, never between cached refreshes. They stay `null` on the first reading (so `--once` and
`--json` always show `null`), after a counter decrease, after an `engine` or `model_name` change, or when
the previous reading is more than 60 s old; an idle server shows 0. They are labelled as derived,
server-level rates, not per worker or per GPU. `vllm:prompt_tokens_total` counts prompt tokens per
sequence (with `n` parallel samples each prompt counts `n` times) and includes prefix-cache hits
([vllm#56361](https://github.com/vllm-project/vllm/issues/56361)), so the prompt rate is neither the
tokens clients submitted nor the prefill tokens actually computed.

**Token rates need two fresh probes in the same running session.** The TUI and `gputaskman record`
show them from the second probe onward; one-shot `--once` and `--json` output probe once, so their
rates are always unavailable (`null`), not broken.

Parent-discovered
ports are **always unauthenticated**, even when parent and worker launch arguments match:
the worker's key is never sent there. A 401 is shown as **Parent-process API locked**.
Probe caches separate own/parent origins, process creation times, runtime and credentials, so
an authenticated own-port result cannot silently satisfy a parent request.

### Ollama logs and model estimates

Ollama's local `server.log` is considered when one Ollama runner is detected. The monitor reads at
most 512 KiB from the tail and shows recent runtime-reported buffer records in a separate history
section in text and the inspector. Each record uses only its own timestamp, if present, and carries a
memory tier (`gpu`, `host` for `CPU` / `CPU_Mapped` / `CPU_REPACK` / `*_Host` / `MMAP`, or `remote`
for `RPC[...]`). Records
are not summed or assumed to describe the same load, and never enter the current allocation
breakdown. In JSON, `llm.log_history` lists the device, tier, buffer kind, bytes, timestamp, and
`timestamp_issue` for each record, separately from current `segments`. Missing timestamps are
`null`; timezone-free or unusable timestamps are not compared to process start.
Explicit launch-flag offload settings for `llama.cpp` (`-cmoe`/`--cpu-moe`, `-ncmoe`/`--n-cpu-moe`,
`-ncffn`/`--n-cpu-ffn`, `--moe-cache-mib`, `--moe-cache-fit`, `-nkvo`/`--no-kv-offload`,
`-ot`/`--override-tensor`, and partial `-ngl`) and `vLLM` (`--offload-backend`, `--cpu-offload-gb`,
`--cpu-offload-params`, `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`,
`--offload-params`, `--kv-offloading-size`, `--kv-offloading-backend`, `--swap-space`) are reported
separately in `llm.offload` as `runtime-configured` (from the process's own command line or a
verified unambiguous vLLM parent server, never added to measured VRAM or `attributed`, and never
reading `--config` files).
Any inferred remainder in the current breakdown is runtime/unknown overhead, not an exact
measurement of the CUDA context.

Without logs, estimates assume llama.cpp-style placement. Architecture, partial offload,
KV quantization, sliding-window attention, and multiple models in one process can all change
the result. Separate runner processes get separate rows; per-model KV accounting within
one process is not yet supported. In a hybrid model such as Qwen3-Next, Qwen3.5 or MiniMax-01,
the layers that the header marks recurrent (`attention.recurrent_layers`, one flag a layer or one
for every layer, or all but every `full_attention_interval`-th layer) keep a fixed-size state per
sequence, not a per-token KV cache. llama.cpp leaves them out of its KV cache, and so does the
estimate. A header with neither key is not given its architecture's default, and the indexer cache
that some sparse-attention layers add is not counted.

### Spot checks against llama.cpp

The following comparisons used llama.cpp b12061, CUDA 13.4, and an RTX 4080 SUPER.
They validate these examples, not every model architecture or backend.

| Allocation | GGUF estimate | Runtime log |
|---|---|---|
| Qwen3-0.6B Q8_0 GPU weights | 604.15 MiB | 604.15 MiB |
| Qwen3-0.6B KV, 8,192 context, f16 | 896 MiB | 896 MiB |
| Gemma-3-270M GPU weights | 271.81 MiB | 271.86 MiB |
| Gemma-3-270M KV, 4,096 context | 72 MiB upper bound | 49.5 MiB with sliding-window attention |

## Privacy and troubleshooting

The monitor reads local process metadata, compatible model headers, load logs, and local server
responses. It does not dump model weights or send telemetry. **The normal inspector and JSON
output can contain paths, command-line flags, model names, and local ports. Review and redact
captures before posting them publicly.** The screenshot helper omits command lines and full
file paths, but model and process names still require review.

| Symptom | What to check |
|---|---|
| `uv` or `git` is not recognized | Install the prerequisites, then open a new terminal |
| Empty or incomplete GPU readings | Check the GPU driver and WDDM 2.0+ support in `dxdiag`; use a normal local desktop session |
| "supports Windows (WDDM), Linux/WSL ... and macOS (Apple Silicon) only" | The operating system is not supported (for example FreeBSD) |
| WSL: `Windows host counters: off (WSL interop is disabled)` | Enable `[interop]` in `/etc/wsl.conf`, then `wsl --shutdown`; or accept device-wide numbers |
| WSL: `starting` for a few seconds | The first Windows counter sample takes about 2.5 s |
| WSL: `unmatched` | No Windows adapter's usage matched the NVML device; multi-GPU WSL is not validated |
| WSL: Linux rows show `?` | Processes were running before gputaskman started; they become `*` with evidence (see the matching table) |
| Linux: a GPU process is missing | Processes owned by other users need `sudo`; Docker and other WSL distros are not visible from this one |
| Linux: NVML process list failed | The attributed total is unknown; check the reported NVML error and retry after restoring process-list access |
| Linux container: `H:<pid>` rows | NVML's host PIDs with unresolved local ownership; possibly this container, another container, or the host. Measured counters stay here; local order guesses are separate |
| Missing DLLs or model details | Protected processes may deny inspection; basic counters can still work without elevation |
| No exact LLM breakdown | Enable compatible buffer logging, or use the GGUF estimate; API/log access is optional |
| The screen looks cramped | Widen the terminal or use `--once` / `--json` |

## Development

```powershell
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv build
```

CI runs hardware-independent checks on Windows, Ubuntu and macOS, Python 3.11 and 3.13. Live GPU behavior
still needs real hardware; the CI does not pretend to validate that. The WSL matching tests replay
context sequences measured on a real WSL2 machine.

Contributors and coding agents: [AGENTS.md](../AGENTS.md) lists the evidence rules every change must
keep, a module map, verification steps, and the release process.

### Building portable releases

Use Python 3.13 of the **target architecture**. PyInstaller does not cross-compile: an x64
Python process makes an x64 executable even when running under ARM64 emulation.

```powershell
uv sync --locked --group release --python 3.13
uv run --locked --group release python tools\build_portable.py --arch x64
# On a native ARM64 interpreter, use --arch arm64 instead.
```

The same command on Linux (`tools/build_portable.py`) produces a `.tar.gz`, which keeps the
executable bit. The builder refuses to package NVIDIA driver libraries (`libnvidia-ml.so`,
`libcuda.so`) on either platform; they come from the installed driver.

The builder verifies the interpreter and executable architectures, includes Textual resources
and dependency licenses, and writes the complete portable ZIP and SHA-256 file to `dist`.
It does not bundle Windows or GPU driver DLLs, inference servers, or models. Keep uv for development;
the executable ZIP is for running the monitor without a Python environment.

The **Portable release** GitHub Actions workflow builds on `windows-2022` (x64), `windows-11-arm`
(ARM64), `ubuntu-22.04` (Linux x64), and `ubuntu-22.04-arm` (Linux ARM64). Linux builds use the
oldest supported Ubuntu because the frozen binary needs the build machine's glibc or newer. A manual run produces downloadable workflow artifacts without publishing
a release. A pushed `vVERSION` tag must match `project.version` in `pyproject.toml`; once all builds
pass, the workflow publishes all four archives and checksums together with generated release notes.
The workflow also builds a Python wheel and source distribution. On tags, after all builds
succeed, a separate job publishes them to PyPI using Trusted Publishing (GitHub OIDC), with no
stored API token. Manual runs produce artifacts only and publish neither a GitHub release nor
a PyPI package.

Before the first PyPI publication, configure a pending publisher for project `gputaskman` on
PyPI: owner `shanselman`, repository `gputaskman`, workflow `release.yml`, environment `pypi`.
The workflow uses that exact GitHub environment; any environment approval rules must be satisfied
before publishing. The first successful tagged publication creates the PyPI project. Once
published, install with `uv tool install gputaskman` or `pipx install gputaskman` (Python 3.11+).

Build jobs have read-only permissions; only the tag-triggered GitHub release job can write releases,
and only the PyPI publishing job has `id-token: write`.
CI checks the extracted executable's `--help` outside the checkout with Python removed from `PATH`;
interactive rendering and real GPU snapshots require local hardware testing.

To capture native SVG screenshots of your own running workloads:

```powershell
uv run --locked python tools\capture_screenshots.py --output .\captures
```

The checked-in gallery uses PNG renderings of these captures. No models, logs, or executable
downloads are bundled in this repository.

### Module map

| Module | Responsibility |
|---|---|
| `pdh.py` / `dxgi.py` | Windows counters and adapter enumeration |
| `linux.py` | Linux backend: NVML adapters and per-process usage, container PID matching, WSL detection, `/dev/dxg` holders |
| `grace.py` | NUMA node capacities and per-process resident mappings on NVIDIA C2C systems |
| `drm.py` | AMD, Intel, and Mali on native Linux: sysfs discovery, per-process resident memory/engine time from DRM fdinfo; device readings where available |
| `wslhost.py` | WSL: interop check, Windows host counter stream, adapter pairing, context matching |
| `macos.py` | macOS backend: IOKit device stats and per-process GPU time, `footprint` GPU memory poller, libproc memory maps |
| `nvml.py` | NVIDIA device readings |
| `tcc.py` | NVIDIA compute GPUs omitted by DXGI. Uses PDH for matched MCDM adapters and NVML for TCC and fallback |
| `adl.py`, `amdsmi.py` | Optional AMD device readings |
| `procinfo.py` | Runtime, mapped-file, and process discovery |
| `stores.py` | Friendly names from Ollama, LM Studio, and Hugging Face model stores |
| `gguf.py` | Model metadata, kind, and size estimates |
| `llm.py` | Buffer logs, local server probing, and breakdowns |
| `host.py` | System RAM and CPU as the OS reports them: psutil totals, per-process RAM and CPU%, and the Windows process-list reader |
| `collector.py` | Shared snapshot collection |
| `app.py` / `report.py` / `cli.py` | TUI, text/JSON, and command-line entry points |
| `diff.py` | Before/after comparison of two `--json` snapshots |
| `record.py` | `gputaskman record`: appends one `--json` snapshot per interval to a JSON Lines file |
| `capture.py` | Optional `record --vram-above-gib`: one in-memory pre-trigger window, then a single post-trigger capture |
| `summary.py` | `gputaskman summary`: average and peak readings and top processes per run of a record file |
| `growth.py` | Optional `summary --vram-growth`: continuous measured VRAM rises per host PID |
| `compare.py` | `gputaskman compare`: offline comparison of two recorded runs |
| `replay.py` | `gputaskman replay`: offline playback of a `record` JSON Lines file |

## Next

- Model identity for non-GGUF runtimes (ONNX Runtime, TensorRT) beyond installed candidates.
- Explicit provenance and availability for every counter and estimate.
- Reliable multi-GPU matching and per-device model placement.
- NVIDIA TCC-mode GPUs: per-process load and model breakdowns, which
  the Windows counters would supply for a WDDM GPU.
- Intel `xe` device-wide telemetry and controlled-load/shared-buffer validation of its per-process
  counters; Intel validation beyond the Arc A770 / UHD 730 pair.
- macOS: a portable build, Intel Mac hardware validation, and Ollama/llama.cpp validation. MLX launch-argument naming was checked live on an M2 Ultra: the loaded server kept its weights in GPU memory and the row showed the launch argument.
- WSL: per-process GPU load for Linux rows, and Ollama's systemd journal as a log source.
- Live throughput deltas, LM Studio validation, and per-model context accounting.
- Opt-in ETW file-open tracing to name models loaded by read-and-close runtimes (any whisper or ONNX
  app), correlated with the process's VRAM jump at load time.
- Data-driven app adapters (settings path plus load/unload log patterns) once a second app needs one.
- Optional ETW / runtime instrumentation for allocation lifetime and residency detail.

## License

[MIT](../LICENSE).
