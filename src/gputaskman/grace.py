"""Linux NUMA placement on C2C systems. A resident mapping is not evidence of GPU access."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from weakref import WeakValueDictionary

import psutil


@dataclass(frozen=True)
class C2CTopology:
    cpu_total_bytes: dict[int, int]
    hbm_node: int | None
    hbm_status: str  # online | not_exposed | unknown
    reason: str = ""


@dataclass(frozen=True)
class NumaResidency:
    cpu_bytes: dict[int, int] | None
    hbm_bytes: int | None
    sampled_at: float | None
    reason: str = ""


@dataclass
class NumaScan:
    """One local process's raw node counts, before selecting an adapter's HBM node."""
    counts: dict[int, int] | None = None
    sampled_at: float | None = None
    reason: str = ""
    tried_at: float = float("-inf")
    timeouts: int = 0
    deferred: bool = False  # interrupted after another walk used part of this refresh

    def project(self, topology: C2CTopology, reason: str = "") -> NumaResidency:
        if self.counts is None:
            return NumaResidency(None, None, self.sampled_at, reason or self.reason)
        cpu = {node: self.counts.get(node, 0) for node in topology.cpu_total_bytes}
        hbm = self.counts.get(topology.hbm_node, 0) if topology.hbm_node is not None else None
        return NumaResidency(cpu, hbm, self.sampled_at, reason or self.reason)


# Only the live ProcDetails own scans. Pruning the last collector's row drops the shared entry.
NumaCache = WeakValueDictionary[tuple[int, float], NumaScan]


def topology(gpu_node: int | None, root: Path = Path("/sys/devices/system/node")) -> C2CTopology:
    """Only NVML can identify this GPU's HBM. Memory-only nodes can also belong to peers."""
    if isinstance(gpu_node, bool) or (gpu_node is not None and (not isinstance(gpu_node, int) or gpu_node < 0)):
        gpu_node = None
    cpu = {}
    memory_only = set()
    zero_capacity_memory_only = set()
    try:
        for path in root.glob("node[0-9]*"):
            if not path.name[4:].isdigit():
                continue
            node = int(path.name[4:])
            info = (path / "meminfo").read_text(encoding="utf-8")
            match = re.search(rf"^Node\s+{node}\s+MemTotal:\s+(\d+) kB$", info, re.M)
            if not match:
                raise ValueError
            size = int(match[1]) * 1024
            has_cpus = bool((path / "cpulist").read_text(encoding="utf-8").strip())
            if not size:
                if not has_cpus:
                    zero_capacity_memory_only.add(node)
                continue
            if has_cpus:
                cpu[node] = size
            else:
                memory_only.add(node)
    except (OSError, ValueError):
        return C2CTopology({}, None, "unknown", "Cannot read NUMA node capacities from sysfs")
    if not cpu:
        return C2CTopology({}, None, "unknown", "No CPU memory nodes visible in sysfs")
    cpu = dict(sorted(cpu.items()))
    if gpu_node in memory_only:
        return C2CTopology(cpu, gpu_node, "online")
    if gpu_node in zero_capacity_memory_only:
        return C2CTopology(cpu, None, "not_exposed", f"NUMA node N{gpu_node} reports zero memory capacity in sysfs")
    if not memory_only and gpu_node is None:
        return C2CTopology(cpu, None, "not_exposed")
    return C2CTopology(cpu, None, "unknown", "NVML could not be paired with a memory-only NUMA node")


def _node_bytes(lines: BinaryIO, deadline: float | None) -> dict[int, int]:
    totals = {}
    saw_vma = False
    for line in lines:
        # A page-table walk can block inside the kernel. Stop between lines and discard partial totals.
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError
        if not line.endswith(b"\n"):
            raise ValueError  # Incomplete record, even if the last page count looks valid.
        if b" N" not in line and b" kernelpagesize_kB=" not in line:
            continue
        pages = {}
        unit = None
        # Kernel seq_file_path escapes space/tab/newline/'=' in file=, not \v/\f/\r; split only on ' '.
        for token in line[:-1].split(b" "):
            if not token:
                continue
            if token.startswith(b"N"):
                match = re.fullmatch(rb"N(\d+)=(\d+)", token)
                if not match or int(match[1]) in pages:
                    raise ValueError
                pages[int(match[1])] = int(match[2])
            elif token.startswith(b"kernelpagesize_kB="):
                size = token.partition(b"=")[2]
                if unit is not None or not size.isdigit():
                    raise ValueError
                unit = int(size) * 1024
        if not unit:
            raise ValueError
        saw_vma = True
        for node, count in pages.items():
            totals[node] = totals.get(node, 0) + count * unit
    if not totals and not saw_vma:
        raise ValueError
    return totals


def read_residency(pid: int, create_time: float, topology: C2CTopology,
                   deadline: float | None = None, *, scan: NumaScan | None = None,
                   first_walk: bool = True) -> NumaResidency:
    """Read one local PID. Never substitute a host PID or add mapped pages to NVML."""
    now = time.time()
    if not topology.cpu_total_bytes:
        return NumaResidency(None, None, now, topology.reason)
    if not create_time:
        return NumaResidency(None, None, now, "Process start time unavailable")
    if scan is None:
        scan = NumaScan()
    if deadline is not None and time.perf_counter() >= deadline:
        return scan.project(topology, "NUMA scan deferred")
    scan.deferred = False
    reason = ""
    try:
        # Limit read-ahead between deadline checks; a single VMA can still block in the kernel.
        with open(f"/proc/{pid}/numa_maps", "rb", 1024 if deadline is not None else -1) as stream:
            counts = _node_bytes(stream, deadline)
        # Keep a complete walk even if the final read or start-time check ran past the deadline.
        if psutil.Process(pid).create_time() != create_time:
            counts, reason = None, "Process changed during NUMA scan"
    except TimeoutError:
        if not first_walk:
            # Try this PID first next time before charging it for a full turn.
            scan.deferred = True
            return scan.project(topology, "NUMA scan deferred")
        scan.tried_at = time.time()
        scan.timeouts = min(scan.timeouts + 1, 5)
        if scan.timeouts == 5:
            scan.counts = None  # A formerly small process may never fit the budget again.
        if scan.counts is None:
            scan.sampled_at = None
        scan.reason = "NUMA scan exceeded the refresh budget. Use --once or --json for an unbudgeted scan"
        return scan.project(topology)  # Preserve only a previously completed reading.
    except (PermissionError, psutil.AccessDenied):
        counts, reason = None, "Permission denied reading numa_maps"
    except (OSError, psutil.Error):
        counts, reason = None, "Cannot read numa_maps or verify the process"
    except ValueError:
        counts, reason = None, "Missing or invalid NUMA page counts or page sizes"
    scan.tried_at = now
    scan.counts, scan.sampled_at, scan.reason, scan.timeouts = counts, now, reason, 0
    return scan.project(topology)
