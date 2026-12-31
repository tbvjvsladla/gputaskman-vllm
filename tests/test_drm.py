from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

from gputaskman import drm

GiB = 1 << 30
MiB = 1 << 20
KiB = 1 << 10

FDINFO = """pos:\t0
flags:\t02100002
mnt_id:\t28
ino:\t415
drm-driver:\tamdgpu
drm-client-id:\t26
drm-pdev:\t0000:03:00.0
pasid:\t25
drm-total-cpu:\t0
drm-shared-cpu:\t0
drm-resident-cpu:\t0
drm-purgeable-cpu:\t0
drm-total-gtt:\t2 MiB
drm-shared-gtt:\t0
drm-resident-gtt:\t2060 KiB
drm-purgeable-gtt:\t0
drm-total-vram:\t12 KiB
drm-shared-vram:\t0
drm-resident-vram:\t0
drm-purgeable-vram:\t0
drm-memory-vram:\t0 KiB
drm-memory-gtt: \t2060 KiB
drm-memory-cpu: \t0 KiB
amd-evicted-vram:\t12 KiB
amd-requested-vram:\t12 KiB
amd-requested-gtt:\t2048 KiB
drm-engine-gfx:\t5308400172 ns
drm-engine-compute:\t0 ns
drm-engine-enc:\t1200 ns
drm-engine-capacity-gfx:\t1
"""

# The Intel samples are laid out the way the kernels print them (i915_drm_client.c; the xe_drm_client.c documentation
# sample; sizes in the units drm_print_memory_stats uses). They are built from that code, not captured from hardware.
I915_FDINFO = """pos:\t0
flags:\t02100002
mnt_id:\t28
ino:\t415
drm-driver:\ti915
drm-pdev:\t0000:03:00.0
drm-client-id:\t42
drm-total-system0:\t8 MiB
drm-shared-system0:\t0
drm-active-system0:\t0
drm-resident-system0:\t6 MiB
drm-purgeable-system0:\t0
drm-total-local0:\t2048 MiB
drm-shared-local0:\t0
drm-active-local0:\t16 MiB
drm-resident-local0:\t2048 MiB
drm-purgeable-local0:\t0
drm-total-stolen-local0:\t0
drm-shared-stolen-local0:\t0
drm-active-stolen-local0:\t0
drm-resident-stolen-local0:\t64 KiB
drm-purgeable-stolen-local0:\t0
drm-engine-render:\t5308400172 ns
drm-engine-copy:\t1200 ns
drm-engine-video:\t0 ns
drm-engine-capacity-video:\t2
drm-engine-video-enhance:\t0 ns
drm-engine-capacity-video-enhance:\t2
drm-engine-compute:\t750000000 ns
drm-engine-capacity-compute:\t4
"""

# An integrated GPU has no local0 region, only system0 and its stolen carve-out.
I915_IGPU_FDINFO = """pos:\t0
flags:\t02100002
mnt_id:\t28
ino:\t415
drm-driver:\ti915
drm-pdev:\t0000:00:02.0
drm-client-id:\t7
drm-total-system0:\t64 MiB
drm-shared-system0:\t0
drm-active-system0:\t0
drm-resident-system0:\t60 MiB
drm-purgeable-system0:\t0
drm-total-stolen-system0:\t0
drm-shared-stolen-system0:\t0
drm-active-stolen-system0:\t0
drm-resident-stolen-system0:\t0
drm-purgeable-stolen-system0:\t0
drm-engine-render:\t1200000000 ns
drm-engine-copy:\t0 ns
drm-engine-video:\t300000000 ns
drm-engine-video-enhance:\t0 ns
"""

# The Vivobook's vkmark client (Xe-LP iGPU, i915) under load: resident system memory, part of it
# shared with the compositor, so the bytes are measurable but not attributable to the process.
I915_IGPU_SHARED_FDINFO = """pos:\t0
flags:\t02100002
mnt_id:\t41
ino:\t427
drm-driver:\ti915
drm-client-id:\t54
drm-pdev:\t0000:00:02.0
drm-total-system0:\t37476 KiB
drm-shared-system0:\t8576 KiB
drm-active-system0:\t0
drm-resident-system0:\t37476 KiB
drm-purgeable-system0:\t156 KiB
drm-total-stolen-system0:\t0
drm-shared-stolen-system0:\t0
drm-active-stolen-system0:\t0
drm-resident-stolen-system0:\t0
drm-purgeable-stolen-system0:\t0
drm-engine-render:\t8242337792 ns
drm-engine-copy:\t0 ns
drm-engine-video:\t0 ns
drm-engine-video-enhance:\t0 ns
"""

# i915 before Gen8 prints the memory stats but no drm-engine lines at all.
I915_GEN7_FDINFO = """drm-driver:\ti915
drm-pdev:\t0000:00:02.0
drm-client-id:\t5
drm-total-system0:\t4 MiB
drm-shared-system0:\t0
drm-active-system0:\t0
drm-resident-system0:\t4 MiB
drm-purgeable-system0:\t0
"""

# xe: memory regions are named system/gtt/vram0/stolen and the load is drm-cycles-*, not drm-engine-<class> ns.
XE_FDINFO = """pos:\t0
flags:\t0100002
mnt_id:\t26
ino:\t685
drm-driver:\txe
drm-client-id:\t3
drm-pdev:\t0000:03:00.0
drm-total-system:\t0
drm-shared-system:\t0
drm-active-system:\t0
drm-resident-system:\t0
drm-purgeable-system:\t0
drm-total-gtt:\t192 KiB
drm-shared-gtt:\t0
drm-active-gtt:\t0
drm-resident-gtt:\t192 KiB
drm-total-vram0:\t23992 KiB
drm-shared-vram0:\t16 MiB
drm-active-vram0:\t0
drm-resident-vram0:\t23992 KiB
drm-total-stolen:\t0
drm-shared-stolen:\t0
drm-active-stolen:\t0
drm-resident-stolen:\t0
drm-cycles-rcs:\t28257900
drm-total-cycles-rcs:\t7655183225
drm-cycles-bcs:\t0
drm-total-cycles-bcs:\t7655183225
drm-cycles-vcs:\t0
drm-total-cycles-vcs:\t7655183225
drm-engine-capacity-vcs:\t2
drm-cycles-vecs:\t0
drm-total-cycles-vecs:\t7655183225
drm-engine-capacity-vecs:\t2
drm-cycles-ccs:\t0
drm-total-cycles-ccs:\t7655183225
drm-engine-capacity-ccs:\t4
"""


def _make_card(root: Path, name, pdev, vendor, device, vram, driver="amdgpu", gtt=0, apu=False) -> Path:
    dev = root / "drm" / name / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text(f"0x{vendor:04x}\n")
    (dev / "device").write_text(f"0x{device:04x}\n")
    (dev / "mem_info_vram_total").write_text(str(vram))
    (dev / "mem_info_gtt_total").write_text(str(gtt))
    if not apu:
        (dev / "mem_info_vram_vendor").write_text("samsung\n")  # only discrete cards have VRAM chips
    driver_dir = root / "drivers" / driver
    driver_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(driver_dir, dev / "driver")
    (dev / "uevent").write_text(f"DRIVER={driver}\nPCI_SLOT_NAME={pdev}\n")
    return dev


def _make_intel_card(root: Path, name, pdev, device, driver="i915") -> Path:
    """An Intel card's sysfs: there are no mem_info_* files, the local-memory BAR is the resource2 file."""
    dev = root / "drm" / name / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text("0x8086\n")
    (dev / "device").write_text(f"0x{device:04x}\n")
    driver_dir = root / "drivers" / driver
    driver_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(driver_dir, dev / "driver")
    (dev / "uevent").write_text(f"DRIVER={driver}\nPCI_SLOT_NAME={pdev}\n")
    return dev


def _card(dev, pdev, name="AMD GPU", vram=16 * GiB, vendor=0x1002, device=0x7550) -> drm.DrmCard:
    return drm.DrmCard(
        key=drm.pci_key(pdev), pdev=pdev, sysfs=str(dev), driver="amdgpu",
        vendor_id=vendor, device_id=device, name=name, vram_total=vram,
        integrated=vram <= 4 * GiB,
    )


def _write_fd(proc: Path, pid, fd, text, target="/dev/dri/renderD128") -> None:
    """One process fd: the fdinfo contents plus the /proc/<pid>/fd symlink DrmCounters filters on."""
    fdinfo = proc / str(pid) / "fdinfo"
    fdinfo.mkdir(parents=True, exist_ok=True)
    (fdinfo / str(fd)).write_text(text)
    fds = proc / str(pid) / "fd"
    fds.mkdir(parents=True, exist_ok=True)
    link = fds / str(fd)
    if not link.is_symlink():
        os.symlink(target, link)


def _fdinfo(client, pdev, gfx=0, vram=0, gtt=0, shared_vram=0, shared_gtt=0, shared_cpu=0) -> str:
    return (
        "pos:\t0\n"
        "drm-driver:\tamdgpu\n"
        f"drm-client-id:\t{client}\n"
        f"drm-pdev:\t{pdev}\n"
        f"drm-shared-vram:\t{shared_vram} KiB\n"
        f"drm-resident-vram:\t{vram} KiB\n"
        f"drm-shared-gtt:\t{shared_gtt} KiB\n"
        f"drm-resident-gtt:\t{gtt} KiB\n"
        f"drm-shared-cpu:\t{shared_cpu} KiB\n"
        "drm-resident-cpu:\t0\n"
        f"drm-engine-gfx:\t{gfx} ns\n"
        f"drm-engine-capacity-gfx:\t1\n"
    )


def _i915_fdinfo(client, pdev, render=0, video=0, local_mib=0, system_mib=0, shared_local_mib=0, engines=True) -> str:
    """A discrete i915 client's fdinfo: memory by region (sizes in MiB) and, unless engines is False, the engine
    classes the way i915 prints them."""
    text = (
        "pos:\t0\n"
        "drm-driver:\ti915\n"
        f"drm-client-id:\t{client}\n"
        f"drm-pdev:\t{pdev}\n"
        f"drm-shared-system0:\t0\n"
        f"drm-resident-system0:\t{system_mib} MiB\n"
        f"drm-shared-local0:\t{shared_local_mib} MiB\n"
        f"drm-resident-local0:\t{local_mib} MiB\n"
    )
    if engines:
        text += (f"drm-engine-render:\t{render} ns\n"
                 "drm-engine-copy:\t0 ns\n"
                 f"drm-engine-video:\t{video} ns\n")
    return text


class Clock:
    """A monotonic_ns stand-in the test advances by hand: every fdinfo read in one refresh sees the same time."""

    def __init__(self) -> None:
        self.t = 0

    def __call__(self) -> int:
        return self.t

    def tick(self, seconds: float = 1.0) -> None:
        self.t += int(seconds * 1_000_000_000)


class MaliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.proc = self.root / "proc"
        self.proc.mkdir()
        self.clock = Clock()

    def make_card(self, driver="panfrost", address="fbe40000.gpu", node=0, render_only=False):
        device = self.root / "devices" / address
        device.mkdir(parents=True)
        (device / "uevent").write_text(f"DRIVER={driver}\n")
        for name in ([f"renderD{128 + node}"] if render_only else [f"card{node}", f"renderD{128 + node}"]):
            entry = self.root / "drm" / name
            entry.mkdir(parents=True)
            os.symlink(device, entry / "device")
        return device

    def counters(self):
        counters = drm.DrmCounters(drm.cards(str(self.root / "drm")), proc=str(self.proc), clock=self.clock)
        counters.scan_budget = None
        return counters

    @staticmethod
    def fdinfo(driver="panfrost", client=1, resident="8 MiB", shared="0", engine=None):
        # Synthetic standard DRM memory fields, not a hardware capture. Platform GPUs have no drm-pdev.
        text = f"drm-driver:\t{driver}\ndrm-client-id:\t{client}\n"
        if resident is not None:
            text += f"drm-resident-memory:\t{resident}\n"
        if shared is not None:
            text += f"drm-shared-memory:\t{shared}\n"
        if engine is not None:
            text += f"drm-engine-fragment:\t{engine} ns\n"
        return text

    def test_platform_discovery_deduplicates_card_and_render_node(self):
        self.make_card()
        self.make_card("panthor", "fb000000.gpu", 1, render_only=True)
        found = drm.cards(str(self.root / "drm"))
        self.assertEqual(len(found), 2)
        self.assertEqual(len({c.key for c in found}), 2)
        self.assertEqual([c.key for c in found], [c.key for c in drm.cards(str(self.root / "drm"))])
        for card, adapter in zip(found, drm.adapters(found)):
            self.assertLess(card.key, 0)
            self.assertTrue(card.integrated)
            self.assertEqual(card.vendor_id, 0x13B5)
            self.assertEqual(adapter.vendor, "ARM")
            self.assertIn("Mali", card.name)
            self.assertEqual(card.vram_total, 0)
        self.assertEqual(found[0].nodes, ("card0", "renderD128"))

    def test_two_platform_gpus_are_matched_by_node_not_driver_or_client_id(self):
        self.make_card()
        self.make_card(address="fb000000.gpu", node=1)
        _write_fd(self.proc, 10, 3, self.fdinfo(), target="/dev/dri/renderD128")
        _write_fd(self.proc, 20, 3, self.fdinfo(resident="4 MiB"), target="/dev/dri/renderD129")
        _write_fd(self.proc, 30, 3, self.fdinfo(), target="/dev/dri/renderD130")
        counters = self.counters()
        procs, _ = counters.sample()
        self.assertEqual(procs[counters.cards[0].key][10].dedicated, 8 * MiB)
        self.assertEqual(procs[counters.cards[1].key][20].dedicated, 4 * MiB)
        self.assertEqual(sum(len(rows) for rows in procs.values()), 2)

    def test_driver_must_match_node(self):
        self.make_card()
        _write_fd(self.proc, 10, 3, self.fdinfo("panthor"))
        counters = self.counters()
        self.assertEqual(counters.sample()[0][counters.cards[0].key], {})

    def test_private_unified_memory_and_unknown_device_totals(self):
        for driver in drm.MALI_DRIVERS:
            with self.subTest(driver=driver):
                info = drm.parse_fdinfo(self.fdinfo(driver))
                self.assertEqual(info["gtt"], 8 * MiB)
                self.assertEqual(info["shared"], 0)
                self.assertIsNone(info["vram"])
                self.assertIsNone(info["engines"])
        self.make_card()
        _write_fd(self.proc, 10, 3, self.fdinfo())
        counters = self.counters()
        rows, adapters = counters.sample()
        gpu = rows[counters.cards[0].key][10]
        self.assertEqual(gpu.dedicated, 8 * MiB)
        self.assertEqual(gpu.resident_gtt, 8 * MiB)
        self.assertTrue(gpu.attributed)
        self.assertNotIn("shared", gpu.available)
        self.assertNotIn("engine", gpu.available)
        self.assertIsNone(adapters[counters.cards[0].key].dedicated)
        device = drm.read_device(counters.cards[0], 0)
        self.assertEqual(device.source, "Mali DRM")
        self.assertEqual(device.pci_bus, "")
        self.assertIsNone(device.mem_used)
        self.assertIsNone(device.mem_total)
        self.assertIsNone(device.util_gpu)

    def test_shared_missing_and_malformed_stats_never_charge_memory(self):
        self.make_card()
        cases = [
            (dict(shared="1 MiB"), drm.REASON_SHARED_BUFFERS),
            (dict(shared=None), drm.REASON_LEGACY),
            (dict(shared="invalid"), drm.REASON_LEGACY),
            (dict(resident=None), drm.REASON_LEGACY),
            (dict(resident="invalid"), drm.REASON_LEGACY),
            (dict(resident="-1 MiB"), drm.REASON_LEGACY),
            (dict(shared="-1 MiB"), drm.REASON_LEGACY),
        ]
        counters = self.counters()
        for args, reason in cases:
            with self.subTest(args=args):
                _write_fd(self.proc, 10, 3, self.fdinfo(**args))
                gpu = counters.sample()[0][counters.cards[0].key][10]
                self.assertFalse(gpu.attributed)
                self.assertEqual(gpu.drm_reason, reason)
                self.assertNotIn("dedicated", gpu.available)
        # An unknown extra shared region also closes the gate.
        info = drm.parse_fdinfo(self.fdinfo() + "drm-shared-other:\tbad\n")
        self.assertIsNone(info["shared"])
        info = drm.parse_fdinfo(self.fdinfo().replace("drm-client-id:\t1\n", ""))
        self.assertIsNone(info["shared"])

    def test_measured_zero_stays_zero(self):
        self.make_card()
        _write_fd(self.proc, 10, 3, self.fdinfo(resident="0"))
        counters = self.counters()
        gpu = counters.sample()[0][counters.cards[0].key][10]
        self.assertTrue(gpu.attributed)
        self.assertEqual(gpu.shown_vram, 0)

    def test_shared_client_and_primary_node_are_not_private(self):
        self.make_card()
        _write_fd(self.proc, 10, 3, self.fdinfo())
        _write_fd(self.proc, 20, 3, self.fdinfo())
        _write_fd(self.proc, 30, 3, self.fdinfo(client=2), target="/dev/dri/card0")
        counters = self.counters()
        rows = counters.sample()[0][counters.cards[0].key]
        for pid in (10, 20):
            self.assertEqual(rows[pid].drm_reason, drm.REASON_SHARED_CLIENT)
            self.assertNotIn("engine", rows[pid].available)
        self.assertEqual(rows[30].drm_reason, drm.REASON_PRIMARY)

    def test_engine_rates_and_missing_timing_are_independent_of_memory(self):
        self.make_card()
        _write_fd(self.proc, 10, 3, self.fdinfo(shared="1 MiB", engine=100))
        counters = self.counters()
        counters.sample()
        self.clock.tick()
        _write_fd(self.proc, 10, 3, self.fdinfo(shared="1 MiB", engine=500000100))
        gpu = counters.sample()[0][counters.cards[0].key][10]
        self.assertFalse(gpu.attributed)
        self.assertIn("engine", gpu.available)
        self.assertAlmostEqual(gpu.gpu_pct, 50)
        self.clock.tick()
        _write_fd(self.proc, 10, 3, self.fdinfo())
        gpu = counters.sample()[0][counters.cards[0].key][10]
        self.assertTrue(gpu.attributed)
        self.assertNotIn("engine", gpu.available)
        self.clock.tick()
        _write_fd(self.proc, 10, 3, self.fdinfo(engine=900000100))
        gpu = counters.sample()[0][counters.cards[0].key][10]
        self.assertNotIn("engine", gpu.available)  # profiling resumed: a new baseline, not a rate over a gap

    def test_overlapping_engine_times_are_not_added(self):
        self.make_card()
        _write_fd(self.proc, 10, 3, self.fdinfo(engine=0) + "drm-engine-vertex-tiler:\t0 ns\n")
        counters = self.counters()
        counters.sample()
        self.clock.tick()
        _write_fd(self.proc, 10, 3, self.fdinfo(engine=500000000)
                  + "drm-engine-vertex-tiler:\t500000000 ns\n")
        gpu = counters.sample()[0][counters.cards[0].key][10]
        self.assertEqual(gpu.engines, {"fragment": 50, "vertex-tiler": 50})
        self.assertEqual(gpu.gpu_pct, 50)

    def test_panthor_timing_and_cycles_only(self):
        self.make_card("panthor")
        timing = self.fdinfo("panthor", engine=0).replace("engine-fragment", "engine-panthor")
        _write_fd(self.proc, 10, 3, timing)
        counters = self.counters()
        counters.sample()
        self.clock.tick()
        _write_fd(self.proc, 10, 3, timing.replace("0 ns", "250000000 ns"))
        gpu = counters.sample()[0][counters.cards[0].key][10]
        self.assertEqual(gpu.engines, {"panthor": 25})
        self.clock.tick()
        _write_fd(self.proc, 10, 3, self.fdinfo("panthor") + "drm-cycles-panthor:\t10000\n")
        gpu = counters.sample()[0][counters.cards[0].key][10]
        self.assertNotIn("engine", gpu.available)

    def test_deferred_scan_revalidates_reused_fd_target(self):
        self.make_card()
        self.make_card(address="fb000000.gpu", node=1)
        _write_fd(self.proc, 10, 3, self.fdinfo())
        counters = self.counters()
        counters.sample()
        link = self.proc / "10" / "fd" / "3"
        link.unlink()
        os.symlink("/dev/dri/renderD129", link)
        counters.scan_budget = 0  # reuse cached targets, but read current fdinfo
        rows = counters.sample()[0]
        self.assertEqual(rows[counters.cards[0].key], {})
        self.assertIn(10, rows[counters.cards[1].key])
        self.assertEqual(rows[counters.cards[1].key][10].drm_reason, drm.REASON_PARTIAL_SCAN)

    def test_collector_text_and_json_keep_provenance_and_nulls(self):
        from gputaskman import collector, report
        from gputaskman.procinfo import ProcDetail

        self.make_card()
        _write_fd(self.proc, 10, 3, self.fdinfo())
        counters = self.counters()
        wrapper = SimpleNamespace(drm=counters, sample=counters.sample, close=counters.close)
        inspector = Mock()
        inspector.get.return_value = ProcDetail(pid=10, name="graphics-app")
        inspector.needs_scan.return_value = False
        with (patch.object(collector, "BACKEND", "nvml"),
              patch.object(collector, "GpuCounters", return_value=wrapper),
              patch.object(collector, "Nvml"),
              patch.object(collector, "AmdSmi"),
              patch.object(collector, "Adl"),
              patch.object(collector, "ProcInspector", return_value=inspector)):
            monitor = collector.Collector(adapters=drm.adapters(counters.cards), host=False)
            self.addCleanup(monitor.close)
            snap = monitor.sample()
        data = report.to_dict(snap)
        self.assertEqual(data["backend"], "drm")
        self.assertFalse(data["shared_is_spill"])
        self.assertEqual(data["attributed"], 8 * MiB)
        for key in ("vram_used", "vram_total", "shared_used"):
            self.assertIsNone(data[key])
        row = data["processes"][0]
        self.assertEqual(row["vram_bytes"], 8 * MiB)
        self.assertEqual(row["gtt_resident_bytes"], 8 * MiB)
        for key in ("gpu_pct", "engines", "shared_bytes", "committed_bytes", "paged_out_bytes"):
            self.assertIsNone(row[key])
        self.assertIn("unified system memory", data["counter_status"])
        self.assertIn(data["counter_status"], report.to_text(snap))


class ParseTests(unittest.TestCase):
    def test_parse_size(self):
        self.assertEqual(drm.parse_size("2060 KiB"), 2060 * 1024)
        self.assertEqual(drm.parse_size("2 MiB"), 2 * 1024**2)
        self.assertEqual(drm.parse_size("1 GiB"), 1024**3)
        self.assertEqual(drm.parse_size("12 KiB"), 12 * 1024)
        self.assertEqual(drm.parse_size("0"), 0)
        self.assertEqual(drm.parse_size("512"), 512)
        self.assertEqual(drm.parse_size("  4 KiB  "), 4096)
        self.assertIsNone(drm.parse_size("bogus"))  # unknown, not 0
        self.assertIsNone(drm.parse_size("12 bananas"))
        self.assertIsNone(drm.parse_size(None))

    def test_parse_fdinfo_example(self):
        info = drm.parse_fdinfo(FDINFO)
        self.assertIsNotNone(info)
        self.assertEqual(info["driver"], "amdgpu")
        self.assertEqual(info["client_id"], 26)
        self.assertEqual(info["pdev"], "0000:03:00.0")
        self.assertEqual(info["vram"], 0)
        self.assertEqual(info["gtt"], 2060 * 1024)
        self.assertEqual(info["cpu"], 0)
        self.assertEqual(info["engines"], {"gfx": 5308400172, "compute": 0, "enc": 1200})

    def test_parse_fdinfo_non_drm(self):
        self.assertIsNone(drm.parse_fdinfo("pos:\t0\nflags:\t02\nmnt_id:\t28\n"))

    def test_radeon_fdinfo_counters_remain_unknown(self):
        info = drm.parse_fdinfo(
            "drm-driver:\tradeon\n"
            "drm-client-id:\t7\n"
            "drm-pdev:\t0000:01:00.0\n"
            "drm-resident-vram:\t8 MiB\n"
            "drm-engine-gfx:\t100 ns\n"
        )
        self.assertEqual(info["driver"], "radeon")
        self.assertIsNone(info["vram"])
        self.assertIsNone(info["gtt"])
        self.assertIsNone(info["shared"])
        self.assertIsNone(info["engines"])

    def test_parse_fdinfo_resident_fallback(self):
        info = drm.parse_fdinfo(
            "drm-driver:\tamdgpu\n"
            "drm-resident-vram:\t8 KiB\n"
            "drm-resident-gtt:\t3 MiB\n"
            "drm-resident-cpu:\t0\n"
        )
        self.assertIsNotNone(info)
        self.assertEqual(info["vram"], 8 * 1024)
        self.assertEqual(info["gtt"], 3 * 1024**2)
        self.assertEqual(info["cpu"], 0)
        self.assertEqual(info["engines"], {})
        self.assertIsNone(info["client_id"])
        self.assertIsNone(info["shared"])  # no drm-shared-* keys: unknown, not 0

    def test_parse_fdinfo_prefers_resident_keys(self):
        info = drm.parse_fdinfo("drm-driver:\tamdgpu\ndrm-resident-vram:\t8 KiB\ndrm-memory-vram:\t9 KiB\n"
                                "drm-shared-vram:\t0\ndrm-shared-gtt:\t4 KiB\ndrm-shared-cpu:\t0\n")
        self.assertEqual(info["vram"], 8 * 1024)
        self.assertEqual(info["shared"], 4 * 1024)

    def test_parse_fdinfo_shared_needs_all_memory_regions(self):
        info = drm.parse_fdinfo("drm-driver:\tamdgpu\ndrm-memory-vram:\t300 MiB\ndrm-shared-vram:\t0\n")
        self.assertIsNone(info["shared"])  # no drm-shared-gtt: whether GTT buffers are shared is unknown
        info = drm.parse_fdinfo("drm-driver:\tamdgpu\ndrm-shared-vram:\t0\ndrm-shared-gtt:\t0\n")
        self.assertIsNone(info["shared"])  # no drm-shared-cpu: a shared CPU-preferred buffer may be resident in GTT

    def test_parse_fdinfo_shared_cpu_counts_toward_private_gate(self):
        info = drm.parse_fdinfo("drm-driver:\tamdgpu\ndrm-shared-vram:\t0\ndrm-shared-gtt:\t0\n"
                                "drm-shared-cpu:\t64 KiB\n")
        self.assertEqual(info["shared"], 64 * 1024)
        info = drm.parse_fdinfo("drm-driver:\tamdgpu\ndrm-shared-vram:\t0\ndrm-shared-gtt:\t0\n"
                                "drm-shared-cpu:\tlots\n")
        self.assertIsNone(info["shared"])

    def test_parse_fdinfo_unparseable_is_unknown(self):
        info = drm.parse_fdinfo("drm-driver:\tamdgpu\ndrm-resident-vram:\tlots\ndrm-shared-vram:\t0\n"
                                "drm-shared-gtt:\t?\ndrm-engine-gfx:\ttorn\n")
        self.assertIsNone(info["vram"])
        self.assertIsNone(info["gtt"])  # missing entirely
        self.assertIsNone(info["shared"])
        self.assertIsNone(info["engines"])


PCI_IDS = """# fake
1002  Advanced Micro Devices, Inc. [AMD/ATI]
\t7550  Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]
\t\t7550 1234  Subsystem line that must be skipped
\t13c0  Granite Ridge [Radeon 610M]
1003  Somebody else
\t9999  Not this vendor
"""


class CardsTests(unittest.TestCase):
    def test_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # An APU with a large BIOS carve-out is still integrated: the flag doesn't depend on size.
            _make_card(root, "card0", "0000:05:00.0", 0x1002, 0x13C0, 8 * GiB, gtt=3 * GiB, apu=True)
            _make_card(root, "card1", "0000:03:00.0", 0x1002, 0x7550, 16 * GiB, gtt=32 * GiB)
            _make_card(root, "card2", "0000:0a:00.0", 0x10DE, 0x9999, 24 * GiB, driver="nvidia")
            for junk in ("card1-DP-1", "renderD128"):
                (root / "drm" / junk).mkdir(parents=True)
            pci_ids = root / "pci.ids"
            pci_ids.write_text(PCI_IDS)

            found = drm.cards(str(root / "drm"), str(pci_ids))

            self.assertEqual([c.pdev for c in found], ["0000:03:00.0", "0000:05:00.0"])
            self.assertEqual([c.name for c in found], [
                "AMD Radeon RX 9070/9070 XT/9070 GRE",
                "AMD Radeon 610M",
            ])
            self.assertFalse(found[0].integrated)
            self.assertTrue(found[1].integrated)
            self.assertEqual(found[0].vram_total, 16 * GiB)
            self.assertEqual(found[0].key, drm.pci_key("0000:03:00.0"))
            self.assertEqual(found[0].vendor_id, 0x1002)
            self.assertEqual(found[0].device_id, 0x7550)

            adapters = drm.adapters(found)
            self.assertEqual([a.luid for a in adapters], [c.key for c in found])
            self.assertEqual(adapters[0].dedicated_vram, 16 * GiB)
            self.assertEqual(adapters[0].shared_system, 32 * GiB)
            self.assertEqual(adapters[1].shared_system, 3 * GiB)
            self.assertFalse(any(a.software for a in adapters))

    def test_radeon_cards_are_detected_without_memory_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = _make_card(root, "card0", "0000:01:00.0", 0x1002, 0x9640, 512 * MiB,
                             driver="radeon", gtt=2 * GiB, apu=True)
            (dev / "mem_info_vram_used").write_text(str(256 * MiB))

            (card,) = drm.cards(str(root / "drm"))
            (adapter,) = drm.adapters([card])

            self.assertEqual(card.driver, "radeon")
            self.assertFalse(card.integrated)
            self.assertEqual(card.vram_total, 0)
            self.assertEqual(adapter.dedicated_vram, 0)
            self.assertEqual(adapter.shared_system, 0)

    def test_radeon_adapter_counters_ignore_untrusted_memory_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            radeon = _make_card(root, "card0", "0000:01:00.0", 0x1002, 0x9640, 512 * MiB,
                                driver="radeon", gtt=2 * GiB)
            amd = _make_card(root, "card1", "0000:02:00.0", 0x1002, 0x7550, 16 * GiB)
            for dev in (radeon, amd):
                (dev / "mem_info_vram_used").write_text(str(256 * MiB))
                (dev / "mem_info_gtt_used").write_text(str(128 * MiB))
            found = drm.cards(str(root / "drm"))
            counters = drm.DrmCounters(found, proc=str(root / "proc"))
            readings = counters._adapters()
            by_driver = {card.driver: readings[card.key] for card in found}
            self.assertIsNone(by_driver["radeon"].dedicated)
            self.assertIsNone(by_driver["radeon"].shared)
            self.assertEqual(by_driver["amdgpu"].dedicated, 256 * MiB)
            self.assertEqual(by_driver["amdgpu"].shared, 128 * MiB)


class ReadDeviceTests(unittest.TestCase):
    def test_read_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "card0" / "device"
            dev.mkdir(parents=True)
            (dev / "mem_info_vram_total").write_text(str(16 * GiB))
            (dev / "mem_info_vram_used").write_text(str(3 * GiB))
            (dev / "gpu_busy_percent").write_text("42\n")
            (dev / "mem_busy_percent").write_text("7\n")
            (dev / "current_link_speed").write_text("32.0 GT/s PCIe\n")
            (dev / "current_link_width").write_text("16\n")
            (dev / "pp_dpm_sclk").write_text("0: 500Mhz\n1: 2100Mhz\n2: 2570Mhz *\nS: 44Mhz *\n")
            hwmon = dev / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            (hwmon / "temp1_label").write_text("edge\n")
            (hwmon / "temp1_input").write_text("57000\n")
            (hwmon / "temp2_label").write_text("junction\n")
            (hwmon / "temp2_input").write_text("65000\n")
            (hwmon / "power1_average").write_text("47000000\n")
            (hwmon / "power1_label").write_text("PPT\n")
            (hwmon / "power1_cap").write_text("340000000\n")
            (hwmon / "freq1_label").write_text("sclk\n")
            (hwmon / "freq1_input").write_text("27000000\n")
            (hwmon / "freq2_label").write_text("mclk\n")
            (hwmon / "freq2_input").write_text("1258000000\n")
            (hwmon / "fan1_input").write_text("1000\n")
            (hwmon / "fan1_max").write_text("2000\n")

            card = _card(dev, "0000:03:00.0", name="AMD Radeon RX 9070")
            d = drm.read_device(card, 0)

            self.assertEqual(d.index, 0)
            self.assertEqual(d.name, "AMD Radeon RX 9070")
            self.assertEqual(d.pci_bus, "0000:03:00.0")
            self.assertEqual(d.driver_model, "amdgpu")
            self.assertEqual(d.mem_total, 16 * GiB)
            self.assertEqual(d.mem_used, 3 * GiB)
            self.assertEqual(d.util_gpu, 42)
            self.assertEqual(d.util_mem, 7)
            self.assertEqual(d.temp, 57)
            self.assertEqual(d.power_w, 47.0)
            self.assertEqual(d.power_limit_w, 340.0)
            self.assertEqual(d.fan, 50)
            self.assertEqual(d.gfx_clock, 27)
            self.assertEqual(d.source, "AMD sysfs")
            self.assertEqual(d.power_kind, "PPT")
            self.assertEqual(d.mem_clock, 1258)
            self.assertEqual(d.sm_clock_max, 2570)
            self.assertEqual(d.pcie_gen, 5)
            self.assertEqual(d.pcie_width, 16)
            self.assertIsNone(d.enc)
            self.assertIsNone(d.dec)

    def test_radeon_reports_only_hwmon_temperature_and_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "card0" / "device"
            dev.mkdir(parents=True)
            (dev / "mem_info_vram_total").write_text(str(16 * GiB))
            (dev / "mem_info_vram_used").write_text(str(3 * GiB))
            (dev / "gpu_busy_percent").write_text("42\n")
            hwmon = dev / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            (hwmon / "temp1_input").write_text("57000\n")
            (hwmon / "freq1_input").write_text("270000000\n")

            card = _card(dev, "0000:01:00.0", name="AMD Radeon HD 7660G")
            card.driver = "radeon"
            d = drm.read_device(card, 0)

            self.assertEqual(d.source, "AMD sysfs")
            self.assertEqual((d.temp, d.gfx_clock), (57, 270))
            self.assertIsNone(d.mem_total)
            self.assertIsNone(d.mem_used)
            self.assertIsNone(d.util_gpu)
            self.assertIsNone(d.util_mem)
            self.assertIsNone(d.power_w)
            self.assertIsNone(d.mem_clock)

            (hwmon / "temp1_input").write_text("bad\n")
            (hwmon / "freq1_input").write_text("0\n")
            d = drm.read_device(card, 0)
            self.assertIsNone(d.temp)
            self.assertEqual(d.gfx_clock, 0)
            (hwmon / "freq1_input").unlink()
            self.assertIsNone(drm.read_device(card, 0).gfx_clock)

    def test_radeon_collector_reports_unknown_memory_and_displays_hwmon(self):
        from gputaskman import collector, report
        from gputaskman.app import GpuTaskManager
        from gputaskman.procinfo import ProcDetail

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = _make_card(root, "card0", "0000:01:00.0", 0x1002, 0x9640, 512 * MiB,
                             driver="radeon", gtt=2 * GiB)
            (dev / "mem_info_vram_used").write_text(str(256 * MiB))
            (dev / "mem_info_gtt_used").write_text(str(128 * MiB))
            hwmon = dev / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            (hwmon / "temp1_input").write_text("57000\n")
            (hwmon / "freq1_input").write_text("270000000\n")
            proc = root / "proc"
            proc.mkdir()
            _write_fd(proc, 10, 3, "drm-driver:\tradeon\ndrm-client-id:\t7\n"
                                  "drm-pdev:\t0000:01:00.0\ndrm-resident-vram:\t8 MiB\n"
                                  "drm-engine-gfx:\t100 ns\n")
            counters = drm.DrmCounters(drm.cards(str(root / "drm")), proc=str(proc))
            wrapper = SimpleNamespace(drm=counters, sample=counters.sample, close=counters.close)
            inspector = Mock()
            inspector.get.return_value = ProcDetail(pid=10, name="graphics-app")
            with (patch.object(collector, "BACKEND", "nvml"),
                  patch.object(collector, "GpuCounters", return_value=wrapper),
                  patch.object(collector, "Nvml"),
                  patch.object(collector, "AmdSmi"),
                  patch.object(collector, "Adl"),
                  patch.object(collector, "ProcInspector", return_value=inspector),
                  patch.object(collector.os, "uname", return_value=SimpleNamespace(release="test"), create=True)):
                monitor = collector.Collector(adapters=drm.adapters(counters.cards), host=False)
                try:
                    snap = monitor.sample()
                finally:
                    monitor.close()

            data = json.loads(report.dump(snap, as_json=True))
            self.assertEqual(data["backend"], "drm")
            for key in ("vram_total", "vram_used", "shared_used", "attributed"):
                self.assertIsNone(data[key])
            self.assertIsNone(data["adapter"]["dedicated_vram"])
            self.assertIsNone(data["adapter"]["shared_system"])
            self.assertEqual(len(data["processes"]), 1)
            process = data["processes"][0]
            self.assertEqual(process["name"], "graphics-app")
            self.assertFalse(process["vram_attributed"])
            self.assertIsNone(process["vram_bytes"])
            self.assertIsNone(process["gpu_pct"])
            self.assertEqual(data["device"]["driver_model"], "radeon")
            self.assertEqual((data["device"]["temp"], data["device"]["gfx_clock"]), (57, 270))
            self.assertIsNone(data["device"]["util_gpu"])
            self.assertIn("per-process GPU memory and load attribution are unavailable", data["counter_status"])

            text = report.dump(snap, as_json=False)
            self.assertIn("VRAM N/A / N/A", text)
            self.assertIn("gfx 270 MHz", text)
            self.assertIn(data["counter_status"], text)
            tui = "\n".join(line.plain for line in GpuTaskManager().render_device(snap).renderables)
            self.assertIn("gfx 270 MHz", tui)
            self.assertIn(data["counter_status"], tui)

    def test_cpu_package_temp_prefers_package_id_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nvme = root / "hwmon0"
            nvme.mkdir()
            (nvme / "name").write_text("nvme\n")
            cpu = root / "hwmon1"
            cpu.mkdir()
            (cpu / "name").write_text("coretemp\n")
            (cpu / "temp1_label").write_text("Package id 0\n")
            (cpu / "temp1_input").write_text("55000\n")
            (cpu / "temp2_label").write_text("Core 0\n")
            (cpu / "temp2_input").write_text("99000\n")  # a core is not the package
            self.assertEqual(drm._cpu_package_temp(str(root)), 55)

    def test_cpu_package_temp_missing_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu = root / "hwmon0"
            cpu.mkdir()
            (cpu / "name").write_text("coretemp\n")
            (cpu / "temp1_label").write_text("Core 0\n")  # no package sensor: no guessing from cores
            (cpu / "temp1_input").write_text("99000\n")
            self.assertIsNone(drm._cpu_package_temp(str(root)))
            self.assertIsNone(drm._cpu_package_temp(str(root / "no-such-dir")))

    def test_cpu_package_temp_skips_torn_readings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu = root / "hwmon0"
            cpu.mkdir()
            (cpu / "name").write_text("coretemp\n")
            (cpu / "temp1_label").write_text("Package id 0\n")
            (cpu / "temp1_input").write_text("lots\n")  # torn: try the other sensors
            (cpu / "temp2_label").write_text("Package id 1\n")
            (cpu / "temp2_input").write_text("48000\n")
            self.assertEqual(drm._cpu_package_temp(str(root)), 48)

    def test_read_device_intel_falls_back_to_cpu_package_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_sysfs = Path(tmp) / "card1"
            dev = card_sysfs / "device"
            dev.mkdir(parents=True)
            card = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs=str(dev), driver="i915",
                               vendor_id=0x8086, device_id=0xA7AD, name="Intel Intel Graphics",
                               vram_total=0, integrated=True, intel=True)
            with patch.object(drm, "_cpu_package_temp", return_value=55):
                d = drm.read_device(card, 0)
            self.assertEqual((d.temp, d.temp_kind), (55, "CPU package"))

    def test_read_device_intel_clock_and_throttle(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_sysfs = Path(tmp) / "card1"
            dev = card_sysfs / "device"
            dev.mkdir(parents=True)
            gt = card_sysfs / "gt" / "gt0"
            gt.mkdir(parents=True)
            (gt / "rps_act_freq_mhz").write_text("300\n")
            (gt / "rps_cur_freq_mhz").write_text("350\n")
            (gt / "rps_RP0_freq_mhz").write_text("1250\n")
            (gt / "throttle_reason_pl1").write_text("1\n")
            (gt / "throttle_reason_pl2").write_text("0\n")
            (gt / "throttle_reason_thermal").write_text("0\n")

            card = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs=str(dev), driver="i915",
                               vendor_id=0x8086, device_id=0xA7AD, name="Intel Intel Graphics",
                               vram_total=0, integrated=True, intel=True)
            d = drm.read_device(card, 0)

            self.assertEqual(d.sm_clock, 300)  # the actual frequency, not the requested one
            self.assertEqual(d.gfx_clock, 350)
            self.assertEqual(d.sm_clock_max, 1250)
            self.assertEqual(d.throttle, ["PL1"])
            self.assertEqual(d.source, "Intel sysfs")

    def test_read_device_intel_clock_falls_back_to_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_sysfs = Path(tmp) / "card1"
            dev = card_sysfs / "device"
            dev.mkdir(parents=True)
            gt = card_sysfs / "gt" / "gt0"
            gt.mkdir(parents=True)
            (gt / "rps_cur_freq_mhz").write_text("300\n")
            (gt / "rps_RP0_freq_mhz").write_text("1250\n")

            card = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs=str(dev), driver="i915",
                               vendor_id=0x8086, device_id=0xA7AD, name="Intel Intel Graphics",
                               vram_total=0, integrated=True, intel=True)
            d = drm.read_device(card, 0)

            self.assertEqual(d.sm_clock, 300)
            # No throttle node is readable here: unknown, not "no throttling".
            self.assertIsNone(d.throttle)

    def test_read_device_intel_throttle_all_idle_is_empty_not_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_sysfs = Path(tmp) / "card1"
            dev = card_sysfs / "device"
            dev.mkdir(parents=True)
            gt = card_sysfs / "gt" / "gt0"
            gt.mkdir(parents=True)
            (gt / "throttle_reason_pl1").write_text("0\n")
            (gt / "throttle_reason_thermal").write_text("0\n")

            card = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs=str(dev), driver="i915",
                               vendor_id=0x8086, device_id=0xA7AD, name="Intel Intel Graphics",
                               vram_total=0, integrated=True, intel=True)
            self.assertEqual(drm.read_device(card, 0).throttle, [])

    def test_intel_throttle_skips_unreadable_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp)
            (gt / "throttle_reason_pl2").write_text("1\n")
            (gt / "throttle_reason_thermal").write_text("lots\n")  # unparseable: unknown, not active
            self.assertEqual(drm._intel_throttle(str(gt)), ["PL2"])

    def test_read_device_intel_gpu_sensor_wins_over_cpu_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_sysfs = Path(tmp) / "card1"
            dev = card_sysfs / "device"
            dev.mkdir(parents=True)
            hwmon = dev / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            (hwmon / "temp1_label").write_text("edge\n")
            (hwmon / "temp1_input").write_text("61000\n")
            card = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs=str(dev), driver="i915",
                               vendor_id=0x8086, device_id=0xA7AD, name="Intel Intel Graphics",
                               vram_total=0, integrated=True, intel=True)
            with patch.object(drm, "_cpu_package_temp", return_value=55):
                d = drm.read_device(card, 0)
            self.assertEqual((d.temp, d.temp_kind), (61, ""))

    def test_read_device_intel_reports_pmu_and_rapl(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_sysfs = Path(tmp) / "card1"
            dev = card_sysfs / "device"
            dev.mkdir(parents=True)
            card = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs=str(dev), driver="i915",
                               vendor_id=0x8086, device_id=0xA7AD, name="Intel Intel Graphics",
                               vram_total=0, integrated=True, intel=True)
            with patch.object(drm, "_intel_pmu_rates", return_value=(42.0, 7.0)), \
                    patch.object(drm, "_intel_rapl_w", return_value=5.0):
                d = drm.read_device(card, 0)
            self.assertEqual((d.util_gpu, d.video), (42.0, 7.0))
            self.assertEqual((d.power_w, d.power_kind), (5.0, "RAPL uncore"))

    def test_read_device_discrete_intel_without_sensor_stays_unknown(self):
        # The CPU package shares a die with an integrated GPU only; on a discrete card it is
        # not the GPU's temperature, so there is no fallback.
        with tempfile.TemporaryDirectory() as tmp:
            card_sysfs = Path(tmp) / "card1"
            dev = card_sysfs / "device"
            dev.mkdir(parents=True)
            card = drm.DrmCard(key=12288, pdev="0000:03:00.0", sysfs=str(dev), driver="i915",
                               vendor_id=0x8086, device_id=0x56A0, name="Intel Arc A770",
                               vram_total=16 * GiB, integrated=False, intel=True)
            with patch.object(drm, "_cpu_package_temp", return_value=55):
                d = drm.read_device(card, 0)
            self.assertEqual((d.temp, d.temp_kind), (None, ""))

    def test_read_device_discrete_intel_skips_rapl(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_sysfs = Path(tmp) / "card1"
            dev = card_sysfs / "device"
            dev.mkdir(parents=True)
            card = drm.DrmCard(key=12288, pdev="0000:03:00.0", sysfs=str(dev), driver="i915",
                               vendor_id=0x8086, device_id=0x56A0, name="Intel Arc A770",
                               vram_total=16 * GiB, integrated=False, intel=True)
            with patch.object(drm, "_intel_pmu_rates", return_value=(42.0, None)), \
                    patch.object(drm, "_intel_rapl_w") as rapl:
                d = drm.read_device(card, 0)
            rapl.assert_not_called()  # uncore is not a discrete card's power
            self.assertEqual(d.util_gpu, 42.0)
            self.assertIsNone(d.power_w)


class DrmCountersTests(unittest.TestCase):
    def test_drm_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdev = "0000:03:00.0"
            dev = tmp / "drm" / "card1" / "device"
            dev.mkdir(parents=True)
            (dev / "mem_info_vram_total").write_text(str(16 * GiB))
            (dev / "mem_info_vram_used").write_text(str(1 * GiB))
            (dev / "mem_info_gtt_total").write_text(str(8 * GiB))
            (dev / "mem_info_gtt_used").write_text(str(64 * 1024))
            card = _card(dev, pdev)

            proc = tmp / "proc"
            _write_fd(proc, 100, 10, _fdinfo(26, pdev, gfx=1_000_000_000, vram=3, gtt=2))
            _write_fd(proc, 300, 12, _fdinfo(27, "0000:ff:00.0", gfx=9_999_999_999, vram=4))
            # DRM-looking fdinfo behind a non-DRM fd: the /proc/<pid>/fd target rules it out.
            _write_fd(proc, 400, 13, _fdinfo(28, pdev, gfx=9_999_999_999, vram=4), target="socket:[123]")

            clock = Clock()
            counters = drm.DrmCounters(found=[card], proc=str(proc), clock=clock)
            counters.start()
            clock.tick()

            self.assertTrue(counters.ok)
            procs, adapters = counters.sample()
            self.assertEqual(list(procs), [card.key])
            self.assertIn(100, procs[card.key])
            self.assertNotIn(300, procs[card.key])  # unknown pdev
            self.assertNotIn(400, procs[card.key])  # non-DRM fd
            g = procs[card.key][100]
            self.assertEqual(g.dedicated, 3 * 1024)  # private client, no shared buffers: resident is its own
            self.assertEqual(g.resident_vram, 3 * 1024)
            self.assertEqual(g.shared, 2048)
            self.assertEqual(g.drm_reason, "")
            self.assertFalse(g.paged_available)  # no commit counter: unavailable, not 0
            self.assertEqual(g.committed, 0)
            self.assertEqual(g.engines.get("3d", 0.0), 0.0)  # idle since the baseline
            self.assertEqual(adapters[card.key].dedicated, 1 * GiB)
            self.assertEqual(adapters[card.key].shared, 64 * 1024)

            (dev / "mem_info_vram_used").write_text(str(2 * GiB))
            _write_fd(proc, 100, 10, _fdinfo(26, pdev, gfx=1_500_000_000, vram=1, gtt=2))
            clock.tick()
            procs, adapters = counters.sample()
            self.assertEqual(procs[card.key][100].engines["3d"], 50.0)
            self.assertIn("engine", procs[card.key][100].available)
            self.assertEqual(adapters[card.key].dedicated, 2 * GiB)
            counters.close()

    def test_constructor_does_not_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "drm" / "card1" / "device"
            dev.mkdir(parents=True)
            with patch.object(drm.DrmCounters, "sample") as sample:
                drm.DrmCounters(found=[_card(dev, "0000:03:00.0")], proc=str(Path(tmp) / "proc"))
            sample.assert_not_called()  # an NVIDIA GPU may be selected: no fd walk until start()

    def test_rocm_process_engine_load_is_unknown(self):
        # A HIP process (llama.cpp-ROCm) holds /dev/kfd next to its render node: its VRAM is in fdinfo, but
        # its compute runs on KFD user queues with no per-process busy time, so engines are unavailable.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdev = "0000:03:00.0"
            dev = tmp / "drm" / "card1" / "device"
            dev.mkdir(parents=True)
            card = _card(dev, pdev)
            proc = tmp / "proc"
            _write_fd(proc, 100, 3, "pos:\t0\nflags:\t02\n", target="/dev/kfd")
            _write_fd(proc, 100, 7, _fdinfo(500, pdev, vram=3891436))
            _write_fd(proc, 200, 7, _fdinfo(501, pdev, gfx=5, vram=4))  # a graphics client, for contrast
            clock = Clock()
            counters = drm.DrmCounters(found=[card], proc=str(proc), clock=clock)
            counters.start()
            clock.tick()
            procs, _ = counters.sample()
            self.assertEqual(procs[card.key][100].dedicated, 3891436 * 1024)
            self.assertTrue(procs[card.key][100].kfd)
            self.assertNotIn("engine", procs[card.key][100].available)
            self.assertIn("engine", procs[card.key][200].available)


class DrmEdgeCaseTests(unittest.TestCase):
    def _counters(self, tmp, fds, unified_video=False, sysfs=True):
        pdev = "0000:03:00.0"
        dev = tmp / "drm" / "card1" / "device"
        dev.mkdir(parents=True)
        if sysfs:
            (dev / "mem_info_vram_used").write_text(str(GiB))
            (dev / "mem_info_gtt_used").write_text("0")
        card = _card(dev, pdev)
        card.unified_video = unified_video
        proc = tmp / "proc"
        for fd_spec in fds:
            pid, fd, text, *target = fd_spec
            _write_fd(proc, pid, fd, text.replace("PDEV", pdev), *target)
        self.clock = Clock()
        counters = drm.DrmCounters(found=[card], proc=str(proc), clock=self.clock)
        counters.start()
        self.clock.tick()
        return card, proc, counters

    def test_old_kernel_without_shared_keys_is_not_summed(self):
        old = "drm-driver:\tamdgpu\ndrm-client-id:\t5\ndrm-pdev:\tPDEV\ndrm-memory-vram:\t4096 KiB\n"
        with tempfile.TemporaryDirectory() as tmp:
            card, _, counters = self._counters(Path(tmp), [(100, 5, old)])
            g = counters.sample()[0][card.key][100]
            self.assertFalse(g.attributed)  # resident may include imports: would double count
            self.assertEqual(g.drm_reason, drm.REASON_LEGACY)
            self.assertEqual(g.dedicated, 0)
            self.assertNotIn("dedicated", g.available)
            self.assertNotIn("shared", g.available)
            self.assertEqual(g.resident_vram, 4096 * 1024)  # still shown as a reference

    def test_missing_or_malformed_client_id_blocks_private_attribution(self):
        valid = _fdinfo(7, "PDEV", vram=256 * 1024, gtt=64)
        for text in (
            valid.replace("drm-client-id:\t7\n", ""),
            valid.replace("drm-client-id:\t7", "drm-client-id:\tnot-a-number"),
        ):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                card, _, counters = self._counters(Path(tmp), [(100, 5, text)])
                g = counters.sample()[0][card.key][100]
                self.assertEqual(g.drm_reason, drm.REASON_CLIENT_ID)
                self.assertFalse(g.attributed)
                self.assertNotIn("dedicated", g.available)
                self.assertEqual(g.resident_vram, 256 * 1024 * 1024)
                self.assertEqual(g.resident_gtt, 64 * 1024)

    def test_inherited_client_without_id_is_not_attributed_to_either_process(self):
        from gputaskman.collector import ProcRow, Snapshot
        from gputaskman.procinfo import ProcDetail
        from gputaskman.report import to_dict, to_text

        valid = _fdinfo(7, "PDEV", vram=256 * 1024, gtt=64)
        for text in (
            valid.replace("drm-client-id:\t7\n", ""),
            valid.replace("drm-client-id:\t7", "drm-client-id:\tnot-a-number"),
        ):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                card, proc, counters = self._counters(Path(tmp), [(100, 5, text), (200, 9, text)])
                busy = text.replace("PDEV", card.pdev).replace("drm-engine-gfx:\t0 ns", "drm-engine-gfx:\t250000000 ns")
                _write_fd(proc, 100, 5, busy)
                _write_fd(proc, 200, 9, busy)
                proc_map, adapter_map = counters.sample()
                rows = proc_map[card.key]
                self.assertEqual(set(rows), {100, 200})
                for pid in (100, 200):
                    g = rows[pid]
                    self.assertEqual(g.drm_reason, drm.REASON_CLIENT_ID)
                    self.assertFalse(g.attributed)
                    self.assertEqual(g.dedicated, 0)
                    self.assertNotIn("dedicated", g.available)
                    self.assertEqual(g.resident_vram, 256 * 1024 * 1024)

                adapter = adapter_map[card.key]
                snapshot = Snapshot(
                    taken=1, adapter=None, adapters=[], nv=None, driver="", cuda="",
                    vram_total=card.vram_total, vram_used=adapter.dedicated, shared_used=adapter.shared,
                    backend="drm",
                    procs=[ProcRow(pid, "renderer", "renderer", g, ProcDetail(pid, "renderer"))
                           for pid, g in rows.items()],
                )
                self.assertIsNone(snapshot.attributed)
                report = to_dict(snapshot)
                self.assertIsNone(report["attributed"])
                self.assertEqual(report["vram_used"], GiB)
                self.assertEqual([p["vram_bytes"] for p in report["processes"]], [None, None])
                for row in report["processes"]:
                    self.assertIsNone(row["gpu_pct"])
                    self.assertIsNone(row["engines"])
                    self.assertEqual(row["engine_unavailable_reason"], "client_id")
                self.assertIn("VRAM and GPU% n/a: this driver's fdinfo has no usable drm-client-id", to_text(snapshot))

    def test_duplicate_unidentified_descriptors_are_not_summed(self):
        text = _fdinfo(7, "PDEV", vram=256 * 1024, gtt=64)
        text = text.replace("drm-client-id:\t7\n", "")
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._counters(Path(tmp), [(100, 5, text), (100, 6, text)])
            busy = text.replace("PDEV", card.pdev).replace("drm-engine-gfx:\t0 ns", "drm-engine-gfx:\t250000000 ns")
            _write_fd(proc, 100, 5, busy)
            _write_fd(proc, 100, 6, busy)
            g = counters.sample()[0][card.key][100]
            self.assertNotIn("engine", g.available, f"reported GPU%: {g.gpu_pct}")
            self.assertFalse(g.engines)
            self.assertEqual(g.drm_reason, drm.REASON_CLIENT_ID)
            self.assertFalse(g.attributed)
            self.assertNotIn("dedicated", g.available)
            self.assertIsNone(g.resident_vram)
            self.assertIsNone(g.resident_gtt)

    def test_duplicate_descriptors_with_valid_client_id_are_counted_once(self):
        text = _fdinfo(7, "PDEV", vram=256 * 1024, gtt=64)
        with tempfile.TemporaryDirectory() as tmp:
            card, _, counters = self._counters(Path(tmp), [(100, 5, text), (100, 6, text)])
            g = counters.sample()[0][card.key][100]
            self.assertEqual(g.drm_reason, "")
            self.assertTrue(g.attributed)
            self.assertEqual(g.dedicated, 256 * 1024 * 1024)
            self.assertEqual(g.resident_gtt, 64 * 1024)

    def test_negative_shared_line_does_not_cancel_positive_shared_in_counters(self):
        base = (
            "drm-driver:\tamdgpu\n"
            "drm-client-id:\t9\n"
            "drm-pdev:\tPDEV\n"
            "drm-resident-vram:\t2048 KiB\n"
            "drm-shared-vram:\t1024 KiB\n"
            "drm-shared-gtt:\t-1024 KiB\n"
            "drm-engine-gfx:\t0 ns\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._counters(Path(tmp), [(100, 5, base)])
            busy = base.replace("PDEV", card.pdev).replace(
                "drm-engine-gfx:\t0 ns", "drm-engine-gfx:\t250000000 ns"
            )
            _write_fd(proc, 100, 5, busy)
            g = counters.sample()[0][card.key][100]
            self.assertIsNone(g.shown_vram)
            self.assertEqual(g.resident_vram, 2048 * 1024)
            self.assertIn("engine", g.available)
            self.assertAlmostEqual(g.gpu_pct, 25.0, places=1)

    def test_any_shared_buffer_leaves_the_process_unattributed(self):
        # drm-shared-* counts by preferred placement and drm-resident-* by current placement, so resident minus
        # shared is not this process's private memory. Any sharing at all: n/a, never a subtraction.
        for extra in ({"shared_vram": 2}, {"shared_gtt": 4}, {"shared_cpu": 6}):
            with self.subTest(extra), tempfile.TemporaryDirectory() as tmp:
                card, proc, counters = self._counters(Path(tmp), [(100, 5, _fdinfo(7, "PDEV", vram=3, gtt=10, **extra))])
                _write_fd(proc, 100, 5, _fdinfo(7, card.pdev, gfx=250_000_000, vram=3, gtt=10, **extra))
                g = counters.sample()[0][card.key][100]
                self.assertEqual(g.drm_reason, drm.REASON_SHARED_BUFFERS)
                self.assertIsNone(g.shown_vram)
                self.assertNotIn("shared", g.available)
                self.assertEqual(g.resident_vram, 3 * 1024)
                self.assertEqual(g.resident_gtt, 10 * 1024)
                self.assertIn("engine", g.available)  # sharing buffers doesn't share the client's engine time
                self.assertEqual(g.gpu_pct, 25.0)
                self.assertFalse(g.engine_reason)

    def test_primary_node_is_not_charged(self):
        # logind (root) holds a copy of a compositor's /dev/dri/card* fd that a normal user can't see.
        with tempfile.TemporaryDirectory() as tmp:
            card, _, counters = self._counters(Path(tmp), [(100, 5, _fdinfo(7, "PDEV", vram=3), "/dev/dri/card1")])
            g = counters.sample()[0][card.key][100]
            self.assertEqual(g.drm_reason, drm.REASON_PRIMARY)
            self.assertIsNone(g.shown_vram)

    def test_unparseable_memory_is_unknown(self):
        text = _fdinfo(7, "PDEV", vram=3).replace("drm-resident-vram:\t3 KiB", "drm-resident-vram:\tlots")
        with tempfile.TemporaryDirectory() as tmp:
            card, _, counters = self._counters(Path(tmp), [(100, 5, text)])
            g = counters.sample()[0][card.key][100]
            self.assertIsNone(g.resident_vram)
            self.assertIsNone(g.shown_vram)

    def test_torn_engine_counter_is_unknown(self):
        text = _fdinfo(7, "PDEV").replace("drm-engine-gfx:\t0 ns", "drm-engine-gfx:\t")
        with tempfile.TemporaryDirectory() as tmp:
            card, _, counters = self._counters(Path(tmp), [(100, 5, text)])
            self.assertNotIn("engine", counters.sample()[0][card.key][100].available)

    def test_engine_counter_stepping_back_is_not_counted_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._counters(Path(tmp), [(100, 5, _fdinfo(7, "PDEV", gfx=1_000_000_000))])
            path = proc / "100" / "fdinfo" / "5"
            path.write_text(_fdinfo(7, card.pdev, gfx=900_000_000))  # the DRM spec allows a brief step back
            self.assertEqual(counters.sample()[0][card.key][100].engines.get("3d", 0.0), 0.0)
            self.clock.tick()
            path.write_text(_fdinfo(7, card.pdev, gfx=1_500_000_000))
            self.assertEqual(counters.sample()[0][card.key][100].engines["3d"], 50.0)  # from the high-water mark

    def test_unified_vcn_reports_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._counters(Path(tmp), [(100, 5, _fdinfo(9, "PDEV").replace(
                "drm-engine-gfx:\t0 ns", "drm-engine-enc:\t0 ns"))], unified_video=True)
            (proc / "100" / "fdinfo" / "5").write_text(_fdinfo(9, card.pdev).replace(
                "drm-engine-gfx:\t0 ns", "drm-engine-enc:\t1000000000 ns"))
            engines = counters.sample()[0][card.key][100].engines
            self.assertEqual(engines["video"], 100.0)
            self.assertNotIn("encode", engines)

    def test_missing_sysfs_memory_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, _, counters = self._counters(Path(tmp), [], sysfs=False)
            a = counters.sample()[1][card.key]
            self.assertIsNone(a.dedicated)
            self.assertIsNone(a.shared)
            self.assertIsNone(drm.read_device(card, 0).mem_used)

    def test_power_average_of_zero_falls_back_to_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "device"
            hwmon = dev / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            (hwmon / "power1_average").write_text("0\n")
            (hwmon / "power1_input").write_text("42000000\n")
            self.assertEqual(drm.read_device(_card(dev, "0000:03:00.0"), 0).power_w, 42.0)
            (hwmon / "power1_average").unlink()
            (hwmon / "power1_input").write_text("0\n")
            self.assertEqual(drm.read_device(_card(dev, "0000:03:00.0"), 0).power_w, 0.0)  # measured 0 stays 0

    def test_vcn_major_from_ip_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            uvd = Path(tmp) / "ip_discovery" / "die" / "0" / "UVD" / "0"
            uvd.mkdir(parents=True)
            (uvd / "major").write_text("5\n")
            self.assertEqual(drm._vcn_major(tmp), 5)
            self.assertEqual(drm._vcn_major(str(Path(tmp) / "none")), 0)


class DrmScanTests(unittest.TestCase):
    PDEV = "0000:03:00.0"

    def _setup(self, tmp, timer=None):
        dev = tmp / "drm" / "card1" / "device"
        dev.mkdir(parents=True)
        card = _card(dev, self.PDEV)
        proc = tmp / "proc"
        proc.mkdir()
        self.clock = Clock()
        kw = {"clock": self.clock}
        if timer is not None:
            kw["timer"] = timer
        return card, proc, kw

    def test_new_client_engine_load_is_unknown_until_two_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, gfx=0, vram=4096))
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.start()
            self.clock.tick()
            _write_fd(proc, 200, 5, _fdinfo(2, self.PDEV, gfx=500_000_000, vram=4096))
            procs = counters.sample()[0][card.key]
            self.assertIn("engine", procs[100].available)  # in the baseline: a real, measured idle
            self.assertNotIn("engine", procs[200].available)  # first seen now: unknown, not 0
            self.assertEqual(procs[200].dedicated, 4096 * 1024)  # memory doesn't need two samples
            self.assertFalse(procs[200].kfd)
            self.clock.tick()
            _write_fd(proc, 200, 5, _fdinfo(2, self.PDEV, gfx=1_000_000_000, vram=4096))
            self.assertEqual(counters.sample()[0][card.key][200].engines["3d"], 50.0)

    def test_engine_first_reported_counts_from_zero(self):
        # amdgpu omits an engine until it has run, so its whole counter is new work.
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV).replace("drm-engine-gfx:\t0 ns\n", ""))
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.start()
            self.clock.tick()
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, gfx=250_000_000))
            self.assertEqual(counters.sample()[0][card.key][100].engines["3d"], 25.0)

    def test_client_held_by_several_processes_is_charged_to_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, gfx=0, vram=4096))
            _write_fd(proc, 200, 9, _fdinfo(1, self.PDEV, gfx=0, vram=4096))
            _write_fd(proc, 300, 5, _fdinfo(2, self.PDEV, gfx=0, vram=8192))
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.start()
            self.clock.tick()
            procs = counters.sample()[0][card.key]
            for pid in (100, 200):
                self.assertEqual(procs[pid].drm_reason, drm.REASON_SHARED_CLIENT)
                self.assertIsNone(procs[pid].shown_vram)
                self.assertNotIn("engine", procs[pid].available)
            self.assertEqual(procs[300].shown_vram, 8192 * 1024)
            # The other rows still add up: the shared client's bytes are left out, not the whole total.
            self.assertEqual(sum(g.dedicated for g in procs.values()), 8192 * 1024)

    def test_private_and_co_owned_clients_leave_the_whole_process_unattributed(self):
        # pid 100 alone holds client 1 and shares client 2 with pid 200: charging client 1 to it would depend on
        # which other processes happened to be visible, so neither process gets bytes.
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, vram=1024))
            _write_fd(proc, 100, 6, _fdinfo(2, self.PDEV, vram=2048))
            _write_fd(proc, 200, 5, _fdinfo(2, self.PDEV, vram=2048))
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.start()
            procs = counters.sample()[0][card.key]
            for pid in (100, 200):
                self.assertEqual(procs[pid].drm_reason, drm.REASON_SHARED_CLIENT)
                self.assertEqual(procs[pid].dedicated, 0)
                self.assertNotIn("dedicated", procs[pid].available)
            self.assertEqual(procs[100].resident_vram, 3072 * 1024)

    def test_uninspectable_processes_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, vram=4096))
            (proc / "200" / "fd").mkdir(parents=True)
            real = os.scandir

            def scandir(path):
                if str(path).endswith(os.path.join("200", "fd")):
                    raise PermissionError(path)
                return real(path)

            with patch.object(drm.os, "scandir", scandir):
                counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
                self.assertIn(100, counters.sample()[0][card.key])
            self.assertIn("1 processes not inspectable", counters.status)
            counters.sample()
            self.assertEqual(counters.status, "")  # readable now

    def test_unreadable_fd_after_listing_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, vram=4096))
            _write_fd(proc, 100, 6, _fdinfo(2, self.PDEV, vram=4096))
            real = os.readlink

            def readlink(path):
                if str(path).endswith(os.path.join("100", "fd", "6")):
                    raise PermissionError(path)
                return real(path)

            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            with patch.object(drm.os, "readlink", readlink):
                g = counters.sample()[0][card.key][100]
            self.assertEqual(g.drm_reason, drm.REASON_INCOMPLETE)  # client 2 might be shared: don't charge 1
            self.assertIsNone(g.shown_vram)

    def test_unreadable_fdinfo_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, vram=4096))
            _write_fd(proc, 100, 6, _fdinfo(2, self.PDEV, vram=4096))
            real = open

            def guarded(path, *a, **k):
                if str(path).endswith(os.path.join("fdinfo", "6")):
                    raise PermissionError(path)
                return real(path, *a, **k)

            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            with patch("builtins.open", guarded):
                g = counters.sample()[0][card.key][100]
            self.assertEqual(g.drm_reason, drm.REASON_INCOMPLETE)

    def test_reused_pid_drops_cached_fds(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, vram=4096))
            (proc / "100" / "stat").write_text("100 (old) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 1000 0\n")
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.sample()
            self.assertIn(100, counters._known)
            (proc / "100" / "stat").write_text("100 (new) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 2000 0\n")
            counters.scan_budget = 0.0  # nothing is rescanned: only the cache could keep pid 100
            self.assertNotIn(100, counters.sample()[0][card.key])
            self.assertNotIn(100, counters._known)

    def test_scan_budget_keeps_rows_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ticks = [0.0]

            def timer():
                ticks[0] += 1.0
                return ticks[0]

            card, proc, kw = self._setup(Path(tmp), timer)
            for pid in (100, 200, 300, 400):
                _write_fd(proc, pid, 5, _fdinfo(pid, self.PDEV, gfx=0, vram=4096))
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.start()  # the baseline is never limited
            self.assertEqual(sorted(counters._known), [100, 200, 300, 400])
            counters.scan_budget = 2.5  # one process per refresh with this timer
            _write_fd(proc, 500, 5, _fdinfo(500, self.PDEV, gfx=0, vram=4096))
            rows = counters.sample()[0][card.key]
            self.assertTrue({100, 200, 300, 400} <= set(rows))  # no row flickers while the scan is partial
            self.assertIn(500, rows)  # processes not seen before are scanned first
            self.assertIn("scan budget reached", counters.status)
            counters.scan_budget = None
            counters.sample()
            self.assertEqual(counters.status, "")

    def test_budget_is_checked_inside_one_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            ticks = [0.0]

            def timer():
                ticks[0] += 1.0
                return ticks[0]

            card, proc, kw = self._setup(Path(tmp), timer)
            _write_fd(proc, 50, 5, _fdinfo(1, self.PDEV, vram=4096))
            for fd in range(200):  # a process with many fds
                _write_fd(proc, 100, fd, "pos:\t0\n", target=f"socket:[{fd}]")
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.scan_budget = 3.5  # pid 50 and the first 127 fds of pid 100
            counters.sample()
            self.assertIn(50, counters._known)  # the first process of a refresh is listed in full
            self.assertNotIn(100, counters._known)  # interrupted partway: deferred, not cached as fd-less
            self.assertIn("scan budget reached", counters.status)

    def test_one_huge_process_does_not_stall_the_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ticks = [0.0]

            def timer():
                ticks[0] += 1.0
                return ticks[0]

            card, proc, kw = self._setup(Path(tmp), timer)
            for fd in range(200):
                _write_fd(proc, 100, fd, "pos:\t0\n", target=f"socket:[{fd}]")
            _write_fd(proc, 200, 5, _fdinfo(2, self.PDEV, vram=4096))
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.scan_budget = 1.5
            for _ in range(3):
                counters.sample()
            self.assertEqual(sorted(counters._known), [100, 200])

    def test_partial_scan_charges_no_one(self):
        # A process the budget skipped may hold the same client, so single ownership isn't proven this refresh.
        with tempfile.TemporaryDirectory() as tmp:
            ticks = [0.0]

            def timer():
                ticks[0] += 1.0
                return ticks[0]

            card, proc, kw = self._setup(Path(tmp), timer)
            for pid in (100, 200):
                _write_fd(proc, pid, 5, _fdinfo(pid, self.PDEV, vram=4096))
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.start()
            counters.scan_budget = 1.5
            procs = counters.sample()[0][card.key]
            self.assertTrue(counters.partial)
            for pid in (100, 200):
                self.assertEqual(procs[pid].drm_reason, drm.REASON_PARTIAL_SCAN)
                self.assertIsNone(procs[pid].shown_vram)
                self.assertNotIn("engine", procs[pid].available)
                self.assertEqual(procs[pid].resident_vram, 4096 * 1024)

    def test_rotation_resumes_at_a_known_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            ticks = [0.0]

            def timer():
                ticks[0] += 1.0
                return ticks[0]

            card, proc, kw = self._setup(Path(tmp), timer)
            for pid in (100, 200, 300):
                _write_fd(proc, pid, 5, _fdinfo(pid, self.PDEV, vram=4096))
            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            counters.start()
            for pid in (900, 901):  # new processes are scanned first and run out the budget
                _write_fd(proc, pid, 5, _fdinfo(pid, self.PDEV, vram=4096))
            counters._cursor = 200
            counters.scan_budget = 1.5
            counters.sample()
            self.assertEqual(counters._cursor, 200)  # not 901: known processes 200 and 300 aren't skipped

    def test_incomplete_process_has_no_partial_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, kw = self._setup(Path(tmp))
            _write_fd(proc, 100, 5, _fdinfo(1, self.PDEV, gfx=0, vram=4096))
            _write_fd(proc, 100, 6, _fdinfo(2, self.PDEV, gfx=0, vram=4096))
            real = open

            def guarded(path, *a, **k):
                if str(path).endswith(os.path.join("fdinfo", "6")):
                    raise PermissionError(path)
                return real(path, *a, **k)

            counters = drm.DrmCounters(found=[card], proc=str(proc), **kw)
            with patch("builtins.open", guarded):
                counters.start()
                self.clock.tick()
                g = counters.sample()[0][card.key][100]
            self.assertIsNone(g.resident_vram)
            self.assertNotIn("engine", g.available)
            self.assertIn("1 processes whose fds or fdinfo", counters.status)

class DrmReportTests(unittest.TestCase):
    def test_json_and_text_keep_unknown_apart_from_zero(self):
        from gputaskman.collector import ProcRow, Snapshot
        from gputaskman.pdh import ProcGpu
        from gputaskman.procinfo import ProcDetail
        from gputaskman.report import DRM_NOTES, to_dict, to_text

        private = ProcGpu(dedicated=GiB, shared=0, available={"dedicated", "shared", "engine"},
                          resident_vram=float(GiB), resident_gtt=0.0)
        compositor = ProcGpu(attributed=False, available={"engine"}, resident_vram=float(2 * GiB),
                             resident_gtt=None, drm_reason=drm.REASON_SHARED_BUFFERS)
        unidentified = ProcGpu(attributed=False, available={"engine"}, drm_reason=drm.REASON_CLIENT_ID)
        rows = [ProcRow(100, "llama-server", "LLM", private, ProcDetail(100, "llama-server")),
                ProcRow(200, "kwin_wayland", "compositor", compositor, ProcDetail(200, "kwin_wayland")),
                ProcRow(300, "renderer", "renderer", unidentified, ProcDetail(300, "renderer"))]
        snap = Snapshot(taken=1, adapter=None, adapters=[], nv=None, driver="", cuda="", vram_total=16 * GiB,
                        vram_used=4 * GiB, shared_used=0, backend="drm", procs=rows, shared_is_spill=True)
        data = to_dict(snap)
        self.assertTrue(data["shared_is_spill"])
        llama, kwin, renderer = data["processes"]
        self.assertEqual((llama["vram_bytes"], llama["shared_bytes"], llama["vram_resident_bytes"]), (GiB, 0, GiB))
        self.assertIsNone(llama["vram_unattributed_reason"])
        self.assertEqual((kwin["vram_bytes"], kwin["shared_bytes"]), (None, None))
        self.assertEqual((kwin["vram_resident_bytes"], kwin["gtt_resident_bytes"]), (2 * GiB, None))
        self.assertEqual(kwin["vram_unattributed_reason"], "shared_buffers")
        self.assertEqual(renderer["vram_unattributed_reason"], "client_id")
        text = to_text(snap)
        line = next(x for x in text.splitlines() if x.lstrip().startswith("200"))
        self.assertEqual(line.split()[3:5], ["n/a", "N/A"])  # VRAM and SPILL unknown, not blank or 0
        self.assertIn(DRM_NOTES["shared_buffers"], text)
        self.assertIn(DRM_NOTES["client_id"], text)
        self.assertNotIn(DRM_NOTES["legacy"], text)


class EngineAndSelectionTests(unittest.TestCase):
    def test_engine_names(self):
        self.assertEqual(drm._engine_key("gfx"), "3d")
        self.assertEqual(drm._engine_key("compute"), "compute")
        self.assertEqual(drm._engine_key("dma"), "copy")
        self.assertEqual(drm._engine_key("enc_1"), "encode")
        self.assertEqual(drm._engine_key("jpeg"), "decode")
        self.assertEqual(drm._engine_key("vpe"), "other")
        self.assertEqual(drm._engine_key("enc", unified_video=True), "video")
        self.assertEqual(drm._engine_key("gfx", unified_video=True), "3d")
        self.assertEqual(drm._engine_key("rcs0", intel=True), "3d")
        self.assertEqual(drm._engine_key("ccs0", intel=True), "compute")
        self.assertEqual(drm._engine_key("bcs0", intel=True), "copy")
        self.assertEqual(drm._engine_key("vcs0", intel=True), "video")
        self.assertEqual(drm._engine_key("vecs0", intel=True), "video")  # video-enhance is post-processing, not encode
        self.assertEqual(drm._engine_key("rcs0", intel=False), "other")  # Intel-only prefix on AMD

    def test_amd_selectable_next_to_nvidia_on_linux(self):
        from gputaskman import collector
        from gputaskman.dxgi import Adapter

        nvidia = Adapter(1, "NVIDIA GPU", 0x10DE, 8 * GiB, 0, False)
        amd = Adapter(2, "AMD Radeon 610M", 0x1002, 2 * GiB, 0, False)
        with patch.object(collector, "BACKEND", "nvml"):
            self.assertIs(collector.select_adapter([amd, nvidia], 0), nvidia)
            self.assertIs(collector.select_adapter([amd, nvidia], 1), amd)

    def test_intel_selectable_next_to_nvidia_on_linux(self):
        from gputaskman import collector
        from gputaskman.dxgi import Adapter

        nvidia = Adapter(1, "NVIDIA GPU", 0x10DE, 8 * GiB, 0, False)
        intel = Adapter(2, "Intel Arc A770", 0x8086, 16 * GiB, 0, False)
        with patch.object(collector, "BACKEND", "nvml"):
            self.assertIs(collector.select_adapter([intel, nvidia], 0), nvidia)
            self.assertIs(collector.select_adapter([intel, nvidia], 1), intel)


class IntelCardTests(unittest.TestCase):
    """Intel (i915/xe) cards through the same DRM fdinfo backend, from a synthetic sysfs tree."""

    INTEL = drm.DrmCard(key=12288, pdev="0000:03:00.0", sysfs="/x/card2/device", driver="i915",
                        vendor_id=0x8086, device_id=0x56A0, name="Intel Arc A770",
                        vram_total=16 * GiB, integrated=False, intel=True)
    IGPU = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs="/x/card1/device", driver="i915",
                       vendor_id=0x8086, device_id=0xA782, name="Intel UHD Graphics",
                       vram_total=0, integrated=True, intel=True)
    AMD = drm.DrmCard(key=0, pdev="0000:43:00.0", sysfs="/x/amd/device", driver="amdgpu",
                      vendor_id=0x1002, device_id=0x7480, name="AMD GPU", vram_total=8 * GiB,
                      integrated=False)

    def make(self, cards):
        return drm.DrmCounters(found=cards)

    def test_intel_engine_names(self):
        self.assertEqual(drm._engine_key("rcs0", intel=True), "3d")
        self.assertEqual(drm._engine_key("ccs0", intel=True), "compute")
        self.assertEqual(drm._engine_key("bcs0", intel=True), "copy")
        self.assertEqual(drm._engine_key("vcs0", intel=True), "video")
        self.assertEqual(drm._engine_key("vecs0", intel=True), "video")
        self.assertEqual(drm._engine_key("rcs0", intel=False), "other")

    def test_intel_engine_classes_as_i915_prints_them(self):
        # i915 names whole classes (i915_drm_client.c uabi_class_names), not command streamers.
        for name, expected in (("render", "3d"), ("copy", "copy"), ("video", "video"),
                               ("video-enhance", "video"), ("compute", "compute")):
            with self.subTest(name=name):
                self.assertEqual(drm._engine_key(name, intel=True), expected)
        self.assertEqual(drm._engine_key("something-new", intel=True), "other")
        self.assertEqual(drm._engine_key("render", intel=False), "other")  # not an AMD engine name

    def test_intel_card_is_recognized_and_amd_unchanged(self):
        counters = self.make([self.INTEL])
        self.assertTrue(counters.ok)
        self.assertEqual([c.pdev for c in counters.cards], ["0000:03:00.0"])
        self.assertTrue(counters.cards[0].intel)

    def test_intel_fdinfo_fields_parse(self):
        text = ("drm-driver:\ti915\n"
                "drm-client-id:\t99\n"
                "drm-pdev:\t0000:03:00.0\n"
                "drm-engine-rcs0:\t1200000000 ns\n"
                "drm-engine-bcs0:\t400000000 ns\n"
                "drm-engine-ccs0:\t800000000 ns\n"
                "drm-engine-vcs0:\t200000000 ns\n"
                "drm-engine-vecs0:\t100000000 ns\n"
                "drm-resident-local0:\t1073741824\n"
                "drm-resident-stolen-local0:\t1048576\n"
                "drm-resident-system0:\t268435456\n")
        fields = drm.parse_fdinfo(text)
        self.assertEqual(fields["driver"], "i915")
        self.assertEqual(fields["pdev"], "0000:03:00.0")
        self.assertEqual(fields["client_id"], 99)
        self.assertEqual(fields["engines"], {"rcs0": 1_200_000_000, "bcs0": 400_000_000,
                                             "ccs0": 800_000_000, "vcs0": 200_000_000,
                                             "vecs0": 100_000_000})
        self.assertEqual(fields["vram"], GiB + 1_048_576)  # local0 + stolen-local0
        self.assertEqual(fields["gtt"], 268_435_456)  # system0
        self.assertIsNone(fields["shared"])  # shared gate needs both Intel shared regions

    def test_intel_missing_regions_stay_unknown_not_zero(self):
        text = ("drm-driver:\txe\n"
                "drm-client-id:\t7\n"
                "drm-engine-rcs0:\t1000 ns\n")
        fields = drm.parse_fdinfo(text)
        self.assertIsNone(fields["vram"])  # an iGPU has no local0: unknown, not 0
        self.assertIsNone(fields["gtt"])

    def test_intel_adapters_trust_the_client_stamp(self):
        self.INTEL.vram_used = 15 * GiB
        counters = self.make([self.INTEL])
        out = counters._adapters()
        self.assertEqual(out[self.INTEL.key].dedicated, float(15 * GiB))
        self.assertIsNone(out[self.INTEL.key].shared)  # no device-wide shared counter on Intel
        self.IGPU.vram_used = None
        counters = self.make([self.IGPU])
        out = counters._adapters()
        self.assertIsNone(out[self.IGPU.key].dedicated)
        self.assertIsNone(out[self.IGPU.key].shared)


class IntelFdinfoTests(unittest.TestCase):
    """fdinfo laid out the way the Intel kernels print it (the fixtures at the top of this file)."""

    def test_i915_discrete_client(self):
        info = drm.parse_fdinfo(I915_FDINFO)
        self.assertEqual((info["driver"], info["client_id"], info["pdev"]), ("i915", 42, "0000:03:00.0"))
        self.assertEqual(info["vram"], 2048 * MiB + 64 * 1024)  # local0 plus stolen-local0 (the fixture's 64 KiB is synthetic)
        self.assertEqual(info["gtt"], 6 * MiB)  # system0
        self.assertEqual(info["shared"], 0)  # both shared regions are reported, and empty
        # Only the drm-engine-<class> counters are engines; the capacity lines are not.
        self.assertEqual(info["engines"], {"render": 5308400172, "copy": 1200, "video": 0,
                                           "video-enhance": 0, "compute": 750_000_000})

    def test_i915_integrated_client(self):
        info = drm.parse_fdinfo(I915_IGPU_FDINFO)
        self.assertIsNone(info["vram"])  # no local0 on an integrated GPU: unknown, not 0
        self.assertEqual(info["gtt"], 60 * MiB)  # system0 plus an empty stolen-system0
        self.assertEqual(info["shared"], 0)  # no local0 to require: the gate needs only system0, empty here
        self.assertEqual(set(info["engines"]), {"render", "copy", "video", "video-enhance"})

    def test_i915_integrated_client_with_shared_buffers(self):
        # The Vivobook's vkmark client under load: resident system memory, some of it shared
        # (the compositor imports the window), so the bytes stay unattributed but measurable.
        info = drm.parse_fdinfo(I915_IGPU_SHARED_FDINFO)
        self.assertIsNone(info["vram"])
        self.assertEqual(info["gtt"], 37476 * KiB)
        self.assertEqual(info["shared"], 8576 * KiB)

    def test_i915_discrete_client_missing_shared_local0_stays_legacy(self):
        # A discrete card prints local0 regions, so a missing drm-shared-local0 is a kernel gap,
        # not an integrated GPU: the gate stays closed.
        text = "\n".join(line for line in I915_FDINFO.splitlines() if "drm-shared-local0" not in line)
        self.assertIn("drm-resident-local0", text)
        self.assertIsNone(drm.parse_fdinfo(text)["shared"])

    def test_i915_without_engine_lines_has_unknown_load(self):
        info = drm.parse_fdinfo(I915_GEN7_FDINFO)
        self.assertIsNone(info["engines"])  # unknown, not an empty (zero) load
        self.assertEqual(info["gtt"], 4 * MiB)  # the memory is still read

    def test_i915_unparseable_region_makes_that_figure_unknown(self):
        # Treating a region that won't parse as 0 would show a smaller number than the process holds.
        info = drm.parse_fdinfo(I915_FDINFO.replace("drm-resident-local0:\t2048 MiB", "drm-resident-local0:\tlots"))
        self.assertIsNone(info["vram"])  # stolen-local0 still parses, but the local0 half is unknown
        self.assertEqual(info["gtt"], 6 * MiB)  # the other figure is unaffected
        info = drm.parse_fdinfo(I915_FDINFO.replace("drm-resident-system0:\t6 MiB", "drm-resident-system0:\t?"))
        self.assertIsNone(info["gtt"])
        self.assertEqual(info["vram"], 2048 * MiB + 64 * 1024)

    def test_i915_region_it_does_not_print_adds_nothing(self):
        # i915 prints a line for every region the device has, so a missing stolen-local0 line is a region it lacks.
        text = "\n".join(line for line in I915_FDINFO.splitlines() if "stolen-local0" not in line)
        self.assertEqual(drm.parse_fdinfo(text)["vram"], 2048 * MiB)

    def test_xe_client_reports_memory_and_paired_gpu_ticks(self):
        info = drm.parse_fdinfo(XE_FDINFO)
        self.assertEqual((info["driver"], info["client_id"], info["pdev"]), ("xe", 3, "0000:03:00.0"))
        self.assertEqual((info["vram"], info["gtt"], info["cpu"], info["shared"]),
                         (23992 * KiB, 192 * KiB, 0, 16 * MiB))
        self.assertIsNone(info["engines"])  # GPU ticks must never masquerade as nanoseconds
        self.assertEqual(info["cycles"]["rcs"], (28257900, 7655183225))


class IntelBarTests(unittest.TestCase):
    """cards() takes an Intel card's total from the size of its local-memory BAR file. The sizes are faked: a real
    BAR is GiBs of address space, not data."""

    def _cards(self, bars: dict[str, int], driver="i915"):
        real_getsize = os.path.getsize

        def getsize(path):
            name = os.path.basename(path)
            if name not in ("resource2_wc", "resource2"):
                return real_getsize(path)
            if name not in bars:
                raise FileNotFoundError(path)
            return bars[name]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_intel_card(root, "card0", "0000:03:00.0", 0x56A0, driver)
            with patch.object(os.path, "getsize", getsize):
                return drm.cards(str(root / "drm"), str(root / "pci.ids"))

    def test_resizable_bar_marks_a_discrete_card_and_sizes_it(self):
        (card,) = self._cards({"resource2_wc": 16 * GiB})
        self.assertTrue(card.intel)
        self.assertEqual((card.vram_total, card.integrated), (16 * GiB, False))

    def test_resource2_alone_is_enough(self):
        (card,) = self._cards({"resource2": 8 * GiB})  # no write-combining alias to read
        self.assertEqual((card.vram_total, card.integrated), (8 * GiB, False))

    def test_empty_resource2_wc_falls_back_to_resource2(self):
        (card,) = self._cards({"resource2_wc": 0, "resource2": 8 * GiB})
        self.assertEqual(card.vram_total, 8 * GiB)

    def test_small_or_missing_window_is_an_unknown_total_not_a_size(self):
        (card,) = self._cards({"resource2_wc": 256 * MiB})  # an iGPU's system-memory window
        self.assertEqual((card.vram_total, card.integrated), (0, True))
        (card,) = self._cards({})  # no BAR file at all
        self.assertEqual((card.vram_total, card.integrated), (0, True))

    def test_xe_card_is_sized_the_same_way(self):
        (card,) = self._cards({"resource2_wc": 16 * GiB}, driver="xe")
        self.assertEqual((card.driver, card.intel, card.vram_total), ("xe", True, 16 * GiB))


class IntelScanTests(unittest.TestCase):
    """DrmCounters.sample() over Intel clients in a fake /proc. Each test builds its own card, because a sample
    stamps the card's used memory."""

    PDEV = "0000:03:00.0"

    def _setup(self, tmp, driver="i915", vram_total=16 * GiB, integrated=False):
        proc = Path(tmp) / "proc"
        proc.mkdir()
        card = drm.DrmCard(key=drm.pci_key(self.PDEV), pdev=self.PDEV, sysfs=str(Path(tmp) / "card1" / "device"),
                           driver=driver, vendor_id=0x8086, device_id=0x56A0, name="Intel Arc A770",
                           vram_total=vram_total, integrated=integrated, intel=True)
        self.clock = Clock()
        return card, proc, drm.DrmCounters(found=[card], proc=str(proc), clock=self.clock)

    def test_local_memory_in_fdinfo_makes_a_card_with_a_small_window_discrete(self):
        # An Arc without resizable BAR has a window under 1 GiB, so cards() calls it integrated; only a card with
        # local memory prints local0, and that is what shows it is discrete.
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._setup(tmp, vram_total=0, integrated=True)
            counters.sample()
            self.assertTrue(card.integrated)  # no client yet: nothing shows otherwise
            _write_fd(proc, 100, 5, _i915_fdinfo(1, self.PDEV, local_mib=64))
            counters.sample()
            self.assertFalse(card.integrated)
            self.assertEqual(card.vram_total, 0)  # and its total is still unknown, not invented

    def test_integrated_gpu_stays_integrated_when_its_clients_print_no_local_memory(self):
        pdev = "0000:00:02.0"
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            proc.mkdir()
            card = drm.DrmCard(key=drm.pci_key(pdev), pdev=pdev, sysfs=str(Path(tmp) / "card0" / "device"),
                               driver="i915", vendor_id=0x8086, device_id=0xA782, name="Intel UHD Graphics",
                               vram_total=0, integrated=True, intel=True)
            counters = drm.DrmCounters(found=[card], proc=str(proc), clock=Clock())
            _write_fd(proc, 100, 5, I915_IGPU_FDINFO)
            counters.sample()
            self.assertTrue(card.integrated)

    def test_render_and_video_load_are_measured_between_two_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._setup(tmp)
            _write_fd(proc, 100, 5, _i915_fdinfo(1, self.PDEV, local_mib=256, system_mib=8))
            counters.start()
            self.clock.tick()
            _write_fd(proc, 100, 5, _i915_fdinfo(1, self.PDEV, render=500_000_000, video=250_000_000,
                                                 local_mib=256, system_mib=8))
            g = counters.sample()[0][card.key][100]
            self.assertIn("engine", g.available)
            self.assertEqual(dict(g.engines), {"3d": 50.0, "copy": 0.0, "video": 25.0})  # none fell into "other"
            self.assertEqual(g.gpu_pct, 50.0)
            self.assertEqual((g.drm_reason, g.dedicated, g.shared), ("", 256 * MiB, 8 * MiB))

    def test_xe_shared_buffers_have_measured_residency_but_no_private_charge(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._setup(tmp, driver="xe")
            _write_fd(proc, 100, 5, XE_FDINFO)
            counters.start()
            self.clock.tick()
            procs, adapters = counters.sample()
            g = procs[card.key][100]
            self.assertEqual(g.drm_reason, drm.REASON_SHARED_BUFFERS)
            self.assertNotIn("engine", g.available)  # unchanged total ticks: no measured interval
            self.assertNotIn("dedicated", g.available)
            self.assertEqual(g.resident_vram, 23992 * KiB)
            self.assertEqual(adapters[card.key].dedicated, 23992 * KiB)

    def test_unknown_engine_load_does_not_hide_measured_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._setup(tmp)
            _write_fd(proc, 100, 5, _i915_fdinfo(1, self.PDEV, local_mib=64, engines=False))
            counters.start()
            self.clock.tick()
            g = counters.sample()[0][card.key][100]
            self.assertNotIn("engine", g.available)  # no drm-engine lines: the load is unknown
            self.assertIn("dedicated", g.available)  # and that has no bearing on the memory
            self.assertEqual(g.dedicated, 64 * MiB)

    def test_integrated_gpu_charges_private_system_memory(self):
        # An integrated GPU has no local memory: a private client's system0 bytes are its GPU memory.
        pdev = "0000:00:02.0"
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            proc.mkdir()
            card = drm.DrmCard(key=drm.pci_key(pdev), pdev=pdev, sysfs=str(Path(tmp) / "card0" / "device"),
                               driver="i915", vendor_id=0x8086, device_id=0xA782, name="Intel UHD Graphics",
                               vram_total=0, integrated=True, intel=True)
            clock = Clock()
            counters = drm.DrmCounters(found=[card], proc=str(proc), clock=clock)
            _write_fd(proc, 100, 5, I915_IGPU_FDINFO)
            counters.start()
            clock.tick()
            _write_fd(proc, 100, 5, I915_IGPU_FDINFO.replace("render:\t1200000000", "render:\t1700000000"))
            procs, adapters = counters.sample()
            g = procs[card.key][100]
            self.assertEqual((g.drm_reason, g.dedicated), ("", 60 * MiB))
            self.assertNotIn("shared", g.available)  # system0 is memory here, not spill
            self.assertIn("engine", g.available)
            self.assertEqual(g.engines["3d"], 50.0)
            self.assertEqual(adapters[card.key].dedicated, 60 * MiB)  # the stamped device total

    def test_integrated_gpu_with_shared_buffers_stays_unattributed(self):
        # The shared case from the Vivobook: measurable and referenced, but charged to nobody.
        pdev = "0000:00:02.0"
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            proc.mkdir()
            card = drm.DrmCard(key=drm.pci_key(pdev), pdev=pdev, sysfs=str(Path(tmp) / "card0" / "device"),
                               driver="i915", vendor_id=0x8086, device_id=0xA782, name="Intel UHD Graphics",
                               vram_total=0, integrated=True, intel=True)
            counters = drm.DrmCounters(found=[card], proc=str(proc), clock=Clock())
            _write_fd(proc, 100, 5, I915_IGPU_SHARED_FDINFO)
            procs, adapters = counters.sample()
            g = procs[card.key][100]
            self.assertEqual(g.drm_reason, drm.REASON_SHARED_BUFFERS)
            self.assertNotIn("dedicated", g.available)
            self.assertEqual(g.resident_gtt, 37476 * KiB)  # still shown as a reference
            # The stamped device total sums resident system memory (shared buffers can double-count it).
            self.assertEqual(adapters[card.key].dedicated, 37476 * KiB)

    def test_mixed_discrete_and_integrated_cards_charge_each_by_its_rule(self):
        disc_pdev = "0000:03:00.0"
        igpu_pdev = "0000:00:02.0"
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            proc.mkdir()
            disc = drm.DrmCard(key=drm.pci_key(disc_pdev), pdev=disc_pdev, sysfs=str(Path(tmp) / "d" / "device"),
                               driver="i915", vendor_id=0x8086, device_id=0x56A0, name="Intel Arc A770",
                               vram_total=16 * GiB, integrated=False, intel=True)
            igpu = drm.DrmCard(key=drm.pci_key(igpu_pdev), pdev=igpu_pdev, sysfs=str(Path(tmp) / "i" / "device"),
                               driver="i915", vendor_id=0x8086, device_id=0xA782, name="Intel UHD Graphics",
                               vram_total=0, integrated=True, intel=True)
            counters = drm.DrmCounters(found=[disc, igpu], proc=str(proc), clock=Clock())
            _write_fd(proc, 100, 5, _i915_fdinfo(1, disc_pdev, local_mib=64, system_mib=8))
            _write_fd(proc, 200, 6, I915_IGPU_FDINFO)
            procs, adapters = counters.sample()
            g_disc = procs[disc.key][100]
            self.assertEqual((g_disc.dedicated, g_disc.shared), (64 * MiB, 8 * MiB))
            g_igpu = procs[igpu.key][200]
            self.assertEqual(g_igpu.dedicated, 60 * MiB)
            self.assertNotIn("shared", g_igpu.available)
            self.assertEqual(adapters[disc.key].dedicated, 64 * MiB)
            self.assertEqual(adapters[igpu.key].dedicated, 60 * MiB)

    def test_start_arms_device_wide_baselines(self):
        # --once sleeps a second after Collector init, so the primed baselines make its
        # single sample a rate over a real interval instead of a first-sample N/A.
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            proc.mkdir()
            card = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs=str(Path(tmp) / "card0" / "device"),
                               driver="i915", vendor_id=0x8086, device_id=0xA7AD, name="Intel Intel Graphics",
                               vram_total=0, integrated=True, intel=True)
            counters = drm.DrmCounters(found=[card], proc=str(proc), clock=Clock())
            with patch.object(drm, "_intel_pmu_rates") as pmu, \
                    patch.object(drm, "_intel_rapl_w") as rapl:
                counters.start()
            pmu.assert_called_once_with(card)
            rapl.assert_called_once_with()

    def test_device_used_sums_each_client_once_and_is_unknown_when_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            card, proc, counters = self._setup(tmp)
            self.assertIsNone(counters.sample()[1][card.key].dedicated)  # no client visible: unknown, not 0
            _write_fd(proc, 100, 5, _i915_fdinfo(1, self.PDEV, local_mib=100))
            _write_fd(proc, 200, 5, _i915_fdinfo(1, self.PDEV, local_mib=100))  # the same client, held by a second process
            _write_fd(proc, 300, 5, _i915_fdinfo(2, self.PDEV, local_mib=50))
            adapters = counters.sample()[1]
            self.assertEqual(adapters[card.key].dedicated, 150 * MiB)
            self.assertIsNone(adapters[card.key].shared)  # Intel has no device-wide system-memory counter
            _write_fd(proc, 400, 5, f"drm-driver:\ti915\ndrm-client-id:\t3\ndrm-pdev:\t{self.PDEV}\n"
                                    "drm-resident-local0:\tlots\n")
            self.assertIsNone(counters.sample()[1][card.key].dedicated)  # one client unreadable: the sum is unknown


class IntelPmuTests(unittest.TestCase):
    """Whole-GPU load from the i915 performance counters, against a fake PMU sysfs tree."""

    def setUp(self):
        self.card = drm.DrmCard(key=32, pdev="0000:00:02.0", sysfs="/x/card1/device",
                                driver="i915", vendor_id=0x8086, device_id=0xA7AD, name="Intel Graphics",
                                vram_total=0, integrated=True, intel=True)

    def _pmu(self, root, events=("rcs0-busy", "bcs0-busy", "vcs0-busy"), cpumask="0\n"):
        (root / "type").write_text("28\n")
        (root / "cpumask").write_text(cpumask)
        events_dir = root / "events"
        events_dir.mkdir(exist_ok=True)
        for i, event in enumerate(events):
            (events_dir / event).write_text(f"config=0x{i * 0x1000:x}\n")

    def test_spec_parses_type_cpu_and_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._pmu(root)
            pmu_type, cpu, configs = drm._intel_pmu_spec(str(root))
            self.assertEqual((pmu_type, cpu), (28, 0))
            self.assertEqual(configs, {"rcs0": 0, "bcs0": 0x1000, "vcs0": 0x2000})

    def test_spec_missing_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(drm._intel_pmu_spec(str(Path(tmp) / "no-such-dir")))
            root = Path(tmp)
            (root / "type").write_text("28\n")
            (root / "cpumask").write_text("not-a-cpu\n")
            self.assertIsNone(drm._intel_pmu_spec(str(root)))

    def test_compute_and_secondary_engine_activity_is_not_lost(self):
        events = ("rcs0-busy", "ccs0-busy", "bcs1-busy", "vcs0-busy", "vcs1-busy", "vecs1-busy")
        for active in ("ccs0", "bcs1", "vcs1", "vecs1"):
            with self.subTest(active=active), tempfile.TemporaryDirectory() as tmp:
                self.card.pmu_state.clear()
                root = Path(tmp)
                self._pmu(root, events=events)
                values = {}
                with patch.object(drm, "_intel_pmu_path", return_value=str(root)), \
                        patch.object(drm, "_perf_open", side_effect=lambda typ, config, cpu: (config + 10, None)), \
                        patch.object(drm, "_read_counter", side_effect=lambda fd: values.get(fd, 0)):
                    self.assertEqual(drm._intel_pmu_rates(self.card, now=0), (None, None))
                    config = drm._intel_pmu_spec(str(root))[2][active]
                    values[config + 10] = 850_000_000
                    video = 85.0 if active.startswith(("vcs", "vecs")) else 0.0
                    self.assertEqual(drm._intel_pmu_rates(self.card, now=1_000_000_000), (85.0, video))

    def test_unreadable_busy_event_does_not_leave_partial_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._pmu(root, events=("rcs0-busy", "ccs0-busy"))
            (root / "events" / "ccs0-busy").write_text("unparseable\n")
            self.assertIsNone(drm._intel_pmu_spec(str(root)))
            (root / "events" / "ccs0-busy").write_text("config=not-hex\n")
            self.assertIsNone(drm._intel_pmu_spec(str(root)))

    def test_discovery_uses_pci_identity_and_never_assigns_igpu_pmu_to_discrete_or_xe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "i915"
            legacy.mkdir()
            self.assertEqual(drm._intel_pmu_path(self.card, str(root)), str(legacy))
            self.card.pdev = "0000:03:00.0"
            self.card.integrated = False
            self.assertIsNone(drm._intel_pmu_path(self.card, str(root)))
            discrete = root / "i915_0000_03_00.0"
            discrete.mkdir()
            self.assertEqual(drm._intel_pmu_path(self.card, str(root)), str(discrete))
            self.card.integrated = True  # a small BAR can initially look integrated
            self.assertEqual(drm._intel_pmu_path(self.card, str(root)), str(discrete))
            self.card.driver = "xe"
            self.assertIsNone(drm._intel_pmu_path(self.card, str(root)))

    def test_distinct_pmus_sample_each_card_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "proc"
            proc.mkdir()
            a = self.card
            b = drm.DrmCard(key=2, pdev="0000:03:00.0", sysfs="/x/card2/device", driver="i915",
                            vendor_id=0x8086, device_id=0x56A0, name="Intel Arc A770",
                            vram_total=16 * GiB, integrated=False, intel=True)
            igpu = root / "i915"
            dgpu = root / "i915_0000_03_00.0"
            igpu.mkdir()
            dgpu.mkdir()
            self._pmu(igpu, events=("rcs0-busy",))
            self._pmu(dgpu, events=("ccs0-busy",))
            (dgpu / "type").write_text("29\n")
            path_for = drm._intel_pmu_path
            counters = drm.DrmCounters(found=[a, b], proc=str(proc), clock=Clock())
            values = {28: 0, 29: 0}
            with patch.object(drm, "_intel_pmu_path", side_effect=lambda card: path_for(card, str(root))), \
                    patch.object(drm, "_intel_rapl_w"), \
                    patch.object(drm, "_perf_open", side_effect=lambda typ, config, cpu: (typ, None)) as opened, \
                    patch.object(drm, "_read_counter", side_effect=lambda fd: values[fd]), \
                    patch.object(drm.time, "monotonic_ns", return_value=0), \
                    patch.object(drm.os, "close") as closed:
                counters.start()
                self.assertEqual(opened.call_args_list, [unittest.mock.call(28, 0, 0),
                                                         unittest.mock.call(29, 0, 0)])
                values.update({28: 200_000_000, 29: 900_000_000})
                self.assertEqual(drm._intel_pmu_rates(a, now=1_000_000_000), (20.0, None))
                self.assertEqual(drm._intel_pmu_rates(b, now=1_000_000_000), (90.0, None))
                counters.close()
                self.assertCountEqual([c.args[0] for c in closed.call_args_list], [28, 29])

    def test_collectors_keep_same_device_baselines_and_handles_independent(self):
        a = self.card
        b = drm.DrmCard(key=a.key, pdev=a.pdev, sysfs=a.sysfs, driver=a.driver,
                                vendor_id=a.vendor_id, device_id=a.device_id, name=a.name,
                                vram_total=a.vram_total, integrated=a.integrated, intel=True)
        first, second = drm.DrmCounters(found=[a]), drm.DrmCounters(found=[b])
        values = {101: 0, 102: 0}
        with patch.object(drm, "_intel_pmu_spec", return_value=(28, 0, {"ccs0": 0})), \
                patch.object(drm, "_perf_open", side_effect=[(101, None), (102, None)]) as opened, \
                patch.object(drm, "_read_counter", side_effect=lambda fd: values[fd]), \
                patch.object(drm.os, "close") as closed:
            drm._intel_pmu_rates(a, now=0)
            drm._intel_pmu_rates(b, now=0)
            values.update({101: 200_000_000, 102: 800_000_000})
            self.assertEqual(drm._intel_pmu_rates(a, now=1_000_000_000), (20.0, None))
            self.assertEqual(drm._intel_pmu_rates(b, now=1_000_000_000), (80.0, None))
            first.close()
            first.close()
            closed.assert_called_once_with(101)
            values[102] = 1_300_000_000
            self.assertEqual(drm._intel_pmu_rates(b, now=2_000_000_000), (50.0, None))
            self.assertEqual(opened.call_count, 2)
            second.close()
            self.assertEqual([call.args[0] for call in closed.call_args_list], [101, 102])

    def test_selected_amd_card_does_not_open_intel_device_counters(self):
        amd = _card("/x/amd/device", "0000:01:00.0")
        counters = drm.DrmCounters(found=[amd, self.card])
        with patch.object(counters, "sample"), \
                patch.object(drm, "_intel_pmu_rates") as pmu, \
                patch.object(drm, "_intel_rapl_w") as rapl:
            counters.start(amd)
        pmu.assert_not_called()
        rapl.assert_not_called()

    def test_selected_intel_card_primes_only_its_own_device_counters(self):
        other = drm.DrmCard(key=2, pdev="0000:03:00.0", sysfs="/x/card2/device", driver="i915",
                            vendor_id=0x8086, device_id=1, name="Intel", vram_total=16 * GiB,
                            integrated=False, intel=True)
        counters = drm.DrmCounters(found=[self.card, other])
        with patch.object(counters, "sample"), \
                patch.object(drm, "_intel_pmu_path", side_effect=lambda c: c.sysfs), \
                patch.object(drm, "_intel_pmu_rates") as pmu, \
                patch.object(drm, "_intel_rapl_w") as rapl:
            counters.start(other)
        pmu.assert_called_once_with(other)
        rapl.assert_not_called()

    def test_failed_counter_closes_only_its_own_handles_and_retries(self):
        other = drm.DrmCard(key=2, pdev="0000:03:00.0", sysfs="/x/card2/device", driver="i915",
                                    vendor_id=0x8086, device_id=1, name="Intel", vram_total=16 * GiB,
                                    integrated=False, intel=True)
        with patch.object(drm, "_intel_pmu_spec", return_value=(28, 0, {"vcs1": 0})), \
                patch.object(drm, "_perf_open", side_effect=[(101, None), (102, None), (103, None)]), \
                patch.object(drm, "_read_counter", side_effect=[0, 0, None, 900_000_000, 0]), \
                patch.object(drm.os, "close") as closed:
            drm._intel_pmu_rates(self.card, now=0)
            drm._intel_pmu_rates(other, now=0)
            self.assertEqual(drm._intel_pmu_rates(self.card, now=1_000_000_000), (None, None))
            closed.assert_called_once_with(101)
            self.assertEqual(drm._intel_pmu_rates(other, now=1_000_000_000), (90.0, 90.0))
            self.assertEqual(drm._intel_pmu_rates(self.card, now=2_000_000_000), (None, None))
            self.assertEqual(self.card.pmu_state["fds"], {"vcs1": 103})

    def test_rates_need_two_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._pmu(root)
            with patch.object(drm, "_intel_pmu_spec", return_value=(28, 0, {"rcs0": 0, "bcs0": 0x1000})), \
                    patch.object(drm, "_perf_open", side_effect=[(10, None), (11, None)]) as opened, \
                    patch.object(drm, "_read_counter", side_effect=[0, 0, 500_000_000, 250_000_000]):
                self.assertEqual(drm._intel_pmu_rates(self.card, now=0), (None, None))
                self.assertEqual(opened.call_count, 2)
                self.assertEqual(drm._intel_pmu_rates(self.card, now=1_000_000_000), (50.0, None))
                # "copy" is not video; with no video engine the video figure stays unknown
                self.assertEqual(self.card.pmu_state["fail"], None)

    def test_video_is_the_video_engines_busy_share(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(drm, "_intel_pmu_spec", return_value=(28, 0, {"vcs0": 0, "vecs0": 1})), \
                    patch.object(drm, "_perf_open", side_effect=[(10, None), (11, None)]), \
                    patch.object(drm, "_read_counter", side_effect=[0, 0, 800_000_000, 200_000_000]):
                drm._intel_pmu_rates(self.card, now=0)
                self.assertEqual(drm._intel_pmu_rates(self.card, now=1_000_000_000), (80.0, 80.0))

    def test_stepped_back_counter_re_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(drm, "_intel_pmu_spec", return_value=(28, 0, {"rcs0": 0})), \
                    patch.object(drm, "_perf_open", return_value=(10, None)), \
                    patch.object(drm, "_read_counter", side_effect=[1_000_000_000, 900_000_000, 1_500_000_000]) as reads:
                drm._intel_pmu_rates(self.card, now=0)
                self.assertEqual(drm._intel_pmu_rates(self.card, now=1_000_000_000), (None, None))
                self.assertEqual(drm._intel_pmu_rates(self.card, now=2_000_000_000), (60.0, None))
                self.assertEqual(reads.call_count, 3)

    def test_reset_engine_does_not_make_other_idle_engines_look_like_idle_gpu(self):
        with patch.object(drm, "_intel_pmu_spec", return_value=(28, 0, {"ccs0": 0, "vcs0": 1})), \
                patch.object(drm, "_perf_open", side_effect=[(10, None), (11, None)]), \
                patch.object(drm, "_read_counter", side_effect=[100, 0, 99, 0]):
            drm._intel_pmu_rates(self.card, now=0)
            self.assertEqual(drm._intel_pmu_rates(self.card, now=1_000_000_000), (None, 0.0))

    def test_denied_open_reports_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(drm, "_intel_pmu_spec", return_value=(28, 0, {"rcs0": 0})), \
                    patch.object(drm, "_perf_open", return_value=(None, "denied")):
                self.assertEqual(drm._intel_pmu_rates(self.card), (None, None))
                self.assertEqual(self.card.pmu_state["fail"], "denied")

    def test_missing_spec_reports_missing(self):
        with patch.object(drm, "_intel_pmu_spec", return_value=None):
            self.assertEqual(drm._intel_pmu_rates(self.card), (None, None))
            self.assertEqual(self.card.pmu_state["fail"], "missing")

    def test_unsupported_arch_reports_missing_not_denied(self):
        with patch.object(drm.platform, "machine", return_value="riscv"), \
                patch.object(drm.ctypes, "get_errno", return_value=13):
            self.assertEqual(drm._perf_open(28, 0, 0), (None, "missing"))

    def test_busy_cannot_exceed_wall_time(self):
        with patch.object(drm, "_intel_pmu_spec", return_value=(28, 0, {"rcs0": 0})), \
                patch.object(drm, "_perf_open", return_value=(10, None)), \
                patch.object(drm, "_read_counter", side_effect=[0, 3_000_000_000]):
            drm._intel_pmu_rates(self.card, now=0)
            util, _video = drm._intel_pmu_rates(self.card, now=1_000_000_000)
            self.assertEqual(util, 100.0)

    def test_ambiguous_legacy_pmu_is_not_shared_between_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            proc.mkdir()
            a = drm.DrmCard(key=1, pdev="0000:00:02.0", sysfs=str(Path(tmp) / "a"), driver="i915",
                            vendor_id=0x8086, device_id=0xA782, name="Intel UHD Graphics",
                            vram_total=0, integrated=True, intel=True)
            b = drm.DrmCard(key=2, pdev="0000:03:00.0", sysfs=str(Path(tmp) / "b"), driver="i915",
                            vendor_id=0x8086, device_id=0x56A0, name="Intel Arc A770",
                            vram_total=0, integrated=True, intel=True)
            counters = drm.DrmCounters(found=[a, b], proc=str(proc), clock=Clock())
            with patch.object(drm, "_intel_pmu_path", return_value="/pmu/i915"), \
                    patch.object(drm, "_intel_rapl_w"), patch.object(drm, "_perf_open") as opened:
                counters.start()
            opened.assert_not_called()
            self.assertEqual(a.pmu_state["fail"], "shared")
            self.assertEqual(b.pmu_state["fail"], "shared")


class IntelRaplTests(unittest.TestCase):
    """GPU power from RAPL's uncore zone, against a fake powercap tree."""

    def setUp(self):
        drm._INTEL_RAPL_PREV.clear()
        drm._INTEL_RAPL_FAIL = None

    def _zone(self, root, energy="1000000\n", max_range="100000000\n", name="uncore"):
        package = root / "intel-rapl:0"
        package.mkdir(parents=True, exist_ok=True)
        sibling = package / "intel-rapl:0:0"
        sibling.mkdir(exist_ok=True)
        (sibling / "name").write_text("core\n")  # a named non-uncore zone the search must skip
        zone = package / "intel-rapl:0:1"
        zone.mkdir(exist_ok=True)
        (zone / "name").write_text(name + "\n")
        energy_path = zone / "energy_uj"
        energy_path.write_text(energy)
        if max_range is not None:
            (zone / "max_energy_range_uj").write_text(max_range)
        return str(energy_path)

    @unittest.skipIf(sys.platform == "win32", "powercap sysfs names contain a colon")
    def test_zone_discovery_prefers_uncore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            energy = self._zone(root)
            self.assertEqual(drm._intel_rapl_zone(str(root))[0], energy)

    @unittest.skipIf(sys.platform == "win32", "powercap sysfs names contain a colon")
    def test_zone_missing_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(drm._intel_rapl_zone(str(Path(tmp) / "no-such-dir")))
            root = Path(tmp)
            package = root / "intel-rapl:0"
            package.mkdir()
            self.assertIsNone(drm._intel_rapl_zone(str(root)))  # no uncore zone: unknown, not 0 W

    @unittest.skipIf(sys.platform == "win32", "powercap sysfs names contain a colon")
    def test_power_needs_two_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            energy = self._zone(Path(tmp))
            with patch.object(drm, "_intel_rapl_zone", return_value=(energy, 100_000_000)):
                self.assertIsNone(drm._intel_rapl_w(now=0.0))
                Path(energy).write_text("6000000\n")  # 5 J in 1 s
                self.assertAlmostEqual(drm._intel_rapl_w(now=1.0), 5.0)

    @unittest.skipIf(sys.platform == "win32", "powercap sysfs names contain a colon")
    def test_stepped_back_counter_re_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            energy = self._zone(Path(tmp))
            with patch.object(drm, "_intel_rapl_zone", return_value=(energy, 100_000_000)):
                self.assertIsNone(drm._intel_rapl_w(now=0.0))
                Path(energy).write_text("1000\n")  # reset, not a negative power draw
                self.assertIsNone(drm._intel_rapl_w(now=1.0))
                Path(energy).write_text("6001000\n")
                self.assertAlmostEqual(drm._intel_rapl_w(now=2.0), 6.0)

    def test_missing_zone_reports_missing(self):
        with patch.object(drm, "_intel_rapl_zone", return_value=None):
            self.assertIsNone(drm._intel_rapl_w(now=0.0))
            self.assertEqual(drm._INTEL_RAPL_FAIL, "missing")

    def test_unreadable_zone_reports_denied(self):
        # No filesystem fixture: the zone path is patched in, so this runs everywhere.
        with patch.object(drm, "_intel_rapl_zone", return_value=("/no/energy_uj", 10_000_000)), \
                patch("builtins.open", side_effect=PermissionError(13, "Permission denied")):
            self.assertIsNone(drm._intel_rapl_w(now=0.0))
            self.assertEqual(drm._INTEL_RAPL_FAIL, "denied")

    @unittest.skipIf(sys.platform == "win32", "powercap sysfs names contain a colon")
    def test_unparseable_zone_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            energy = self._zone(Path(tmp), energy="lots\n")
            with patch.object(drm, "_intel_rapl_zone", return_value=(energy, 10_000_000)):
                self.assertIsNone(drm._intel_rapl_w(now=0.0))
                self.assertEqual(drm._INTEL_RAPL_FAIL, "missing")


class IntelCounterStatusTests(unittest.TestCase):
    """The N/A explanation names what is missing and why; silence when all present."""

    def _card(self, pdev="0000:00:02.0", integrated=True):
        return drm.DrmCard(key=32, pdev=pdev, sysfs="/x/card1/device", driver="i915",
                           vendor_id=0x8086, device_id=0xA7AD, name="Intel Intel Graphics",
                           vram_total=0, integrated=integrated, intel=True)

    def setUp(self):
        drm._INTEL_RAPL_PREV.clear()
        drm._INTEL_RAPL_FAIL = None

    def test_not_intel_is_silent(self):
        card = drm.DrmCard(key=0, pdev="0000:03:00.0", sysfs="/x/amd/device", driver="amdgpu",
                           vendor_id=0x1002, device_id=0x7480, name="AMD GPU", vram_total=8 * GiB,
                           integrated=False)
        self.assertEqual(drm.intel_counter_status(card, None), "")

    def test_denied_names_privileges(self):
        card = self._card()
        card.pmu_state["fail"] = "denied"
        drm._INTEL_RAPL_FAIL = "denied"
        with patch.object(drm, "_read", return_value="2"):
            status = drm.intel_counter_status(card, None)
        self.assertIn("perf_event_paranoid=2", status)
        self.assertIn("root", status)
        self.assertIn("unknown, not zero", status)

    def test_missing_names_the_gap(self):
        card = self._card()
        card.pmu_state["fail"] = "missing"
        drm._INTEL_RAPL_FAIL = "missing"
        status = drm.intel_counter_status(card, None)
        self.assertIn("performance counters", status)
        self.assertIn("uncore", status)

    def test_hwmon_power_needs_no_rapl_reason(self):
        # A discrete card's hwmon sensor already answered: RAPL was never needed, so its
        # failure must not be reported. (start() primes RAPL only for integrated cards.)
        drm._INTEL_RAPL_FAIL = "denied"
        nv = SimpleNamespace(power_kind="Board")
        self.assertEqual(drm.intel_counter_status(self._card(), nv), "")

    def test_all_present_is_silent(self):
        self.assertEqual(drm.intel_counter_status(self._card(), None), "")

    def test_discrete_card_omits_rapl(self):
        card = self._card(integrated=False)
        card.pmu_state["fail"] = "denied"
        drm._INTEL_RAPL_FAIL = "denied"
        with patch.object(drm, "_read", return_value="2"):
            status = drm.intel_counter_status(card, None)
        self.assertIn("load", status)
        self.assertNotIn("RAPL", status)

    def test_shared_pmu_is_refused(self):
        card = self._card()
        card.pmu_state["fail"] = "shared"
        status = drm.intel_counter_status(card, None)
        self.assertIn("multiple Intel GPUs", status)


class IntelNoteTests(unittest.TestCase):
    """Intel's device VRAM used is a sum over the clients gputaskman can inspect and its total is a PCI window size,
    and the output says so."""

    def _snapshot(self, source, vram_used=4 * GiB, vram_total=16 * GiB):
        from gputaskman.collector import Snapshot
        from gputaskman.telemetry import DeviceTelemetry

        return Snapshot(taken=1, adapter=None, adapters=[], nv=DeviceTelemetry(index=0, source=source), driver="",
                        cuda="", vram_total=vram_total, vram_used=vram_used, shared_used=None, backend="drm",
                        procs=[])

    def _panel(self, snapshot):
        from gputaskman.app import GpuTaskManager

        return "\n".join(item.plain for item in GpuTaskManager().render_device(snapshot).renderables)

    def test_text_carries_the_note_for_intel_only(self):
        from gputaskman.report import INTEL_MEMORY_NOTE, to_text

        self.assertIn(INTEL_MEMORY_NOTE, to_text(self._snapshot("Intel sysfs")))
        self.assertNotIn(INTEL_MEMORY_NOTE, to_text(self._snapshot("AMD sysfs")))  # amdgpu has a device counter
        # Nothing derived from the client sum or the window is shown (N/A used, unknown total): no caveat to make.
        self.assertNotIn(INTEL_MEMORY_NOTE, to_text(self._snapshot("Intel sysfs", vram_used=None, vram_total=0)))

    def test_device_panel_carries_the_note_for_intel_only(self):
        from gputaskman.report import INTEL_MEMORY_NOTE

        self.assertIn(INTEL_MEMORY_NOTE, self._panel(self._snapshot("Intel sysfs")))
        self.assertNotIn(INTEL_MEMORY_NOTE, self._panel(self._snapshot("AMD sysfs")))
        self.assertNotIn(INTEL_MEMORY_NOTE, self._panel(self._snapshot("Intel sysfs", vram_used=None, vram_total=0)))

    def test_unknown_total_reads_n_a_and_free_is_left_out(self):
        from gputaskman.report import to_text

        snapshot = self._snapshot("Intel sysfs", vram_used=3 * GiB, vram_total=0)
        self.assertIn("VRAM 3.00 GB / N/A", to_text(snapshot))
        panel = self._panel(snapshot)
        self.assertIn("3.00 GB / N/A", panel)
        self.assertNotIn("/ 0 MB", panel)
        self.assertNotRegex(panel, r"free \d")  # a free figure needs a total (the note's own "free memory" wording is not one)

    def test_window_total_is_not_turned_into_a_free_figure(self):
        panel = self._panel(self._snapshot("Intel sysfs"))  # 4 GB used of a 16 GB window
        self.assertIn("4.00 GB / 16.00 GB", panel)
        self.assertNotRegex(panel, r"free \d")
        self.assertIn("free 12.00 GB", self._panel(self._snapshot("AMD sysfs")))  # AMD's total is a device counter

    def test_json_says_unknown_and_carries_the_note(self):
        from gputaskman.report import INTEL_MEMORY_NOTE, to_dict

        unknown = to_dict(self._snapshot("Intel sysfs", vram_used=3 * GiB, vram_total=0))
        self.assertIsNone(unknown["vram_total"])  # unknown, not 0 bytes
        self.assertEqual(unknown["vram_used"], 3 * GiB)
        self.assertEqual(unknown["memory_note"], INTEL_MEMORY_NOTE)
        window = to_dict(self._snapshot("Intel sysfs"))
        self.assertEqual((window["vram_total"], window["memory_note"]), (16 * GiB, INTEL_MEMORY_NOTE))
        amd = to_dict(self._snapshot("AMD sysfs"))
        self.assertEqual((amd["vram_total"], amd["memory_note"]), (16 * GiB, None))


class AsahiTests(unittest.TestCase):
    # Captured on an Apple MacBook Air (M2, 2022), kernel 7.2.15+2-asahi_1: the asahi driver prints no drm-* fields.
    NO_FDINFO = "pos:\t0\nflags:\t0400002\nmnt_id:\t30\nino:\t134\n"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.proc = self.root / "proc"
        self.proc.mkdir()

    def make_card(self, address="206400000.gpu", node=1, render=128,
                  compatible=("apple,agx-t8112", "apple,agx-g14g"), driver="asahi"):
        device = self.root / "devices" / address
        device.mkdir(parents=True)
        lines = [f"DRIVER={driver}", "OF_NAME=gpu"]
        lines += [f"OF_COMPATIBLE_{i}={c}" for i, c in enumerate(compatible)]
        (device / "uevent").write_text("\n".join(lines) + "\n")
        for name in (f"card{node}", f"renderD{render}"):
            entry = self.root / "drm" / name
            entry.mkdir(parents=True)
            os.symlink(device, entry / "device")
        return device

    def counters(self):
        counters = drm.DrmCounters(drm.cards(str(self.root / "drm")), proc=str(self.proc), clock=Clock())
        counters.scan_budget = None
        return counters

    def test_discovery_names_the_soc_and_uses_a_platform_key(self):
        self.make_card()
        # The display controller is a separate DRM device on another driver: not a GPU we read.
        display = self.root / "devices" / "display-subsystem"
        display.mkdir(parents=True)
        (display / "uevent").write_text("DRIVER=apple-drm\n")
        (self.root / "drm" / "card2").mkdir(parents=True)
        os.symlink(display, self.root / "drm" / "card2" / "device")
        found = drm.cards(str(self.root / "drm"))
        self.assertEqual(len(found), 1)
        card = found[0]
        self.assertEqual(card.name, "Apple M2 GPU (G14G, asahi)")
        self.assertEqual(card.vendor_id, drm.VENDOR_APPLE)
        self.assertLess(card.key, 0)
        self.assertTrue(card.integrated)
        self.assertEqual(card.vram_total, 0)
        self.assertEqual(card.nodes, ("card1", "renderD128"))
        adapter = drm.adapters(found)[0]
        self.assertEqual((adapter.dedicated_vram, adapter.shared_system), (0, 0))

    def test_unknown_soc_falls_back_to_generation_or_generic(self):
        self.make_card(compatible=("apple,agx-t9999", "apple,agx-g99x"))
        self.assertEqual(drm.cards(str(self.root / "drm"))[0].name, "Apple GPU (G99X, asahi)")
        self.assertEqual(drm._apple_gpu_name({}, "asahi"), "Apple GPU (asahi)")

    def test_holders_are_listed_with_everything_unknown(self):
        self.make_card()
        _write_fd(self.proc, 10, 3, self.NO_FDINFO, target="/dev/dri/renderD128")
        _write_fd(self.proc, 10, 4, self.NO_FDINFO, target="/dev/dri/renderD128")
        _write_fd(self.proc, 20, 3, self.NO_FDINFO, target="/dev/dri/card1")
        _write_fd(self.proc, 30, 3, self.NO_FDINFO, target="/dev/dri/card2")  # display controller, not the GPU
        _write_fd(self.proc, 40, 3, "pos:\t0\n", target="/dev/null")
        counters = self.counters()
        procs, adapters = counters.sample()
        rows = procs[counters.cards[0].key]
        self.assertEqual(sorted(rows), [10, 20])
        for gpu in rows.values():
            self.assertFalse(gpu.attributed)  # unattributed: vram_bytes is null in JSON, never 0 (rule 2)
            self.assertEqual(gpu.drm_reason, drm.REASON_NO_FDINFO)
            self.assertEqual(gpu.engine_reason, drm.REASON_NO_FDINFO)
            self.assertIsNone(gpu.resident_gtt)
            self.assertFalse(gpu.available & {"dedicated", "shared", "engine"})
            self.assertEqual(gpu.engines, {})
        self.assertIsNone(adapters[counters.cards[0].key].dedicated)

    def test_standard_fdinfo_would_be_read_like_mali(self):
        # Synthetic: no asahi kernel prints these yet. If one does, the standard fields keep their meaning.
        self.make_card()
        text = "drm-driver:\tasahi\ndrm-client-id:\t7\ndrm-resident-memory:\t8 MiB\ndrm-shared-memory:\t0\n"
        _write_fd(self.proc, 10, 3, text, target="/dev/dri/renderD128")
        counters = self.counters()
        gpu = counters.sample()[0][counters.cards[0].key][10]
        self.assertTrue(gpu.attributed)
        self.assertEqual(gpu.dedicated, 8 * MiB)
        self.assertEqual(gpu.drm_reason, "")

    def _maps(self, pid, *paths_and_sizes):
        lines, start = [], 0x10000
        for path, size in paths_and_sizes:
            lines.append(f"{start:x}-{start + size:x} rw-s 0 00:07 134 {path}".rstrip())
            start += size
        (self.proc / str(pid)).mkdir(parents=True, exist_ok=True)
        (self.proc / str(pid) / "maps").write_text("\n".join(lines) + "\n")

    def test_mapped_node_bytes_are_a_display_only_estimate(self):
        from gputaskman.report import vram_label

        self.make_card()
        _write_fd(self.proc, 10, 3, self.NO_FDINFO, target="/dev/dri/renderD128")
        self._maps(10, ("/dev/dri/renderD128", 4 * MiB), ("/dev/dri/card1", 2 * MiB),
                   ("/dev/dri/card2", 8 * MiB), ("/usr/lib/libGL.so", 16 * MiB), ("", 32 * MiB))
        _write_fd(self.proc, 20, 3, self.NO_FDINFO, target="/dev/dri/renderD128")
        self._maps(20, ("/usr/lib/libGL.so", 16 * MiB))  # holds the GPU, maps none of it
        counters = self.counters()
        rows = counters.sample()[0][counters.cards[0].key]
        gpu = rows[10]
        self.assertEqual(gpu.mapped_estimate, 6 * MiB)  # only this GPU's nodes, not the display controller's
        self.assertFalse(gpu.attributed)
        self.assertIsNone(gpu.shown_vram)  # never used for sorting, budgets or totals
        self.assertEqual(vram_label(gpu), "~6 MB")
        self.assertIsNone(rows[20].mapped_estimate)  # nothing mapped is no estimate, not 0
        self.assertEqual(vram_label(rows[20]), "n/a")

    def test_max_clock_comes_from_the_devicetree_opp_table(self):
        dt = self.root / "dt" / "base"
        gpu = dt / "soc" / "gpu@206400000"
        gpu.mkdir(parents=True)
        (gpu / "operating-points-v2").write_bytes((0x18).to_bytes(4, "big"))
        other = dt / "opp-table-0"
        (other / "opp00").mkdir(parents=True)
        (other / "phandle").write_bytes((0x17).to_bytes(4, "big"))
        (other / "opp00" / "opp-hz").write_bytes((3_000_000_000).to_bytes(8, "big"))
        table = dt / "opp-table-gpu"
        (table / "phandle").parent.mkdir(parents=True)
        (table / "phandle").write_bytes((0x18).to_bytes(4, "big"))
        for i, hz in enumerate((444_000_000, 1_398_000_000, 912_000_000)):
            (table / f"opp0{i}").mkdir()
            (table / f"opp0{i}" / "opp-hz").write_bytes(hz.to_bytes(8, "big"))
        device = self.make_card()
        os.symlink(gpu, device / "of_node")
        card = drm.cards(str(self.root / "drm"))[0]
        self.assertEqual(card.clock_max, 1398)
        device_metrics = drm.read_device(card, 0)
        self.assertEqual(device_metrics.sm_clock_max, 1398)
        self.assertIsNone(device_metrics.sm_clock)  # the current clock is not exposed

    def test_missing_opp_table_leaves_the_clock_unknown(self):
        self.make_card()
        self.assertIsNone(drm.cards(str(self.root / "drm"))[0].clock_max)

    def test_smc_gpu_sensors_by_label(self):
        hwmon = self.root / "hwmon"
        smc = hwmon / "hwmon2"
        smc.mkdir(parents=True)
        (smc / "name").write_text("macsmc_hwmon\n")
        for name, label, value in (("temp1", "NAND Flash Temperature", 90000), ("temp2", "GPU Temperature 1", 41500),
                                   ("temp3", "GPU Temperature 2", 43250), ("power1", "Total System Power", 9000000),
                                   ("power2", "GPU Power", 1250000)):
            (smc / f"{name}_label").write_text(label + "\n")
            (smc / f"{name}_input").write_text(f"{value}\n")
        other = hwmon / "hwmon0"
        other.mkdir()
        (other / "name").write_text("macsmc_battery\n")
        (other / "temp1_label").write_text("GPU Temperature\n")  # not the SMC sensor node
        (other / "temp1_input").write_text("99000\n")
        self.assertEqual(drm._smc_gpu_sensors(str(hwmon)), (43.25, 1.25))
        (smc / "temp2_label").unlink()
        (smc / "temp3_label").unlink()
        (smc / "power2_label").unlink()
        self.assertEqual(drm._smc_gpu_sensors(str(hwmon)), (None, None))  # unexported: unknown, never system power
        self.assertEqual(drm._smc_gpu_sensors(str(self.root / "missing")), (None, None))

    def test_mapped_reads_are_budgeted_and_cached_per_process(self):
        from gputaskman.pdh import ProcGpu

        now = [0.0]
        sizes = {10: 4 * MiB, 20: 8 * MiB, 30: 0}
        reads = []

        def read(_proc, pid, _nodes):
            reads.append(pid)
            now[0] += 0.015  # each maps read costs 15 ms of the 20 ms budget
            return sizes[pid]

        clock = Clock()
        counters = drm.DrmCounters([], proc=str(self.proc), clock=clock, timer=lambda: now[0])
        self.assertEqual(counters.maps_budget, drm.MAPS_BUDGET)
        counters._known = {pid: (str(pid * 10), [], False, True) for pid in (10, 20, 30)}

        def refresh():
            rows = {pid: ProcGpu() for pid in (10, 20, 30)}
            counters.status = ""
            with patch.object(drm, "_mapped_bytes", side_effect=read):
                counters._estimate_mapped([(pid, ("renderD128",), rows[pid]) for pid in rows])
            return {pid: row.mapped_estimate for pid, row in rows.items()}

        self.assertEqual(refresh(), {10: 4 * MiB, 20: 8 * MiB, 30: None})  # 30 never read: unknown, not 0
        self.assertEqual(reads, [10, 20])
        self.assertIn("not re-read for 1 processes", counters.status)

        reads.clear()
        clock.t = 5
        sizes.update({10: 6 * MiB, 20: 2 * MiB})
        # The unread process goes first, then the longest unread; 20 keeps its last estimate.
        self.assertEqual(refresh(), {10: 6 * MiB, 20: 8 * MiB, 30: None})  # 30 mapped nothing: still no estimate
        self.assertEqual(reads, [30, 10])

        reads.clear()
        counters.maps_budget = 0
        counters._known[10] = ("777", [], False, True)  # pid reused by a new process
        counters._known[20] = ("888", [], False, True)
        estimates = refresh()
        self.assertEqual(len(reads), 1)  # the first is always read so the rotation advances
        stale = ({10, 20} - set(reads)).pop()
        self.assertIsNone(estimates[stale])  # a reused pid never inherits the old process's estimate

        reads.clear()
        counters.maps_budget = None  # one-shot output reads every holder
        refresh()
        self.assertEqual(sorted(reads), [10, 20, 30])

    def test_platform_output_leaves_out_fields_that_do_not_apply(self):
        from gputaskman.collector import Snapshot
        from gputaskman.report import to_text
        from gputaskman.telemetry import DeviceTelemetry
        from gputaskman.app import GpuTaskManager

        nv = DeviceTelemetry(index=0, source="Asahi DRM", sm_clock_max=1398, temp=41.0)
        snap = Snapshot(taken=1, adapter=None, adapters=[], nv=nv, driver="", cuda="", vram_total=0, vram_used=None,
                        shared_used=None, backend="drm", procs=[])
        text = to_text(snap)
        self.assertIn("GPU mem N/A", text)
        self.assertIn("clock max 1398 MHz", text)
        self.assertIn("41C", text)
        for absent in ("PCIe", "video", "shared (in system RAM)", "mem-bandwidth", "P N/A"):
            self.assertNotIn(absent, text)
        panel = "\n".join(item.plain for item in GpuTaskManager().render_device(snap).renderables)
        self.assertIn("clock max 1398 MHz", panel)
        self.assertNotIn("PCIe", panel)

    def test_device_readings_are_unknown(self):
        self.make_card()
        device = drm.read_device(drm.cards(str(self.root / "drm"))[0], 0)
        self.assertEqual(device.source, "Asahi DRM")
        self.assertIsNone(device.mem_total)
        self.assertIsNone(device.mem_used)
        self.assertIsNone(device.util_gpu)
        self.assertIsNone(device.temp)


class DrmValidationTests(unittest.TestCase):
    def test_parse_size_rejects_negative_and_trailing_tokens(self):
        self.assertEqual(drm.parse_size("0"), 0)
        self.assertEqual(drm.parse_size("2048 KiB"), 2048 * 1024)
        for bad in ("-1", "-1024 KiB", "1024 KiB extra", "1024 B trailing", "1024 bytes"):
            with self.subTest(bad=bad):
                self.assertIsNone(drm.parse_size(bad))

    def test_negative_shared_size_cannot_cancel_out_and_bypass_provenance_gate(self):
        text = (
            "drm-driver:\tamdgpu\n"
            "drm-client-id:\t7\n"
            "drm-pdev:\t0000:01:00.0\n"
            "drm-resident-vram:\t2048 KiB\n"
            "drm-resident-gtt:\t0 KiB\n"
            "drm-resident-cpu:\t0 KiB\n"
            "drm-shared-vram:\t1024 KiB\n"
            "drm-shared-gtt:\t-1024 KiB\n"
            "drm-shared-cpu:\t0 KiB\n"
            "drm-engine-gfx:\t1000 ns\n"
        )
        info = drm.parse_fdinfo(text)
        self.assertIsNotNone(info)
        self.assertIsNone(info["shared"])

    def test_negative_resident_and_client_id_stay_unknown(self):
        amd = drm.parse_fdinfo(
            "drm-driver:\tamdgpu\n"
            "drm-client-id:\t-5\n"
            "drm-pdev:\t0000:01:00.0\n"
            "drm-resident-vram:\t-2048 KiB\n"
            "drm-resident-gtt:\t1024 KiB extra\n"
            "drm-resident-cpu:\t0 KiB\n"
            "drm-shared-vram:\t0 KiB\n"
            "drm-shared-gtt:\t0 KiB\n"
            "drm-shared-cpu:\t0 KiB\n"
        )
        self.assertIsNone(amd["client_id"])
        self.assertIsNone(amd["vram"])
        self.assertIsNone(amd["gtt"])

        i915 = drm.parse_fdinfo(
            "drm-driver:\ti915\n"
            "drm-client-id:\t12\n"
            "drm-pdev:\t0000:00:02.0\n"
            "drm-resident-system0:\t-64 KiB\n"
            "drm-shared-system0:\t0 KiB\n"
            "drm-engine-render:\t0 ns\n"
        )
        self.assertIsNone(i915["gtt"])

        xe = drm.parse_fdinfo(
            "drm-driver:\txe\n"
            "drm-client-id:\t12\n"
            "drm-pdev:\t0000:03:00.0\n"
            "drm-resident-vram0:\t-64 KiB\n"
            "drm-resident-gtt:\t0 KiB\n"
            "drm-resident-system:\t0 KiB\n"
            "drm-shared-vram0:\t0 KiB\n"
            "drm-shared-gtt:\t0 KiB\n"
            "drm-shared-system:\t0 KiB\n"
        )
        self.assertIsNone(xe["vram"])

    def test_parse_fdinfo_rejects_negative_and_non_ns_engine_counters(self):
        base = (
            "drm-driver:\tamdgpu\n"
            "drm-client-id:\t7\n"
            "drm-pdev:\t0000:01:00.0\n"
            "drm-resident-vram:\t1024 KiB\n"
            "drm-resident-gtt:\t0 KiB\n"
            "drm-resident-cpu:\t0 KiB\n"
            "drm-shared-vram:\t0 KiB\n"
            "drm-shared-gtt:\t0 KiB\n"
            "drm-shared-cpu:\t0 KiB\n"
        )
        for bad_line in (
            "drm-engine-gfx:\t-500 ns\n",
            "drm-engine-gfx:\t500 us\n",
            "drm-engine-gfx:\t500 ms\n",
            "drm-engine-gfx:\t500 ns extra\n",
        ):
            with self.subTest(bad_line=bad_line):
                info = drm.parse_fdinfo(base + bad_line)
                self.assertIsNone(info["engines"])

        # Valid nanosecond and bare-integer counters still parse.
        valid = drm.parse_fdinfo(base + "drm-engine-gfx:\t1500 NS\ndrm-engine-compute:\t250\n")
        self.assertEqual(valid["engines"], {"gfx": 1500, "compute": 250})

    def test_mapped_bytes_rejects_reversed_or_malformed_address_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_dir = Path(tmp) / "42"
            pid_dir.mkdir()
            maps = pid_dir / "maps"

            maps.write_text(
                "00001000-00003000 rw-s 00000000 00:06 10 /dev/dri/renderD128\n"
                "00005000-00004000 rw-s 00000000 00:06 10 /dev/dri/renderD128\n",
                encoding="utf-8",
            )
            self.assertIsNone(drm._mapped_bytes(tmp, 42, ("renderD128",)))

            maps.write_text(
                "00001000 rw-s 00000000 00:06 10 /dev/dri/renderD128\n",
                encoding="utf-8",
            )
            self.assertIsNone(drm._mapped_bytes(tmp, 42, ("renderD128",)))

            maps.write_text(
                "00001000-00003000 rw-s 00000000 00:06 10 /dev/dri/renderD128\n"
                "00004000-00005000 rw-s 00000000 00:06 10 /dev/dri/renderD128\n",
                encoding="utf-8",
            )
            self.assertEqual(drm._mapped_bytes(tmp, 42, ("renderD128",)), 0x3000)


if __name__ == "__main__":
    unittest.main()
