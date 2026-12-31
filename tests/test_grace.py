"""Linux C2C discovery and placement, without GPU or procfs requirements."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from gputaskman import collector, grace, linux
from gputaskman.dxgi import Adapter, VENDOR_NVIDIA
from gputaskman.pdh import ProcGpu
from gputaskman.procinfo import ProcDetail, ProcInspector

MiB = 1 << 20
BUS = "00000009:01:00.0"
KEY = linux.pci_key(BUS)
ONLINE = grace.C2CTopology({0: 480 << 30}, 1, "online")


class TopologyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def node(self, number, cpus="", kb=1024):
        path = self.root / f"node{number}"
        path.mkdir()
        (path / "meminfo").write_text(f"Node {number} MemTotal:       {kb} kB\n", encoding="utf-8")
        (path / "cpulist").write_text(cpus + "\n", encoding="utf-8")

    def test_two_cpu_nodes_sorted_and_zero_capacity_placeholder(self):
        self.node(1, "72-143", kb=2048)
        self.node(0, "0-71", kb=1024)
        self.node(4, kb=0)
        (self.root / "online").write_text("0-1,4\n", encoding="utf-8")
        (self.root / "node0_note").write_text("ignored", encoding="utf-8")
        topo = grace.topology(None, self.root)
        self.assertEqual(topo, grace.C2CTopology({0: MiB, 1: 2 * MiB}, None, "not_exposed"))
        self.assertEqual(list(topo.cpu_total_bytes), [0, 1])
        self.assertEqual(grace.topology(-1, self.root), topo)
        self.assertEqual(
            grace.topology(4, self.root),
            grace.C2CTopology({0: MiB, 1: 2 * MiB}, None, "not_exposed",
                              "NUMA node N4 reports zero memory capacity in sysfs"),
        )

    def test_only_the_paired_memory_node_is_hbm(self):
        self.node(0, "0-71")
        self.node(1)
        self.node(2)
        self.assertEqual(grace.topology(2, self.root), grace.C2CTopology({0: MiB}, 2, "online"))
        for gpu_node in (None, -1, True, 0, 9):
            t = grace.topology(gpu_node, self.root)
            self.assertEqual(t.hbm_status, "unknown")
            self.assertIsNone(t.hbm_node)
            self.assertEqual(t.cpu_total_bytes, {0: MiB})
            self.assertTrue(t.reason)

    def test_incomplete_sysfs_is_unavailable(self):
        self.node(0, "0-71")
        self.node(1)
        (self.root / "node1" / "cpulist").unlink()
        t = grace.topology(1, self.root)
        self.assertTrue(t.reason)
        self.assertIsNone(grace.read_residency(42, 1, t).cpu_bytes)

    def test_c2c_requires_a_unique_matching_device_and_native_linux(self):
        counters = linux.LinuxCounters.__new__(linux.LinuxCounters)
        counters.wsl = False
        counters._devices = [(0, "zero"), (linux.pci_key("0000:01:00.0"), "other"), (KEY, "selected")]
        with patch.object(linux, "N") as nv, patch.object(linux, "topology", return_value=ONLINE) as probe:
            nv.nvmlDeviceGetPciInfo.return_value.busId = BUS.encode()
            mode = nv.nvmlDeviceGetC2cModeInfoV
            mode.return_value.isC2cEnabled = 1
            nv.nvmlDeviceGetNumaNodeId.return_value = 1
            self.assertIsNone(counters.c2c_topology(0))
            self.assertEqual(counters.c2c_topology(KEY), ONLINE)
            mode.assert_called_once_with("selected")
            probe.assert_called_once_with(1)
            for sentinel in (-1, True):
                nv.nvmlDeviceGetNumaNodeId.return_value = sentinel
                counters.c2c_topology(KEY)
                probe.assert_called_with(None)
            nv.nvmlDeviceGetNumaNodeId.side_effect = RuntimeError
            counters.c2c_topology(KEY)
            probe.assert_called_with(None)
            probe.reset_mock()
            mode.return_value.isC2cEnabled = 0
            self.assertIsNone(counters.c2c_topology(KEY))
            mode.side_effect = AttributeError
            self.assertIsNone(counters.c2c_topology(KEY))
            mode.reset_mock(side_effect=True)
            mode.return_value.isC2cEnabled = 1
            self.assertIsNone(counters.c2c_topology(linux.pci_key("0000:01:00.0")))
            counters.wsl = True
            self.assertIsNone(counters.c2c_topology(KEY))
            counters.wsl = False
            counters._devices.append((KEY, "duplicate"))
            self.assertIsNone(counters.c2c_topology(KEY))
            mode.assert_not_called()
            probe.assert_not_called()


class ResidencyTests(unittest.TestCase):
    def read(self, data, start=12, deadline=None):
        with patch("builtins.open", return_value=io.BytesIO(data)), patch.object(grace.psutil, "Process") as ps:
            ps.return_value.create_time.return_value = start
            return grace.read_residency(42, 12, ONLINE, deadline)

    def test_page_size_per_mapping_control_chars_in_path_and_zero_resident_vmas(self):
        r = self.read(b"1000 default\n"
                      b"2000 default file=/tmp/N1=3\x0bN1\x0cN2\rN3\\040space\\075eq N0=1 N1=2 kernelpagesize_kB=64\n"
                      b"3000 bind:0 anon=3 N0=3 kernelpagesize_kB=4\n"
                      b"4000 default huge N1=1 N2=5 kernelpagesize_kB=2048\n")
        self.assertEqual(r.cpu_bytes, {0: (64 + 3 * 4) * 1024})
        self.assertEqual(r.hbm_bytes, 2 * 65536 + 2 * MiB)
        self.assertEqual(self.read(b"1000 default N0=1 kernelpagesize_kB=64\n").hbm_bytes, 0)
        swapped = self.read(b"1000 default swapcache=4 kernelpagesize_kB=64\n")
        self.assertEqual(swapped.cpu_bytes, {0: 0})
        self.assertEqual(swapped.hbm_bytes, 0)
        self.assertEqual(swapped.reason, "")

    def test_missing_or_invalid_counts_do_not_return_partial_totals(self):
        self.assertIsNone(self.read(b"").cpu_bytes)
        self.assertIsNone(self.read(b"1000 default\n").cpu_bytes)
        self.assertIsNone(self.read(b"1000 default kernelpagesize_kB=0\n").cpu_bytes)
        prefix = b"1000 default N0=4 kernelpagesize_kB=64\n2000 default "
        for line in (b"N0=4\n", b"N0=x kernelpagesize_kB=4\n", b"N0=1 N0=2 kernelpagesize_kB=4\n",
                     b"N1=3 kernelpagesize_kB=0\n", b"N1=3 kernelpagesize_kB=6"):
            with self.subTest(line=line):
                r = self.read(prefix + line)
                self.assertIsNone(r.cpu_bytes)
                self.assertIsNone(r.hbm_bytes)
                self.assertTrue(r.reason)

    def test_budget_expired_during_walk_leaves_sampled_at_unset(self):
        with patch.object(grace.time, "perf_counter", side_effect=[1, 2, 3]):
            r = self.read(b"1000 default N0=1 kernelpagesize_kB=64\n" * 2, deadline=3)
        self.assertIsNone(r.cpu_bytes)
        self.assertIsNone(r.sampled_at)
        self.assertIn("budget", r.reason)
        self.assertIn("--once", r.reason)

    def test_completed_walk_survives_late_pid_check(self):
        ticks = [1.0]
        with patch.object(grace.time, "perf_counter", side_effect=lambda: ticks[0]), \
                patch("builtins.open", return_value=io.BytesIO(b"1000 default N0=3 kernelpagesize_kB=64\n")), \
                patch.object(grace.psutil, "Process") as ps:
            def late_check():
                ticks[0] = 4.0
                return 12

            ps.return_value.create_time.side_effect = late_check
            self.assertEqual(grace.read_residency(42, 12, ONLINE, deadline=3).cpu_bytes, {0: 3 * 65536})

    def test_protected_or_replaced_process(self):
        with patch("builtins.open", side_effect=PermissionError) as read:
            self.assertIsNone(grace.read_residency(42, 0, ONLINE).cpu_bytes)
            read.assert_not_called()
            denied = grace.read_residency(42, 12, ONLINE)
            self.assertIsNone(denied.cpu_bytes)
            self.assertIn("Permission denied", denied.reason)
            read.assert_called_once_with("/proc/42/numa_maps", "rb", -1)
        r = self.read(b"1000 default N0=1 kernelpagesize_kB=64\n", start=13)
        self.assertIsNone(r.cpu_bytes)
        self.assertIn("changed", r.reason)


class PlacementCollectorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(collector, "BACKEND", "nvml"))
        self.enterContext(patch.object(collector, "Nvml", return_value=Mock(ok=False)))
        self.enterContext(patch.object(collector, "AmdSmi"))
        self.enterContext(patch.object(collector, "Adl"))
        self.counters = self.enterContext(patch.object(collector, "GpuCounters")).return_value
        self.counters.drm = None
        self.counters.c2c_topology.return_value = ONLINE
        # Identical numeric PID in two namespaces. Only the local row has a /proc entry.
        local = ProcGpu(attributed=False, inferred=700 * MiB, inferred_by="order", available=set())
        self.counters.sample.return_value = ({KEY: {42: local}}, {})
        self.counters.host_procs = {KEY: {42: ProcGpu(dedicated=700 * MiB)}}
        adapter = Adapter(KEY, "GPU", VENDOR_NVIDIA, 96 << 30, 0, False)
        self.c = collector.Collector(adapters=[adapter], host=False)
        self.counters.c2c_topology.assert_called_once_with(KEY)
        self.start = self.enterContext(patch("gputaskman.procinfo._create_time", return_value=12))
        self.prepare(self.c)
        ps = self.enterContext(patch.object(grace.psutil, "Process"))
        ps.return_value.create_time.side_effect = lambda: self.start.return_value
        self.open = self.enterContext(patch.object(grace, "open", create=True))
        self.open.side_effect = lambda *args: self.pages(1)
        self.reader = self.enterContext(patch.object(collector, "read_residency", wraps=grace.read_residency))

    def prepare(self, c):
        c.inspector._refresh_ports = Mock()
        c.inspector.needs_scan = Mock(return_value=False)
        c.inspector._new = lambda pid: ProcDetail(pid, f"client-{pid}", create_time=self.start.return_value)

    @staticmethod
    def pages(cpu, hbm=0):
        return io.BytesIO(f"1000 default N0={cpu} N1={hbm} N2=2 kernelpagesize_kB=1024\n".encode())

    def test_refresh_with_flat_vram_and_pid_reuse(self):
        first = grace.NumaResidency({0: MiB}, 0, 100)
        second = grace.NumaResidency({0: 0}, MiB, 106)
        self.open.side_effect = [self.pages(1), self.pages(0, 1), self.pages(1)]
        with patch.object(collector.time, "time", return_value=100) as clock:
            s = self.c.sample()
            self.assertEqual(s.attributed, 700 * MiB)
            self.assertIsNone(next(r for r in s.procs if r.host).numa)
            self.assertEqual(next(r for r in s.procs if not r.host).numa, first)
            clock.return_value += 1
            self.c.sample()
            self.reader.assert_called_once()
            clock.return_value += ProcInspector.SCAN_MIN_GAP
            s = self.c.sample()
            self.assertEqual(next(r for r in s.procs if not r.host).numa, second)
            self.assertEqual(s.attributed, 700 * MiB)
            self.start.return_value = 18
            self.c.sample()
            self.assertEqual(self.reader.call_args.args[:3], (42, 18, ONLINE))

    def test_deferred_with_no_time_left_and_complete_in_one_shot(self):
        self.c.scan_budget = 0
        local = next(r for r in self.c.sample().procs if not r.host)
        self.assertIsNone(local.numa.cpu_bytes)
        self.assertIsNone(local.numa.sampled_at)
        self.reader.assert_not_called()
        self.c.scan_budget = None
        self.c.sample()
        self.reader.assert_called_once_with(42, 12, ONLINE, None)

    def test_application_shares_one_walk_but_projects_each_gpus_hbm(self):
        other = Adapter(KEY + 1, "GPU 2", VENDOR_NVIDIA, 96 << 30, 0, False)
        self.counters.c2c_topology.return_value = grace.C2CTopology(ONLINE.cpu_total_bytes, 2, "online")
        self.counters.sample.return_value[0][other.luid] = {42: ProcGpu(dedicated=512 * MiB)}
        peer = collector.Collector(adapters=[other], host=False, numa_cache=self.c.numa_cache)
        self.prepare(peer)
        self.open.side_effect = [self.pages(1, 3), self.pages(4), self.pages(5), self.pages(6), self.pages(7)]
        with patch.object(collector.time, "time", return_value=100.0):
            first = self.c.sample().procs[0].numa
            second = peer.sample().procs[0].numa
            self.open.assert_called_once_with("/proc/42/numa_maps", "rb", 1024)
            self.assertEqual((first.hbm_bytes, second.hbm_bytes), (3 * MiB, 2 * MiB))
            self.assertEqual(first.cpu_bytes, second.cpu_bytes)
            # Neither another application nor an unbudgeted request can inherit this reading.
            independent = collector.Collector(adapters=[other], host=False)
            self.prepare(independent)
            self.assertEqual(independent.sample().procs[0].numa.cpu_bytes, {0: 4 * MiB})
            peer.scan_budget = None
            for expected in (5, 6):
                self.assertEqual(peer.sample().procs[0].numa.cpu_bytes, {0: expected * MiB})
            self.start.return_value = 99
            self.assertEqual(self.c.sample().procs[0].numa.cpu_bytes, {0: 7 * MiB})
            self.assertEqual(self.open.call_count, 5)

    def test_outside_deep_set_is_explained_and_gone_processes_are_pruned(self):
        self.counters.host_procs = {}
        self.counters.sample.return_value = ({KEY: {pid: ProcGpu(dedicated=(30 - pid) * MiB)
                                                    for pid in range(1, 27)}}, {})
        with patch.object(collector.time, "perf_counter", return_value=1.0):
            last = self.c.sample().procs[-1].numa
            self.assertIsNone(last.cpu_bytes)
            self.assertIn("top 25", last.reason)
            self.assertIn("--json", last.reason)
            self.assertEqual(self.open.call_count, 25)
            self.reader.reset_mock()  # Release mocks' references to the scans and process details.
            self.c.inspector.needs_scan.reset_mock()
            self.counters.sample.return_value = ({KEY: {}}, {})
            self.c.sample()
            self.assertEqual(len(self.c.numa_cache), 0)

    def test_timeout_does_not_starve_peers_or_wipe_verified_prior_readings(self):
        self.counters.host_procs = {}
        self.counters.sample.return_value = ({KEY: {
            10: ProcGpu(dedicated=900 * MiB),
            20: ProcGpu(dedicated=800 * MiB),
        }}, {})
        first_10 = grace.NumaResidency({0: 2 * MiB}, 0, 100.0)
        self.open.side_effect = [self.pages(2), self.pages(4, 1), TimeoutError, self.pages(4, 1),
                                 PermissionError, self.pages(4, 1)]
        with patch.object(collector.time, "time", return_value=100.0) as clock:
            s0 = {r.pid: r.numa for r in self.c.sample().procs}
            self.assertEqual(s0[10], first_10)
            clock.return_value = 105.0
            self.c.scan_budget = 0
            s2 = {r.pid: r.numa for r in self.c.sample().procs}
            self.assertEqual(s2[10].sampled_at, first_10.sampled_at)
            self.assertEqual(s2[10].cpu_bytes, first_10.cpu_bytes)
            self.c.scan_budget = collector.Collector.SCAN_BUDGET
            clock.return_value = 105.8
            s3 = {r.pid: r.numa for r in self.c.sample().procs}
            self.assertEqual(s3[10].cpu_bytes, first_10.cpu_bytes)
            self.assertEqual(s3[10].sampled_at, first_10.sampled_at)
            self.assertIn("budget", s3[10].reason)
            clock.return_value = 111.0
            s4 = {r.pid: r.numa for r in self.c.sample().procs}
            self.assertIsNone(s4[10].cpu_bytes)
            self.assertIn("Permission denied", s4[10].reason)

    def test_one_slow_timeout_rotates_behind_unattempted_peers(self):
        self.counters.host_procs = {}
        self.counters.sample.return_value = ({KEY: {
            10: ProcGpu(dedicated=900 * MiB),
            20: ProcGpu(dedicated=800 * MiB),
        }}, {})
        ok_20 = grace.NumaResidency({0: MiB}, 0, 101.0)
        clock_ticks = [0.0]

        def advance_when_10_times_out(name, mode, buffering):
            if name == "/proc/10/numa_maps":
                clock_ticks[0] += 0.20  # consumes the 0.15s scan budget
            return self.pages(1)

        self.open.side_effect = advance_when_10_times_out
        with patch.object(collector.time, "time", return_value=100.0) as clock, \
                patch.object(collector.time, "perf_counter", side_effect=lambda: clock_ticks[0]):
            s0 = {r.pid: r.numa for r in self.c.sample().procs}
            self.assertIn("budget", s0[10].reason)
            self.assertEqual(s0[20].reason, "NUMA scan deferred")
            clock.return_value = 101.0
            s1 = {r.pid: r.numa for r in self.c.sample().procs}
            self.assertEqual(s1[20], ok_20)
            self.assertEqual([call.args[0] for call in self.reader.call_args_list], [10, 20])
            clock.return_value = 106.0
            self.c.sample()  # Both stale. PID 10 consumes this tick, then backs off for ten seconds.
            clock.return_value = 107.0
            self.assertEqual(self.c.sample().procs[1].numa.sampled_at, 107.0)
            for tick in (108.0, 115.0):
                clock.return_value = tick
                self.c.sample()
            self.assertEqual([call.args[0] for call in self.reader.call_args_list], [10, 20, 10, 20, 20])
            clock.return_value = 116.0
            self.c.sample()
            self.assertEqual(self.reader.call_args.args[0], 10)

    def test_repeated_timeouts_are_capped_and_success_resets_the_retry_gap(self):
        self.open.side_effect = [TimeoutError] * 6 + [self.pages(1), self.pages(2)]
        with patch.object(collector.time, "time", return_value=0.0) as clock:
            for attempt, gap in enumerate((5, 10, 20, 40, 60, 60), 1):
                self.assertIsNone(self.c.sample().procs[0].numa.sampled_at)
                clock.return_value += gap - 1
                self.assertIsNone(self.c.sample().procs[0].numa.sampled_at)
                self.assertEqual(self.open.call_count, attempt)
                clock.return_value += 1
            self.assertEqual(self.c.sample().procs[0].numa.cpu_bytes, {0: MiB})
            clock.return_value += ProcInspector.SCAN_MIN_GAP
            self.assertEqual(self.c.sample().procs[0].numa.cpu_bytes, {0: 2 * MiB})

    def test_partial_second_walk_gets_first_turn_without_backoff_or_partial_counts(self):
        self.c.scan_budget = 0.075
        self.counters.host_procs = {}
        procs = {10: ProcGpu(dedicated=900 * MiB), 20: ProcGpu(dedicated=800 * MiB)}
        self.counters.sample.return_value = ({KEY: procs}, {})
        ticks = [0.0]

        class TwoLines(io.BytesIO):
            def __next__(self):
                line = super().__next__()
                ticks[0] += 0.020  # Each walk takes 40 ms. Only one fits in 75 ms.
                return line

        self.open.side_effect = lambda *args: TwoLines(self.pages(1).getvalue() * 2)
        with patch.object(collector.time, "time", return_value=100.0) as clock, \
                patch.object(collector.time, "perf_counter", side_effect=lambda: ticks[0]):
            first, second = self.c.sample().procs
            self.assertEqual(first.numa.cpu_bytes, {0: 2 * MiB})
            self.assertIsNone(second.numa.cpu_bytes)
            self.assertEqual(second.numa.reason, "NUMA scan deferred")
            self.assertEqual(second.detail.numa_scan.timeouts, 0)
            # A new, higher-VRAM process must not take the interrupted row's next turn.
            procs[5] = ProcGpu(dedicated=950 * MiB)
            clock.return_value = 101.0
            rows = {r.pid: r.numa for r in self.c.sample().procs}
            self.assertEqual(rows[20].cpu_bytes, {0: 2 * MiB})
            self.assertEqual(rows[5].reason, "NUMA scan deferred")
            self.assertEqual([call.args[0] for call in self.reader.call_args_list], [10, 20, 20, 5])

    def test_two_oversize_walks_each_back_off_on_their_own_turn(self):
        self.counters.host_procs = {}
        self.counters.sample.return_value = ({KEY: {10: ProcGpu(dedicated=900 * MiB),
                                                    20: ProcGpu(dedicated=800 * MiB)}}, {})
        ticks = [0.0]

        def too_slow(*args):
            ticks[0] += 0.2
            return self.pages(1)

        self.open.side_effect = too_slow
        with patch.object(collector.time, "time") as clock, \
                patch.object(collector.time, "perf_counter", side_effect=lambda: ticks[0]):
            for tick in (100, 101, 102, 105, 106, 107, 114):
                clock.return_value = tick
                rows = self.c.sample().procs
            self.assertEqual([call.args[0] for call in self.reader.call_args_list], [10, 20, 10, 20])
            self.assertEqual([r.detail.numa_scan.timeouts for r in rows], [2, 2])

    def test_fifth_full_timeout_expires_last_verified_sample(self):
        self.open.side_effect = [self.pages(2, 1)] + [TimeoutError] * 5 + [self.pages(3)]
        with patch.object(collector.time, "time", return_value=100.0) as clock:
            original = self.c.sample().procs[0].numa
            for tick in (105, 110, 120, 140):
                clock.return_value = tick
                cached = self.c.sample().procs[0].numa
                self.assertEqual(cached.sampled_at, 100.0)
                self.assertEqual(cached.cpu_bytes, {0: 2 * MiB})
            clock.return_value = 180
            expired = self.c.sample().procs[0].numa
            self.assertIsNone(expired.cpu_bytes)
            self.assertIsNone(expired.hbm_bytes)
            self.assertIsNone(expired.sampled_at)
            self.assertIn("budget", expired.reason)
            self.assertEqual(original.hbm_bytes, MiB)
            clock.return_value = 240
            self.assertEqual(self.c.sample().procs[0].numa.cpu_bytes, {0: 3 * MiB})
