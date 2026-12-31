"""Keep Linux NUMA placement separate from per-process GPU counters across live, diff, and replay views."""

import json
import unittest
from unittest.mock import patch

from textual.widgets import Static

from gputaskman.app import GpuTaskManager, HELP_MD
from gputaskman.collector import ProcRow, Snapshot
from gputaskman.diff import diff, to_text as diff_text
from gputaskman.dxgi import Adapter, VENDOR_NVIDIA
from gputaskman.grace import C2CTopology, NumaResidency
from gputaskman.pdh import ProcGpu
from gputaskman.procinfo import ProcDetail
from gputaskman.replay import Playback, describe as replay_describe, peak_memory_index, process_rows
from gputaskman.report import dump, to_json_dict, to_text

MiB = 1 << 20
GiB = 1 << 30


def snapshot():
    adapter = Adapter(0x901000, "NVIDIA GH200 480GB", VENDOR_NVIDIA, 96 * GiB, 0, False)
    row = ProcRow(42, "python", "compute", ProcGpu(dedicated=700 * MiB), ProcDetail(42, "python", create_time=10.0))
    return Snapshot(100.0, adapter, [adapter], None, "", "", 96 * GiB, 90 * GiB, None, [row], backend="nvml")


class C2CReportTests(unittest.TestCase):
    def test_mappings_do_not_increase_vram_or_shared_memory(self):
        s = snapshot()
        s.c2c = C2CTopology({0: 480 * GiB}, 1, "online")
        s.procs[0].numa = NumaResidency({0: 3 * GiB}, 100 * MiB, 97.0)
        data = json.loads(dump(s, True))
        self.assertEqual(data["c2c"]["cpu_total_bytes"], {"0": 480 * GiB})
        self.assertEqual(data["c2c"]["hbm_node"], 1)
        p = data["processes"][0]
        self.assertEqual(p["numa"], {"cpu_bytes": {"0": 3 * GiB}, "hbm_bytes": 100 * MiB,
                                     "sampled_at": 97.0, "reason": ""})
        self.assertEqual(p["vram_bytes"], 700 * MiB)
        self.assertIsNone(p["shared_bytes"])
        self.assertEqual(data["attributed"], 700 * MiB)
        text = to_text(s)
        self.assertIn("HBM on NUMA node N1", text)
        self.assertIn("CPU RAM N0 3.00 GB   mapped HBM 100 MB (cached 3.0s ago)", text)
        self.assertIn("ordinary process memory", text)
        self.assertIn("overlap NVML VRAM", text)
        self.assertNotIn("spill", text)

    def test_cpu_only_nodes_and_host_pid(self):
        s = snapshot()
        s.c2c = C2CTopology({1: 480 * GiB, 0: 480 * GiB}, None, "not_exposed")
        s.procs[0].numa = NumaResidency({0: 0, 1: 65536}, None, 100.0)
        s.procs.append(ProcRow(42, "host", "compute", ProcGpu(), ProcDetail(42), host=True, origin="nvml"))
        local, host = json.loads(dump(s, True))["processes"]
        self.assertEqual(local["numa"]["cpu_bytes"], {"0": 0, "1": 65536})
        self.assertIsNone(local["numa"]["hbm_bytes"])
        self.assertNotIn("numa", host)
        text = to_text(s)
        self.assertIn("CPU capacity N0 480.00 GB, N1 480.00 GB", text)
        self.assertIn("HBM not visible as a NUMA node", text)
        self.assertIn("CPU RAM N0 0 MB, N1 <1 MB", text)
        self.assertNotIn("mapped hbm", text.lower())
        self.assertNotIn("cached", text)

    def test_unavailable_placement_and_unidentified_hbm(self):
        s = snapshot()
        s.c2c = C2CTopology({0: 480 * GiB}, None, "unknown", "No matching node")
        s.procs[0].numa = NumaResidency(None, None, None, "Permission denied")
        self.assertIsNone(json.loads(dump(s, True))["processes"][0]["numa"]["cpu_bytes"])
        text = to_text(s)
        self.assertIn("HBM NUMA node unknown (No matching node)", text)
        self.assertIn("CPU RAM n/a (Permission denied)", text)

    def test_ordinary_nvml_output_omits_placement(self):
        s = snapshot()
        data = json.loads(dump(s, True))
        self.assertNotIn("c2c", data)
        self.assertNotIn("numa", data["processes"][0])
        self.assertNotIn("C2C", to_text(s))
        self.assertNotIn("NUMA", to_text(s))

    def test_diff_reports_numa_placement_changes_when_vram_stays_flat(self):
        before = snapshot()
        after = snapshot()
        after.taken = 108.0
        before.c2c = after.c2c = C2CTopology({0: 480 * GiB}, 1, "online")
        before.procs[0].numa = NumaResidency({0: 300 * MiB}, 0, 100.0)
        after.procs[0].numa = NumaResidency({0: 300 * MiB + 8 * GiB}, 256 * MiB, 108.0)
        b_json = json.loads(json.dumps(to_json_dict(before)))
        a_json = json.loads(json.dumps(to_json_dict(after)))
        result = diff(b_json, a_json)
        self.assertEqual(result["device"]["attributed"]["delta"], 0)
        row = result["processes"][0]
        self.assertEqual(row["measured"]["vram_bytes"]["delta"], 0)
        self.assertEqual(row["numa"]["cpu_bytes"]["0"]["delta"], 8 * GiB)
        self.assertEqual(row["numa"]["hbm_bytes"]["delta"], 256 * MiB)
        rendered = diff_text(result)
        self.assertIn("NUMA CPU RAM N0 (ordinary RAM included, not GPU-access proof)  300 MB -> 8.29 GB  +8.00 GB",
                      rendered)
        self.assertIn("NUMA mapped HBM (may overlap NVML VRAM)  0 MB -> 256 MB  +256 MB", rendered)
        # Sub-16 MiB allocator churn stays quiet when VRAM is also flat.
        quiet = json.loads(json.dumps(to_json_dict(before)))
        quiet["processes"][0]["numa"]["cpu_bytes"]["0"] += MiB
        self.assertIn("(no process changed by 16 MB or more)", diff_text(diff(b_json, quiet)))

    def test_invalid_numa_keys_do_not_hide_valid_nodes_in_diff_or_replay(self):
        s = snapshot()
        s.c2c = C2CTopology({0: 480 * GiB}, None, "not_exposed")
        s.procs[0].numa = NumaResidency({0: GiB}, None, 100.0)
        recorded = json.loads(dump(s, True))
        for key in ("²", "00", "9" * 5000):
            with self.subTest(prefix=key[:4]):
                recorded["c2c"]["cpu_total_bytes"] = {"0": 480 * GiB, key: None}
                recorded["processes"][0]["numa"]["cpu_bytes"] = {"0": GiB, key: None}
                row = diff(recorded, recorded)["processes"][0]
                self.assertEqual(list(row["numa"]["cpu_bytes"]), ["0"])
                self.assertEqual(row["numa"]["cpu_bytes"]["0"]["delta"], 0)
                self.assertIn("NUMA CPU RAM N0 1.00 GB", process_rows(recorded)[0][0][7])

    def test_replay_shows_recorded_c2c_and_numa_without_changing_vram_or_peaks(self):
        class View:
            path = "grace.jsonl"
            warnings: list[str] = []
            gpu_count = 1
            count = 1
            timed = False
            taken = [100.0]

        s = snapshot()
        s.c2c = C2CTopology({0: 480 * GiB}, 1, "online")
        s.procs[0].numa = NumaResidency({0: 3 * GiB}, 256 * MiB, 97.0)
        s.procs.append(ProcRow(99, "(unresolved host PID)", "external", ProcGpu(dedicated=700 * MiB),
                               ProcDetail(99), host=True, origin="nvml"))
        recorded = json.loads(json.dumps(to_json_dict(s)))
        text = replay_describe(View(), Playback(1, [100.0], timed=False), recorded)
        self.assertIn("C2C: CPU capacity N0 480.00 GB   HBM on NUMA node N1", text)
        self.assertIn("Mapped HBM may overlap NVML VRAM.", text)
        rows, _ = process_rows(recorded)
        self.assertEqual(rows[0][3], "700 MB")
        self.assertIn("NUMA CPU RAM N0 3.00 GB, mapped HBM 256 MB (cached 3.0s ago)", rows[0][7])
        self.assertNotIn("NUMA", rows[1][7])
        # Peak search still follows recorded vram_used only, never huge CPU NUMA mappings.
        low_vram_huge_cpu = dict(recorded, taken=1.0, vram_used=GiB)
        high_vram_low_cpu = json.loads(json.dumps(to_json_dict(snapshot())))
        high_vram_low_cpu["taken"] = 2.0
        high_vram_low_cpu["vram_used"] = 4 * GiB
        self.assertEqual(peak_memory_index([low_vram_huge_cpu, high_vram_low_cpu], 0), 1)
        # Malformed recorded c2c/numa fields render safely without crashing.
        malformed = dict(recorded, c2c={"cpu_total_bytes": {"x": 1, "0": True}, "hbm_node": True,
                                        "hbm_status": "online", "reason": "bad\x1b[31m"})
        malformed["processes"] = [dict(recorded["processes"][0], numa={"cpu_bytes": "bad", "hbm_bytes": -5,
                                                                       "sampled_at": "bad", "reason": "denied"})]
        safe = replay_describe(View(), Playback(1, [100.0], timed=False), malformed)
        self.assertIn("C2C: CPU capacity N0 n/a   HBM NUMA node unknown (bad[31m)", safe)
        self.assertIn("NUMA CPU RAM n/a, mapped HBM n/a (denied)", process_rows(malformed)[0][0][7])


class C2CAppTests(unittest.IsolatedAsyncioTestCase):
    async def test_device_help_and_selected_process(self):
        self.assertIn("Grace Hopper", HELP_MD)
        s = snapshot()
        s.c2c = C2CTopology({0: 480 * GiB}, 1, "online")
        s.procs[0].numa = NumaResidency({0: GiB}, 0, 100.0)
        with patch("gputaskman.app.BACKEND", "nvml"), patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager(system=False)
            app.selected_key = s.procs[0].key
            async with app.run_test(size=(140, 42)) as pilot:
                app.apply(s)
                await pilot.pause()
                device = app.query_one("#device", Static).content
                inspector = app.query_one("#inspector", Static).content
                self.assertIn("HBM on NUMA node N1", "\n".join(line.plain for line in device.renderables))
                text = "\n".join(getattr(line, "plain", "") for line in inspector.renderables)
                self.assertIn("VRAM 700 MB", text)
                self.assertIn("CPU RAM N0 1.00 GB   mapped HBM 0 MB", text)
                self.assertIn("cannot show GPU access", text)
