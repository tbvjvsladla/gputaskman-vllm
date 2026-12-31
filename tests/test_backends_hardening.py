"""Regression tests for backend counter validation and parser hardening."""

import json
import os
import tempfile
import unittest

from gputaskman.ascend import parse_info, parse_watch_line
from gputaskman.macos import FootprintPoller, parse_clients
from gputaskman.nvml import format_metric
from gputaskman.sensors import hwmon_temps
from gputaskman.tcc import _value as tcc_value
from gputaskman.wslhost import ContextTracker, parse_line


class BackendsHardeningTests(unittest.TestCase):
    def test_nvml_format_metric_handles_nonfinite(self):
        self.assertEqual(format_metric(float("nan")), "N/A")
        self.assertEqual(format_metric(float("inf")), "N/A")
        self.assertEqual(format_metric(float("-inf")), "N/A")

    def test_tcc_value_rejects_invalid_types_negatives_and_nonfinite(self):
        self.assertIsNone(tcc_value(-1))
        self.assertIsNone(tcc_value(True))
        self.assertIsNone(tcc_value(float("nan")))
        self.assertIsNone(tcc_value("bad"))
        self.assertEqual(tcc_value(0), 0)

    def test_macos_parse_clients_handles_malformed_entries(self):
        out = parse_clients([
            "not-a-dict",
            {"IOUserClientCreator": "pid 10, app", "accumulatedGPUTime": None},
            {"IOUserClientCreator": "pid 10, app", "IORegistryEntryID": [], "AppUsage": [{"accumulatedGPUTime": "bad"}]},
        ])
        self.assertEqual(out, {10: {-2: None, -3: None}})

    def test_macos_footprint_poller_clears_retry_on_unmeasured_pid_reuse(self):
        poller = FootprintPoller()
        poller.set_targets([(10, 1.0, True)])
        poller._fails[10] = 3
        poller._retry[10] = 999999.0
        poller.set_targets([(10, 2.0, True)])
        self.assertNotIn(10, poller._retry)
        self.assertNotIn(10, poller._fails)

    def test_ascend_parse_watch_line_bounds_digits_and_parse_info_omitted_aicore(self):
        self.assertIsNone(parse_watch_line("0 0 10.0 45 " + "9" * 4301 + " 0 0 0 0"))
        chips = parse_info("| 0 310P3 | OK | 15.2 45 0 / 0 |\n| 0 0 | 0000:05:00.0 | 1522 / 47302 |\n")
        self.assertEqual(len(chips), 1)
        self.assertIsNone(chips[0]["aicore"])
        self.assertEqual(chips[0]["mem_used"], 1522)

    def test_wslhost_context_tracker_overflow_and_parse_line_invalid_engine(self):
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as f:
            f.write('{"boot_id":"b","luid":1,"foreign":[' + "1" + "0" * 400 + "]}")
            path = f.name
        try:
            tracker = ContextTracker(path=path, boot_id="b")
            self.assertIsNone(tracker.luid)
            self.assertEqual(tracker.cached_foreign, [])
        finally:
            os.unlink(path)

        res = parse_line(
            json.dumps({
                "s": [
                    ["utilization percentage", "pid_42_luid_0x00000000_0x00010000_phys_0_eng_0_engtype_3D", 50.0],
                    ["utilization percentage", "pid_42_luid_0x00000000_0x00010000_phys_0_eng_1_engtype_Compute", None],
                ],
                "n": {"42": "app"},
            }),
            now=1.0,
        )
        proc_gpu = next(iter(next(iter(res.procs.values())).values()))
        self.assertEqual(proc_gpu.engines, {})
        self.assertNotIn("engine", proc_gpu.available)

    def test_sensors_hwmon_temps_handles_non_utf8_bytes(self):
        d = tempfile.mkdtemp()
        try:
            with open(os.path.join(d, "name"), "wb") as f:
                f.write(b"\xff\xfe\x80\n")
            entry = hwmon_temps(d)
            self.assertIsInstance(entry["name"], str)
        finally:
            os.unlink(os.path.join(d, "name"))
            os.rmdir(d)


if __name__ == "__main__":
    unittest.main()
