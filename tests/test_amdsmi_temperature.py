"""Uncovered input shapes for the AMD SMI edge-temperature sentinel (issue #24 family).

The rule in amdsmi.py: an edge critical limit of exactly zero means the sensor is unsupported,
so the current reading is unknown (None), never 0; a measured current of 0 with a supported
(nonzero) limit stays 0. The covered shapes live in test_core.py
(test_amdsmi_matches_pci_and_handles_partial_metrics keeps the value when the wrapper's
enum has no CRITICAL; test_amdsmi_unsupported_sensor_and_power_cap_do_not_hide_valid_zeros
covers limit==0 -> None and CURRENT=0 with a supported limit -> 0).

These fixtures demonstrate parser behavior for shapes no existing test exercises. They do
not establish what a real device reports; that needs hardware.
"""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from gputaskman.amdsmi import AmdSmi
from gputaskman.collector import Snapshot
from gputaskman.dxgi import Adapter
from gputaskman.report import to_dict

GiB = 1 << 30


def amd_adapter():
    return Adapter(1, "AMD", 0x1002, 8 * GiB, 0, False, (3, 0, 0))


def api_with_temp(metric):
    """Minimal AMD SMI wrapper stub: one GPU at 0000:03:00.0; the temp metric delegates to `metric`."""
    return SimpleNamespace(
        amdsmi_init=lambda: None, amdsmi_shut_down=lambda: None,
        amdsmi_get_processor_handles=lambda: ["gpu"],
        amdsmi_get_gpu_device_bdf=lambda h: "0000:03:00.0",
        AmdSmiTemperatureType=SimpleNamespace(EDGE=1),
        AmdSmiTemperatureMetric=SimpleNamespace(CURRENT=1, CRITICAL=2),
        amdsmi_get_temp_metric=metric,
    )


class EdgeTemperatureSentinelTests(unittest.TestCase):
    def test_critical_call_returning_none_keeps_the_measured_current(self):
        # The wrapper returns None for CRITICAL (limit unverifiable) and reports a current
        # temperature. The zero-limit rule cannot fire, so the measured value is kept and no
        # unsupported note is added. Synthetic: parser behavior only.
        api = api_with_temp(lambda h, sensor, m: 47 if m == 1 else None)
        provider = AmdSmi(amd_adapter(), [amd_adapter()], api)
        self.addCleanup(provider.close)
        sample = provider.sample()
        self.assertEqual(sample.temp, 47)
        self.assertNotIn("unsupported", provider.status)

    def test_non_numeric_current_readings_are_unknown(self):
        # CURRENT returns a non-numeric sentinel ("N/A", bool, NaN, inf) while the limit is
        # supported. Expected: unknown (None) -- never 0, never a formatted string. Synthetic:
        # the power-path fixtures in test_core.py already use "N/A" strings for this wrapper.
        for bad in ("N/A", True, math.nan, math.inf):
            api = api_with_temp(lambda h, sensor, m, bad=bad: bad if m == 1 else 90)
            with self.subTest(current=bad):
                provider = AmdSmi(amd_adapter(), [amd_adapter()], api)
                self.addCleanup(provider.close)
                self.assertIsNone(provider.sample().temp)

    def test_raising_current_metric_is_unknown_not_zero(self):
        # amdsmi_get_temp_metric raises for CURRENT (vendor wrappers signal unsupported
        # metrics with exceptions) while CRITICAL works. _call() swallows the exception;
        # expected: temp stays None, never 0. Synthetic.
        def metric(h, sensor, m):
            if m == 1:
                raise RuntimeError("amdsmi_get_temp_metric: unsupported metric")
            return 90

        provider = AmdSmi(amd_adapter(), [amd_adapter()], api_with_temp(metric))
        self.addCleanup(provider.close)
        sample = provider.sample()
        self.assertIsNone(sample.temp)
        # End to end: unknown reaches JSON as null in the device section, not 0.
        snap = Snapshot(taken=0.0, adapter=amd_adapter(), adapters=[amd_adapter()], nv=sample,
                        driver="", cuda="", vram_total=8 * GiB, vram_used=None, shared_used=None)
        self.assertIsNone(to_dict(snap)["device"]["temp"])


if __name__ == "__main__":
    unittest.main()