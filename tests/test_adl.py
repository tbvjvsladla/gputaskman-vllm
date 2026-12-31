"""Tests for AMD ADL PMLog and the OverdriveN fallback.

The driver DLL is faked: a Polaris card whose PMLog reports no sensors gets
temperature, clocks, utilization, fan and power from the OverdriveN APIs,
while a card with working PMLog never touches them. No AMD hardware is needed.
"""
import ctypes
import unittest
from unittest.mock import patch

from gputaskman import adl as adl_mod
from gputaskman.dxgi import Adapter, VENDOR_AMD

RX570 = Adapter(luid=1, name="Radeon RX 570 Series", vendor_id=VENDOR_AMD,
                 dedicated_vram=8 << 30, shared_system=0, software=False,
                 pci_address=(1, 0, 0))


def _set_int(ref, value):
    ctypes.cast(ref, ctypes.POINTER(ctypes.c_int)).contents.value = value


def _set_void_p(ref, value):
    ctypes.cast(ref, ctypes.POINTER(ctypes.c_void_p)).contents.value = value


class _FakeCrt:
    # __init__ sets .argtypes/.restype on this and wraps it in a CFUNCTYPE,
    # so malloc must be a plain function attribute, not a bound method.
    def __init__(self):
        self.malloc = lambda size: 0x1000


class _FakeDll:
    """atiadlxx.dll stand-in. pmlog: 'ok' | 'empty' | 'fail'. odn_version:
    Overdrive version reported by ADL2_Overdrive_Caps (7 = N, 6 = 6, 5 = 5).
    pmlog_export=False omits the ADL2_New_QueryPMLogData_Get export entirely.

    The entry points are plain function attributes (not bound methods) so the
    production code can set .argtypes on them, as it does on real ctypes
    function pointers.
    """

    def __init__(self, *, pmlog="empty", pmlog_export=True, odn_version=7, odn_supported=1,
                 fan_mode=1, temp_milli=65000, core_clock=125500,
                 mem_clock=175000, activity=42, bus_lanes=16, power=25600,
                 odn_fail=(), pmlog_sensors=None):
        self.pmlog = pmlog
        self.odn_version = odn_version
        self.odn_supported = odn_supported
        self.fan_mode = fan_mode
        self.temp_milli = temp_milli
        self.core_clock = core_clock
        self.mem_clock = mem_clock
        self.activity = activity
        self.bus_lanes = bus_lanes
        self.power = power
        self.odn_fail = set(odn_fail)
        self.pmlog_sensors = pmlog_sensors or {}
        self.calls = []

        def main_control_create(malloc, enum_connected, context):
            _set_void_p(context, 7)
            return 0

        def adapter_count(context, count):
            _set_int(count, 1)
            return 0

        def adapter_info(context, entries, size):
            entries[0].bus, entries[0].device, entries[0].function = 1, 0, 0
            return 0

        def query_pmlog(context, index, metrics_ref):
            self.calls.append("pmlog")
            metrics = ctypes.cast(metrics_ref, ctypes.POINTER(adl_mod._Metrics)).contents
            if self.pmlog == "fail":
                return -8
            if self.pmlog == "ok":
                for sensor_index, value in self.pmlog_sensors.items():
                    metrics.sensors[sensor_index].supported = 1
                    metrics.sensors[sensor_index].value = value
            return 0

        def overdrive_caps(context, index, supported, enabled, version):
            self.calls.append("caps")
            _set_int(supported, self.odn_supported)
            _set_int(enabled, 1)
            _set_int(version, self.odn_version)
            return 0

        def temperature_get(context, index, temp_type, temp):
            self.calls.append("temp")
            if "temp" in self.odn_fail:
                return -8
            _set_int(temp, self.temp_milli)
            return 0

        def performance_status_get(context, index, perf_ref):
            self.calls.append("perf")
            if "perf" in self.odn_fail:
                return -8
            perf = ctypes.cast(perf_ref, ctypes.POINTER(adl_mod._OdnPerformanceStatus)).contents
            perf.iCoreClock = self.core_clock
            perf.iMemoryClock = self.mem_clock
            perf.iGPUActivityPercent = self.activity
            perf.iCurrentBusLanes = self.bus_lanes
            return 0

        def fan_control_get(context, index, fan_ref):
            self.calls.append("fan")
            if "fan" in self.odn_fail:
                return -8
            fan = ctypes.cast(fan_ref, ctypes.POINTER(adl_mod._OdnFanControl)).contents
            fan.iFanControlMode = self.fan_mode
            fan.iCurrentFanSpeed = 37
            return 0

        def current_power_get(context, index, power_type, power):
            self.calls.append("power")
            if "power" in self.odn_fail:
                return -8
            _set_int(power, self.power)
            return 0

        self.ADL2_Main_Control_Create = main_control_create
        self.ADL2_Main_Control_Destroy = lambda context: 0
        self.ADL2_Adapter_NumberOfAdapters_Get = adapter_count
        self.ADL2_Adapter_AdapterInfo_Get = adapter_info
        if pmlog_export:
            self.ADL2_New_QueryPMLogData_Get = query_pmlog
        self.ADL2_Overdrive_Caps = overdrive_caps
        self.ADL2_OverdriveN_Temperature_Get = temperature_get
        self.ADL2_OverdriveN_PerformanceStatus_Get = performance_status_get
        self.ADL2_OverdriveN_FanControl_Get = fan_control_get
        self.ADL2_Overdrive6_CurrentPower_Get = current_power_get


class AdlOverdriveNTests(unittest.TestCase):
    def _make_adl(self, dll):
        self.crt = _FakeCrt()
        self.dll = dll
        loader = patch.object(adl_mod.ctypes, "CDLL", side_effect=self._load)
        loader.start()
        self.addCleanup(loader.stop)
        return adl_mod.Adl(RX570, [RX570])

    def _load(self, path, *args, **kwargs):
        return self.crt if "msvcrt" in str(path) else self.dll

    def test_pmlog_empty_falls_back_to_overdrive_n(self):
        """The #164 case: PMLog reports no sensors, OverdriveN fills them in."""
        adl = self._make_adl(_FakeDll(pmlog="empty"))
        self.assertEqual(adl.index, 0)
        d = adl.sample()
        self.assertIsNotNone(d)
        self.assertEqual(d.source, "AMD ADL (OverdriveN)")
        self.assertEqual(d.temp, 65)  # 65000 millidegrees
        self.assertEqual(d.gfx_clock, 1255)  # 125500 x 10 kHz
        self.assertEqual(d.mem_clock, 1750)
        self.assertEqual(d.util_gpu, 42)
        self.assertEqual(d.fan, 37)
        self.assertEqual(d.power_w, 100.0)  # 25600 / 256 W
        self.assertEqual(d.power_kind, "total")
        self.assertEqual(d.pcie_width, 16)

    def test_pmlog_failure_falls_back_to_overdrive_n(self):
        adl = self._make_adl(_FakeDll(pmlog="fail"))
        d = adl.sample()
        self.assertIsNotNone(d)
        self.assertEqual(d.source, "AMD ADL (OverdriveN)")
        self.assertEqual(d.temp, 65)

    def test_pmlog_working_never_calls_overdrive_n(self):
        """RDNA cards keep the PMLog path exactly as before."""
        adl = self._make_adl(_FakeDll(pmlog="ok", pmlog_sensors={
            1: 1300, 2: 1750, 8: 61, 15: 40, 19: 55, 23: 120, 41: 16}))
        d = adl.sample()
        self.assertIsNotNone(d)
        self.assertEqual(d.source, "AMD ADL")
        self.assertEqual(d.gfx_clock, 1300)
        self.assertEqual(d.mem_clock, 1750)
        self.assertEqual(d.temp, 61)
        self.assertEqual(d.fan, 40)
        self.assertEqual(d.util_gpu, 55)
        self.assertEqual(d.power_w, 120)
        self.assertEqual(d.power_kind, "ASIC")
        self.assertEqual(d.pcie_width, 16)
        self.assertNotIn("caps", self.dll.calls)
        self.assertNotIn("temp", self.dll.calls)

    def test_pmlog_gfx_temperature_without_edge(self):
        # Windows 11 Radeon 1002:13c0, driver 32.0.21045.26001 (--sensors, issue #24).
        adl = self._make_adl(_FakeDll(pmlog="ok", pmlog_sensors={
            1: 600, 2: 3400, 3: 1200, 7: 100, 16: 1240, 17: 14, 18: 11, 19: 0,
            21: 1235, 23: 54, 28: 49, 29: 55, 30: 25, 31: 20, 35: 0, 40: 3, 41: 16}))
        d = adl.sample()
        self.assertEqual((d.temp, d.temp_kind), (49, "GFX"))
        self.assertEqual(self.dll.calls, ["pmlog"])

    def test_pmlog_temperature_prefers_edge_and_never_substitutes_soc_or_cpu(self):
        adl = self._make_adl(_FakeDll(pmlog="ok"))
        for sensors, expected in [
            ({8: 0, 28: 49}, (0, "")),
            ({8: -1, 28: 0}, (0, "GFX")),
            ({28: -1, 29: 55, 32: 60}, (None, "")),
        ]:
            with self.subTest(sensors=sensors):
                self.dll.pmlog_sensors = sensors
                d = adl.sample()
                self.assertEqual((d.temp, d.temp_kind), expected)

    def test_overdrive_version_7_is_accepted(self):
        # AMD's OverdriveN sample gates on iVersion == 7; the first version
        # of this fix wrongly required 8 (from OSHI) and returned nothing.
        adl = self._make_adl(_FakeDll(pmlog="empty", odn_version=7))
        d = adl.sample()
        self.assertIsNotNone(d)
        self.assertEqual(d.source, "AMD ADL (OverdriveN)")
        self.assertEqual(d.temp, 65)
        self.assertEqual(d.gfx_clock, 1255)

    def test_missing_pmlog_export_falls_back_to_overdrive_n(self):
        # A driver without ADL2_New_QueryPMLogData_Get must not fail init:
        # initialization keeps the adapter index so sample() can fall back.
        adl = self._make_adl(_FakeDll(pmlog="empty", pmlog_export=False))
        self.assertEqual(adl.index, 0)
        d = adl.sample()
        self.assertIsNotNone(d)
        self.assertEqual(d.source, "AMD ADL (OverdriveN)")
        self.assertEqual(d.temp, 65)
        self.assertNotIn("pmlog", self.dll.calls)

    def test_overdrive_unsupported_returns_none(self):
        # Overdrive 5-only card (pre-Polaris): no OverdriveN, nothing to show.
        adl = self._make_adl(_FakeDll(pmlog="empty", odn_version=5))
        self.assertIsNone(adl.sample())

    def test_caps_not_supported_returns_none(self):
        adl = self._make_adl(_FakeDll(pmlog="empty", odn_supported=0))
        self.assertIsNone(adl.sample())

    def test_all_overdrive_readings_fail_returns_none(self):
        adl = self._make_adl(_FakeDll(
            pmlog="empty", odn_fail=("temp", "perf", "fan", "power")))
        self.assertIsNone(adl.sample())

    def test_partial_overdrive_readings_still_reported(self):
        # Only the temperature sensor answers; the rest stays unknown, not zero.
        adl = self._make_adl(_FakeDll(pmlog="empty", odn_fail=("perf", "fan", "power")))
        d = adl.sample()
        self.assertIsNotNone(d)
        self.assertEqual(d.temp, 65)
        self.assertIsNone(d.gfx_clock)
        self.assertIsNone(d.mem_clock)
        self.assertIsNone(d.util_gpu)
        self.assertIsNone(d.fan)
        self.assertIsNone(d.power_w)

    def test_fan_rpm_mode_stays_unknown(self):
        # iFanControlMode != PERCENT means iCurrentFanSpeed is RPM with no max.
        adl = self._make_adl(_FakeDll(pmlog="empty", fan_mode=2))
        d = adl.sample()
        self.assertIsNotNone(d)
        self.assertIsNone(d.fan)
        self.assertEqual(d.temp, 65)

    def test_negative_sensor_values_ignored(self):
        adl = self._make_adl(_FakeDll(pmlog="empty", temp_milli=-1,
                                      core_clock=-1, mem_clock=-1, activity=101))
        d = adl.sample()
        self.assertIsNotNone(d)
        self.assertIsNone(d.temp)
        self.assertIsNone(d.gfx_clock)
        self.assertIsNone(d.mem_clock)
        self.assertIsNone(d.util_gpu)
        # Fan and power still come through, so the sample is not empty.
        self.assertEqual(d.fan, 37)
        self.assertEqual(d.power_w, 100.0)


if __name__ == "__main__":
    unittest.main()
