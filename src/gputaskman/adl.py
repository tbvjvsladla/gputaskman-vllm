"""Read-only AMD Display Library telemetry supplied by the Windows driver.

ADL2_New_QueryPMLogData_Get is deprecated by AMD; failures leave data unavailable.
On pre-RDNA cards (for example Polaris/GCN 4) the driver's PMLog reports no
sensors, so sampling falls back to the OverdriveN APIs, which AMD supports on
Radeon RX 400 series and newer. Definitions:
https://github.com/GPUOpen-LibrariesAndSDKs/display-library/tree/master/include
"""
from __future__ import annotations

import ctypes
import os

from .dxgi import Adapter, VENDOR_AMD
from .telemetry import DeviceTelemetry

# ADL return code and Overdrive capability constants (adl_defines.h).
# ADL_OVERDRIVE_VERSION_N is 7: AMD's own OverdriveN sample gates the
# OverdriveN APIs on iVersion == 7 (GPUOpen display-library, Sample/OverdriveN).
# (OSHI's Adl.java lists 8 for this constant; the AMD sample is authoritative.)
_ADL_OK = 0
_ADL_OVERDRIVE_VERSION_N = 7
_ADL_OVERDRIVE_VERSION_6 = 6
_ADL_OVERDRIVE_TEMPERATURE_EDGE = 1
_PMLOG_TEMPERATURE_EDGE = 8
_PMLOG_TEMPERATURE_GFX = 28
_ADL_FAN_SPEED_MODE_PERCENT = 1
_ODN_GPU_TOTAL_POWER = 0  # ADLODNCurrentPowerType: total board power


class _AdapterInfo(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("index", ctypes.c_int), ("udid", ctypes.c_char * 256),
                ("bus", ctypes.c_int), ("device", ctypes.c_int), ("function", ctypes.c_int),
                ("vendor", ctypes.c_int), ("name", ctypes.c_char * 256),
                ("display", ctypes.c_char * 256), ("present", ctypes.c_int), ("exists", ctypes.c_int),
                ("driver", ctypes.c_char * 256), ("driver_ext", ctypes.c_char * 256),
                ("pnp", ctypes.c_char * 256), ("os_index", ctypes.c_int)]


class _Sensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class _Metrics(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", _Sensor * 256)]


class _OdnPerformanceStatus(ctypes.Structure):
    """ADLODNPerformanceStatus (adl_structures.h): 18 ints, no size field.

    Clocks are in 10 kHz units; iGPUActivityPercent is 0-100.
    """
    _fields_ = [("iCoreClock", ctypes.c_int), ("iMemoryClock", ctypes.c_int),
                ("iDCEFClock", ctypes.c_int), ("iGFXClock", ctypes.c_int),
                ("iUVDClock", ctypes.c_int), ("iVCEClock", ctypes.c_int),
                ("iGPUActivityPercent", ctypes.c_int),
                ("iCurrentCorePerformanceLevel", ctypes.c_int),
                ("iCurrentMemoryPerformanceLevel", ctypes.c_int),
                ("iCurrentDCEFPerformanceLevel", ctypes.c_int),
                ("iCurrentGFXPerformanceLevel", ctypes.c_int),
                ("iUVDPerformanceLevel", ctypes.c_int),
                ("iVCEPerformanceLevel", ctypes.c_int),
                ("iCurrentBusSpeed", ctypes.c_int), ("iCurrentBusLanes", ctypes.c_int),
                ("iMaximumBusLanes", ctypes.c_int),
                ("iVDDC", ctypes.c_int), ("iVDDCI", ctypes.c_int)]


class _OdnFanControl(ctypes.Structure):
    """ADLODNFanControl (adl_structures.h): 8 ints, no size field.

    iCurrentFanSpeed is a percentage only when iFanControlMode is
    ADL_FAN_SPEED_MODE_PERCENT; in RPM mode there is no max to scale by.
    """
    _fields_ = [("iMode", ctypes.c_int), ("iFanControlMode", ctypes.c_int),
                ("iCurrentFanSpeedMode", ctypes.c_int), ("iCurrentFanSpeed", ctypes.c_int),
                ("iTargetFanSpeed", ctypes.c_int), ("iTargetTemperature", ctypes.c_int),
                ("iMinPerformanceClock", ctypes.c_int), ("iMinFanLimit", ctypes.c_int)]


class Adl:
    def __init__(self, adapter: Adapter | None, adapters: list[Adapter]):
        self.dll = None
        self.context = ctypes.c_void_p()
        self.index = None
        self.driver = ""
        if not adapter or adapter.vendor_id != VENDOR_AMD or adapter.pci_address is None:
            return
        if sum(a.pci_address == adapter.pci_address for a in adapters if not a.software) != 1:
            return
        try:
            # System32 is the AMD driver's installation location, not the working directory.
            self.dll = ctypes.CDLL(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "atiadlxx.dll"))
            crt = ctypes.CDLL("msvcrt")
            crt.malloc.argtypes = [ctypes.c_size_t]
            crt.malloc.restype = ctypes.c_void_p
            self._malloc = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)(crt.malloc)
            self.dll.ADL2_Main_Control_Create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
            self.dll.ADL2_Main_Control_Destroy.argtypes = [ctypes.c_void_p]
            self.dll.ADL2_Adapter_NumberOfAdapters_Get.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            self.dll.ADL2_Adapter_AdapterInfo_Get.argtypes = [ctypes.c_void_p, ctypes.POINTER(_AdapterInfo), ctypes.c_int]
            # ADL2_New_QueryPMLogData_Get is resolved lazily in sample(): a
            # driver without that export must not fail initialization, or the
            # OverdriveN fallback could never run.
            if self.dll.ADL2_Main_Control_Create(self._malloc, 1, ctypes.byref(self.context)) != 0:
                return
            count = ctypes.c_int()
            if self.dll.ADL2_Adapter_NumberOfAdapters_Get(self.context, ctypes.byref(count)) != 0 or not 0 < count.value <= 256:
                return
            entries = (_AdapterInfo * count.value)()
            for entry in entries:
                entry.size = ctypes.sizeof(_AdapterInfo)
            if self.dll.ADL2_Adapter_AdapterInfo_Get(self.context, entries, ctypes.sizeof(entries)) != 0:
                return
            matches = {entry.index for entry in entries if (entry.bus, entry.device, entry.function) == adapter.pci_address}
            # ADL may return several logical display handles for the same physical GPU.
            if matches:
                self.index = min(matches)
        except (OSError, AttributeError, ValueError):
            self.close()
        finally:
            if self.index is None:
                self.close()

    def _optional(self, name, argtypes):
        """An OverdriveN driver export, or None when this atiadlxx.dll lacks it.

        Resolved lazily so a driver without the OverdriveN entry points cannot
        break the PMLog path, which is probed first.
        """
        if self.dll is None:
            return None
        try:
            fn = getattr(self.dll, name)
        except (AttributeError, OSError):
            return None
        try:
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
        return fn

    def sample(self) -> DeviceTelemetry | None:
        if self.index is None:
            return None
        metrics = _Metrics()
        metrics.size = ctypes.sizeof(metrics)
        pmlog = self._optional("ADL2_New_QueryPMLogData_Get",
                               [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Metrics)])
        if pmlog is None:
            # No PMLog export at all (older driver): go straight to OverdriveN.
            return self._sample_overdrive_n()
        try:
            status = pmlog(self.context, self.index, ctypes.byref(metrics))
        except (OSError, AttributeError):
            return self._sample_overdrive_n()
        if status != 0 or not any(item.supported for item in metrics.sensors):
            # PMLog has no sensors on pre-RDNA cards (Polaris/GCN 4 and older):
            # fall back to the OverdriveN APIs instead of reporting nothing.
            return self._sample_overdrive_n()
        def sensor(index):
            item = metrics.sensors[index]
            return item.value if item.supported and item.value >= 0 else None
        board_power = sensor(73)
        asic_power = sensor(23)
        edge = sensor(_PMLOG_TEMPERATURE_EDGE)
        gfx = sensor(_PMLOG_TEMPERATURE_GFX) if edge is None else None
        return DeviceTelemetry(index=self.index, source="AMD ADL", gfx_clock=sensor(1), mem_clock=sensor(2),
                               temp=edge if edge is not None else gfx, temp_kind="GFX" if gfx is not None else "",
                               fan=sensor(15), util_gpu=sensor(19),
                               power_w=board_power if board_power is not None else asic_power,
                               power_kind="board" if board_power is not None else "ASIC" if asic_power is not None else "",
                               pcie_width=sensor(41))

    def _sample_overdrive_n(self) -> DeviceTelemetry | None:
        """Device telemetry via the OverdriveN APIs, for cards without PMLog.

        Gated on ADL2_Overdrive_Caps: OverdriveN needs version 7 or newer
        (Radeon RX 400 series and newer, including Polaris). Each reading is
        independent, so a card that implements only some of them still reports
        the rest; power needs the Overdrive 6 API (version 6 or newer) and is
        in 1/256 W units. Nothing is returned when no reading succeeds.
        """
        caps = self._optional("ADL2_Overdrive_Caps",
                              [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)])
        if caps is None:
            return None
        supported = ctypes.c_int()
        enabled = ctypes.c_int()
        version = ctypes.c_int()
        try:
            if caps(self.context, self.index, ctypes.byref(supported), ctypes.byref(enabled),
                    ctypes.byref(version)) != _ADL_OK:
                return None
        except (OSError, AttributeError):
            return None
        if not supported.value or version.value < _ADL_OVERDRIVE_VERSION_N:
            return None
        d = DeviceTelemetry(index=self.index, source="AMD ADL (OverdriveN)")
        temp_fn = self._optional("ADL2_OverdriveN_Temperature_Get",
                                 [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)])
        if temp_fn is not None:
            temp = ctypes.c_int()
            try:
                # Millidegrees Celsius; a negative value is an unsupported sensor.
                if (temp_fn(self.context, self.index, _ADL_OVERDRIVE_TEMPERATURE_EDGE,
                            ctypes.byref(temp)) == _ADL_OK and temp.value >= 0):
                    d.temp = temp.value // 1000
            except (OSError, AttributeError):
                pass
        perf_fn = self._optional("ADL2_OverdriveN_PerformanceStatus_Get",
                                 [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_OdnPerformanceStatus)])
        if perf_fn is not None:
            perf = _OdnPerformanceStatus()
            try:
                if perf_fn(self.context, self.index, ctypes.byref(perf)) == _ADL_OK:
                    # Clocks are in 10 kHz units; a negative value is unsupported.
                    if perf.iCoreClock >= 0:
                        d.gfx_clock = perf.iCoreClock // 100
                    if perf.iMemoryClock >= 0:
                        d.mem_clock = perf.iMemoryClock // 100
                    if 0 <= perf.iGPUActivityPercent <= 100:
                        d.util_gpu = perf.iGPUActivityPercent
                    if perf.iCurrentBusLanes > 0:
                        d.pcie_width = perf.iCurrentBusLanes
            except (OSError, AttributeError):
                pass
        fan_fn = self._optional("ADL2_OverdriveN_FanControl_Get",
                                [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_OdnFanControl)])
        if fan_fn is not None:
            fan = _OdnFanControl()
            try:
                if fan_fn(self.context, self.index, ctypes.byref(fan)) == _ADL_OK:
                    if (fan.iFanControlMode == _ADL_FAN_SPEED_MODE_PERCENT
                            and 0 <= fan.iCurrentFanSpeed <= 100):
                        d.fan = fan.iCurrentFanSpeed
            except (OSError, AttributeError):
                pass
        if version.value >= _ADL_OVERDRIVE_VERSION_6:
            power_fn = self._optional("ADL2_Overdrive6_CurrentPower_Get",
                                      [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                       ctypes.POINTER(ctypes.c_int)])
            if power_fn is not None:
                power = ctypes.c_int()
                try:
                    if (power_fn(self.context, self.index, _ODN_GPU_TOTAL_POWER,
                                 ctypes.byref(power)) == _ADL_OK and power.value >= 0):
                        d.power_w = power.value / 256
                        d.power_kind = "total"
                except (OSError, AttributeError):
                    pass
        if (d.temp is None and d.gfx_clock is None and d.mem_clock is None and d.util_gpu is None
                and d.fan is None and d.power_w is None):
            return None
        return d

    def close(self):
        self.index = None
        if self.dll is not None and self.context.value:
            context = self.context
            self.context = ctypes.c_void_p()
            self.dll.ADL2_Main_Control_Destroy(context)
