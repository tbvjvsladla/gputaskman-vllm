"""`gputaskman --sensors`: what each GPU temperature source returned, for bug reports.

Read-only. It reuses the handles the collector already opened (AMD ADL, AMD SMI, the card's sysfs)
and records every raw reading or error, so a missing temperature can be diagnosed and the output
turned into a test fixture. It reports no paths outside sysfs, process names, or serial numbers.
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
import re

from . import __version__

CPU_SENSORS = ("k10temp", "zenpower", "coretemp")  # CPU dies that can share a GPU
AMDSMI_TYPES = ("EDGE", "HOTSPOT", "JUNCTION", "VRAM")
AMDSMI_METRICS = ("CURRENT", "CRITICAL")


def _error(error: BaseException) -> dict:
    return {"type": type(error).__name__, "errno": getattr(error, "errno", None)}


def _reading(value):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"type": "non-finite number"}
    return {"type": type(value).__name__}


def hwmon_temps(hwmon: str) -> dict:
    """Every temp* label/input/crit file in one hwmon directory, raw, with read errors kept."""
    entry: dict = {"hwmon": os.path.basename(hwmon), "units": {"temp*_input": "milli-C", "temp*_crit": "milli-C"},
                   "files": {}}
    try:
        with open(os.path.join(hwmon, "name"), encoding="utf-8", errors="replace") as f:
            entry["name"] = f.read().strip()
    except OSError as error:
        entry["name"] = None
        entry["name_error"] = _error(error)
    try:
        names = sorted(n for n in os.listdir(hwmon)
                       if re.fullmatch(r"temp\d+_(label|input|crit)", n))
    except OSError as error:
        entry["error"] = _error(error)
        return entry
    for name in names:
        try:
            with open(os.path.join(hwmon, name), encoding="utf-8", errors="replace") as f:
                entry["files"][name] = f.read().strip()
        except OSError as error:
            entry["files"][name] = {"error": _error(error)}
    return entry


def device_hwmons(device: str) -> list[dict]:
    """All hwmon directories of one DRM device (the collector reads only the first)."""
    root = os.path.join(device, "hwmon")
    try:
        return [hwmon_temps(os.path.join(root, n)) for n in sorted(os.listdir(root))]
    except OSError as error:
        return [{"error": _error(error)}]


def cpu_hwmons(root: str = "/sys/class/hwmon") -> list[dict]:
    try:
        dirs = sorted(os.listdir(root))
    except OSError as error:
        return [{"error": _error(error)}]
    found = []
    for d in dirs:
        entry = hwmon_temps(os.path.join(root, d))
        if entry.get("name") in CPU_SENSORS:
            found.append(entry)
    return found


def amdsmi_temps(amdsmi) -> dict:
    """Raw AMD SMI temperature metrics for the matched GPU: the value, or the error, per call."""
    api, handle = getattr(amdsmi, "api", None), getattr(amdsmi, "handle", None)
    if api is None or handle is None:
        return {"available": False, "has_status": bool(getattr(amdsmi, "status", ""))}
    types = getattr(api, "AmdSmiTemperatureType", None)
    metrics = getattr(api, "AmdSmiTemperatureMetric", None)
    readings = {}
    for t in AMDSMI_TYPES:
        for m in AMDSMI_METRICS:
            tv, mv = getattr(types, t, None), getattr(metrics, m, None)
            if tv is None or mv is None:
                continue
            try:
                readings[f"{t}.{m}"] = _reading(api.amdsmi_get_temp_metric(handle, tv, mv))
            except Exception as error:
                readings[f"{t}.{m}"] = {"error": _error(error)}
    return {"available": True, "unit": "C", "readings": readings}


def adl_temps(adl) -> dict:
    """Raw AMD ADL readings: every supported PMLog sensor (8 is edge, 28 is GFX) and OverdriveN."""
    if getattr(adl, "index", None) is None:
        return {"available": False}
    from .adl import _ADL_OVERDRIVE_TEMPERATURE_EDGE, _Metrics, _PMLOG_TEMPERATURE_EDGE

    out: dict = {"available": True}
    pmlog = adl._optional("ADL2_New_QueryPMLogData_Get", [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Metrics)])
    if pmlog is None:
        out["pmlog"] = {"error": "export missing"}
    else:
        metrics = _Metrics()
        metrics.size = ctypes.sizeof(metrics)
        try:
            status = pmlog(adl.context, adl.index, ctypes.byref(metrics))
            out["pmlog"] = {"status": status, "edge_sensor_index": _PMLOG_TEMPERATURE_EDGE, "edge_unit": "C",
                            "supported": {str(i): s.value for i, s in enumerate(metrics.sensors) if s.supported}}
        except (OSError, AttributeError) as error:
            out["pmlog"] = {"error": _error(error)}
    caps = adl._optional("ADL2_Overdrive_Caps", [ctypes.c_void_p, ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3)
    temp_fn = adl._optional("ADL2_OverdriveN_Temperature_Get",
                            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)])
    od: dict = {}
    if caps is not None:
        supported, enabled, version = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        try:
            od["caps_status"] = caps(adl.context, adl.index, ctypes.byref(supported),
                                     ctypes.byref(enabled), ctypes.byref(version))
            od.update(supported=supported.value, enabled=enabled.value, version=version.value)
        except (OSError, AttributeError) as error:
            od["caps_error"] = _error(error)
    if temp_fn is not None:
        temp = ctypes.c_int()
        try:
            od["edge_status"] = temp_fn(adl.context, adl.index, _ADL_OVERDRIVE_TEMPERATURE_EDGE, ctypes.byref(temp))
            od["edge_millidegrees"] = temp.value
            od["edge_unit"] = "milli-C"
        except (OSError, AttributeError) as error:
            od["edge_error"] = _error(error)
    out["overdrive_n"] = od or {"error": "exports missing"}
    return out


def report(collector) -> dict:
    """The temperature gputaskman shows for the selected GPU, next to each raw source behind it."""
    adapter = collector.adapter
    card = getattr(collector, "drm_card", None)
    snap = collector.sample()
    nv = snap.nv
    dev = re.search(r"DEV_([0-9A-F]{4})", getattr(adapter, "device_instance_id", "") or "", re.IGNORECASE)
    gpu = {"name": adapter.name if adapter else None,
           "vendor_id": f"0x{adapter.vendor_id:04x}" if adapter else None,
           "device_id": (f"0x{card.device_id:04x}" if card is not None
                         else f"0x{dev.group(1).lower()}" if dev else None),
           # Only the DRM path decides integrated for AMD; elsewhere it is unknown, not False.
           "integrated": card.integrated if card is not None else None,
           "dedicated_vram": getattr(adapter, "dedicated_vram", None),
           "shared_system": getattr(adapter, "shared_system", None)}
    if collector.backend == "drm" and nv and nv.driver_model == "radeon":
        # Legacy Radeon exposes neither counter. Adapter zeros are placeholders.
        gpu["dedicated_vram"] = gpu["shared_system"] = None
    sources: dict = {}
    if card is not None:
        sources["drm_hwmon"] = device_hwmons(card.sysfs)
    if os.path.isdir("/sys/class/hwmon"):
        sources["cpu_hwmon"] = cpu_hwmons()
    amd = adapter is not None and adapter.vendor_id == 0x1002
    if amd and getattr(collector, "amdsmi", None) is not None:
        sources["amdsmi"] = amdsmi_temps(collector.amdsmi)
    if amd and getattr(collector, "adl", None) is not None:
        sources["adl"] = adl_temps(collector.adl)
    return {
        "gputaskman": __version__,
        "os": {"system": platform.system(), "release": platform.release(),
               **({"build": platform.version()} if platform.system() == "Windows" else {})},
        "backend": collector.backend,
        "gpu": gpu,
        "driver": snap.driver,
        "shown": {"temp": nv.temp if nv else None, "unit": "C", "temp_kind": nv.temp_kind if nv else "",
                  "source": nv.source if nv else None},
        "has_status": bool(snap.counter_status),
        "sources": sources,
    }
