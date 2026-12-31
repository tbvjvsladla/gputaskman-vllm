"""Enumerate GPU adapters via DXGI so performance-counter LUIDs map to real GPU names."""

from __future__ import annotations

import ctypes
from collections import Counter
from ctypes import wintypes
from dataclasses import dataclass


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class _DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", wintypes.UINT),
        ("DeviceId", wintypes.UINT),
        ("SubSysId", wintypes.UINT),
        ("Revision", wintypes.UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", wintypes.UINT),
    ]


class _GUID(ctypes.Structure):
    _fields_ = [("d1", wintypes.DWORD), ("d2", wintypes.WORD), ("d3", wintypes.WORD), ("d4", ctypes.c_ubyte * 8)]


_IID_IDXGIFactory1 = _GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
_GUID_DISPLAY_DEVICE_ARRIVAL = _GUID(
    0x1CA05180, 0xA699, 0x450A, (ctypes.c_ubyte * 8)(0x9A, 0x0C, 0xDE, 0x4F, 0xBE, 0x3D, 0xDD, 0x89)
)
_DIGCF_PRESENT_INTERFACE = 0x12  # DIGCF_PRESENT | DIGCF_DEVICEINTERFACE
VENDOR_NVIDIA = 0x10DE
VENDOR_AMD = 0x1002
VENDOR_INTEL = 0x8086
VENDOR_QUALCOMM = 0x4D4F4351
VENDOR_HUAWEI = 0x19E5  # Ascend NPUs (telemetry via npu-smi, not DRM)
VENDOR_ARM = 0x13B5
_INTEGRATED_MAX_DEDICATED = 512 << 20
VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", VENDOR_INTEL: "Intel", VENDOR_ARM: "ARM", 0x19E5: "Ascend",
           0x1414: "Microsoft", 0x5143: "Qualcomm", VENDOR_QUALCOMM: "Qualcomm"}


@dataclass
class Adapter:
    luid: int
    name: str
    vendor_id: int
    dedicated_vram: int
    shared_system: int
    software: bool
    pci_address: tuple[int, int, int] | None = None
    device_instance_id: str = ""
    identity_status: str = ""

    @property
    def pci_location(self):
        return split_pci(self.pci_address) if self.pci_address else None

    @property
    def root_display(self) -> bool:
        return self.device_instance_id.upper().startswith("ROOT\\DISPLAY\\")

    @property
    def vendor(self) -> str:
        if self.root_display:
            return "ROOT display adapter"
        return VENDORS.get(self.vendor_id, hex(self.vendor_id))

    @property
    def integrated_gpu(self) -> bool:
        return (self.vendor_id in (VENDOR_INTEL, VENDOR_QUALCOMM)
                and self.dedicated_vram <= _INTEGRATED_MAX_DEDICATED
                and self.shared_system > self.dedicated_vram)


def adapter_driver_version(device_instance_id: str) -> str:
    """Read the installed driver version for this exact PnP adapter, or leave it unknown."""
    if not device_instance_id:
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SYSTEM\CurrentControlSet\Enum\{device_instance_id}") as device:
            driver_key, _ = winreg.QueryValueEx(device, "Driver")
        if not isinstance(driver_key, str) or not driver_key:
            return ""
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SYSTEM\CurrentControlSet\Control\Class\{driver_key}") as driver:
            version, _ = winreg.QueryValueEx(driver, "DriverVersion")
    except (ImportError, OSError):
        return ""
    return version.strip() if isinstance(version, str) else ""


def _vcall(obj: ctypes.c_void_p, index: int, restype, *argtypes):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])


class _OpenAdapter(ctypes.Structure):
    _fields_ = [("luid", _LUID), ("handle", wintypes.UINT)]


class _AdapterAddress(ctypes.Structure):
    _fields_ = [("bus", wintypes.UINT), ("device", wintypes.UINT), ("function", wintypes.UINT)]


class _QueryAdapter(ctypes.Structure):
    _fields_ = [("handle", wintypes.UINT), ("kind", wintypes.UINT),
                ("data", ctypes.c_void_p), ("size", wintypes.UINT)]


class _AdapterInfo(ctypes.Structure):
    _fields_ = [("handle", wintypes.UINT), ("luid", _LUID), ("sources", wintypes.ULONG),
                ("precise", wintypes.BOOL)]


class _EnumAdapters3(ctypes.Structure):
    _fields_ = [("filter", ctypes.c_uint64), ("count", wintypes.ULONG),
                ("adapters", ctypes.POINTER(_AdapterInfo))]


class _DeviceInfoHeader(ctypes.Structure):
    _fields_ = [("kind", wintypes.UINT), ("size", wintypes.UINT),
                ("luid", _LUID), ("id", wintypes.UINT)]


class _AdapterName(ctypes.Structure):
    _fields_ = [("header", _DeviceInfoHeader), ("path", ctypes.c_wchar * 128)]


class _DeviceInterface(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("guid", _GUID), ("flags", wintypes.DWORD),
                ("reserved", ctypes.c_size_t)]


class _DeviceInfo(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("guid", _GUID), ("instance", wintypes.DWORD),
                ("reserved", ctypes.c_size_t)]


class _OpenAdapterFromDeviceName(ctypes.Structure):
    _fields_ = [("device_name", wintypes.LPCWSTR), ("handle", wintypes.UINT), ("luid", _LUID)]


def _read_device_identity(setup, devices, info: _DeviceInfo) -> tuple[str, str]:
    instance = ctypes.create_unicode_buffer(512)
    if not setup.SetupDiGetDeviceInstanceIdW(devices, ctypes.byref(info), instance, len(instance), None):
        raise OSError(f"PnP adapter instance unavailable (error {ctypes.get_last_error()})")
    if not instance.value:
        raise OSError("PnP adapter instance is empty")
    for prop in (12, 0):  # SPDRP_FRIENDLYNAME, then SPDRP_DEVICEDESC
        text = ctypes.create_unicode_buffer(1024)
        kind, size = wintypes.DWORD(), wintypes.DWORD()
        if (setup.SetupDiGetDeviceRegistryPropertyW(
                devices, ctypes.byref(info), prop, ctypes.byref(kind), text,
                ctypes.sizeof(text), ctypes.byref(size))
                and kind.value == 1 and 2 <= size.value <= ctypes.sizeof(text)
                and text.value.strip()):
            return instance.value, text.value.strip()
    # Even when the name is missing, a ROOT display must not inherit a physical GPU's name.
    return instance.value, ""


def _configure_setupapi(setup) -> None:
    setup.SetupDiCreateDeviceInfoList.argtypes = [ctypes.POINTER(_GUID), wintypes.HWND]
    setup.SetupDiCreateDeviceInfoList.restype = wintypes.HANDLE
    setup.SetupDiGetClassDevsW.argtypes = [
        ctypes.POINTER(_GUID), wintypes.LPCWSTR, wintypes.HWND, wintypes.DWORD]
    setup.SetupDiGetClassDevsW.restype = wintypes.HANDLE
    setup.SetupDiEnumDeviceInterfaces.argtypes = [
        wintypes.HANDLE, ctypes.c_void_p, ctypes.POINTER(_GUID), wintypes.DWORD,
        ctypes.POINTER(_DeviceInterface)]
    setup.SetupDiEnumDeviceInterfaces.restype = wintypes.BOOL
    setup.SetupDiOpenDeviceInterfaceW.argtypes = [
        wintypes.HANDLE, wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(_DeviceInterface)]
    setup.SetupDiOpenDeviceInterfaceW.restype = wintypes.BOOL
    setup.SetupDiGetDeviceInterfaceDetailW.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_DeviceInterface), ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_DeviceInfo)]
    setup.SetupDiGetDeviceInterfaceDetailW.restype = wintypes.BOOL
    setup.SetupDiGetDeviceInstanceIdW.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_DeviceInfo), wintypes.LPWSTR, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD)]
    setup.SetupDiGetDeviceInstanceIdW.restype = wintypes.BOOL
    setup.SetupDiGetDeviceRegistryPropertyW.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_DeviceInfo), wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD)]
    setup.SetupDiGetDeviceRegistryPropertyW.restype = wintypes.BOOL
    setup.SetupDiDestroyDeviceInfoList.argtypes = [wintypes.HANDLE]
    setup.SetupDiDestroyDeviceInfoList.restype = wintypes.BOOL


# LUIDs change after a reboot or driver reset, so a per-process cache (misses included) is safe.
_arrival_cache: dict[int, tuple[str, str] | None] = {}


def _identity_from_display_arrival(luid: int) -> tuple[str, str] | None:
    """Fall back to GUID_DISPLAY_DEVICE_ARRIVAL when DisplayConfig has no path for this LUID.

    Scans once per LUID per process; hits and misses are cached because rediscovery runs every 5 s.
    """
    if luid not in _arrival_cache:
        _arrival_cache[luid] = _scan_display_arrival(luid)
    return _arrival_cache[luid]


def _scan_display_arrival(luid: int) -> tuple[str, str] | None:
    try:
        setup = ctypes.WinDLL("setupapi", use_last_error=True)
        gdi = ctypes.WinDLL("gdi32")
        _configure_setupapi(setup)
        gdi.D3DKMTOpenAdapterFromDeviceName.argtypes = [ctypes.POINTER(_OpenAdapterFromDeviceName)]
        gdi.D3DKMTOpenAdapterFromDeviceName.restype = wintypes.LONG
        gdi.D3DKMTCloseAdapter.argtypes = [ctypes.POINTER(wintypes.UINT)]
        gdi.D3DKMTCloseAdapter.restype = wintypes.LONG
        devices = setup.SetupDiGetClassDevsW(
            ctypes.byref(_GUID_DISPLAY_DEVICE_ARRIVAL), None, None, _DIGCF_PRESENT_INTERFACE)
    except (OSError, AttributeError):
        return None
    if devices == ctypes.c_void_p(-1).value:
        return None
    cb_size = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6
    try:
        for index in range(256):
            interface = _DeviceInterface()
            interface.size = ctypes.sizeof(interface)
            if not setup.SetupDiEnumDeviceInterfaces(
                    devices, None, ctypes.byref(_GUID_DISPLAY_DEVICE_ARRIVAL), index, ctypes.byref(interface)):
                break
            detail = ctypes.create_string_buffer(4096)
            # SP_DEVICE_INTERFACE_DETAIL_DATA_W has a packed WCHAR path but pointer-size alignment on x64.
            ctypes.cast(detail, ctypes.POINTER(wintypes.DWORD))[0] = cb_size
            info = _DeviceInfo()
            info.size = ctypes.sizeof(info)
            if not setup.SetupDiGetDeviceInterfaceDetailW(
                    devices, ctypes.byref(interface), detail, ctypes.sizeof(detail), None, ctypes.byref(info)):
                continue
            # Windows writes UTF-16LE; decode explicitly rather than with the host's wchar_t width.
            device_path = detail.raw[4:].decode("utf-16-le", "ignore").split("\0", 1)[0]
            if not device_path:
                continue
            request = _OpenAdapterFromDeviceName(device_path, 0, _LUID(0, 0))
            try:
                if gdi.D3DKMTOpenAdapterFromDeviceName(ctypes.byref(request)) != 0:
                    continue
            except (OSError, AttributeError):
                return None
            try:
                entry_luid = ((request.luid.HighPart & 0xffffffff) << 32) | request.luid.LowPart
                if entry_luid == luid:
                    return _read_device_identity(setup, devices, info)
            finally:
                if request.handle:
                    gdi.D3DKMTCloseAdapter(ctypes.byref(wintypes.UINT(request.handle)))
        return None
    finally:
        setup.SetupDiDestroyDeviceInfoList(devices)


def adapter_identity(luid: int) -> tuple[str, str]:
    """Resolve this exact LUID via DisplayConfig, falling back to GUID_DISPLAY_DEVICE_ARRIVAL.

    DisplayConfig resolves the LUID without enumerating other devices. Only when it has no path
    does a one-time per-LUID display-interface scan run (bounded to 256 interfaces, cached).
    Fixed buffers and one call per property bound the work; OS calls themselves have no timeout.
    A failed lookup leaves the DXGI description intact, with a reason supplied by the caller.

    Render-only GPUs (such as Optimus discrete GPUs without a connected display) can return an
    empty DisplayConfig path; matching GUID_DISPLAY_DEVICE_ARRIVAL interfaces by D3DKMT LUID
    still resolves the exact PnP identity.
    """
    user = ctypes.WinDLL("user32")
    get_name = user.DisplayConfigGetDeviceInfo
    get_name.argtypes = [ctypes.POINTER(_DeviceInfoHeader)]
    get_name.restype = wintypes.LONG
    name = _AdapterName()
    name.header = _DeviceInfoHeader(
        4, ctypes.sizeof(name), _LUID(luid & 0xffffffff, ctypes.c_int32(luid >> 32).value), 0)
    status = get_name(ctypes.byref(name.header))
    if status or not name.path:
        fallback = _identity_from_display_arrival(luid)
        if fallback is not None:
            return fallback
        raise OSError(f"DisplayConfig adapter path unavailable (error {status})")

    setup = ctypes.WinDLL("setupapi", use_last_error=True)
    _configure_setupapi(setup)
    devices = setup.SetupDiCreateDeviceInfoList(None, None)
    if devices == ctypes.c_void_p(-1).value:
        raise OSError(f"PnP device list unavailable (error {ctypes.get_last_error()})")
    try:
        interface = _DeviceInterface()
        interface.size = ctypes.sizeof(interface)
        if not setup.SetupDiOpenDeviceInterfaceW(devices, name.path, 0, ctypes.byref(interface)):
            raise OSError(f"PnP adapter interface unavailable (error {ctypes.get_last_error()})")
        detail = ctypes.create_string_buffer(4096)
        # SP_DEVICE_INTERFACE_DETAIL_DATA_W has a packed WCHAR path but pointer-size alignment on x64.
        ctypes.cast(detail, ctypes.POINTER(wintypes.DWORD))[0] = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6
        info = _DeviceInfo()
        info.size = ctypes.sizeof(info)
        if not setup.SetupDiGetDeviceInterfaceDetailW(
                devices, ctypes.byref(interface), detail, ctypes.sizeof(detail), None, ctypes.byref(info)):
            raise OSError(f"PnP adapter details unavailable (error {ctypes.get_last_error()})")
        return _read_device_identity(setup, devices, info)
    finally:
        setup.SetupDiDestroyDeviceInfoList(devices)


def _identify_adapter(adapter: Adapter) -> None:
    try:
        instance, name = adapter_identity(adapter.luid)
    except (OSError, AttributeError) as error:
        adapter.identity_status = f"Windows PnP identity unavailable ({error}); name and vendor are DXGI-reported."
        return
    adapter.device_instance_id = instance
    if adapter.root_display:
        adapter.name = name or f"ROOT display adapter ({instance})"
    # Keep physical DXGI names and capacity-based ordering unchanged.
    if not name:
        adapter.identity_status = "Windows PnP adapter name unavailable; device instance is known."


def split_pci(address: tuple[int, int, int]) -> tuple[int, tuple[int, int, int]]:
    """Windows ADAPTERADDRESS packs the PCI segment above the low eight bus bits on multi-domain hosts."""
    bus, device, function = address
    return bus >> 8, (bus & 0xff, device, function)


def _query_address(gdi, handle: int) -> tuple[int, int, int] | None:
    address = _AdapterAddress()
    query = _QueryAdapter(handle, 6, ctypes.addressof(address), ctypes.sizeof(address))
    if (gdi.D3DKMTQueryAdapterInfo(ctypes.byref(query)) != 0
            or address.device > 31 or address.function > 7):
        return None
    return address.bus, address.device, address.function


def compute_luids() -> tuple[dict[tuple[int, tuple[int, int, int]], int | None], bool]:
    """Compute-only PCI locations and whether the scan was incomplete. None marks an ambiguous match."""
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return {}, True  # the 32-bit KMT ABI pads pointers differently
    try:
        gdi = ctypes.WinDLL("gdi32")
        enum, close = gdi.D3DKMTEnumAdapters3, gdi.D3DKMTCloseAdapter
        request = _EnumAdapters3(1)  # D3DKMT_ENUMADAPTERS_FILTER.IncludeComputeOnly
        if enum(ctypes.byref(request)) or request.count > 256:
            return {}, True
        if not request.count:
            return {}, False
        entries = (_AdapterInfo * request.count)()
        request.adapters = entries
        if enum(ctypes.byref(request)):
            return {}, True
        found = []
        luids = Counter()
        incomplete = False
        try:
            if request.count > len(entries):
                return {}, True
            for entry in entries[:request.count]:
                luid = ((entry.luid.HighPart & 0xffffffff) << 32) | entry.luid.LowPart
                luids[luid] += 1  # even a failed address query can expose a duplicate LUID
                flags = wintypes.UINT()
                query = _QueryAdapter(entry.handle, 15, ctypes.addressof(flags), ctypes.sizeof(flags))
                try:
                    if gdi.D3DKMTQueryAdapterInfo(ctypes.byref(query)):
                        incomplete = True
                        continue
                    if not flags.value & (1 << 11):
                        continue  # KMTQAITYPE_ADAPTERTYPE.ComputeOnly
                    address = _query_address(gdi, entry.handle)
                except (OSError, AttributeError):
                    address = None
                if address is None or not luid:
                    incomplete = True
                if address is not None:
                    found.append((split_pci(address), luid))
        finally:
            for entry in entries[:request.count]:
                if entry.handle:
                    close(ctypes.byref(wintypes.UINT(entry.handle)))
        locations = Counter(pci for pci, _ in found)
        matches = {pci: luid if locations[pci] == luids[luid] == 1 else None for pci, luid in found if luid}
        return matches, incomplete
    except (OSError, AttributeError):
        return {}, True


def adapter_pci_address(luid: int) -> tuple[int, int, int] | None:
    """Obtain the WDDM adapter's raw (possibly packed) bus/device/function."""
    try:
        gdi = ctypes.WinDLL("gdi32")
        opened = _OpenAdapter(_LUID(luid & 0xffffffff, ctypes.c_int32(luid >> 32).value), 0)
        if gdi.D3DKMTOpenAdapterFromLuid(ctypes.byref(opened)) != 0:
            return None
        try:
            return _query_address(gdi, opened.handle)
        finally:
            gdi.D3DKMTCloseAdapter(ctypes.byref(wintypes.UINT(opened.handle)))
    except (OSError, AttributeError):
        return None


BASIC_RENDER = "Microsoft Basic Render Driver"


def _basic_render(desc: _DESC1) -> bool:
    """WARP, Windows' CPU rasterizer: no GPU memory or engines to show. Windows also lists it, without
    DXGI_ADAPTER_FLAG_SOFTWARE, in place of a display adapter whose driver is missing or disabled."""
    return (desc.VendorId, desc.DeviceId) == (0x1414, 0x8C) or desc.Description == BASIC_RENDER


def enumerate_adapters(*, strict: bool = False) -> list[Adapter]:
    try:
        dxgi = ctypes.WinDLL("dxgi")
    except OSError:
        if strict:
            raise
        return []
    factory = ctypes.c_void_p()
    if dxgi.CreateDXGIFactory1(ctypes.byref(_IID_IDXGIFactory1), ctypes.byref(factory)) != 0:
        if strict:
            raise OSError("DXGI adapter discovery failed")
        return []
    out: list[Adapter] = []
    try:
        enum_adapters1 = _vcall(factory, 12, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))
        i = 0
        while True:
            adapter = ctypes.c_void_p()
            status = enum_adapters1(factory, i, ctypes.byref(adapter))
            if status != 0:
                if strict and status & 0xffffffff != 0x887A0002:  # DXGI_ERROR_NOT_FOUND
                    raise OSError("DXGI adapter enumeration failed")
                break
            try:
                desc = _DESC1()
                status = _vcall(adapter, 10, ctypes.c_long, ctypes.POINTER(_DESC1))(adapter, ctypes.byref(desc))
                if status == 0:
                    luid = ((desc.AdapterLuid.HighPart & 0xffffffff) << 32) | desc.AdapterLuid.LowPart
                    found = Adapter(
                        luid=luid,
                        name=desc.Description,
                        vendor_id=desc.VendorId,
                        dedicated_vram=desc.DedicatedVideoMemory,
                        shared_system=desc.SharedSystemMemory,
                        software=bool(desc.Flags & 2) or _basic_render(desc),
                    )
                    _identify_adapter(found)
                    # A ROOT\DISPLAY adapter is a virtual display (streaming, remote desktop, extra monitors):
                    # Windows renders on a real GPU and hands it frames, so it has no memory or engines of its own.
                    found.software = found.software or found.root_display
                    if not found.root_display:
                        found.pci_address = adapter_pci_address(luid)
                    out.append(found)
                elif strict:
                    raise OSError("DXGI adapter description unavailable")
            finally:
                _vcall(adapter, 2, wintypes.ULONG)(adapter)  # Release
            i += 1
    finally:
        _vcall(factory, 2, wintypes.ULONG)(factory)
    return out
