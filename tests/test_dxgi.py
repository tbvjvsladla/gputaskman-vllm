import contextlib
import ctypes
import io
import sys
import unittest
from unittest.mock import Mock, patch

from rich.console import Console

from gputaskman import dxgi
from gputaskman.app import GpuTaskManager
from gputaskman.cli import main
from gputaskman.collector import Collector, ordered_adapters, select_adapter
from gputaskman.pdh import AdapterGpu, ProcGpu
from gputaskman.report import to_dict, to_text


ROOT = "ROOT\\DISPLAY\\0001"
PATH = r"\\?\ROOT#DISPLAY#0001#{5b45201d-f2f2-4f3b-85bb-30ff1f953599}"
STARDESK = "StarDesk Virtual Display Adapter"


class IdentityApiTests(unittest.TestCase):
    def setUp(self):
        dxgi._arrival_cache.clear()
        self.addCleanup(dxgi._arrival_cache.clear)
        self.user, self.setup, self.gdi = Mock(), Mock(), Mock()
        self.user.DisplayConfigGetDeviceInfo.side_effect = self.get_name
        self.setup.SetupDiCreateDeviceInfoList.return_value = 123
        self.setup.SetupDiGetClassDevsW.return_value = 456
        self.setup.SetupDiEnumDeviceInterfaces.return_value = False
        self.setup.SetupDiOpenDeviceInterfaceW.return_value = True
        self.setup.SetupDiGetDeviceInterfaceDetailW.return_value = True
        self.setup.SetupDiGetDeviceInstanceIdW.side_effect = self.get_instance
        self.setup.SetupDiGetDeviceRegistryPropertyW.side_effect = self.get_property
        self.dll = patch.object(dxgi.ctypes, "WinDLL", side_effect=self.load, create=True)
        self.dll.start()
        self.addCleanup(self.dll.stop)
        self.last_error = patch.object(dxgi.ctypes, "get_last_error", return_value=5, create=True)
        self.last_error.start()
        self.addCleanup(self.last_error.stop)

    def load(self, name, **kwargs):
        return {"user32": self.user, "setupapi": self.setup, "gdi32": self.gdi}[name]

    def get_name(self, header):
        request = ctypes.cast(header, ctypes.POINTER(dxgi._AdapterName)).contents
        self.assertEqual(request.header.kind, 4)
        self.assertEqual(request.header.size, ctypes.sizeof(dxgi._AdapterName))
        self.assertEqual(request.header.id, 0)
        self.requested_luid = ((request.header.luid.HighPart & 0xffffffff) << 32
                               | request.header.luid.LowPart)
        request.path = PATH
        return 0

    def get_instance(self, handle, info, buffer, length, required):
        buffer.value = ROOT
        return True

    def get_property(self, handle, info, prop, kind, buffer, length, required):
        self.assertEqual(prop, 12)
        buffer.value = STARDESK
        kind._obj.value = 1
        required._obj.value = (len(STARDESK) + 1) * ctypes.sizeof(ctypes.c_wchar)
        return True

    def test_exact_luid_lookup_needs_no_active_display_path(self):
        self.assertEqual(dxgi.adapter_identity(0x20452), (ROOT, STARDESK))
        self.assertEqual(self.requested_luid, 0x20452)
        self.setup.SetupDiOpenDeviceInterfaceW.assert_called_once()
        self.assertEqual(self.setup.SetupDiOpenDeviceInterfaceW.call_args.args[1], PATH)
        self.setup.SetupDiDestroyDeviceInfoList.assert_called_once_with(123)
        self.assertEqual(self.user.method_calls[0][0], "DisplayConfigGetDeviceInfo")

    def test_signed_high_luid_preserves_all_bits(self):
        dxgi.adapter_identity(0xfedcba9800020452)
        self.assertEqual(self.requested_luid, 0xfedcba9800020452)

    def test_friendly_name_falls_back_to_device_description(self):
        original = self.get_property

        def property_value(*args):
            if args[2] == 12:
                return False
            return original(*args[:2], 12, *args[3:])

        self.setup.SetupDiGetDeviceRegistryPropertyW.side_effect = property_value
        self.assertEqual(dxgi.adapter_identity(0x20452), (ROOT, STARDESK))
        self.assertEqual([c.args[2] for c in self.setup.SetupDiGetDeviceRegistryPropertyW.call_args_list], [12, 0])

    def test_missing_or_invalid_names_keep_verified_instance(self):
        for kind, size, text in ((7, 100, STARDESK), (1, 100000, STARDESK), (1, 0, STARDESK), (1, 4, " ")):
            with self.subTest(kind=kind, size=size, text=text):
                def invalid(*args):
                    args[3]._obj.value = kind
                    args[4].value = text
                    args[6]._obj.value = size
                    return True

                self.setup.SetupDiGetDeviceRegistryPropertyW.side_effect = invalid
                self.assertEqual(dxgi.adapter_identity(0x20452), (ROOT, ""))

    def test_api_failures_are_bounded_and_close_device_list(self):
        for function in ("SetupDiOpenDeviceInterfaceW", "SetupDiGetDeviceInterfaceDetailW",
                         "SetupDiGetDeviceInstanceIdW"):
            with self.subTest(function=function):
                api = getattr(self.setup, function)
                previous_effect, previous_value = api.side_effect, api.return_value
                api.side_effect, api.return_value = None, False
                self.setup.SetupDiDestroyDeviceInfoList.reset_mock()
                with self.assertRaisesRegex(OSError, "error 5"):
                    dxgi.adapter_identity(0x20452)
                self.setup.SetupDiDestroyDeviceInfoList.assert_called_once_with(123)
                api.side_effect, api.return_value = previous_effect, previous_value

    def test_displayconfig_failure_does_not_open_pnp_list(self):
        self.user.DisplayConfigGetDeviceInfo.side_effect = None
        self.user.DisplayConfigGetDeviceInfo.return_value = 87
        with self.assertRaisesRegex(OSError, "error 87"):
            dxgi.adapter_identity(0x20452)
        self.setup.SetupDiCreateDeviceInfoList.assert_not_called()

    def test_invalid_device_list_is_not_used_or_closed(self):
        self.setup.SetupDiCreateDeviceInfoList.return_value = ctypes.c_void_p(-1).value
        with self.assertRaisesRegex(OSError, "device list unavailable"):
            dxgi.adapter_identity(0x20452)
        self.setup.SetupDiOpenDeviceInterfaceW.assert_not_called()
        self.setup.SetupDiDestroyDeviceInfoList.assert_not_called()

    def test_empty_instance_is_not_accepted(self):
        self.setup.SetupDiGetDeviceInstanceIdW.side_effect = None
        with self.assertRaisesRegex(OSError, "instance is empty"):
            dxgi.adapter_identity(0x20452)

    @unittest.skipUnless(sys.platform == "win32", "Windows ABI")
    def test_windows_structure_sizes(self):
        self.assertEqual(ctypes.sizeof(dxgi._AdapterInfo), 20)
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(dxgi._EnumAdapters3), 24)
            self.assertEqual(dxgi._EnumAdapters3.adapters.offset, 16)
        self.assertEqual(ctypes.sizeof(dxgi._DeviceInfoHeader), 20)
        self.assertEqual(ctypes.sizeof(dxgi._AdapterName), 276)
        self.assertEqual(ctypes.sizeof(dxgi._OpenAdapterFromDeviceName),
                         24 if ctypes.sizeof(ctypes.c_void_p) == 8 else 16)
        size = 32 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
        self.assertEqual(ctypes.sizeof(dxgi._DeviceInterface), size)
        self.assertEqual(ctypes.sizeof(dxgi._DeviceInfo), size)

    def _configure_arrival_fallback(self, entries):
        closed_handles = []
        self.user.DisplayConfigGetDeviceInfo.side_effect = self._empty_displayconfig_path

        def enum_iface(devices, dev_info, guid, index, iface):
            return index < len(entries)

        def get_detail(devices, iface, detail, size, required, info):
            idx = self._enum_index
            path, _, _, _ = entries[idx]
            encoded = (path + "\0").encode("utf-16-le")
            ctypes.memmove(ctypes.addressof(detail) + 4, encoded, len(encoded))
            info._obj.instance = idx + 10
            return True

        def open_by_name(ptr):
            req = ptr._obj
            for idx, (path, status, luid, handle) in enumerate(entries):
                if req.device_name == path:
                    if status == 0:
                        req.handle = handle
                        req.luid = dxgi._LUID(luid & 0xffffffff, ctypes.c_int32(luid >> 32).value)
                    return status
            return 1

        def close_handle(ptr):
            closed_handles.append(ptr._obj.value)
            return 0

        self._enum_index = 0

        def enum_tracked(devices, dev_info, guid, index, iface):
            if index < len(entries):
                self._enum_index = index
                return True
            return False

        self.setup.SetupDiEnumDeviceInterfaces.side_effect = enum_tracked
        self.setup.SetupDiGetDeviceInterfaceDetailW.side_effect = get_detail
        self.gdi.D3DKMTOpenAdapterFromDeviceName.side_effect = open_by_name
        self.gdi.D3DKMTCloseAdapter.side_effect = close_handle
        return closed_handles

    def _empty_displayconfig_path(self, header):
        request = ctypes.cast(header, ctypes.POINTER(dxgi._AdapterName)).contents
        request.path = ""
        return 0

    def test_display_arrival_fallback_resolves_render_only_luid(self):
        target_luid = 0xfedcba9800020452
        entries = [
            (r"\\?\pci#other#{1ca05180}", 0, 0x1111, 701),
            (r"\\?\pci#dgpu#{1ca05180}", 0, target_luid, 702),
        ]
        closed = self._configure_arrival_fallback(entries)
        dgpu_inst = r"PCI\VEN_10DE&DEV_1FB9&SUBSYS_097D1028\4&123456"
        self.setup.SetupDiGetDeviceInstanceIdW.side_effect = (
            lambda handle, info, buf, length, req: setattr(buf, "value", dgpu_inst) or True
        )
        self.assertEqual(dxgi.adapter_identity(target_luid), (dgpu_inst, STARDESK))
        self.assertEqual(closed, [701, 702])
        self.setup.SetupDiDestroyDeviceInfoList.assert_called_once_with(456)
        self.setup.SetupDiCreateDeviceInfoList.assert_not_called()

    def test_displayconfig_error_and_fallback_miss_raise_original_error(self):
        self.user.DisplayConfigGetDeviceInfo.side_effect = None
        self.user.DisplayConfigGetDeviceInfo.return_value = 87
        entries = [(r"\\?\pci#other#{1ca05180}", 0, 0x9999, 801)]
        closed = self._configure_arrival_fallback(entries)
        # Re-override DisplayConfig to return non-zero error 87
        self.user.DisplayConfigGetDeviceInfo.side_effect = None
        self.user.DisplayConfigGetDeviceInfo.return_value = 87
        with self.assertRaisesRegex(OSError, "DisplayConfig adapter path unavailable \\(error 87\\)"):
            dxgi.adapter_identity(0x20452)
        self.assertEqual(closed, [801])
        self.setup.SetupDiDestroyDeviceInfoList.assert_called_once_with(456)

        self.setup.SetupDiGetClassDevsW.return_value = ctypes.c_void_p(-1).value
        self.setup.SetupDiDestroyDeviceInfoList.reset_mock()
        with self.assertRaisesRegex(OSError, "DisplayConfig adapter path unavailable \\(error 87\\)"):
            dxgi.adapter_identity(0x30452)
        self.setup.SetupDiDestroyDeviceInfoList.assert_not_called()

    def test_display_arrival_scan_runs_once_per_luid(self):
        target_luid = 0x20452
        self._configure_arrival_fallback([(r"\\?\pci#dgpu#{1ca05180}", 0, target_luid, 702)])

        def calls():
            return (self.setup.SetupDiGetClassDevsW.call_count,
                    self.setup.SetupDiEnumDeviceInterfaces.call_count,
                    self.gdi.D3DKMTOpenAdapterFromDeviceName.call_count)

        self.assertEqual(dxgi.adapter_identity(target_luid), (ROOT, STARDESK))
        after_hit = calls()
        self.assertEqual(dxgi.adapter_identity(target_luid), (ROOT, STARDESK))
        self.assertEqual(calls(), after_hit)

        with self.assertRaisesRegex(OSError, "DisplayConfig adapter path unavailable"):
            dxgi.adapter_identity(0x9999)
        after_miss = calls()
        self.assertEqual(after_miss[0], after_hit[0] + 1)  # a different LUID still scans
        with self.assertRaisesRegex(OSError, "DisplayConfig adapter path unavailable"):
            dxgi.adapter_identity(0x9999)
        self.assertEqual(calls(), after_miss)

    def test_display_arrival_empty_instance_raises_and_closes_handles(self):
        entries = [(r"\\?\pci#dgpu#{1ca05180}", 0, 0x20452, 901)]
        closed = self._configure_arrival_fallback(entries)
        self.setup.SetupDiGetDeviceInstanceIdW.side_effect = None
        with self.assertRaisesRegex(OSError, "instance is empty"):
            dxgi.adapter_identity(0x20452)
        self.assertEqual(closed, [901])
        self.setup.SetupDiDestroyDeviceInfoList.assert_called_once_with(456)


class ComputeAdapterTests(unittest.TestCase):
    def probe(self, entries, fail=None, fail_kind=None):
        closed = []

        def enum(ptr):
            request = ptr._obj
            self.assertEqual(request.filter, 1)
            if not request.adapters:
                request.count = len(entries)
                return 0
            for i, (luid, _, _) in enumerate(entries):
                request.adapters[i] = dxgi._AdapterInfo(i + 1, dxgi._LUID(luid, -1))
            return 0

        def query(ptr):
            q = ptr._obj
            _, compute, bus = entries[q.handle - 1]
            if q.handle == fail and fail_kind is None:
                raise OSError()
            if q.handle == fail and q.kind == fail_kind:
                return 1
            if q.kind == 15:
                ctypes.c_uint.from_address(q.data).value = int(compute) << 11
            else:
                self.assertEqual(q.kind, 6)
                dxgi._AdapterAddress.from_address(q.data).bus = bus
            return 0

        gdi = Mock(D3DKMTEnumAdapters3=enum, D3DKMTQueryAdapterInfo=query,
                   D3DKMTCloseAdapter=lambda ptr: closed.append(ptr._obj.value))
        with patch.object(ctypes, "WinDLL", return_value=gdi, create=True):
            result = dxgi.compute_luids()
        self.assertEqual(closed, list(range(1, len(entries) + 1)))
        return result

    def test_compute_only_and_unique_in_both_directions(self):
        result, incomplete = self.probe([(1, False, 0x401), (2, True, 0x906), (3, True, 6),
                                         (4, True, 6), (5, True, 7), (5, True, 8)])
        self.assertFalse(incomplete)
        self.assertEqual(result, {(9, (6, 0, 0)): 0xffffffff00000002,
                                  (0, (6, 0, 0)): None, (0, (7, 0, 0)): None, (0, (8, 0, 0)): None})

    def test_partial_query_keeps_other_matches_and_releases_all_handles(self):
        entries = [(1, True, 0x401), (2, True, 0x906)]
        for kind in (None, 15, 6):
            with self.subTest(kind=kind):
                result = self.probe(entries, fail=1, fail_kind=kind)
                self.assertEqual(result, ({(9, (6, 0, 0)): 0xffffffff00000002}, True))
        # A failed address query does not make a duplicate LUID unique.
        entries[0] = (2, True, 0x401)
        self.assertEqual(self.probe(entries, fail=1, fail_kind=6), ({(9, (6, 0, 0)): None}, True))

    def test_missing_api_is_distinct_from_a_successful_empty_scan(self):
        with patch.object(ctypes, "WinDLL", return_value=object(), create=True):
            self.assertEqual(dxgi.compute_luids(), ({}, True))
        self.assertEqual(self.probe([]), ({}, False))
        self.assertEqual(self.probe([(2, False, 6)]), ({}, False))


class AdapterIdentityTests(unittest.TestCase):
    def adapter(self, luid=0x20452, vendor=0x8086):
        return dxgi.Adapter(luid, "Intel(R) UHD Graphics 630", vendor, 128 << 20, 8 << 30, False)

    def identify(self, adapter, instance=ROOT, name=STARDESK):
        with patch.object(dxgi, "adapter_identity", return_value=(instance, name)):
            dxgi._identify_adapter(adapter)
        return adapter

    def test_root_name_comes_from_exact_pnp_identity_not_dxgi_vendor(self):
        for vendor in (0x8086, 0x10de, 0x1002, 0):
            with self.subTest(vendor=vendor):
                a = self.identify(self.adapter(vendor=vendor))
                self.assertEqual(a.name, STARDESK)
                self.assertEqual(a.vendor_id, vendor)
                self.assertEqual(a.vendor, "ROOT display adapter")
                self.assertEqual(a.device_instance_id, ROOT)

    def test_physical_name_and_vendor_are_unchanged(self):
        a = self.identify(self.adapter(0x1295f), "PCI\\VEN_8086&DEV_3E9B\\123", "Generic PnP description")
        self.assertEqual(a.name, "Intel(R) UHD Graphics 630")
        self.assertEqual(a.vendor, "Intel")
        self.assertFalse(a.root_display)

    def test_root_instance_not_duplicate_name_proves_root_display(self):
        for instance, root in (("root\\display\\0001", True), ("ROOT\\DISPLAYOTHER\\0001", False),
                               ("PCI\\VEN_8086\\0001", False), ("", False)):
            with self.subTest(instance=instance):
                a = self.identify(self.adapter(), instance)
                self.assertEqual(a.root_display, root)
                self.assertEqual(a.name, STARDESK if root else "Intel(R) UHD Graphics 630")

    def test_missing_pnp_name_has_explicit_root_label_and_reason(self):
        a = self.identify(self.adapter(), name="")
        self.assertEqual(a.name, f"ROOT display adapter ({ROOT})")
        self.assertIn("name unavailable", a.identity_status)
        self.assertEqual(a.vendor, "ROOT display adapter")

    def test_probe_failure_preserves_dxgi_and_explains_uncertainty(self):
        for error in (OSError("access denied"), AttributeError("API missing")):
            with self.subTest(error=error), patch.object(dxgi, "adapter_identity", side_effect=error):
                a = self.adapter()
                dxgi._identify_adapter(a)
                self.assertEqual(a.name, "Intel(R) UHD Graphics 630")
                self.assertEqual(a.device_instance_id, "")
                self.assertIn(str(error), a.identity_status)
                self.assertIn("DXGI-reported", a.identity_status)

    def test_list_explains_failed_identity_lookup(self):
        a = self.adapter()
        a.identity_status = "Windows PnP identity unavailable; name and vendor are DXGI-reported."
        output = io.StringIO()
        with patch("sys.argv", ["gputaskman", "--list-gpus"]), patch("gputaskman.cli._check_platform"), \
                patch("gputaskman.collector.enumerate_adapters", return_value=[a]), \
                contextlib.redirect_stdout(output):
            main()
        self.assertIn(a.name, output.getvalue())
        self.assertIn(a.identity_status, output.getvalue())

    def test_enumeration_hides_root_display_and_does_not_query_its_pci_location(self):
        # #238: a ROOT\DISPLAY adapter is a virtual display with no memory or engines of its own.
        luids = [0x142f1, 0x1295f, 0x20452]

        def enum(factory, index, out):
            if index == len(luids):
                return 0x887a0002
            out._obj.value = index + 10
            return 0

        def description(adapter, desc):
            index = adapter.value - 10
            desc._obj.Description = "NVIDIA Quadro P620" if index == 0 else "Intel(R) UHD Graphics 630"
            desc._obj.AdapterLuid.LowPart = luids[index]
            desc._obj.VendorId = 0x10de if index == 0 else 0x8086
            desc._obj.DedicatedVideoMemory = 128 << 20
            return 0

        def vcall(obj, index, *types):
            return {12: enum, 10: description, 2: lambda obj: None}[index]

        def identity(luid):
            return (ROOT, STARDESK) if luid == 0x20452 else ("PCI\\physical", "PnP name")

        api = Mock()
        api.CreateDXGIFactory1.return_value = 0
        with patch.object(dxgi.ctypes, "WinDLL", return_value=api, create=True), \
                patch.object(dxgi, "_vcall", side_effect=vcall), \
                patch.object(dxgi, "adapter_identity", side_effect=identity), \
                patch.object(dxgi, "adapter_pci_address", return_value=(1, 0, 0)) as pci:
            found = dxgi.enumerate_adapters(strict=True)
        adapters = ordered_adapters(found)
        self.assertEqual([a.luid for a in adapters], luids[:2])
        self.assertEqual([a.name for a in adapters], ["NVIDIA Quadro P620", "Intel(R) UHD Graphics 630"])
        self.assertTrue(found[2].software)
        self.assertIsNone(found[2].pci_address)
        self.assertEqual([call.args[0] for call in pci.call_args_list], luids[:2])
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["gputaskman", "--list-gpus"]), patch("gputaskman.cli._check_platform"), \
                patch("gputaskman.collector.enumerate_adapters", return_value=found), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            main()
        self.assertNotIn(STARDESK, out.getvalue())
        self.assertIn(f"Hidden (virtual display, no GPU to monitor): {STARDESK}", err.getvalue())
        self.assertNotIn("software rendering", err.getvalue())

    def test_basic_render_stand_ins_are_hidden_with_a_reason(self):
        # The reporter's machine (#133): two RTX 3090s plus two Basic Render adapters without the software flag.
        rows = [("NVIDIA GeForce RTX 3090", 0x10de, 0x2204, 0, 24 << 30),
                (dxgi.BASIC_RENDER, 0x1414, 0x8c, 0, 0),
                (dxgi.BASIC_RENDER, 0x1414, 0x8c, 2, 0),  # the always-present WARP adapter
                (dxgi.BASIC_RENDER, 0x1234, 0x1, 0, 0),
                ("Microsoft Hyper-V Video", 0x1414, 0x5353, 0, 0)]

        def enum(factory, index, out):
            if index == len(rows):
                return 0x887a0002
            out._obj.value = index + 10
            return 0

        def description(adapter, desc):
            name, vendor, device, flags, vram = rows[adapter.value - 10]
            desc._obj.Description, desc._obj.VendorId, desc._obj.DeviceId = name, vendor, device
            desc._obj.Flags, desc._obj.DedicatedVideoMemory = flags, vram
            desc._obj.AdapterLuid.LowPart = adapter.value
            return 0

        api = Mock()
        api.CreateDXGIFactory1.return_value = 0
        with patch.object(dxgi.ctypes, "WinDLL", return_value=api, create=True), \
                patch.object(dxgi, "_vcall", side_effect=lambda obj, index, *types: {
                    12: enum, 10: description, 2: lambda obj: None}[index]), \
                patch.object(dxgi, "adapter_identity", return_value=("PCI\\x", "")), \
                patch.object(dxgi, "adapter_pci_address", return_value=None):
            found = dxgi.enumerate_adapters(strict=True)
        self.assertEqual([a.software for a in found], [False, True, True, True, False])
        self.assertEqual([a.name for a in ordered_adapters(found)],
                         ["NVIDIA GeForce RTX 3090", "Microsoft Hyper-V Video"])
        for listed, hint in ((found, False), ([a for a in found if a.software], True)):
            with self.subTest(hint=hint):
                out, err = io.StringIO(), io.StringIO()
                with patch("sys.argv", ["gputaskman", "--list-gpus"]), patch("gputaskman.cli._check_platform"), \
                        patch("gputaskman.collector.enumerate_adapters", return_value=listed), \
                        contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    main()
                self.assertNotIn(dxgi.BASIC_RENDER, out.getvalue())
                self.assertIn(f"Hidden (software rendering, no GPU to monitor): {dxgi.BASIC_RENDER}", err.getvalue())
                self.assertEqual("No hardware GPU found" in err.getvalue(), hint)

    def test_unmatched_report_stays_unknown_in_json_text_and_tui(self):
        c = Collector.__new__(Collector)
        c.adapter = self.identify(self.adapter())
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {0x1295f: {4: ProcGpu(dedicated=1024, engines={"compute": 10})}},
            {0x1295f: AdapterGpu(dedicated=1024, shared=0)})
        c.inspector, c.prober = Mock(), Mock()
        for reason in ("", "Windows PnP name unavailable"):
            with self.subTest(reason=reason), patch("gputaskman.collector.BACKEND", "wddm"):
                c.adapter.identity_status = reason
                s = c.sample()
                data = to_dict(s)
                self.assertEqual(data["gpu"], STARDESK)
                self.assertEqual(data["adapter"]["device_instance_id"], ROOT)
                for key in ("vram_used", "shared_used", "attributed"):
                    self.assertIsNone(data[key])
                self.assertFalse(data["counter_adapter_matched"])
                self.assertEqual(data["processes"], [])
                self.assertIn("could not be matched", data["counter_status"])
                self.assertIn(reason, data["counter_status"])
                self.assertIn(STARDESK, to_text(s))
                output = io.StringIO()
                Console(file=output, width=200).print(GpuTaskManager().render_device(s))
                self.assertIn(STARDESK, output.getvalue())
                self.assertIn(reason, output.getvalue())


class AdapterDriverVersionTests(unittest.TestCase):
    def test_reads_version_from_the_exact_device_driver_key(self):
        registry = Mock()
        device, driver = Mock(), Mock()
        registry.OpenKey.side_effect = [contextlib.nullcontext(device), contextlib.nullcontext(driver)]
        registry.HKEY_LOCAL_MACHINE = "HKLM"
        registry.QueryValueEx.side_effect = [(r"{4d36e968-e325-11ce-bfc1-08002be10318}\0002", 1),
                                             ("32.0.163.2", 1)]
        with patch.dict(sys.modules, {"winreg": registry}):
            version = dxgi.adapter_driver_version("PCI\\VEN_4D4F&DEV_1234\\DEVICE")

        self.assertEqual(version, "32.0.163.2")
        self.assertEqual(registry.OpenKey.call_args_list[0].args[1],
                         r"SYSTEM\CurrentControlSet\Enum\PCI\VEN_4D4F&DEV_1234\DEVICE")
        self.assertEqual(registry.OpenKey.call_args_list[1].args[1],
                         r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0002")

    def test_unavailable_registry_values_remain_unknown(self):
        registry = Mock()
        registry.HKEY_LOCAL_MACHINE = "HKLM"
        registry.OpenKey.side_effect = OSError("not available")
        with patch.dict(sys.modules, {"winreg": registry}):
            self.assertEqual(dxgi.adapter_driver_version("PCI\\VEN_4D4F&DEV_1234\\DEVICE"), "")
        self.assertEqual(dxgi.adapter_driver_version(""), "")
