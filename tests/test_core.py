from __future__ import annotations

import contextlib
import dataclasses
import asyncio
import ctypes
import io
import json
import os
import stat
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, PropertyMock, patch

import psutil
from rich.console import Console
from rich.table import Table
from textual.geometry import Size
from textual.widgets import Footer, Select, Static

from gputaskman import amdsmi
from gputaskman.amdsmi import AmdSmi, _read_vram_bytes
from gputaskman.adl import Adl, _Metrics
from gputaskman.app import GpuTaskManager, explain, kind_label, spark, stacked_bar, vram_tail
from gputaskman.cli import main
from gputaskman.collector import (Collector, ProcRow, Snapshot, _is_live, _llm_wanted, select_adapter,
                                select_nv_device)
from gputaskman.drm import DrmCard
from gputaskman.dxgi import Adapter
from gputaskman.gguf import GgufInfo, merge_split, read_gguf
from gputaskman.handy import HandyEvidence, inspect_handy, _log_cache, _settings_cache
from gputaskman.host import HostSample
from gputaskman.llm import (MAX_TENSOR_OVERRIDES, LlmView, LoggedBuffer, ServerInfo, ServerProber, TensorOverride,
                            _get, api_key, buffer_tier, build_view, gb, is_gpu_device, llama_server_models,
                            lmstudio_models, log_buffer_text, offload_text, ollama_models, parse_flags,
                            parse_llama_offload, parse_load_log, probe_server, redact_cmdline)
from gputaskman.nvml import NvDevice, Nvml
from gputaskman.pdh import AdapterGpu, GpuCounters, ProcGpu
from gputaskman.procinfo import (AI_KINDS, AMBIGUOUS_EXTS, MODEL_EXTS, PATH_ARG_CANDIDATES, PATH_ARG_TOKENS,
                                MappedModel, ProcDetail, ProcInspector, _is_model_file, _match_runtimes,
                                _models_from_cmdline, _models_from_path_args, classify, file_key, installed_models,
                                make_model)
from gputaskman.report import to_dict, to_text
from gputaskman.stores import ollama_names, store_name
from gputaskman.tcc import TccAdapter
from tools.capture_screenshots import for_publication
from test_gguf import LLM_META, gguf_model, split_meta


def native(path: str) -> str:
    """Windows-style test paths as native paths, so path logic is exercised the same way on Linux."""
    return path if os.sep == "\\" else "/" + path.split(":", 1)[-1].lstrip("\\").replace("\\", "/")

GiB = 1 << 30
MiB = 1 << 20


def snapshot() -> Snapshot:
    return Snapshot(
        taken=1, adapter=None, adapters=[], nv=None, driver="", cuda="",
        vram_total=16 * GiB, vram_used=10 * GiB, shared_used=GiB,
        procs=[
            ProcRow(10, "llama-server.exe", "LLM",
                    ProcGpu(dedicated=8 * GiB, shared=GiB, committed=9 * GiB),
                    ProcDetail(10, "llama-server.exe", cmdline=["server.exe", "--api-key", "private-test-value"]),
                    LlmView(server=ServerInfo("llama-server", "http://127.0.0.1:8080"))),
            ProcRow(20, "dwm.exe", "compositor",
                    ProcGpu(dedicated=2 * GiB, committed=3 * GiB),
                    ProcDetail(20, "dwm.exe")),
        ],
    )


class CliTests(unittest.TestCase):
    def test_wsl_list_gpus_explains_missing_stack_without_installing(self):
        output, errors = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["gputaskman", "--list-gpus"]), \
                patch("gputaskman.collector.BACKEND", "wsl"), \
                patch("gputaskman.collector.enumerate_adapters", return_value=[]), \
                patch("gputaskman.tcc.tcc_discovery_status", return_value=""), \
                patch("subprocess.Popen") as popen, \
                patch.object(amdsmi, "_discovery_status", ""), \
                patch.object(amdsmi.importlib, "import_module", side_effect=ImportError("amdsmi missing")), \
                patch.object(amdsmi.os.path, "isdir", return_value=False), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            self.assertIsNone(amdsmi._import_amdsmi())
            main()
            popen.assert_not_called()
        self.assertEqual(output.getvalue(), "")
        self.assertIn("amdsmi missing", errors.getvalue())
        self.assertIn("rocdxg-amd-smi-lib", errors.getvalue())
        self.assertIn("rocdxg-roct", errors.getvalue())
        self.assertIn("never installs", errors.getvalue())

    def test_invalid_options_fail_before_collecting(self):
        for args in (["--gpu", "-1"], ["-i", "0"], ["-i", "-1"],
                     ["-i", "nan"], ["-i", "inf"]):
            with self.subTest(args=args), patch("sys.argv", ["gputaskman", *args]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_help_needs_no_gpu(self):
        output = io.StringIO()
        with patch("sys.argv", ["gputaskman", "--help"]), contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 0)
        self.assertIn("implies --once", output.getvalue())

    def test_version_prints_installed_version_without_a_gpu(self):
        from importlib.metadata import PackageNotFoundError, version
        output = io.StringIO()
        with patch("sys.argv", ["gputaskman", "--version"]), patch("gputaskman.cli._check_platform") as check, \
                contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 0)
        expected = None
        for dist_name in ("gputaskman-vllm", "gputaskman"):
            try:
                expected = version(dist_name)
                break
            except PackageNotFoundError:
                continue
        self.assertIsNotNone(expected)
        self.assertEqual(output.getvalue().strip(), f"gputaskman {expected}")
        check.assert_not_called()

    def test_json_implies_once(self):
        output = io.StringIO()
        with patch("sys.argv", ["gputaskman", "--json"]), patch("gputaskman.cli.time.sleep"):
            with patch("gputaskman.collector.Collector") as collector, contextlib.redirect_stdout(output):
                collector.return_value.sample.return_value = snapshot()
                main()
                collector.return_value.close.assert_called_once()
        self.assertEqual(len(json.loads(output.getvalue())["processes"]), 2)

    def test_wsl_json_timeout_reports_unknown_attribution(self):
        output = io.StringIO()
        snap = snapshot()
        snap.backend, snap.host_status, snap.procs = "wsl", "starting", []
        with patch("sys.argv", ["gputaskman", "--once", "--json", "--no-system"]), \
                patch("gputaskman.cli.time.sleep"), \
                patch("gputaskman.collector.Collector") as collector, contextlib.redirect_stdout(output):
            collector.return_value.host.wait.return_value = False
            collector.return_value.sample.return_value = snap
            main()
            collector.return_value.host.wait.assert_called_once_with(15.0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["host_status"], "starting")
        self.assertIsNone(data["attributed"])
        self.assertEqual(data["processes"], [])

    def test_snapshot_failure_closes_collector(self):
        with patch("sys.argv", ["gputaskman", "--once"]), patch("gputaskman.cli.time.sleep"):
            with patch("gputaskman.collector.Collector") as collector:
                collector.return_value.sample.side_effect = OSError("counter unavailable")
                with self.assertRaisesRegex(OSError, "counter unavailable"):
                    main()
                collector.return_value.close.assert_called_once()

    def test_piped_text_output_survives_names_the_code_page_cannot_hold(self):
        # On Windows a pipe or a file gets the ANSI code page, which can't hold every process name or path.
        snap = snapshot()
        snap.procs[1].name = "\u5fae\u4fe1.exe"
        with tempfile.TemporaryDirectory() as folder:
            paths = [os.path.join(folder, name) for name in ("before.json", "after.json")]
            for path, procs in zip(paths, ([], snap.procs)):
                with open(path, "w", encoding="utf-8") as file:
                    json.dump(to_dict(dataclasses.replace(snap, procs=procs)), file)
            for args in (["--once", "--no-system"], ["diff", *paths]):
                raw = io.BytesIO()
                output = io.TextIOWrapper(raw, encoding="cp1252")
                with self.subTest(command=args[0]), patch("sys.argv", ["gputaskman", *args]), \
                        patch("gputaskman.cli.time.sleep"), patch("gputaskman.collector.Collector") as collector, \
                        contextlib.redirect_stdout(output):
                    collector.return_value.sample.return_value = snap
                    main()
                    output.flush()
                    self.assertIn(rb"\u5fae\u4fe1.exe", raw.getvalue())
                    self.assertIn(b"llama-server.exe", raw.getvalue())

    def test_out_of_range_gpu_is_rejected(self):
        adapter = Adapter(1, "NVIDIA GPU", 0x10DE, 16 * GiB, 0, False)
        output = io.StringIO()
        with patch("sys.argv", ["gputaskman", "--gpu", "1", "--json"]), \
                patch("gputaskman.collector.enumerate_adapters", return_value=[adapter]), \
                patch("gputaskman.collector.Collector") as collector, contextlib.redirect_stderr(output):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("out of range", output.getvalue())
        collector.assert_not_called()


class DeviceSelectionTests(unittest.TestCase):
    def test_adl_empty_or_failed_sample_allows_fallback(self):
        provider = Adl.__new__(Adl)
        provider.context, provider.index = ctypes.c_void_p(1), 4
        provider.dll = SimpleNamespace(ADL2_New_QueryPMLogData_Get=lambda *args: 0,
                                       ADL2_Main_Control_Destroy=lambda context: None)
        self.assertIsNone(provider.sample())
        provider.dll.ADL2_New_QueryPMLogData_Get = lambda *args: -1
        self.assertIsNone(provider.sample())
        provider.close()
        provider.close()
        self.assertIsNone(provider.sample())

    def test_shared_listen_port_is_not_used_for_server_attribution(self):
        inspector = ProcInspector()
        inspector._ports = {1: [9090, 9091], 2: [9090]}
        with patch.object(inspector, "_refresh_ports"):
            self.assertEqual(inspector.exclusive_ports(1), [9091])
            self.assertEqual(inspector.exclusive_ports(2), [])

    def test_adl_uses_only_supported_sensors_and_reports_board_power(self):
        def read(_context, _index, pointer):
            sensors = ctypes.cast(pointer, ctypes.POINTER(_Metrics)).contents.sensors
            for index, value in ((1, 2500), (8, 55), (19, 0), (73, 120)):
                sensors[index].supported, sensors[index].value = 1, value
            return 0

        provider = Adl.__new__(Adl)
        provider.context, provider.index = ctypes.c_void_p(1), 4
        provider.dll = SimpleNamespace(ADL2_New_QueryPMLogData_Get=read)
        sample = provider.sample()
        self.assertEqual((sample.gfx_clock, sample.temp, sample.util_gpu), (2500, 55, 0))
        self.assertEqual((sample.power_w, sample.power_kind), (120, "board"))
        self.assertIsNone(sample.mem_clock)
        self.assertIsNone(sample.util_mem)

    def test_amdsmi_matches_pci_and_handles_partial_metrics(self):
        amd = Adapter(1, "AMD", 0x1002, 16 * GiB, 0, False, (10, 0, 0))
        closed = []
        api = SimpleNamespace(
            amdsmi_init=lambda: None, amdsmi_shut_down=lambda: closed.append(True),
            amdsmi_get_processor_handles=lambda: ["other", "target"],
            amdsmi_get_gpu_device_bdf=lambda h: "0000:0a:00.0" if h == "target" else "0000:0b:00.0",
            amdsmi_get_gpu_driver_info=lambda h: {"driver_version": "test"},
            amdsmi_get_gpu_activity=lambda h: {"gfx_activity": 0},
            amdsmi_get_power_info=lambda h: {"socket_power": 42, "power_limit": "N/A"},
            AmdSmiTemperatureType=SimpleNamespace(EDGE=1),
            AmdSmiTemperatureMetric=SimpleNamespace(CURRENT=2),
            amdsmi_get_temp_metric=lambda *args: 47,  # AMD SMI reports degrees Celsius
        )
        provider = AmdSmi(amd, [amd], api)
        sample = provider.sample()
        self.assertEqual((sample.source, sample.util_gpu, sample.temp, sample.power_w), ("AMD SMI", 0, 47, 42))
        self.assertIsNone(sample.power_limit_w)
        self.assertIsNone(sample.util_mem)
        provider.close()
        provider.close()
        self.assertEqual(closed, [True])
        self.assertIsNone(provider.sample())

    def test_amdsmi_rejects_ambiguous_and_nonzero_domain(self):
        amd = Adapter(1, "AMD", 0x1002, 16 * GiB, 0, False, (10, 0, 0))
        other = Adapter(2, "AMD", 0x1002, 16 * GiB, 0, False, (10, 0, 0))
        api = SimpleNamespace(amdsmi_init=lambda: None, amdsmi_shut_down=lambda: None,
                              amdsmi_get_processor_handles=lambda: [1],
                              amdsmi_get_gpu_device_bdf=lambda h: "0001:0a:00.0")
        self.assertIsNone(AmdSmi(amd, [amd, other], api).sample())
        provider = AmdSmi(amd, [amd], api)
        self.assertIsNone(provider.sample())
        provider.close()

    @patch("gputaskman.amdsmi.sys.platform", "linux")
    def test_amdsmi_prefers_memory_usage_over_uninitialized_rocm_wsl_vram_usage(self):
        amd = Adapter(1, "AMD Radeon RX 7900 XTX", 0x1002, 24 * GiB, 0, False, (3, 0, 0))
        api = SimpleNamespace(
            amdsmi_init=lambda: None, amdsmi_shut_down=lambda: None,
            amdsmi_get_processor_handles=lambda: ["h0"],
            amdsmi_get_gpu_device_bdf=lambda h: "0000:03:00.0",
            amdsmi_get_gpu_driver_info=lambda h: {"driver_version": "26.20.15.07"},
            AmdSmiMemoryType=SimpleNamespace(VRAM=1),
            amdsmi_get_gpu_memory_total=lambda h, t: 24 * GiB,
            amdsmi_get_gpu_memory_usage=lambda h, t: 4 * GiB,
            amdsmi_get_gpu_vram_usage=lambda h: {"vram_total": 24576, "vram_used": 446623},
            amdsmi_get_gpu_activity=lambda h: {"gfx_activity": 21, "umc_activity": 0},
            amdsmi_get_power_info=lambda h: {"socket_power": "N/A", "power_limit": 0},
            amdsmi_get_gpu_metrics_info=lambda h: {"current_socket_power": 38, "average_socket_power": 11},
            amdsmi_get_power_cap_info=lambda h, i: {"power_cap": 430_000_000},
        )
        provider = AmdSmi(amd, [amd], api)
        sample = provider.sample()
        self.assertEqual((sample.mem_total, sample.mem_used), (24 * GiB, 4 * GiB))
        self.assertEqual((sample.power_w, sample.power_limit_w, sample.power_kind), (38, 430.0, "socket"))
        provider.close()

    def test_amdsmi_unreliable_vram_fallback_requires_a_total(self):
        for total, used, expected in ((None, 435000, (None, None)),
                                      (24576, 435000, (24 * GiB, None)),
                                      (24576, 4096, (24 * GiB, 4 * GiB)),
                                      (24576, 0, (24 * GiB, 0))):
            api = SimpleNamespace(
                amdsmi_get_gpu_vram_usage=lambda h: {"vram_total": total, "vram_used": used})
            with self.subTest(total=total, used=used):
                self.assertEqual(_read_vram_bytes(api, "gpu"), expected)

    def test_amdsmi_rechecks_usage_against_a_fallback_total(self):
        api = SimpleNamespace(
            AmdSmiMemoryType=SimpleNamespace(VRAM=1),
            amdsmi_get_gpu_memory_total=lambda h, t: 0,
            amdsmi_get_gpu_memory_usage=lambda h, t: 400 * GiB,
            amdsmi_get_gpu_vram_usage=lambda h: {"vram_total": 24576, "vram_used": 4096})
        self.assertEqual(_read_vram_bytes(api, "gpu"), (24 * GiB, None))

    def test_wsl_never_uses_uninitialized_fallback_even_if_it_looks_plausible(self):
        api = SimpleNamespace(
            AmdSmiMemoryType=SimpleNamespace(VRAM=1),
            amdsmi_get_gpu_memory_total=lambda h, t: 512 * MiB,
            amdsmi_get_gpu_memory_usage=Mock(return_value=540 * MiB),
            amdsmi_get_gpu_vram_usage=Mock(return_value={"vram_total": 512, "vram_used": 501}))
        self.assertEqual(_read_vram_bytes(api, "gpu", wsl=True), (512 * MiB, None))
        api.amdsmi_get_gpu_vram_usage.assert_not_called()
        api.amdsmi_get_gpu_memory_usage.return_value = 0
        self.assertEqual(_read_vram_bytes(api, "gpu", wsl=True), (512 * MiB, 0))

    @patch("gputaskman.amdsmi.sys.platform", "linux")
    def test_amdsmi_unsupported_sensor_and_power_cap_do_not_hide_valid_zeros(self):
        amd = Adapter(1, "AMD", 0x1002, GiB, 0, False, (3, 0, 0))
        api = SimpleNamespace(
            amdsmi_init=lambda: None, amdsmi_shut_down=lambda: None,
            amdsmi_get_processor_handles=lambda: ["gpu"],
            amdsmi_get_gpu_device_bdf=lambda h: "0000:03:00.0",
            amdsmi_get_power_info=lambda h: {"current_socket_power": 0, "average_socket_power": 10},
            amdsmi_get_power_cap_info=Mock(),
            AmdSmiTemperatureType=SimpleNamespace(EDGE=1),
            AmdSmiTemperatureMetric=SimpleNamespace(CURRENT=1, CRITICAL=2),
            amdsmi_get_temp_metric=Mock(return_value=0))
        provider = AmdSmi(amd, [amd], api)
        self.addCleanup(provider.close)
        for cap in ((1 << 32) - 1, (1 << 64) - 1):
            api.amdsmi_get_power_cap_info.return_value = {"power_cap": cap}
            sample = provider.sample()
            self.assertIsNone(sample.temp)
            self.assertIsNone(sample.power_limit_w)
            self.assertEqual(sample.power_w, 0)
            self.assertIn("temperature is unsupported", provider.status)
        api.amdsmi_get_temp_metric.side_effect = lambda h, sensor, metric: 90 if metric == 2 else 0
        api.amdsmi_get_power_cap_info.return_value = {"power_cap": 5000}
        sample = provider.sample()
        self.assertEqual(sample.temp, 0)
        self.assertEqual(sample.power_limit_w, 0.005)

    def test_amdsmi_discovery_and_other_collectors_do_not_shutdown_live_handles(self):
        from gputaskman.linux import _amdsmi_adapters

        gpus = [Adapter(i, "AMD", 0x1002, GiB, 0, False, (i, 0, 0)) for i in (3, 4)]
        running = False
        def initialize():
            nonlocal running
            running = True
        def shutdown():
            nonlocal running
            running = False
        def activity(h):
            if not running:
                raise RuntimeError("uninitialized")
            return {"gfx_activity": 42}
        api = SimpleNamespace(
            amdsmi_init=Mock(side_effect=initialize), amdsmi_shut_down=Mock(side_effect=shutdown),
            amdsmi_get_processor_handles=lambda: [3, 4],
            amdsmi_get_gpu_device_bdf=lambda h: f"0000:0{h}:00.0",
            amdsmi_get_gpu_activity=activity)
        first = AmdSmi(gpus[0], gpus, api)
        second = AmdSmi(gpus[1], gpus, api)
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        with patch("gputaskman.amdsmi._import_amdsmi", return_value=api), \
                patch("gputaskman.linux.os.path.exists", return_value=True):
            self.assertEqual(len(_amdsmi_adapters()), 2)
        self.assertEqual(first.sample().util_gpu, 42)
        second.close()
        self.assertEqual(first.sample().util_gpu, 42)
        api.amdsmi_init.assert_called_once()
        api.amdsmi_shut_down.assert_not_called()
        first.close()
        api.amdsmi_shut_down.assert_called_once()

    def test_amdsmi_rejects_mismatched_wrapper_and_library_with_reason(self):
        amd = Adapter(1, "AMD", 0x1002, GiB, 0, False, (3, 0, 0))
        api = SimpleNamespace(
            __version__="1.2.2", amdsmi_init=Mock(), amdsmi_shut_down=Mock(),
            amdsmi_get_lib_version=lambda: {"major": 26, "minor": 5, "release": 0})
        with patch("gputaskman.amdsmi.os.path.exists", return_value=True):
            provider = AmdSmi(amd, [amd], api)
        self.assertIsNone(provider.sample())
        self.assertIn("different major versions", provider.status)
        self.assertIn("matching WSL AMD SMI", provider.status)
        api.amdsmi_shut_down.assert_called_once()

    def test_amdsmi_import_failure_does_not_corrupt_json_stdout(self):
        def load(_):
            print("vendor library loader error")
            raise OSError("library missing")
        output = io.StringIO()
        with patch.object(amdsmi, "_discovery_status", ""), \
                patch.object(amdsmi.importlib, "import_module", side_effect=load), \
                patch.object(amdsmi.os.path, "isdir", return_value=False), \
                contextlib.redirect_stdout(output):
            self.assertIsNone(amdsmi._import_amdsmi())
            self.assertIn("library missing", amdsmi.amdsmi_status())
        self.assertEqual(output.getvalue(), "")

    def test_amdsmi_discovery_explains_missing_dxg_bridge_and_unsupported_hardware(self):
        from gputaskman.linux import _amdsmi_adapters

        with patch.object(amdsmi, "_discovery_status", ""), \
                patch("gputaskman.linux.os.path.exists", return_value=False), \
                patch.object(amdsmi, "_import_amdsmi") as load:
            self.assertEqual(_amdsmi_adapters(), [])
            self.assertIn("/dev/dxg", amdsmi.amdsmi_status())
            load.assert_not_called()
        api = SimpleNamespace(
            amdsmi_init=Mock(), amdsmi_shut_down=Mock(), amdsmi_get_processor_handles=lambda: [])
        with patch.object(amdsmi, "_discovery_status", ""), \
                patch("gputaskman.linux.os.path.exists", return_value=True), \
                patch.object(amdsmi, "_import_amdsmi", return_value=api):
            self.assertEqual(_amdsmi_adapters(), [])
            self.assertIn("no usable WSL GPU", amdsmi.amdsmi_status())
            api.amdsmi_init.side_effect = RuntimeError("ROCDXG bridge unavailable")
            self.assertEqual(_amdsmi_adapters(), [])
            self.assertIn("ROCDXG bridge unavailable", amdsmi.amdsmi_status())
            self.assertIn("rocdxg-roct", amdsmi.amdsmi_status())

    def test_amdsmi_discovery_skips_bad_and_ambiguous_pci_identities(self):
        from gputaskman.linux import _amdsmi_adapters

        api = SimpleNamespace(
            amdsmi_init=lambda: None, amdsmi_shut_down=lambda: None,
            amdsmi_get_processor_handles=lambda: [0, 1, 2, 3],
            amdsmi_get_gpu_device_bdf=lambda h: ["bad", "0000:03:00.0", "0000:03:00.0", "0000:04:00.0"][h])
        with patch.object(amdsmi, "_discovery_status", ""), \
                patch("gputaskman.linux.os.path.exists", return_value=True), \
                patch.object(amdsmi, "_import_amdsmi", return_value=api):
            adapters = _amdsmi_adapters()
            self.assertEqual([a.pci_address for a in adapters], [(4, 0, 0)])
            self.assertIn("duplicate PCI addresses", amdsmi.amdsmi_status())

    def test_mixed_vendor_adapters_are_selectable(self):
        amd = Adapter(2, "AMD GPU", 0x1002, 24 * GiB, 0, False)
        nvidia = Adapter(1, "NVIDIA GPU", 0x10DE, 8 * GiB, 0, False)
        self.assertIs(select_adapter([amd, nvidia], 0), nvidia)
        self.assertIs(select_adapter([amd, nvidia], 1), amd)

    def test_amd_snapshot_does_not_show_cuda_header(self):
        s = snapshot()
        s.adapter = Adapter(2, "AMD GPU", 0x1002, 24 * GiB, 0, False)
        self.assertNotIn("CUDA", to_text(s).splitlines()[0])
        self.assertEqual(to_dict(s)["adapter"]["vendor_id"], 0x1002)

    def test_ai_process_doing_video_keeps_both_kinds(self):
        teams = ProcDetail(1, "ms-teams.exe", runtimes=["ONNX RT"])
        self.assertEqual(classify(teams, {"decode": 0.5}), "AI")
        self.assertEqual(classify(teams, {"decode": 3}), "AI+video")
        self.assertEqual(classify(ProcDetail(2, "player.exe"), {"decode": 3}), "video")

    def test_hip_runtime_is_compute_evidence(self):
        self.assertEqual(classify(ProcDetail(1, "worker.exe", runtimes=["HIP"]), {}), "compute")
        for dll in ("amdhip64.dll", "amdhip64_6.dll"):
            self.assertIn("HIP", _match_runtimes({dll}))
        self.assertNotIn("HIP", _match_runtimes({"amd_comgr_2.dll"}))

    def test_adapter_indices_do_not_clamp_to_another_gpu(self):
        gpu = Adapter(1, "NVIDIA GPU", 0x10DE, 16 * GiB, 0, False)
        software = Adapter(2, "Software", 0x1414, 0, 0, True)
        self.assertIs(select_adapter([software, gpu], 0), gpu)
        with self.assertRaisesRegex(ValueError, "out of range"):
            select_adapter([software, gpu], 1)
        self.assertIsNone(select_adapter([], 0))
        with self.assertRaisesRegex(ValueError, "out of range"):
            select_adapter([], 1)

    @patch("gputaskman.collector.sys.platform", "win32")
    def test_nvml_matches_pci_address_not_name_or_index(self):
        gpu = Adapter(1, "NVIDIA RTX Spark", 0x10DE, 64 * GiB, 0, False, (10, 0, 0))
        npu = NvDevice(index=0, name="NVIDIA NPU", driver_model="MCDM")
        nv_gpu = NvDevice(index=1, name="NVIDIA RTX SPARK", pci_bus="00000000:0A:00.0", driver_model="WDDM")
        self.assertIs(select_nv_device(gpu, [npu, nv_gpu], 0), nv_gpu)
        self.assertIs(select_nv_device(None, [npu, nv_gpu], 0), npu)
        self.assertIsNone(select_nv_device(gpu, [npu], 0))
        self.assertIsNone(select_nv_device(gpu, [nv_gpu, nv_gpu], 0))
        intel = Adapter(2, "Intel GPU", 0x8086, 8 * GiB, 0, False)
        self.assertIsNone(select_nv_device(intel, [nv_gpu], 0))
        # Windows reports PCI segment 15 bus 1 as bus 0xF01 (RTX Spark N1X, driver 621.14).
        spark = Adapter(3, "NVIDIA RTX Spark N1X", 0x10DE, 80 * GiB, 0, False, (0xF01, 0, 0))
        nv_spark = NvDevice(index=0, pci_bus="0000000F:01:00.0", driver_model="WDDM")
        nv_bus1 = NvDevice(index=1, pci_bus="00000000:01:00.0", driver_model="WDDM")
        self.assertIs(select_nv_device(spark, [npu, nv_bus1, nv_spark], 0), nv_spark)
        self.assertIsNone(select_nv_device(spark, [npu, nv_bus1], 0))

    @patch("gputaskman.collector.sys.platform", "win32")
    def test_mcdm_peer_in_another_domain_does_not_hide_wddm_telemetry(self):
        gpu = Adapter(1, "RTX", 0x10DE, 16 * GiB, 0, False, (6, 0, 0))
        compute = TccAdapter((1 << 62) | 9 << 16 | 6 << 8, "GB300", 0x10DE, 256 * GiB, 0, False,
                             (6, 0, 0), pci_domain=9, driver_model="MCDM")
        nv_gpu = NvDevice(index=0, pci_bus="00000000:06:00.0", driver_model="WDDM")
        nv_compute = NvDevice(index=1, pci_bus="00000009:06:00.0", driver_model="MCDM")
        devices = [nv_compute, nv_gpu]
        self.assertIs(select_nv_device(gpu, devices, 0, [compute, gpu]), nv_gpu)
        self.assertIs(select_nv_device(compute, devices, 1, [compute, gpu]), nv_compute)

        other = Adapter(2, "RTX", 0x10DE, 16 * GiB, 0, False, (6, 0, 0))
        self.assertIsNone(select_nv_device(gpu, devices, 0, [compute, gpu, other]))
        # Full PCI locations also disambiguate TCC devices in another domain.
        compute.driver_model = nv_compute.driver_model = "TCC"
        self.assertIs(select_nv_device(gpu, devices, 0, [compute, gpu]), nv_gpu)

    @patch("gputaskman.collector.sys.platform", "win32")
    def test_dxgi_listed_mcdm_requires_a_unique_full_pci_match(self):
        gpu = Adapter(11, "GB300", 0x10DE, 256 * GiB, 0, False, (0x401, 0, 0))
        mcdm = NvDevice(index=1, pci_bus="00000004:01:00.0", driver_model="MCDM")
        peer = NvDevice(index=0, pci_bus="00000000:01:00.0", driver_model="WDDM")
        self.assertIs(select_nv_device(gpu, [peer, mcdm], 0, [gpu]), mcdm)
        self.assertIsNone(select_nv_device(gpu, [peer], 0, [gpu]))
        self.assertIsNone(select_nv_device(gpu, [mcdm, mcdm], 0, [gpu]))
        self.assertIsNone(select_nv_device(gpu, [mcdm], 0, [gpu, gpu]))


class MemoryTests(unittest.TestCase):
    def test_one_shot_scans_every_live_process_and_tui_stays_budgeted(self):
        adapter = Adapter(1, "RTX", 0x10DE, 16 * GiB, 0, False)
        procs = {
            pid: ProcGpu(dedicated=(27 - pid) * MiB, shared=0)
            for pid in range(1, 27)
        }

        def make_collector(scan_budget):
            c = Collector.__new__(Collector)
            c.adapter, c.adapters = adapter, [adapter]
            c.drm_card = None
            c.gpu_index, c.scan_budget, c.host, c.host_status = 0, scan_budget, None, ""
            c.nvml = Mock(ok=False)
            c.counters = Mock(host_procs={})
            c.counters.sample.return_value = (
                {1: procs}, {1: AdapterGpu(dedicated=351 * MiB, shared=0)})
            c.inspector, c.prober = Mock(), Mock()
            c.inspector.get.side_effect = lambda pid: ProcDetail(pid, f"process-{pid}.exe")
            c.inspector.needs_scan.return_value = True
            return c

        one_shot = make_collector(None)
        with patch("gputaskman.collector.BACKEND", "wddm"):
            snap = one_shot.sample()
        self.assertEqual(len(snap.procs), 26)
        self.assertEqual([call.args[0].pid for call in one_shot.inspector.scan.call_args_list],
                         list(range(1, 27)))

        tui = make_collector(0.15)
        perf_times = iter([0, 0.01, 0.02, 0.03, 0.16])
        with patch("gputaskman.collector.BACKEND", "wddm"), \
                patch("gputaskman.collector.time.perf_counter", side_effect=lambda: next(perf_times, 0.16)):
            tui.sample()
        self.assertEqual([call.args[0].pid for call in tui.inspector.scan.call_args_list], [1, 2, 3])

    def test_missing_wsl_stack_is_unknown_with_reason_in_text_json_and_ui(self):
        c = Collector.__new__(Collector)
        c.adapter, c.adapters = None, []
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.amdsmi = Mock(status="")
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = ({}, {})
        c.inspector, c.prober = Mock(), Mock()
        reason = "AMD SMI unavailable; install matching WSL AMD SMI and ROCDXG packages yourself."
        with patch("gputaskman.collector.BACKEND", "wsl"), \
                patch("gputaskman.collector.amdsmi_status", return_value=reason):
            s = c.sample()
        self.assertIsNone(s.attributed)
        self.assertIsNone(s.vram_used)
        self.assertEqual(to_dict(s)["counter_status"], reason)
        self.assertIsNone(to_dict(s)["attributed"])
        self.assertIn(reason, to_text(s))
        output = io.StringIO()
        Console(file=output, width=160).print(GpuTaskManager().render_device(s))
        self.assertIn("AMD SMI unavailable", output.getvalue())

    def test_windows_counter_luid_mismatch_is_not_attributed_to_selected_adapter(self):
        c = Collector.__new__(Collector)
        c.adapter = Adapter(0x4bb7, "GPU", 0x10DE, 16 * GiB, 0, False)
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {0x4bf1: {4: ProcGpu(dedicated=GiB, engines={"compute": 10})}},
            {0x4bf1: AdapterGpu(dedicated=GiB, shared=0)})
        c.inspector, c.prober = Mock(), Mock()
        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()
        self.assertIsNone(s.vram_used)
        self.assertIsNone(s.attributed)
        self.assertEqual(s.procs, [])
        self.assertFalse(s.counter_adapter_matched)
        self.assertIn("could not be matched", s.counter_status)
        self.assertIn("temporarily unavailable", s.counter_status)
        self.assertIn("GPU-PV", to_text(s))
        data = to_dict(s)
        self.assertIsNone(data["attributed"])
        self.assertFalse(data["counter_adapter_matched"])
        self.assertEqual(data["counter_status"], s.counter_status)
        output = io.StringIO()
        Console(file=output, width=160).print(GpuTaskManager().render_device(s))
        self.assertIn("could not be matched", output.getvalue())

    def test_nvml_is_swept_only_for_an_nvidia_adapter(self):
        amd_telemetry = NvDevice(index=0, source="AMD ADL", util_gpu=5)
        for vendor, swept, expected in ((0x1002, False, amd_telemetry), (0x8086, False, None),
                                        (0x10DE, True, None)):
            with self.subTest(vendor=hex(vendor)):
                c = Collector.__new__(Collector)
                c.adapter = Adapter(1, "GPU", vendor, 16 * GiB, 0, False, (1, 0, 0))
                c.adapters = [c.adapter]
                c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
                c.nvml = Mock(ok=True)
                c.nvml.sample.return_value = []
                c.adl, c.amdsmi = Mock(), Mock()
                c.adl.sample.return_value = amd_telemetry
                c.counters = Mock(host_procs={})
                c.counters.sample.return_value = ({1: {}}, {1: AdapterGpu(dedicated=0, shared=0)})
                c.inspector, c.prober = Mock(), Mock()
                with patch("gputaskman.collector.BACKEND", "wddm"):
                    s = c.sample()
                self.assertEqual(c.nvml.sample.called, swept)
                self.assertIs(s.nv, expected)

    def test_intel_windows_uses_wddm_adapter_engine_activity(self):
        c = Collector.__new__(Collector)
        c.adapter = Adapter(1, "Intel Arc B580", 0x8086, 12 * GiB, 0, False)
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {1: {}}, {1: AdapterGpu(util_gpu=41.6)})
        c.inspector, c.prober = Mock(), Mock()
        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()
        self.assertEqual((s.nv.source, s.nv.util_gpu), ("Windows WDDM", 42))
        self.assertIsNone(s.nv.temp)
        self.assertIsNone(s.nv.power_w)
        self.assertIn("GPU 42%", to_text(s))
        self.assertEqual(to_dict(s)["device"]["util_gpu"], 42)

    def test_windows_pnp_driver_version_fills_missing_telemetry_version(self):
        c = Collector.__new__(Collector)
        c.adapter = Adapter(1, "Intel GPU", 0x8086, 12 * GiB, 8 * GiB, False)
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c._windows_driver = "32.0.163.2"
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = ({1: {}}, {1: AdapterGpu(util_gpu=41.6)})
        c.inspector, c.prober = Mock(), Mock()
        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()
        self.assertEqual(s.driver, "32.0.163.2")
        self.assertEqual(to_dict(s)["driver"], "32.0.163.2")

    def test_integrated_intel_wddm_keeps_system_memory_out_of_vram(self):
        memory = 776 * MiB
        adapter = Adapter(1, "Intel Iris Xe Graphics", 0x8086, 128 * MiB, 8 * GiB, False)
        c = Collector.__new__(Collector)
        c.adapter = adapter
        c.adapters = [adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {1: {42: ProcGpu(dedicated=memory, shared=0, committed=memory)}},
            {1: AdapterGpu(dedicated=0, shared=memory, util_gpu=41.6)})
        c.inspector, c.prober = Mock(), Mock()
        c.inspector.get.return_value = ProcDetail(42, "example.exe")
        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()
        self.assertEqual((s.vram_total, s.vram_used, s.shared_used), (128 * MiB, 0, memory))
        self.assertFalse(s.shared_is_spill)
        self.assertEqual((s.nv.source, s.nv.util_gpu), ("Windows WDDM", 42))
        self.assertIsNone(s.nv.temp)
        self.assertIsNone(s.nv.power_w)
        self.assertIsNone(s.nv.sm_clock)
        self.assertTrue(adapter.integrated_gpu)
        self.assertFalse(Adapter(2, "Intel Arc B580", 0x8086, 12 * GiB, 8 * GiB, False).integrated_gpu)
        gpu = s.procs[0].gpu
        self.assertEqual((gpu.dedicated, gpu.shared), (0, memory))
        data = to_dict(s)
        self.assertEqual(data["processes"][0]["vram_bytes"], 0)
        self.assertEqual(data["processes"][0]["shared_bytes"], memory)
        text = to_text(s)
        self.assertIn("VRAM 0 MB / 128 MB", text)
        self.assertIn("SHARED", text)
        self.assertIn("shared (in system RAM) 776 MB", text)
        self.assertIn("GPU 42%  (Windows does not report temperature, power, clocks or PCIe", text)
        self.assertNotIn("SM N/A", text)
        output = io.StringIO()
        Console(file=output, width=160).print(GpuTaskManager().render_device(s))
        self.assertIn("GPU 42%", output.getvalue())
        self.assertIn("Windows does not report temperature", output.getvalue())
        self.assertNotIn("N/A", output.getvalue())

    def test_qualcomm_wddm_reports_shared_memory_and_engine_activity(self):
        memory = 45 * GiB
        adapter = Adapter(1, "Qualcomm Adreno X2-85", 0x4D4F4351, 128 * MiB, 48 * GiB, False)
        c = Collector.__new__(Collector)
        c.adapter = adapter
        c.adapters = [adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {1: {42: ProcGpu(dedicated=memory, shared=0, committed=memory)}},
            {1: AdapterGpu(dedicated=0, shared=memory, util_gpu=41.6)})
        c.inspector, c.prober = Mock(), Mock()
        c.inspector.get.return_value = ProcDetail(42, "example.exe")
        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()

        self.assertEqual(adapter.vendor, "Qualcomm")
        self.assertTrue(adapter.integrated_gpu)
        self.assertEqual((s.vram_total, s.vram_used, s.shared_used), (128 * MiB, 0, memory))
        self.assertFalse(s.shared_is_spill)
        self.assertEqual((s.nv.source, s.nv.util_gpu), ("Windows WDDM", 42))
        self.assertEqual(s.attributed, 0)
        self.assertEqual((s.procs[0].gpu.dedicated, s.procs[0].gpu.shared), (0, memory))
        data = to_dict(s)
        self.assertEqual((data["processes"][0]["vram_bytes"], data["processes"][0]["shared_bytes"]), (0, memory))
        self.assertIn("VRAM 0 MB / 128 MB", to_text(s))
        self.assertIn("shared (in system RAM) 45.00 GB", to_text(s))
        output = io.StringIO()
        Console(file=output, width=160).print(GpuTaskManager().render_device(s))
        self.assertNotIn("free 128 MB", output.getvalue())

    def test_integrated_wddm_small_local_process_is_not_filtered_after_remap(self):
        adapter = Adapter(1, "Qualcomm Adreno", 0x4D4F4351, 128 * MiB, 8 * GiB, False)
        c = Collector.__new__(Collector)
        c.adapter = adapter
        c.adapters = [adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {1: {
                42: ProcGpu(dedicated=5 * MiB, shared=0),
                43: ProcGpu(dedicated=0, shared=5 * MiB),
            }},
            {1: AdapterGpu(dedicated=0, shared=10 * MiB)})
        c.inspector, c.prober = Mock(), Mock()
        c.inspector.get.side_effect = lambda pid: ProcDetail(pid, f"process-{pid}.exe")

        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()

        self.assertEqual([row.pid for row in s.procs], [42])
        self.assertEqual((s.procs[0].gpu.dedicated, s.procs[0].gpu.shared), (0, 5 * MiB))

    def test_integrated_wddm_missing_nonlocal_counter_stays_unknown(self):
        adapter = Adapter(1, "Qualcomm Adreno", 0x4D4F4351, 128 * MiB, 8 * GiB, False)
        c = Collector.__new__(Collector)
        c.adapter = adapter
        c.adapters = [adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {1: {42: ProcGpu(dedicated=5 * MiB, shared=0, available={"dedicated", "committed", "engine"})}},
            {1: AdapterGpu(dedicated=0, shared=5 * MiB)})
        c.inspector, c.prober = Mock(), Mock()
        c.inspector.get.return_value = ProcDetail(42, "process.exe")

        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()

        self.assertEqual([row.pid for row in s.procs], [42])
        self.assertNotIn("shared", s.procs[0].gpu.available)
        self.assertIsNone(to_dict(s)["processes"][0]["shared_bytes"])

    def test_lost_nvml_telemetry_is_explained_not_silent(self):
        c = Collector.__new__(Collector)
        c.adapter = Adapter(1, "RTX 3060", 0x10DE, 12 * GiB, 0, False, (5, 0, 0))
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=True, driver="", cuda_version="")
        c.nvml.sample.return_value = []
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = ({1: {}}, {1: AdapterGpu(dedicated=GiB, shared=0)})
        c.inspector, c.prober = Mock(), Mock()
        with patch("gputaskman.collector.BACKEND", "wddm"), \
                patch("gputaskman.collector.sys.platform", "win32"), \
                patch("gputaskman.nvml.LOST", {"00000000:05:00.0"}):
            s = c.sample()
        self.assertIsNone(s.nv)
        self.assertTrue(s.nv_lost)
        self.assertIn("restart gputaskman", s.counter_status)
        self.assertEqual(s.vram_used, GiB)

    def test_windows_matching_counter_zero_is_not_unavailable(self):
        c = Collector.__new__(Collector)
        c.adapter = Adapter(1, "GPU", 0x10DE, 16 * GiB, 0, False)
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {2: {4: ProcGpu(dedicated=GiB)}},
            {2: AdapterGpu(dedicated=GiB, shared=GiB), 1: AdapterGpu(dedicated=0, shared=0)})
        c.inspector, c.prober = Mock(), Mock()
        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()
        self.assertEqual((s.vram_used, s.shared_used), (0, 0))
        self.assertEqual(s.procs, [])
        self.assertTrue(s.counter_adapter_matched)
        self.assertEqual(s.counter_status, "")

    def test_windows_missing_adapter_counter_explains_unavailable_memory(self):
        c = Collector.__new__(Collector)
        c.adapter = Adapter(1, "GPU", 0x10DE, 16 * GiB, 0, False)
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = ({1: {}}, {})
        c.inspector, c.prober = Mock(), Mock()
        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()
        self.assertTrue(s.counter_adapter_matched)
        self.assertIsNone(s.vram_used)
        self.assertIn("adapter memory counters are unavailable", s.counter_status)
        self.assertIn("adapter memory counters are unavailable", to_text(s))

    def test_failed_collection_does_not_reuse_previous_counters(self):
        counters = GpuCounters.__new__(GpuCounters)
        counters._query = None
        with patch("gputaskman.pdh._pdh", SimpleNamespace(PdhCollectQueryData=lambda query: 1)), \
                patch.object(counters, "_read") as read:
            self.assertEqual(counters.sample(), ({}, {}))
            read.assert_not_called()

    def test_counter_samples_track_each_process_field(self):
        counters = GpuCounters.__new__(GpuCounters)
        counters._query = None
        data = {"dedicated": [("pid_42_luid_0x0_0x1_phys_0", 0.0)],
                "engine": [("pid_42_luid_0x0_0x1_phys_0_eng_0_engtype_Compute", 10.0)]}
        with patch.object(counters, "_read", side_effect=lambda key: data.get(key, [])), \
                patch("gputaskman.pdh._pdh", SimpleNamespace(PdhCollectQueryData=lambda query: 0)):
            processes, _ = counters.sample()
        gpu = processes[1][42]
        self.assertEqual(gpu.available, {"dedicated", "engine"})
        self.assertEqual(gpu.dedicated, 0)
        self.assertEqual(gpu.gpu_pct, 10)
        self.assertFalse(gpu.paged_available)

    def test_engine_only_process_does_not_claim_unavailable_vram_attribution(self):
        counters = GpuCounters.__new__(GpuCounters)
        counters._query = None
        counters.fallback_counters = {"dedicated"}
        data = {"engine": [("pid_42_luid_0x0_0x1_phys_0_eng_0_engtype_Compute", 10.0)]}
        with patch.object(counters, "_read", side_effect=lambda key: data.get(key, [])), \
                patch("gputaskman.pdh._pdh", SimpleNamespace(PdhCollectQueryData=lambda query: 0)):
            processes, _ = counters.sample()
        s = snapshot()
        s.procs = [ProcRow(42, "compute.exe", "compute", processes[1][42], ProcDetail(42, "compute.exe"))]
        row = to_dict(s)["processes"][0]
        self.assertFalse(row["vram_attributed"])
        self.assertIsNone(row["vram_bytes"])
        self.assertIsNone(row["wddm_dedicated_usage_bytes"])
        self.assertEqual(row["gpu_pct"], 10)
        self.assertIsNone(row["paged_out_bytes"])

    def test_invalid_windows_memory_values_do_not_mask_other_counters(self):
        counters = GpuCounters.__new__(GpuCounters)
        counters._query = None
        luid = "luid_0x0_0x1_phys_0"
        pid = "pid_42_" + luid
        data = {"dedicated": [(pid, float("nan"))], "shared": [(pid, 0)], "committed": [(pid, -1)],
                "a_dedicated": [(luid, 0)], "a_shared": [(luid, float("inf"))]}
        with patch.object(counters, "_read", side_effect=lambda key: data.get(key, [])), \
                patch("gputaskman.pdh._pdh", SimpleNamespace(PdhCollectQueryData=lambda query: 0)):
            processes, adapters = counters.sample()
        self.assertEqual(processes[1][42].available, {"shared"})
        self.assertEqual(adapters[1], AdapterGpu(dedicated=0))

    def test_invalid_windows_memory_instance_invalidates_only_its_sum(self):
        counters = GpuCounters.__new__(GpuCounters)
        counters._query = None
        luid = "luid_0x0_0x1_phys_0"
        pid = "pid_42_" + luid
        data = {"dedicated": [(pid, GiB), (pid, float("nan")), ("pid_43_" + luid, 0)],
                "shared": [(pid, 0)], "committed": [(pid, -1), (pid, GiB)],
                "a_dedicated": [(luid, GiB), (luid[:-1] + "1", -1)], "a_shared": [(luid, 0)]}
        for fallback in (set(), {"dedicated", "shared"}):
            counters.fallback_counters = fallback
            with self.subTest(fallback=fallback), patch.object(counters, "_read", side_effect=lambda k: data.get(k, [])), \
                    patch("gputaskman.pdh._pdh", SimpleNamespace(PdhCollectQueryData=lambda query: 0)):
                processes, adapters = counters.sample()
                gpu = processes[1][42]
                self.assertEqual(gpu.available, set() if fallback else {"shared"})
                self.assertIsNone(gpu.shown_vram)
                self.assertIsNone(gpu.wddm_dedicated_usage)
                self.assertEqual(gpu.wddm_shared_usage if fallback else gpu.shared, 0)
                peer = processes[1][43]
                self.assertEqual(peer.wddm_dedicated_usage if fallback else peer.shown_vram, 0)
                self.assertEqual(adapters[1], AdapterGpu(shared=0))

    def test_invalid_engine_counter_makes_process_unknown_but_keeps_ordinary_overshoot(self):
        counters = GpuCounters.__new__(GpuCounters)
        counters._query = None
        data = {"engine": [
            ("pid_42_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 18_465_941_443_552.6),
            ("pid_42_luid_0x0_0x1_phys_0_eng_1_engtype_Compute", 50.0),
            ("pid_43_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 312.0),
            ("pid_44_luid_0x0_0x2_phys_0_eng_2_engtype_Compute", 150.0),
            ("pid_45_luid_0x0_0x3_phys_0_eng_3_engtype_3D", float("nan")),
            ("pid_46_luid_0x0_0x3_phys_0_eng_4_engtype_3D", -1.0),
            ("pid_47_luid_0x0_0x3_phys_0_eng_5_engtype_3D", 1000.1),
            ("pid_48_luid_0x0_0x3_phys_0_eng_6_engtype_3D", 1000.0),
        ]}
        with patch.object(counters, "_read", side_effect=lambda key: data.get(key, [])), \
                patch("gputaskman.pdh._pdh", SimpleNamespace(PdhCollectQueryData=lambda query: 0)):
            processes, adapters = counters.sample()
        invalid = processes[1][42]
        self.assertEqual(invalid.engines, {})
        self.assertNotIn("engine", invalid.available)
        self.assertIn("outside the supported 0-1000% range", invalid.engine_reason)
        self.assertTrue(_is_live(invalid))
        for pid in (45, 46, 47):
            self.assertNotIn("engine", processes[3][pid].available)
        self.assertEqual(processes[3][48].gpu_pct, 1000.0)
        self.assertEqual(processes[1][43].engines["3d"], 312.0)
        self.assertEqual(processes[1][43].gpu_pct, 312.0)
        self.assertIsNone(adapters[1].util_gpu)
        self.assertEqual(adapters[2].util_gpu, 100.0)
        self.assertIsNone(adapters[3].util_gpu)

    def test_wddm_adapter_utilization_uses_busiest_combined_engine(self):
        counters = GpuCounters.__new__(GpuCounters)
        counters._query = None
        data = {"engine": [
            ("pid_42_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 35.0),
            ("pid_43_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 40.0),
            ("pid_43_luid_0x0_0x1_phys_0_eng_1_engtype_Copy", 80.0),
            ("pid_44_luid_0x0_0x1_phys_0_eng_2_engtype_Compute", 120.0),
        ]}
        with patch.object(counters, "_read", side_effect=lambda key: data.get(key, [])), \
                patch("gputaskman.pdh._pdh", SimpleNamespace(PdhCollectQueryData=lambda query: 0)):
            _, adapters = counters.sample()
        self.assertEqual(adapters[1].util_gpu, 100.0)

    def test_missing_process_counters_are_not_reported_as_zero(self):
        s = snapshot()
        s.procs[0].gpu.available = {"dedicated"}
        s.procs[0].gpu.engine_reason = "Windows per-process GPU engine counter unavailable."
        row = to_dict(s)["processes"][0]
        self.assertEqual(row["vram_bytes"], 8 * GiB)
        for name in ("shared_bytes", "committed_bytes", "paged_out_bytes", "gpu_pct", "engines"):
            self.assertIsNone(row[name])
        self.assertEqual(row["engine_unavailable_reason"], s.procs[0].gpu.engine_reason)
        self.assertIn("N/A", to_text(s))
        s.procs[0].gpu.available.clear()
        self.assertIsNone(to_dict(s)["attributed"])

    def test_started_at_is_the_creation_time_and_unknown_is_null(self):
        s = snapshot()
        s.procs[0].detail.create_time = 1762680123.4567891
        s.procs.append(ProcRow(30, "browser.exe", "browser", ProcGpu(dedicated=GiB), ProcDetail(30, "browser.exe"),
                               host=True, origin="windows"))
        rows = to_dict(s)["processes"]
        self.assertEqual(rows[0]["started_at"], 1762680123.457)
        self.assertEqual([r["started_at"] for r in rows[1:]], [None, None])  # no creation time (0.0) is unknown, not 1970

    def test_missing_adapter_memory_is_not_reported_as_zero(self):
        s = snapshot()
        s.vram_used = None
        s.shared_used = None
        self.assertIsNone(to_dict(s)["vram_used"])
        self.assertIsNone(to_dict(s)["shared_used"])
        self.assertIn("VRAM N/A", to_text(s))
        self.assertIn("shared (in system RAM) N/A", to_text(s))
        output = io.StringIO()
        Console(file=output, width=120).print(GpuTaskManager().render_device(s))
        self.assertIn("N/A", output.getvalue())

    def test_nvml_free_memory_is_reported_not_derived_from_used(self):
        s = snapshot()
        s.adapter = Adapter(1, "NVIDIA", 0x10DE, 16 * GiB, 0, False)
        s.nv = NvDevice(index=0, mem_free=5 * GiB, mem_reserved=GiB)
        for backend in ("nvml", "wsl"):
            s.backend = backend
            with self.subTest(backend=backend):
                lines = "\n".join(line.plain for line in GpuTaskManager().render_device(s).renderables)
                self.assertIn("free 5.00 GB", lines)
                self.assertNotIn("free 6.00 GB", lines)
                self.assertEqual(to_dict(s)["device"]["mem_free"], 5 * GiB)

        s.nv.mem_free = 0
        lines = "\n".join(line.plain for line in GpuTaskManager().render_device(s).renderables)
        self.assertIn("free 0 MB", lines)
        s.nv.mem_free = None
        lines = "\n".join(line.plain for line in GpuTaskManager().render_device(s).renderables)
        self.assertNotIn("free ", lines)
        self.assertIsNone(to_dict(s)["device"]["mem_free"])
        s.nv = None
        lines = "\n".join(line.plain for line in GpuTaskManager().render_device(s).renderables)
        self.assertNotIn("free ", lines)

    def test_free_and_shared_line_up_across_gpus_with_different_legends(self):
        # The legend length varies per GPU; free and shared(RAM) still start in the same column (#159).
        busy, quiet = snapshot(), snapshot()
        quiet.vram_used = 9 * GiB
        quiet.procs = quiet.procs[:1]
        columns = []
        for s in (busy, quiet):
            vram = next(line.plain for line in GpuTaskManager().render_device(s).renderables
                        if line.plain.startswith("VRAM "))
            columns.append((vram.index("free "), vram.index("shared(RAM) ")))
        self.assertEqual(columns[0], columns[1])

    def vram_lines(self, *snaps, width=140):
        # As on screen: one layout for all the GPUs shown together.
        with patch.object(GpuTaskManager, "size", new_callable=PropertyMock, return_value=Size(width, 40)):
            app = GpuTaskManager()
            layout = app.vram_layout(list(snaps))
            return [next(line for line in app.render_device(s, layout).renderables
                         if line.plain.startswith(("VRAM ", "GPU mem "))) for s in snaps]

    def test_free_and_shared_line_up_across_gpus_at_a_real_terminal_width(self):
        # The bar's width must not depend on each GPU's own tail (#159): at a real width, a GPU without
        # shared(RAM), free values of different lengths and a 100+ GB label still start their columns together.
        busy, quiet, big = snapshot(), snapshot(), snapshot()
        quiet.vram_used, quiet.shared_used = 2 * GiB, 0  # free 14.00 GB, no shared(RAM)
        big.vram_total, big.vram_used = 192 * GiB, 120 * GiB  # " 120.00 GB / 192.00 GB" is 22 wide
        for width in (140, 200):  # below and above the width where the bar stops growing
            with self.subTest(width=width):
                lines = [line.plain for line in self.vram_lines(busy, quiet, big, width=width)]
                self.assertEqual(len({line.index("free ") for line in lines}), 1, lines)
                self.assertEqual(lines[0].index("shared(RAM) "), lines[2].index("shared(RAM) "), lines)

    def test_shared_ram_keeps_its_column_when_free_is_unknown(self):
        known, unknown = snapshot(), snapshot()
        unknown.backend = "nvml"  # NVML memory without an NVML reading: free isn't shown
        for width in (140, 200):
            with self.subTest(width=width):
                lines = [line.plain for line in self.vram_lines(known, unknown, width=width)]
                self.assertNotIn("free ", lines[1])
                self.assertEqual(lines[0].index("shared(RAM) "), lines[1].index("shared(RAM) "), lines)

    def test_one_gpu_only_makes_room_for_the_columns_it_has(self):
        # On its own, a GPU with free but no shared(RAM) keeps a long bar (room for free only), and one with
        # shared(RAM) but no free gets no blank free slot in front of it.
        free_only, shared_only = snapshot(), snapshot()
        free_only.shared_used = None
        shared_only.backend = "nvml"  # NVML memory without an NVML reading: no free
        line = self.vram_lines(free_only, width=120)[0].plain
        self.assertEqual(line.index(" 10.00 GB /") - len("VRAM "), 120 - 40 - len("   free 999.99 GB"))
        line = self.vram_lines(shared_only, width=120)[0].plain
        bar_end = line.index(" 10.00 GB /")
        self.assertEqual(line.index("   shared(RAM) "), bar_end + 22)  # right after the 22-wide used/total label

    def test_gpus_without_a_tail_or_with_another_label_still_line_up(self):
        # A discrete GPU next to one that shows neither free nor shared(RAM), and next to an Intel iGPU whose line
        # says "GPU mem" (Intel Mac): bar, used/total and free start in the same columns.
        discrete, plain = snapshot(), snapshot()
        plain.backend, plain.shared_used = "nvml", None  # no free, no shared(RAM)
        amd, intel = snapshot(), snapshot()
        for s, adapter in ((amd, Adapter(11, "Radeon Pro 5500M", 0x1002, 8 * GiB, 0, False)),
                           (intel, Adapter(22, "Intel UHD 630", 0x8086, 4 * GiB, 0, False))):
            s.backend, s.adapter, s.shared_used = "metal", adapter, None
        for pair in ((discrete, plain), (amd, intel)):
            lines = [line.plain for line in self.vram_lines(*pair)]
            self.assertEqual(len({line.index(" 10.00 GB /") for line in lines}), 1, lines)
        self.assertTrue(lines[1].startswith("GPU mem "))
        self.assertEqual(lines[0].index("free "), lines[1].index("free "), lines)

    def test_vram_line_is_cut_not_wrapped_in_a_narrow_terminal(self):
        line = self.vram_lines(snapshot(), width=80)[0]
        self.assertTrue(line.no_wrap)
        self.assertEqual(line.overflow, "ellipsis")

    def test_best_vram_keeps_measured_and_inferred_zero_distinct_from_unknown(self):
        gpu = ProcGpu(dedicated=0, inferred=8 * GiB)
        self.assertEqual(gpu.shown_vram, 0)
        gpu.attributed = False
        self.assertEqual(gpu.shown_vram, 8 * GiB)
        gpu.inferred = 0
        self.assertEqual(gpu.shown_vram, 0)
        gpu.inferred = None
        self.assertIsNone(gpu.shown_vram)

    def test_local_counters_are_preferred(self):
        self.assertTrue(GpuCounters._COUNTERS["dedicated"][0].endswith(r"\Local Usage"))
        self.assertTrue(GpuCounters._COUNTERS["shared"][0].endswith(r"\Non Local Usage"))

    def test_windows_fallback_selection_and_independent_counters(self):
        names = [f"pid_{pid}_luid_0x0_0x1_phys_0" for pid in (42, 43)]
        for fallback in (set(), {"dedicated"}, {"shared"}, {"dedicated", "shared"}):
            with self.subTest(fallback=fallback):
                def add(query, path, user, handle):
                    for key in fallback:
                        if path == GpuCounters._COUNTERS[key][0]:
                            return 1
                    return 0

                pdh = SimpleNamespace(PdhOpenQueryW=lambda *args: 0, PdhAddEnglishCounterW=add,
                                      PdhCollectQueryData=lambda *args: 0)
                data = {"dedicated": [(n, 512 * MiB) for n in names],
                        "shared": [(n, 0) for n in names],
                        "committed": [(n, GiB) for n in names],
                        "engine": [(names[0] + "_eng_0_engtype_Compute", 42)],
                        "a_dedicated": [("luid_0x0_0x1_phys_0", 512 * MiB)],
                        "a_shared": [("luid_0x0_0x1_phys_0", 0)]}
                with patch("gputaskman.pdh._load_pdh"), patch("gputaskman.pdh._pdh", pdh):
                    counters = GpuCounters()
                    self.assertEqual(counters.fallback_counters, fallback)
                    with patch.object(counters, "_read", side_effect=lambda key: data.get(key, [])):
                        processes, adapters = counters.sample()
                self.assertEqual(adapters[1].dedicated, 512 * MiB)
                self.assertEqual(processes[1][42].gpu_pct, 42)
                for gpu in processes[1].values():
                    self.assertEqual(gpu.wddm_dedicated_usage, 512 * MiB if "dedicated" in fallback else None)
                    self.assertEqual(gpu.wddm_shared_usage, 0 if "shared" in fallback else None)
                    self.assertEqual("dedicated" in gpu.available, "dedicated" not in fallback)
                    self.assertEqual("shared" in gpu.available, "shared" not in fallback)
                    self.assertEqual(gpu.paged_available, not fallback)
                s = snapshot()
                s.vram_used = 512 * MiB
                s.procs = [ProcRow(pid, f"app{pid}", "app", gpu, ProcDetail(pid, f"app{pid}"))
                           for pid, gpu in processes[1].items()]
                result = to_dict(s)
                row = result["processes"][0]
                self.assertEqual(row["vram_counter_source"], "Dedicated Usage" if "dedicated" in fallback else "Local Usage")
                self.assertEqual(row["shared_counter_source"], "Shared Usage" if "shared" in fallback else "Non Local Usage")
                self.assertEqual(row["vram_bytes"], None if "dedicated" in fallback else 512 * MiB)
                self.assertEqual(row["shared_bytes"], None if "shared" in fallback else 0)
                self.assertEqual(row["paged_out_bytes"], None if fallback else 512 * MiB)
                self.assertEqual(result["attributed"], None if "dedicated" in fallback else GiB)
                if fallback:
                    self.assertIn("may include surfaces shared across processes", to_text(s))
                else:
                    self.assertNotIn("Windows fallback", to_text(s))

    def test_fallback_keeps_attributed_unknown_without_live_rows(self):
        c = Collector.__new__(Collector)
        c.adapter = Adapter(1, "GPU", 0x10DE, 16 * GiB, 0, False)
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={}, fallback_counters={"dedicated"})
        c.counters.sample.return_value = ({1: {}}, {1: AdapterGpu(dedicated=512 * MiB, shared=0)})
        c.inspector, c.prober = Mock(), Mock()
        with patch("gputaskman.collector.BACKEND", "wddm"):
            s = c.sample()
        self.assertEqual(s.vram_used, 512 * MiB)
        self.assertIsNone(s.attributed)
        self.assertIn("may overlap", s.counter_status)

    def test_missing_dedicated_counter_is_unknown_with_no_process_rows(self):
        for selected in ("preferred", "fallback", "missing"):
            with self.subTest(selected=selected):
                def add(query, path, user, handle):
                    preferred, fallback = GpuCounters._COUNTERS["dedicated"]
                    if path == preferred and selected != "preferred":
                        return 1
                    if path == fallback and selected == "missing":
                        return 1
                    return 0

                pdh = SimpleNamespace(PdhOpenQueryW=lambda *args: 0, PdhAddEnglishCounterW=add,
                                      PdhCollectQueryData=lambda *args: 0)
                data = {"a_dedicated": [("luid_0x0_0x1_phys_0", 512 * MiB)],
                        "a_shared": [("luid_0x0_0x1_phys_0", 0)]}
                with patch("gputaskman.pdh._load_pdh"), patch("gputaskman.pdh._pdh", pdh):
                    counters = GpuCounters()
                    self.assertEqual(counters.dedicated_counter_missing, selected == "missing")
                    c = Collector.__new__(Collector)
                    c.adapter = Adapter(1, "GPU", 0x10DE, 16 * GiB, 0, False)
                    c.adapters = [c.adapter]
                    c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
                    c.nvml = Mock(ok=False)
                    c.counters = counters
                    c.inspector, c.prober = Mock(), Mock()
                    with patch.object(counters, "_read", side_effect=lambda key: data.get(key, [])), \
                            patch("gputaskman.collector.BACKEND", "wddm"):
                        s = c.sample()
                self.assertEqual(s.procs, [])
                self.assertEqual(s.vram_used, 512 * MiB)
                self.assertEqual(s.attributed, 0 if selected == "preferred" else None)
                self.assertEqual("per-process dedicated memory counters are unavailable" in s.counter_status,
                                 selected == "missing")
                self.assertEqual(to_dict(s)["attributed"], s.attributed)

    def test_missing_shared_counter_keeps_dedicated_attribution_and_explains_paged(self):
        for selected in ("preferred", "fallback", "missing"):
            with self.subTest(selected=selected):
                def add(query, path, user, handle):
                    preferred, fallback = GpuCounters._COUNTERS["shared"]
                    if path == preferred and selected != "preferred":
                        return 1
                    if path == fallback and selected == "missing":
                        return 1
                    return 0

                pdh = SimpleNamespace(PdhOpenQueryW=lambda *args: 0, PdhAddEnglishCounterW=add,
                                      PdhCollectQueryData=lambda *args: 0)
                name = "pid_42_luid_0x0_0x1_phys_0"
                data = {"dedicated": [(name, 128 * MiB)],
                        "shared": [(name, 0)] if selected != "missing" else [],
                        "committed": [(name, 256 * MiB)],
                        "engine": [(name + "_eng_0_engtype_Compute", 10)],
                        "a_dedicated": [("luid_0x0_0x1_phys_0", 512 * MiB)],
                        "a_shared": [("luid_0x0_0x1_phys_0", 0)]}
                with patch("gputaskman.pdh._load_pdh"), patch("gputaskman.pdh._pdh", pdh):
                    counters = GpuCounters()
                    self.assertEqual(counters.shared_counter_missing, selected == "missing")
                    c = Collector.__new__(Collector)
                    c.adapter = Adapter(1, "GPU", 0x10DE, 16 * GiB, 0, False)
                    c.adapters = [c.adapter]
                    c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
                    c.nvml = Mock(ok=False)
                    c.counters = counters
                    c.inspector, c.prober = Mock(), Mock()
                    c.inspector.get.return_value = ProcDetail(42, "compute.exe")
                    c.inspector.needs_scan.return_value = False
                    with patch.object(counters, "_read", side_effect=lambda key: data.get(key, [])), \
                            patch("gputaskman.collector.BACKEND", "wddm"):
                        s = c.sample()
                row = to_dict(s)["processes"][0]
                self.assertEqual(s.attributed, 128 * MiB)
                self.assertEqual(row["vram_bytes"], 128 * MiB)
                self.assertEqual(row["gpu_pct"], 10)
                self.assertEqual(row["shared_bytes"], 0 if selected == "preferred" else None)
                self.assertEqual(row["paged_out_bytes"], 128 * MiB if selected == "preferred" else None)
                self.assertEqual("per-process shared memory counters are unavailable" in s.counter_status,
                                 selected == "missing")
                if selected == "missing":
                    self.assertIn("shared memory and Paged are unknown", to_text(s))

    def test_paged_is_clamped_commit_difference(self):
        gpu = ProcGpu(dedicated=100, shared=20, committed=150)
        self.assertEqual(gpu.paged_out, 30)
        gpu.committed = 10
        self.assertEqual(gpu.paged_out, 0)

    def test_compositor_is_in_attribution(self):
        self.assertEqual(snapshot().attributed, 10 * GiB)

    def test_json_and_text_match_the_snapshot(self):
        data = to_dict(snapshot())
        self.assertEqual(data["processes"][1]["paged_out_bytes"], GiB)
        self.assertEqual(data["processes"][0]["shared_bytes"], GiB)
        self.assertEqual(data["attributed"], 10 * GiB)
        text = to_text(snapshot())
        self.assertIn("PAGED", text)
        self.assertNotIn("gen=None", text)

    def test_text_shows_unavailable_device_metrics_without_fabricating_zeroes(self):
        s = snapshot()
        s.nv = NvDevice(index=0, util_gpu=0, power_w=2.4, pcie_tx_kbs=0, video_clock=656)
        text = to_text(s)
        self.assertIn("GPU 0%", text)
        self.assertIn("mem-bandwidth N/A", text)
        self.assertIn("2/N/A W", text)
        self.assertIn("P N/A", text)
        self.assertIn("video 656 MHz", text)
        self.assertIn("PCIe rx N/A MB/s tx 0 MB/s", text)
        self.assertNotIn("None", text.splitlines()[2])
        self.assertIsNone(to_dict(s)["device"]["power_limit_w"])
        self.assertEqual(to_dict(s)["device"]["video_clock"], 656)

    def test_video_clock_is_optional_nvml_metric(self):
        memory = SimpleNamespace(total=16 * GiB, used=GiB, reserved=2 * GiB, free=13 * GiB)
        clock_calls = []

        def clock_info(_handle, clock):
            clock_calls.append(clock)
            if clock == 8:
                return 656
            raise RuntimeError("unsupported")

        api = SimpleNamespace(
            NVML_CLOCK_SM=1, NVML_CLOCK_MEM=2, NVML_CLOCK_VIDEO=8,
            NVML_TEMPERATURE_GPU=0, nvmlMemory_v2=object(),
            NVML_PCIE_UTIL_RX_BYTES=0, NVML_PCIE_UTIL_TX_BYTES=1,
            nvmlInit=lambda: None, nvmlShutdown=lambda: None,
            nvmlSystemGetDriverVersion=lambda: "621.01",
            nvmlSystemGetCudaDriverVersion_v2=lambda: None,
            nvmlSystemGetCudaDriverVersion=lambda: None,
            nvmlDeviceGetCount=lambda: 1, nvmlDeviceGetHandleByIndex=lambda _i: "gpu",
            nvmlDeviceGetName=lambda _h: "NVIDIA test GPU",
            nvmlDeviceGetPciInfo=lambda _h: SimpleNamespace(busId=b"0000:01:00.0"),
            nvmlDeviceGetDriverModel=lambda _h: (0, 0),
            nvmlDeviceGetMemoryInfo=lambda *_args: memory,
            nvmlDeviceGetUtilizationRates=lambda _h: None,
            nvmlDeviceGetEncoderUtilization=lambda _h: None,
            nvmlDeviceGetDecoderUtilization=lambda _h: None,
            nvmlDeviceGetTemperature=lambda *_args: None,
            nvmlDeviceGetPowerUsage=lambda _h: None,
            nvmlDeviceGetEnforcedPowerLimit=lambda _h: None,
            nvmlDeviceGetFanSpeed=lambda _h: None,
            nvmlDeviceGetPerformanceState=lambda _h: None,
            nvmlDeviceGetClockInfo=clock_info,
            nvmlDeviceGetMaxClockInfo=lambda *_args: None,
            nvmlDeviceGetPcieThroughput=lambda *_args: None,
            nvmlDeviceGetCurrPcieLinkGeneration=lambda _h: None,
            nvmlDeviceGetCurrPcieLinkWidth=lambda _h: None,
            nvmlDeviceGetCurrentClocksEventReasons=lambda _h: None,
            nvmlDeviceGetCurrentClocksThrottleReasons=lambda _h: None,
            nvmlDeviceGetCudaComputeCapability=lambda _h: None,
        )
        with patch("gputaskman.nvml.N", api):
            nvml = Nvml()
            device = nvml.sample()[0]
            self.assertEqual(device.mem_free, 13 * GiB)
            nvml.close()
        self.assertEqual(device.video_clock, 656)
        self.assertIn(api.NVML_CLOCK_VIDEO, clock_calls)
        self.assertIsNone(device.mem_clock)

    def test_capture_does_not_change_original_or_publish_command_line(self):
        original = snapshot()
        original.procs[0].llm.models = [
            GgufInfo(path=native(r"C:\Users\example\models\model.gguf"), file_size=1, version=3)
        ]
        public = for_publication(original)
        self.assertEqual(public.procs[0].detail.cmdline, [])
        self.assertEqual(public.procs[0].llm.models[0].path, "model.gguf")
        self.assertIn("private-test-value", original.procs[0].detail.cmdline)
        self.assertIn("Users", original.procs[0].llm.models[0].path)


class HandyTests(unittest.TestCase):
    def setUp(self):
        _log_cache.clear()
        _settings_cache.clear()

    def test_selected_model_is_distinct_from_runtime_load_and_unload_events(self):
        with tempfile.TemporaryDirectory() as directory:
            appdata, localappdata = Path(directory) / "Roaming", Path(directory) / "Local"
            settings_dir = appdata / "com.pais.handy"
            log_dir = localappdata / "com.pais.handy" / "logs"
            settings_dir.mkdir(parents=True)
            log_dir.mkdir(parents=True)
            selected = "handy-computer/nemotron/model-Q8_0.gguf"
            (settings_dir / "settings_store.json").write_text(
                json.dumps({"settings": {"selected_model": selected}}), encoding="utf-8"
            )
            (log_dir / "handy.log").write_text(
                "[2026-11-02][22:59:00][transcription][INFO] Loaded whisper model 'old.gguf'\n"
                "[2026-11-02][23:01:00][transcription][INFO] Loaded whisper model 'handy-computer/nemotron/model-Q8_0.gguf' (backend 'Vulkan0')\n"
                "[2026-11-02][23:01:01][transcription][INFO] Live streaming transcription started (model 'handy-computer/nemotron/model-Q8_0.gguf', backend 'Vulkan0')\n"
                "[2026-11-02][23:01:02][transcription][INFO] Model idle for 3606s (limit: 3600s), unloading\n"
                "[2026-11-02][23:01:03][transcription][INFO] Model unloaded due to inactivity (took 20ms)\n"
                "[2026-11-02][23:01:04][transcription][INFO] Partial transcription: private dictation text\n",
                encoding="utf-8",
            )
            started = datetime(2026, 11, 2, 23, 0, tzinfo=timezone.utc).timestamp()
            evidence = inspect_handy(started, str(appdata), str(localappdata))
        self.assertEqual(evidence.selected_model, selected)
        self.assertEqual(evidence.last_model, "handy-computer/nemotron/model-Q8_0.gguf")
        self.assertEqual(evidence.last_event, "unloaded")
        self.assertTrue(evidence.last_event_at.endswith("+00:00"))
        local = datetime(2026, 11, 2, 23, 1, 3, tzinfo=timezone.utc).astimezone()
        self.assertEqual(evidence.last_event_local, local.strftime("%Y-%m-%d %H:%M:%S"))
        self.assertNotIn("private dictation text", repr(evidence))

    def test_selected_model_without_fresh_log_is_not_reported_as_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            appdata, localappdata = Path(directory) / "Roaming", Path(directory) / "Local"
            settings_dir = appdata / "com.pais.handy"
            log_dir = localappdata / "com.pais.handy" / "logs"
            settings_dir.mkdir(parents=True)
            log_dir.mkdir(parents=True)
            selected = "handy-computer/nemotron/model-Q8_0.gguf"
            (settings_dir / "settings_store.json").write_text(
                json.dumps({"settings": {"selected_model": selected}}), encoding="utf-8"
            )
            (log_dir / "handy.log").write_text(
                "[2026-11-02][22:59:00][transcription][INFO] Loaded whisper model 'old.gguf'\n",
                encoding="utf-8",
            )
            started = datetime(2026, 11, 2, 23, 0, tzinfo=timezone.utc).timestamp()
            evidence = inspect_handy(started, str(appdata), str(localappdata))
        self.assertEqual(evidence.selected_model, selected)
        self.assertIsNone(evidence.last_model)
        self.assertIsNone(evidence.last_event)

    def test_handy_evidence_is_visible_in_text_and_json(self):
        s = snapshot()
        s.procs[0] = ProcRow(
            10, "handy.exe", "AI", ProcGpu(dedicated=GiB), ProcDetail(10, "handy.exe"),
            handy=HandyEvidence("handy-computer/nemotron/model.gguf", "model.gguf", "loaded",
                                "2026-11-02T23:01:00+00:00"),
        )
        self.assertIn("model.gguf (log)", s.procs[0].inside)
        self.assertIn("not current GPU residency", to_text(s))
        self.assertEqual(to_dict(s)["processes"][0]["handy"]["last_event"], "loaded")

    def test_handy_evidence_paths_are_truncated_to_filename(self):
        for path in (r"C:\Users\Handy\models\whisper.bin", "/models/whisper.bin", "whisper.bin"):
            with self.subTest(path=path):
                last_log = ProcRow(
                    10, "handy.exe", "AI", ProcGpu(dedicated=GiB), ProcDetail(10, "handy.exe"),
                    handy=HandyEvidence(last_model=path, last_event="loaded"),
                )
                self.assertEqual(last_log.inside, "whisper.bin (log)")

                selected = ProcRow(
                    10, "handy.exe", "AI", ProcGpu(dedicated=GiB), ProcDetail(10, "handy.exe"),
                    handy=HandyEvidence(selected_model=path),
                )
                self.assertEqual(selected.inside, "whisper.bin (selected)")


class PathArgumentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "custom model.GGUF"
        self.path.write_bytes(b"GGUF" + bytes(20))

    def detail(self, *args):
        return ProcDetail(123, "custom-server", exe=str(self.root / "custom-server"),
                          cmdline=["custom-server", *map(str, args)])

    def scan(self, detail, maps=()):
        with patch("gputaskman.procinfo._memory_maps", return_value=list(maps)):
            ProcInspector().scan(detail)

    def test_unknown_flags_assignments_and_positional_paths_are_informational(self):
        for args in (["--native", self.path], [f"--native={self.path}"], [self.path], ["--", self.path]):
            with self.subTest(args=args):
                detail = self.detail(*args)
                before = classify(detail, {})
                with patch("gputaskman.procinfo.read_gguf") as header, \
                        patch("gputaskman.procinfo.installed_models") as installed:
                    self.scan(detail)
                header.assert_not_called()
                installed.assert_not_called()
                self.assertEqual(len(detail.models), 1)
                m = detail.models[0]
                self.assertEqual((m.path, m.sources, m.gguf), (str(self.path), ["path-arg"], True))
                self.assertEqual((m.kind, m.kind_hint, m.resident), ("", "", None))
                self.assertEqual(m.evidence, "path-arg (not proven loaded)")
                self.assertFalse(detail.is_ai)
                self.assertEqual(classify(detail, {}), before)
                self.assertEqual(detail.runtimes, [])
                for kind in ("app", "compute", "AI"):
                    row = ProcRow(123, detail.name, kind, ProcGpu(dedicated=GiB, shared=0), detail)
                    self.assertFalse(_llm_wanted(row, True))
                detail.runtimes = ["CUDA"]
                self.assertEqual(classify(detail, {}), "compute")

    def test_regular_file_and_all_extension_size_boundaries(self):
        for ext in sorted(MODEL_EXTS - {".gguf"}):
            threshold = (64 if ext in AMBIGUOUS_EXTS else 4) * MiB
            for size, accepted in ((threshold - 1, False), (threshold, True)):
                with self.subTest(ext=ext, size=size), \
                        patch("gputaskman.procinfo.os.stat",
                              return_value=SimpleNamespace(st_mode=stat.S_IFREG, st_size=size)), \
                        patch("gputaskman.procinfo.store_name", return_value=None), \
                        patch("gputaskman.procinfo.is_gguf") as magic:
                    found = _models_from_path_args(self.detail(self.root / ("model" + ext)))
                    self.assertEqual(bool(found), accepted)
                    magic.assert_not_called()
        for ext in AMBIGUOUS_EXTS:
            with self.subTest(store_ext=ext), \
                    patch("gputaskman.procinfo.os.stat",
                          return_value=SimpleNamespace(st_mode=stat.S_IFREG, st_size=1)), \
                    patch("gputaskman.procinfo.store_name", return_value="org/model"):
                found = _models_from_path_args(self.detail(self.root / ("model" + ext)))
                self.assertEqual(found[0].store_name, "org/model")
                self.assertEqual(found[0].sources, ["path-arg"])

    def test_invalid_magic_is_rejected_even_above_the_size_gate(self):
        for contents in (b"", b"G", b"GGU", b"NOPE"):
            self.path.write_bytes(contents)
            with self.subTest(contents=contents), open(self.path, "ab") as f:
                if contents == b"NOPE":
                    f.truncate(4 * MiB)
            self.assertEqual(_models_from_path_args(self.detail(self.path)), [])

    def test_paths_are_resolved_against_target_cwd_not_monitor_cwd(self):
        other = self.root / "other.GGUF"
        other.write_bytes(b"GGUF")
        with patch("gputaskman.procinfo.psutil.Process") as process:
            process.return_value.cwd.return_value = str(self.root)
            found = _models_from_path_args(self.detail(self.path.name, other.name))
            process.assert_called_once_with(123)
            process.return_value.cwd.assert_called_once_with()
        self.assertEqual([m.path for m in found], [str(self.path), str(other)])
        for cwd in ("", "relative"):
            with patch("gputaskman.procinfo.psutil.Process") as process:
                process.return_value.cwd.return_value = cwd
                self.assertEqual(_models_from_path_args(self.detail(self.path.name)), [])
        with patch("gputaskman.procinfo.psutil.Process") as process:
            process.return_value.cwd.side_effect = PermissionError("protected")
            found = _models_from_path_args(self.detail(self.path.name, other.name, self.path))
            process.return_value.cwd.assert_called_once_with()
            self.assertEqual([m.path for m in found], [str(self.path)])

    def test_nonfiles_and_invalid_paths_are_skipped_before_opening(self):
        folder = self.root / "folder.gguf"
        folder.mkdir()
        for path in (folder, self.root / "missing.gguf"):
            with patch("gputaskman.procinfo.is_gguf") as magic:
                self.assertEqual(_models_from_path_args(self.detail(path)), [])
                magic.assert_not_called()
        for path in ("bad\0.gguf", "https://example.test/model.gguf", "/proc/model.gguf",
                     "/dev/model.gguf", "/sys/model.gguf", "[model.gguf", "settings.json"):
            with self.subTest(path=path), patch("gputaskman.procinfo.os.stat") as probe:
                self.assertEqual(_models_from_path_args(self.detail(path)), [])
                probe.assert_not_called()
        with patch("gputaskman.procinfo.sys.platform", "darwin"), \
                patch("gputaskman.procinfo.os.stat") as probe:
            self.assertEqual(_models_from_path_args(self.detail("/System/model.gguf")), [])
            self.assertEqual(_models_from_path_args(self.detail("/Users/x/Library/Containers/model.gguf")), [])
            probe.assert_not_called()
        for mode in (stat.S_IFIFO, stat.S_IFCHR, stat.S_IFSOCK):
            with patch("gputaskman.procinfo.os.stat", return_value=SimpleNamespace(st_mode=mode)), \
                    patch("gputaskman.procinfo.is_gguf") as magic:
                self.assertEqual(_models_from_path_args(self.detail(self.path)), [])
                magic.assert_not_called()
        for error in (FileNotFoundError(), PermissionError(), ValueError("invalid path")):
            with patch("gputaskman.procinfo.os.stat", side_effect=error):
                self.assertEqual(_models_from_path_args(self.detail(self.path)), [])
        with patch("gputaskman.gguf.open", side_effect=PermissionError()):
            self.assertEqual(_models_from_path_args(self.detail(self.path)), [])

    def test_token_and_attempt_limits_include_unsuccessful_candidates(self):
        self.assertEqual(len(_models_from_path_args(
            self.detail(*(["noop"] * (PATH_ARG_TOKENS - 1)), self.path))), 1)
        self.assertEqual(_models_from_path_args(
            self.detail(*(["noop"] * PATH_ARG_TOKENS), self.path)), [])
        missing = [self.root / f"{i}.gguf" for i in range(PATH_ARG_CANDIDATES)]
        with patch("gputaskman.procinfo.os.stat", wraps=os.stat) as probe:
            self.assertEqual(_models_from_path_args(self.detail(*missing, self.path)), [])
            self.assertEqual(probe.call_count, PATH_ARG_CANDIDATES)
        found = _models_from_path_args(self.detail(*missing[:-1], self.path))
        self.assertEqual([m.path for m in found], [str(self.path)])
        with patch("gputaskman.procinfo.os.stat", wraps=os.stat) as probe:
            self.assertEqual(len(_models_from_path_args(self.detail(*([self.path] * PATH_ARG_TOKENS)))), 1)
            self.assertEqual(probe.call_count, 1)

    def test_known_model_operands_and_secrets_are_not_fallback_candidates(self):
        for flag in ("-m", "--model", "--mmproj", "-md", "--model-draft", "--lora",
                     "--api-key", "--api-key-file", "--api_key", "--api_key_file"):
            for args in ([flag, self.path], [f"{flag}={self.path}"]):
                with self.subTest(args=args), patch("gputaskman.procinfo.os.stat") as probe:
                    self.assertEqual(_models_from_path_args(self.detail(*args)), [])
                    probe.assert_not_called()
        with patch("gputaskman.procinfo.os.stat") as probe:
            self.assertEqual(_models_from_path_args(self.detail("--", "--api-key", self.path)), [])
            self.assertEqual(_models_from_path_args(self.detail("--model", "--api-key", self.path)), [])
            self.assertEqual(_models_from_path_args(self.detail("--model", f"--api-key-file={self.path}")), [])
            self.assertEqual(_models_from_path_args(self.detail("--diffusion-model", self.path,
                                                                "--vae", self.path, f"--llm={self.path}")), [])
            probe.assert_not_called()
        detail = self.detail("--api-key", self.path, f"--api-key-file={self.path}")
        self.scan(detail)
        self.assertEqual(detail.models, [])
        self.assertNotIn(str(self.path), " ".join(redact_cmdline(detail.cmdline)))
        # argv[0] may itself name a model-like executable; it is not an argument.
        self.assertEqual(_models_from_path_args(ProcDetail(123, cmdline=[str(self.path)])), [])

    def test_unobserved_model_residency_is_unknown_but_measured_zero_is_preserved(self):
        detail = self.detail("--model", self.path)
        self.scan(detail)
        self.assertIsNone(detail.models[0].resident)
        s = snapshot()
        s.procs[0].detail = detail
        self.assertIsNone(to_dict(s)["processes"][0]["model_files"][0]["resident"])

        measured = self.detail("--model", self.path)
        self.scan(measured, [SimpleNamespace(path=str(self.path), rss=0)])
        self.assertEqual(measured.models[0].resident, 0)
        s.procs[0].detail = measured
        self.assertEqual(to_dict(s)["processes"][0]["model_files"][0]["resident"], 0)

    def test_api_only_model_has_unknown_residency(self):
        detail = self.detail()
        server = ServerInfo("llama-server", "http://local", model_path=str(self.path))
        with patch("gputaskman.llm.read_gguf", return_value=gguf("qwen3", block_count=1)):
            view = build_view(detail, GiB, 0, server)
        self.assertEqual(view.files[0].sources, ["api"])
        self.assertIsNone(view.files[0].resident)

    @unittest.skipIf(os.name == "nt", "POSIX resolves .. after following directory symlinks")
    def test_symlink_parent_traversal_is_not_rewritten_to_another_file(self):
        base, target = self.root / "base", self.root / "target"
        base.mkdir()
        (target / "inner").mkdir(parents=True)
        (target / "model.gguf").write_bytes(b"GGUF")
        (base / "model.gguf").write_bytes(b"NOPE")
        (base / "link").symlink_to(target / "inner", target_is_directory=True)
        path = base / "link" / ".." / "model.gguf"
        found = _models_from_path_args(self.detail(path, base / "model.gguf"))
        self.assertEqual(len(found), 1)
        self.assertEqual(file_key(found[0].path), file_key(str(target / "model.gguf")))

    def test_aliases_merge_without_fabricating_confirmation(self):
        alias = self.root / "alias.gguf"
        try:
            os.link(self.path, alias)
        except OSError as error:
            self.skipTest(f"hard links unavailable: {error}")
        for args, maps, expected in (
                (["--native", self.path, alias, self.path], [], ["path-arg"]),
                (["--native", alias], [SimpleNamespace(path=str(self.path), rss=42)], ["mapped", "path-arg"]),
                (["--model", self.path, "--native", alias], [], ["cmdline", "path-arg"])):
            detail = self.detail(*args)
            self.scan(detail, maps)
            self.assertEqual(len(detail.models), 1)
            self.assertEqual(detail.models[0].sources, expected)
            self.assertNotIn("confirmed", detail.models[0].evidence)
            if maps:
                self.assertEqual(detail.models[0].resident, 42)
        self.assertEqual(MappedModel("m", 1, None, False, ["api", "path-arg"]).evidence, "reported (api)")
        self.assertEqual(MappedModel("m", 1, 0, False, ["api", "mapped", "path-arg"]).evidence,
                         "confirmed (api+mapped)")

    def test_weak_paths_do_not_suppress_installed_candidates_for_ai_runtimes(self):
        detail = self.detail("--native", self.path)
        with patch("gputaskman.procinfo.installed_models", return_value=[]) as installed:
            self.scan(detail, [SimpleNamespace(path="onnxruntime.dll", rss=0)])
            installed.assert_called_once_with(detail.exe)
        self.assertTrue(detail.is_ai)
        self.assertFalse(_llm_wanted(ProcRow(123, detail.name, "AI", ProcGpu(dedicated=GiB), detail), True))

    def test_collection_adds_the_filename_without_probing_or_changing_memory(self):
        detail = self.detail("--native", self.path)
        c = Collector.__new__(Collector)
        c.adapter = Adapter(1, "GPU", 0x10DE, 16 * GiB, 0, False)
        c.adapters = [c.adapter]
        c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
        c.nvml = Mock(ok=False)
        c.counters = Mock(host_procs={})
        c.counters.sample.return_value = (
            {1: {123: ProcGpu(dedicated=8 * GiB, shared=0)}},
            {1: AdapterGpu(dedicated=8 * GiB, shared=0)})
        c.inspector, c.prober = ProcInspector(), Mock()
        with patch("gputaskman.collector.BACKEND", "wddm"), \
                patch.object(c.inspector, "get", return_value=detail), \
                patch("gputaskman.procinfo._memory_maps", return_value=[]), \
                patch("gputaskman.procinfo.read_gguf") as header:
            s = c.sample()
        c.prober.get.assert_not_called()
        header.assert_not_called()
        self.assertEqual((s.attributed, s.vram_used), (8 * GiB, 8 * GiB))
        self.assertEqual(s.procs[0].kind, "app")
        self.assertIsNone(s.procs[0].llm)
        self.assertIn(self.path.name, s.procs[0].inside)

    def test_weak_files_are_excluded_from_header_math_and_name_only_api_pairing(self):
        weak = MappedModel(str(self.path), GiB, None, True, ["path-arg"], "org/model")
        detail = self.detail()
        detail.models = [weak]
        for server in (None, ServerInfo("ollama", "http://local", models=[{"name": "org/model"}]),
                       ServerInfo("lmstudio", "http://local", models=[{"name": "org/model"}])):
            with self.subTest(server=server), patch("gputaskman.llm.read_gguf") as header:
                view = build_view(detail, GiB, 0, server)
                header.assert_not_called()
                self.assertEqual(view.models, [])
                self.assertEqual(view.other_files[0].sources, ["path-arg"])
                self.assertIsNone(view.kv_per_token)
                self.assertFalse(any(s.kind in ("weights", "kv") for s in view.segments))
        weak.kind, weak.kind_hint = "LLM", "decision model"
        self.assertEqual(classify(detail, {}), "app")  # never infer process kind from a weak entry

    def test_exact_api_identity_upgrades_only_the_view_copy(self):
        detail = self.detail("--native", self.path)
        self.scan(detail)
        server = ServerInfo("llama-server", "http://local", model_path=str(self.path), n_ctx=4096)
        with patch("gputaskman.llm.read_gguf", return_value=gguf("qwen3", block_count=1, context_length=4096)):
            view = build_view(detail, GiB, 0, server)
        self.assertEqual(view.files[0].sources, ["path-arg", "api"])
        self.assertEqual(view.files[0].evidence, "reported (api)")
        self.assertEqual(detail.models[0].sources, ["path-arg"])

    def test_relative_api_model_path_and_log_file_resolve_against_target_cwd(self):
        with tempfile.TemporaryDirectory() as target, tempfile.TemporaryDirectory() as monitor:
            (Path(target) / "model.gguf").write_bytes(b"GGUF" + bytes(20))
            (Path(target) / "server.log").write_text("load_tensors: Vulkan0 model buffer size = 10 MiB\n",
                                                     encoding="utf-8")
            (Path(monitor) / "model.gguf").write_bytes(b"GGUF" + bytes(20))
            detail = ProcDetail(123, "llama-server", cmdline=["llama-server", "--log-file", "server.log"])
            server = ServerInfo("llama-server", "http://local", model_path="model.gguf")
            model = gguf("qwen3", block_count=1, context_length=4096)
            old = os.getcwd()
            os.chdir(monitor)
            try:
                with patch("gputaskman.procinfo.psutil.Process") as process, \
                        patch("gputaskman.llm.read_gguf", return_value=model):
                    process.return_value.cwd.return_value = target
                    view = build_view(detail, GiB, 0, server)
                self.assertEqual([f.path for f in view.files], [str(Path(target) / "model.gguf")])
                self.assertEqual(view.log_source, str(Path(target) / "server.log"))
                # Unknown cwd: neither path is guessed from the monitor's own directory.
                with patch("gputaskman.procinfo.psutil.Process") as process, \
                        patch("gputaskman.llm.read_gguf", return_value=model):
                    process.return_value.cwd.side_effect = PermissionError("protected")
                    view = build_view(detail, GiB, 0, server)
                self.assertEqual(view.files, [])
                self.assertIsNone(view.log_source)
            finally:
                os.chdir(old)

    def test_mixed_files_keep_stronger_selection_and_estimates(self):
        strong = MappedModel("real.gguf", 1000, 0, True, ["cmdline"], kind="LLM")
        weak = MappedModel(str(self.path), GiB, None, True, ["path-arg"])
        detail = self.detail()
        detail.models = [weak, strong]
        model = gguf("qwen3", block_count=1, context_length=4096)
        with patch("gputaskman.llm.read_gguf", return_value=model) as header:
            view = build_view(detail, GiB, 0, None)
            header.assert_called_once_with("real.gguf")
        self.assertEqual(view.files, [strong])
        self.assertEqual(view.other_files, [weak])
        self.assertTrue(ProcRow(123, detail.name, "LLM", ProcGpu(), detail).inside.startswith("real.gguf"))

    def test_table_text_json_and_screenshot_redaction_preserve_uncertainty(self):
        detail = self.detail("--native", self.path)
        self.scan(detail)
        s = snapshot()
        s.procs[0].detail, s.procs[0].llm, s.procs[0].kind = detail, None, "compute"
        before = to_dict(s)
        self.assertIn("path-arg (unproven): custom model.GGUF", s.procs[0].inside)
        self.assertIn("path-arg (not proven loaded)", to_text(s))
        data = to_dict(s)["processes"][0]
        self.assertEqual(data["model_files"][0]["sources"], ["path-arg"])
        self.assertIsNone(data["model_files"][0]["resident"])
        self.assertNotIn("llm", data)
        public = for_publication(s)
        self.assertEqual(public.procs[0].detail.models[0].path, self.path.name)
        detail.models = []
        after = to_dict(s)
        for key in ("attributed", "vram_used", "shared_used"):
            self.assertEqual(before[key], after[key])
        for key in ("vram_bytes", "shared_bytes", "committed_bytes", "paged_out_bytes", "engines"):
            self.assertEqual(before["processes"][0][key], after["processes"][0][key])


class ModelTests(unittest.TestCase):
    def test_diffusion_arguments_do_not_classify_text_encoder_as_llm(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("diffusion.gguf", "encoder.gguf", "vae.safetensors")]
            for path in paths:
                path.touch()
            cmd = ["sd-cli.exe", "--diffusion-model", str(paths[0]),
                   f"--llm={paths[1]}", "--vae", str(paths[2])]
            self.assertEqual(_models_from_cmdline(cmd), [str(path) for path in paths])
            self.assertEqual(_models_from_cmdline(["sd-cli.exe", f"--diffusion-model={paths[0]}"]), [str(paths[0])])
            d = ProcDetail(1, "sd-cli.exe", cmdline=cmd, runtimes=["ggml"],
                           models=[MappedModel(str(paths[1]), 0, 0, True, kind="LLM")])
            self.assertEqual(classify(d, {}), "diffusion")
            d.models[0].kind_hint = "decision model"
            self.assertEqual(classify(d, {}), "diffusion")
            self.assertIn("diffusion", AI_KINDS)

    def test_relative_model_flags_resolve_against_target_cwd(self):
        with tempfile.TemporaryDirectory() as target, tempfile.TemporaryDirectory() as monitor:
            loaded, decoy = Path(target) / "model.gguf", Path(monitor) / "model.gguf"
            loaded.touch()
            decoy.touch()
            cmd = ["llama-server", "-m", "model.gguf"]
            old = os.getcwd()
            os.chdir(monitor)
            try:
                with patch("gputaskman.procinfo.psutil.Process") as process:
                    process.return_value.cwd.return_value = target
                    self.assertEqual(_models_from_cmdline(cmd, 123), [str(loaded)])
                    process.assert_called_once_with(123)
                # The target's cwd is unknown: skip the path rather than guess with the monitor's cwd.
                with patch("gputaskman.procinfo.psutil.Process") as process:
                    process.return_value.cwd.side_effect = PermissionError("protected")
                    self.assertEqual(_models_from_cmdline(cmd, 123), [])
                self.assertEqual(_models_from_cmdline(cmd), [])
            finally:
                os.chdir(old)

    def test_repeated_model_flags_keep_every_file(self):
        with tempfile.TemporaryDirectory() as directory:
            old, new, projector, draft, first, second = [
                Path(directory) / name for name in (
                    "old.gguf", "new.gguf", "mmproj.gguf", "draft.gguf", "a.gguf", "b.gguf")]
            for path in (old, new, projector, draft, first, second):
                path.touch()
            cmd = ["llama-server", "--lora", str(first), "--model", str(old), "--mmproj", str(projector),
                   "--lora", str(second), f"--model={new}", "--model-draft", str(draft)]
            self.assertEqual(_models_from_cmdline(cmd), [
                str(first), str(old), str(projector), str(second), str(new), str(draft)])
            detail = ProcDetail(1, "llama-server", cmdline=cmd)
            with patch("gputaskman.procinfo._memory_maps", return_value=[]):
                ProcInspector().scan(detail)
            self.assertEqual({m.path for m in detail.models},
                             {str(first), str(old), str(projector), str(second), str(new), str(draft)})

    def test_layer_and_kv_estimates(self):
        model = GgufInfo(
            path="model.gguf", file_size=1000, version=3,
            metadata={"general.architecture": "test", "test.block_count": 2,
                      "test.attention.head_count": 4, "test.attention.head_count_kv": 2,
                      "test.embedding_length": 16},
            layer_bytes={0: 100, 1: 100}, output_bytes=50, token_embd_bytes=50,
        )
        self.assertEqual(model.gpu_weight_bytes(), 250)
        self.assertEqual(model.gpu_weight_bytes(1), 100)
        self.assertEqual(model.gpu_weight_bytes(0), 0)
        self.assertEqual(model.kv_bytes_per_token(), 64)

    def test_kv_estimate_leaves_out_the_recurrent_layers_of_a_hybrid_model(self):
        # llama.cpp keeps a per-token KV cache in attention layers only; a recurrent (linear-attention or
        # state-space) layer keeps a fixed-size state per sequence instead.
        def kv(**meta):
            return gguf("hybrid", block_count=4, **{"attention.head_count": 4, "attention.head_count_kv": 2,
                                                    "embedding_length": 16}, **meta).kv_bytes_per_token()
        self.assertEqual(kv(), 128)  # 32 bytes a layer at f16
        self.assertEqual(kv(**{"attention.recurrent_layers": [True, True, True, False]}), 32)
        self.assertEqual(kv(**{"attention.recurrent_layers": [1, 0, 1, 0]}), 64)  # uint32 and int32 arrays load too
        self.assertEqual(kv(full_attention_interval=2), 64)  # the 2nd and 4th layers attend
        self.assertEqual(kv(full_attention_interval=4, **{"attention.recurrent_layers": [False] * 4}), 128)
        # llama.cpp repeats a scalar across every layer and then ignores full_attention_interval
        self.assertEqual(kv(full_attention_interval=2, **{"attention.recurrent_layers": 0}), 128)
        self.assertEqual(kv(**{"attention.recurrent_layers": 1}), 0)
        for unusable in ({"full_attention_interval": 0}, {"full_attention_interval": True},
                         {"attention.recurrent_layers": [True, False]},  # llama.cpp refuses a wrong length
                         {"attention.recurrent_layers": [0.5] * 4}, {"attention.recurrent_layers": -1},
                         {"attention.recurrent_layers": True}):  # a scalar loads only as uint32
            with self.subTest(meta=unusable):
                self.assertEqual(kv(**unusable), 128)  # every layer counts, as without the keys

    def test_hybrid_model_kv_estimate_counts_its_attention_layers_only(self):
        model = gguf("qwen4exp", block_count=4, context_length=4096, full_attention_interval=4,
                     **{"attention.head_count": 4, "attention.head_count_kv": 2, "embedding_length": 16})
        d = ProcDetail(7, "llama-server.exe", cmdline=["llama-server.exe", "-c", "1024"],
                       models=[MappedModel("m.gguf", 1000, None, True, ["mapped"])])
        with patch("gputaskman.llm.read_gguf", return_value=model):
            v = build_view(d, GiB, 0, None)
        self.assertEqual(v.kv_per_token, 32)
        self.assertEqual(next(s.bytes for s in v.segments if s.kind == "kv"), 32 * 1024)
        self.assertIn("Hybrid model: the KV estimate counts the 1 attention layer only; the other 3 are recurrent "
                      "and keep a fixed-size state per sequence, not a per-token KV cache.", v.notes)

    def test_external_per_layer_embedding_table_is_listed_as_a_side_file(self):
        main = gguf("qwen4exp", block_count=2, context_length=4096, **{"general.name": "Qwen4"})
        ple = GgufInfo(path="ple.gguf", file_size=8192, version=3, tensor_bytes=8192, ple_bytes=8192)
        row = ProcRow(1, "llama-server.exe", "LLM", ProcGpu(dedicated=GiB), ProcDetail(1, "llama-server.exe"),
                      LlmView(models=[main, ple]))
        self.assertEqual(row.inside, "Qwen4 0 ?, +per-layer embeddings")

    def write_qwen4_split(self, directory: str) -> tuple[str, str]:
        first, second = (os.path.join(directory, f"Qwen4-UD-Q4_K_XL-{i:05d}-of-00002.gguf") for i in (1, 2))
        Path(first).write_bytes(gguf_model({**LLM_META, "general.name": "Qwen4", **split_meta(0, 2, 4)}, [
            ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024), ("output.weight", 256)]))
        Path(second).write_bytes(gguf_model(split_meta(1, 2, 4), [("per_layer_token_embd.weight", 8192)]))
        return first, second

    def test_split_model_parts_are_one_model_in_the_breakdown(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = self.write_qwen4_split(directory)
            d = ProcDetail(1, "llama-server.exe", models=[
                MappedModel(first, os.path.getsize(first), None, True, ["mapped", "cmdline"]),
                MappedModel(second, os.path.getsize(second), None, True, ["mapped"])])
            v = build_view(d, 4096, 0, None)
        self.assertEqual([g.path for g in v.models], [first])
        self.assertEqual(v.files[0].sources, ["mapped", "cmdline"])
        self.assertEqual(v.segments[0].label, "weights")
        self.assertEqual(v.segments[0].bytes, 1024 + 1024 + 256)  # the per-layer table stays on the CPU
        self.assertFalse([n for n in v.notes if "Weights need" in n])
        row = ProcRow(1, "llama-server.exe", "LLM", ProcGpu(dedicated=4096), d, v)
        self.assertEqual(row.inside, "Qwen4 10496 ?")

    def test_later_split_part_alone_names_the_whole_model(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = self.write_qwen4_split(directory)
            d = ProcDetail(1, "llama-server.exe",
                           models=[MappedModel(second, os.path.getsize(second), None, True, ["mapped"])])
            v = build_view(d, 4096, 0, None)
        self.assertEqual([(g.path, g.name) for g in v.models], [(first, "Qwen4")])

    def test_missing_split_part_is_noted(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = self.write_qwen4_split(directory)
            os.remove(second)
            d = ProcDetail(1, "llama-server.exe",
                           models=[MappedModel(first, os.path.getsize(first), None, True, ["mapped"])])
            v = build_view(d, 4096, 0, None)
        self.assertIn("Split GGUF: 1 of 2 part files found", " ".join(v.notes))

    def test_unreadable_part_one_is_noted_without_borrowing_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = self.write_qwen4_split(directory)
            Path(first).write_bytes(b"corrupt")
            d = ProcDetail(1, "llama-server.exe",
                           models=[MappedModel(second, os.path.getsize(second), None, True, ["mapped"])])
            v = build_view(d, 4096, 0, None)
        notes = " ".join(v.notes)
        self.assertIn(f"{os.path.basename(first)} could not be read", notes)
        self.assertIn("part 1 was not read, so model metadata", notes)
        self.assertIn("KV-cache estimate", notes)
        self.assertEqual((v.models[0].arch, v.models[0].n_layers, v.kv_per_token), ("?", 0, None))

    def test_missing_part_one_and_unreadable_later_part_are_both_noted(self):
        with tempfile.TemporaryDirectory() as directory:
            parts = [os.path.join(directory, f"m-{i:05d}-of-00003.gguf") for i in (1, 2, 3)]
            Path(parts[1]).write_bytes(gguf_model({**LLM_META, **split_meta(1, 3, 2)}, [
                ("blk.16.attn_q.weight", 4096), ("token_embd.weight", 2048)]))
            Path(parts[2]).write_bytes(b"corrupt")
            d = ProcDetail(1, "llama-server.exe",
                           models=[MappedModel(parts[1], os.path.getsize(parts[1]), None, True, ["mapped"])])
            v = build_view(d, 8192, 0, None)
        notes = " ".join(v.notes)
        self.assertIn("Split GGUF: 1 of 3 part files found", notes)
        self.assertIn(f"{os.path.basename(parts[2])} could not be read", notes)
        self.assertIn("part 1 was not read, so model metadata", notes)
        self.assertEqual((v.models[0].arch, v.models[0].n_layers, v.models[0].gpu_weight_bytes()), ("?", 0, 4096))
        self.assertIsNone(v.kv_per_token)

    def test_file_that_is_not_a_part_of_the_split_is_noted(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = self.write_qwen4_split(directory)
            Path(second).write_bytes(gguf_model({}, [("blk.0.attn_k.weight", 4096)]))  # no split keys
            d = ProcDetail(1, "llama-server.exe",
                           models=[MappedModel(first, os.path.getsize(first), None, True, ["mapped"])])
            v = build_view(d, 4096, 0, None)
        self.assertIn(f"Split GGUF: 1 of 2 part files found next to {os.path.basename(first)}; "
                      f"{os.path.basename(second)} is left out because its split.no or split.count does not match",
                      " ".join(v.notes))

    def test_split_model_is_merged_once_however_many_parts_are_mapped(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [os.path.join(directory, f"Big-{i + 1:05d}-of-00004.gguf") for i in range(4)]
            for i, path in enumerate(paths):
                meta = {**LLM_META, **split_meta(0, 4, 4)} if i == 0 else split_meta(i, 4, 4)
                Path(path).write_bytes(gguf_model(meta, [(f"blk.{i % 2}.ffn_up.weight", 1024)]))
            d = ProcDetail(1, "llama-server.exe",
                           models=[MappedModel(path, 1024, None, True, ["mapped"]) for path in reversed(paths)])
            with patch("gputaskman.llm.merge_split", wraps=merge_split) as merge:
                v = build_view(d, 8192, 0, None)
        self.assertEqual((merge.call_count, len(v.models)), (1, 1))
        self.assertEqual(v.source_files, [paths])  # in part order, whichever part the process was seen using first

    def test_part_seen_in_the_process_is_the_file_shown(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = self.write_qwen4_split(directory)
            d = ProcDetail(1, "llama-server.exe",
                           models=[MappedModel(second, os.path.getsize(second), None, True, ["mapped"])])
            v = build_view(d, 4096, 0, None)
        s = snapshot()
        s.procs[0] = ProcRow(1, "llama-server.exe", "LLM", ProcGpu(dedicated=4096), d, v)
        model = to_dict(s)["processes"][0]["llm"]["models"][0]
        self.assertEqual((model["path"], model["source_files"], model["sources"]), (first, [second], ["mapped"]))
        self.assertIn(f"{os.path.basename(second)}  evidence: in use (mapped)", to_text(s))
        both = LlmView(models=v.models, files=v.files, source_files=[[first, second]])
        self.assertEqual(both.file_label(0), f"{os.path.basename(first)} +1 part")

    def test_lmstudio_confirms_a_split_model_as_one_model(self):
        lms = ServerInfo("lmstudio", "http://127.0.0.1:1234", models=[{"name": "qwen4", "ctx": 32768}])
        with tempfile.TemporaryDirectory() as directory:
            first, second = (os.path.join(directory, f"Big-{i:05d}-of-00002.gguf") for i in (1, 2))
            Path(first).write_bytes(gguf_model({**LLM_META, **split_meta(0, 2, 2)}, [("blk.0.attn_q.weight", 1024)]))
            Path(second).write_bytes(gguf_model(split_meta(1, 2, 2), [("blk.1.attn_q.weight", 1024)]))
            shards = [MappedModel(first, 1, None, True, ["mapped"], kind="LLM"),
                      MappedModel(second, 1, None, True, ["mapped"], kind="model")]
            v = build_view(ProcDetail(1, "lms", models=shards), 4096, 0, lms)
            self.assertEqual((len(v.models), v.files[0].sources, v.n_ctx), (1, ["mapped", "api"], 32768))

            _q1, q2 = self.write_qwen4_split(directory)
            ple = MappedModel(q2, 1, None, True, ["mapped"], kind="per-layer embeddings")
            v = build_view(ProcDetail(1, "lms", models=[ple]), 4096, 0, lms)
            self.assertEqual((len(v.models), v.files[0].sources, v.n_ctx), (1, ["mapped", "api"], 32768))

            solo = os.path.join(directory, "solo.gguf")
            Path(solo).write_bytes(gguf_model(LLM_META, [("blk.0.attn_q.weight", 1024)]))
            two = [MappedModel(solo, 1, None, True, ["mapped"], kind="LLM"), ple]
            v = build_view(ProcDetail(1, "lms", models=two), 4096, 0, lms)
            self.assertEqual(len(v.models), 2)  # one listed model, two loaded: no one-to-one match
            self.assertFalse([f for f in v.files if "api" in f.sources])

    def test_unreadable_split_metadata_is_a_note_not_a_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "bad-00001-of-00002.gguf")
            Path(path).write_bytes(gguf_model({**LLM_META, "split.count": "two"}, [("blk.0.attn_q.weight", 1024)]))
            v = build_view(ProcDetail(1, "llama-server.exe",
                                      models=[MappedModel(path, 1024, None, True, ["mapped"])]), 4096, 0, None)
        self.assertEqual(v.models, [])
        self.assertIn("bad-00001-of-00002.gguf: the GGUF header could not be read (invalid split.count",
                      " ".join(v.notes))

    def test_truncated_model_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truncated.gguf"
            path.write_bytes(b"GGUF")
            self.assertIsNotNone(read_gguf(str(path)).error)

    def test_flags_include_equals_and_gpu_layers(self):
        self.assertEqual(parse_flags(["server", "--ctx-size=8192", "-ngl", "all", "--cache-type-k=q8_0"]),
                         {"ctx": 8192, "ngl": -1, "ctk": "q8_0"})

    def test_gpu_buffers_exclude_host_and_cpu(self):
        for device in ("CPU", "CPU_Mapped", "CUDA_Host", "Vulkan_Host"):
            self.assertFalse(is_gpu_device(device))
        for device in ("CUDA0", "Vulkan0"):
            self.assertTrue(is_gpu_device(device))

    def test_latest_load_and_multiple_kv_buffers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                "load_tensors: CUDA0 model buffer size = 900 MiB\n"
                "llama_context: CUDA0 KV buffer size = 800 MiB\n"
                "new load\n"
                "load_tensors: CPU_Mapped model buffer size = 30 MiB\n"
                "load_tensors: CUDA0 model buffer size = 100 MiB\n"
                "llama_context: CUDA0 KV buffer size = 20 MiB\n"
                "llama_context: CUDA0 KV buffer size = 10 MiB\n"
                "llama_context: CUDA0 compute buffer size = 5 MiB\n",
                encoding="utf-8",
            )
            records = parse_load_log(str(path))
            self.assertEqual([(r.device, r.kind, r.bytes // MiB) for r in records], [
                ("CPU_Mapped", "weights", 30), ("CUDA0", "weights", 100), ("CUDA0", "kv", 20),
                ("CUDA0", "kv", 10), ("CUDA0", "compute", 5),
            ])
            self.assertTrue(all(r.timestamp is None and r.timestamp_issue == "missing" for r in records))

    def test_log_tail_does_not_read_old_or_partial_records(self):
        prefix = b"2026-01-01T10:00:00Z load_tensors: "
        clipped = b"CUDA0 model buffer size = 900 MiB\n"
        latest = b"load_tensors: CPU model buffer size = 10 MiB\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_bytes(prefix + clipped + b"\n" * ((512 << 10) - len(clipped) - len(latest)) + latest)
            records = parse_load_log(str(path))
        self.assertEqual([(r.device, r.bytes, r.timestamp) for r in records], [("CPU", 10 * MiB, None)])

    def test_long_unbroken_log_line_does_not_stall_the_parse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                "load_tensors: CUDA0 model buffer size = 100 MiB\n" + "A" * 200_000 + "\n",
                encoding="utf-8",
            )
            started = time.perf_counter()
            records = parse_load_log(str(path))
            elapsed = time.perf_counter() - started
        self.assertEqual([(r.device, r.kind, r.bytes // MiB) for r in records], [("CUDA0", "weights", 100)])
        self.assertLess(elapsed, 5.0)

    def test_malformed_or_overflowing_buffer_sizes_are_skipped(self):
        huge = "9" * 400
        text = "\n".join([
            "load_tensors: CUDA0 model buffer size = 100 MiB",
            "load_tensors: CUDA0 KV buffer size = 1.2.3 MiB",
            "load_tensors: CUDA0 KV buffer size = . MiB",
            f"load_tensors: CUDA0 compute buffer size = {huge} MiB",
            'msg="kv cache" device=CUDA0 size="1.2.3 MiB"',
            f'msg="compute graph" device=CUDA0 size="{huge} GiB"',
            'msg="compute graph" device=CUDA0 size="25 MiB"',
        ]) + "\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(text, encoding="utf-8")
            records = parse_load_log(str(path))
        self.assertEqual([(r.device, r.kind, r.bytes // MiB) for r in records], [
            ("CUDA0", "weights", 100),
            ("CUDA0", "compute", 25),
        ])


def gguf(arch: str, **meta) -> GgufInfo:
    md = {"general.architecture": arch}
    md.update({k if k.startswith(("general.", "stt.")) else f"{arch}.{k}": v for k, v in meta.items()})
    return GgufInfo(path=f"{arch}.gguf", file_size=1000, version=3, metadata=md, layer_bytes={0: 400},
                    tensor_bytes=400)


LAYA = dict(block_count=30, context_length=8192, **{"decision.type": "laya", "attention.causal": False})


def two_gpu_llama_collector() -> Collector:
    """A llama-server split across two 32 GB Radeons (--tensor-split), beside an iGPU and a guessed owner."""
    shown = Adapter(1, "AMD Radeon AI PRO R9700", 0x1002, 32 * GiB, 0, False)
    second = Adapter(2, "AMD Radeon AI PRO R9700", 0x1002, 32 * GiB, 0, False)
    igpu = Adapter(3, "Intel UHD Graphics 770", 0x8086, 128 * MiB, 16 * GiB, False)
    guessed = Adapter(4, "AMD Radeon AI PRO R9700", 0x1002, 32 * GiB, 0, False)
    c = Collector.__new__(Collector)
    c.adapter, c.adapters = shown, [shown, second, igpu, guessed]
    c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
    c.nvml = Mock(ok=False)
    c.adl, c.amdsmi = Mock(**{"sample.return_value": None}), Mock(**{"sample.return_value": None})
    c.counters = Mock(host_procs={})
    c.counters.sample.return_value = ({
        1: {7: ProcGpu(dedicated=25 * GiB, shared=2 * GiB, committed=27 * GiB)},
        2: {7: ProcGpu(dedicated=26 * GiB, shared=2 * GiB, committed=28 * GiB)},
        3: {7: ProcGpu(dedicated=GiB, committed=GiB)},  # an iGPU's "dedicated" is system RAM
        4: {7: ProcGpu(attributed=False, inferred=5 * GiB, inferred_by="order")},  # a guess, not measured
    }, {1: AdapterGpu(dedicated=25 * GiB, shared=2 * GiB)})
    c.inspector, c.prober = Mock(), Mock()
    c.inspector.exclusive_ports.return_value = []  # PID 7 can be a real process with parents on Linux
    c.inspector.get.return_value = ProcDetail(
        7, "llama-server.exe", runtimes=["ggml"],
        models=[MappedModel("m.gguf", 30 * GiB, None, True, ["mapped"], kind="LLM")])
    c.prober.get.return_value = None
    c.prober.locked_port.return_value = None
    return c


class MultiGpuWeightTests(unittest.TestCase):
    """llama.cpp --tensor-split puts layers on several GPUs; one process then holds VRAM on each of them."""

    def view(self, vram: int, other: int, others: int, cmdline: list[str] | None = None, unread: int = 0,
             unknown: int = 0, **meta) -> LlmView:
        model = gguf("qwen3", block_count=2, context_length=4096, **meta)
        model.layer_bytes = {0: 15 * GiB, 1: 15 * GiB}  # 30 GiB of weights, more than one GPU holds
        d = ProcDetail(7, "llama-server.exe", cmdline=cmdline or [],
                       models=[MappedModel("m.gguf", 30 * GiB, None, True, ["mapped"])])
        with patch("gputaskman.llm.read_gguf", return_value=model):
            return build_view(d, vram, 0, None, other_gpu_vram=other, other_gpus=others, unread_gpus=unread,
                              unknown_gpus=unknown)

    def test_weights_split_across_gpus_are_compared_with_vram_on_all_of_them(self):
        v = self.view(25 * GiB, 26 * GiB, 1)
        self.assertFalse([n for n in v.notes if "Weights need" in n])
        self.assertIn("also holds 26.00 GB of VRAM on 1 other GPU", " ".join(v.notes))

    def test_this_gpu_shows_an_estimated_share_of_the_split_weights(self):
        v = self.view(25 * GiB, 26 * GiB, 1)
        weights, rest = v.segments
        self.assertEqual(weights.label, "weights, this GPU's share (est.)")
        self.assertEqual(weights.bytes, 30 * GiB * 25 // 51)  # in proportion to its 25 of 51 GiB
        self.assertEqual((rest.kind, rest.bytes), ("unknown", 25 * GiB - weights.bytes))
        self.assertIn("this GPU's share in proportion to the process's VRAM on each GPU", " ".join(v.notes))

    def test_single_device_launch_does_not_assign_weights_or_kv_to_unmatched_gpus(self):
        main, peer = 24_805_130_240, 192_184_320  # R9700 pair, issue 173
        for flags in (["-sm", "none", "-mg", "1"], ["--device", "ROCm1"]):
            for held, other in ((main, peer), (peer, main)):
                with self.subTest(flags=flags, held=held):
                    v = self.view(held, other, 1, ["llama-server.exe", "-c", "8192", *flags],
                                  **{"attention.head_count": 8, "attention.head_count_kv": 8,
                                     "attention.key_length": 128, "attention.value_length": 128})
                    self.assertEqual([(s.kind, s.bytes) for s in v.segments], [("unknown", held)])
                    self.assertEqual(v.models[0].gpu_weight_bytes(), 30 * GiB)
                    notes = " ".join(v.notes)
                    self.assertIn(f"also holds {gb(other)} of VRAM on 1 other GPU", notes)
                    self.assertIn("per-GPU weights and KV estimates are omitted", notes)
                    self.assertNotIn("Weights need", notes)

    def test_single_device_with_unread_peer_does_not_guess_placement(self):
        cmd = ["llama-server.exe", "-dev", "ROCm1"]
        v = self.view(183 * MiB, 0, 0, cmd, unread=1)
        self.assertEqual([(s.kind, s.bytes) for s in v.segments], [("unknown", 183 * MiB)])
        self.assertIn("not read", " ".join(v.notes))
        v = self.view(30 * GiB, 0, 0, cmd)
        self.assertEqual((v.segments[0].kind, v.segments[0].bytes), ("weights", 30 * GiB))

    def test_final_multi_device_options_still_use_proportional_estimates(self):
        v = self.view(25 * GiB, 26 * GiB, 1,
                      ["llama-server.exe", "-sm", "none", "-dev", "ROCm1",
                       "--split-mode=layer", "--device=ROCm1,ROCm0"])
        self.assertEqual(v.segments[0].label, "weights, this GPU's share (est.)")

    def test_kv_cache_is_shared_out_like_the_weights(self):
        v = self.view(25 * GiB, 26 * GiB, 1, ["llama-server.exe", "-c", "262144"],
                      **{"attention.head_count": 8, "attention.head_count_kv": 8,
                         "attention.key_length": 128, "attention.value_length": 128})  # 8 KiB a token: 2 GiB
        weights, kv, rest = v.segments
        self.assertEqual(kv.label, "KV cache (262,144 ctx, f16) est., this GPU's share")
        self.assertEqual(kv.bytes, 2 * GiB * 25 // 51)
        self.assertEqual((rest.kind, rest.bytes), ("runtime", 25 * GiB - weights.bytes - kv.bytes))

    def test_weights_beyond_every_gpu_are_still_flagged(self):
        v = self.view(10 * GiB, 10 * GiB, 1)
        self.assertIn("Weights need ~30.00 GB but the process holds 20.00 GB of VRAM on 2 GPUs",
                      " ".join(v.notes))
        self.assertEqual(v.segments[0].bytes, 10 * GiB)  # a share never exceeds what this GPU holds

    def test_one_gpu_keeps_the_old_check(self):
        v = self.view(10 * GiB, 0, 0)
        self.assertIn("Weights need ~30.00 GB but the process holds 10.00 GB of VRAM: ", " ".join(v.notes))
        self.assertNotIn("also holds", " ".join(v.notes))

    def test_collector_passes_measured_vram_of_the_same_pid_on_other_gpus(self):
        with patch("gputaskman.collector.BACKEND", "wddm"), \
                patch("gputaskman.collector.build_view", return_value=LlmView()) as view:
            two_gpu_llama_collector().sample()
        self.assertEqual(view.call_args.args[1], 25 * GiB)
        self.assertEqual((view.call_args.kwargs["other_gpu_vram"], view.call_args.kwargs["other_gpus"]),
                         (26 * GiB, 1))
        self.assertEqual(view.call_args.kwargs["unknown_gpus"], 1)  # the guessed owner: unknown, not zero

    def test_integrated_gpu_is_left_out_on_both_sides(self):
        # An iGPU's memory is system RAM: it is neither a peer of a discrete GPU nor split with them.
        c = two_gpu_llama_collector()
        c.adapter = c.adapters[2]  # the Intel UHD 770
        with patch("gputaskman.collector.BACKEND", "wddm"), \
                patch("gputaskman.collector.build_view", return_value=LlmView()) as view:
            c.sample()
        self.assertEqual((view.call_args.kwargs["other_gpu_vram"], view.call_args.kwargs["other_gpus"]), (0, 0))

    def test_linux_integrated_peer_is_known_by_its_drm_card(self):
        # On Linux an Intel iGPU's adapter has no shared-memory size, so the Windows heuristic can't see it.
        c = two_gpu_llama_collector()
        linux_igpu = Adapter(5, "Intel UHD Graphics", 0x8086, 0, 0, False)
        self.assertFalse(linux_igpu.integrated_gpu)
        c.adapters.append(linux_igpu)
        c._note_drm_cards([DrmCard(key=5, pdev="0000:00:02.0", sysfs="/x/card1/device", driver="i915",
                                   vendor_id=0x8086, device_id=0xA782, name="Intel UHD Graphics", vram_total=0,
                                   integrated=True, intel=True)], read=True)
        per_luid = {1: {7: ProcGpu(dedicated=25 * GiB)}, 2: {7: ProcGpu(dedicated=26 * GiB)},
                    4: {}, 5: {7: ProcGpu(dedicated=GiB)}}
        self.assertEqual(c._other_gpu_vram(per_luid, 1, 7), (26 * GiB, 1, 0, 0))

    def test_gpus_whose_processes_are_not_read_are_counted_as_unread(self):
        # Native Linux reads AMD and Intel processes (DRM fdinfo) only when one of those GPUs is shown.
        c = two_gpu_llama_collector()
        amd = DrmCard(key=2, pdev="0000:43:00.0", sysfs="/x/card2/device", driver="amdgpu", vendor_id=0x1002,
                      device_id=0x7551, name="AMD Radeon AI PRO R9700", vram_total=32 * GiB, integrated=False)
        c._note_drm_cards([amd], read=False)
        per_luid = {1: {7: ProcGpu(dedicated=25 * GiB)}, 4: {}}
        self.assertEqual(c._other_gpu_vram(per_luid, 1, 7), (0, 0, 1, 0))

    def test_unsampled_discrete_peers_are_counted_as_unread(self):
        # WDDM with a TCC/MCDM peer, TCC selected, failed/empty PDH, missing/fallback Local Usage,
        # or a peer absent from per_luid without a measured <1 MiB WDDM adapter total: unread, not empty.
        c = two_gpu_llama_collector()
        wddm_a, wddm_b, igpu = c.adapters[0], c.adapters[1], c.adapters[2]
        tcc_peer = TccAdapter(10, "NVIDIA P102-100", 0x10DE, 10 * GiB, 0, False, (0x04, 0, 0), driver_model="TCC")
        mcdm_peer = TccAdapter(11, "NVIDIA Compute", 0x10DE, 16 * GiB, 0, False, (0x05, 0, 0), driver_model="MCDM")

        # Failed / empty PDH collect.
        c.adapters = [wddm_a, wddm_b, igpu]
        c.adapter = wddm_a
        with patch("gputaskman.collector.BACKEND", "wddm"):
            self.assertEqual(c._other_gpu_vram({}, 1, 7, adapters={}), (0, 0, 1, 0))
            # Adapter missing from per_luid with unknown or non-zero adapter dedicated total is unread.
            self.assertEqual(c._other_gpu_vram({1: {7: ProcGpu(dedicated=25 * GiB)}}, 1, 7,
                                               adapters={1: AdapterGpu(dedicated=25 * GiB)}), (0, 0, 1, 0))
            self.assertEqual(c._other_gpu_vram({1: {7: ProcGpu(dedicated=25 * GiB)}}, 1, 7,
                                               adapters={1: AdapterGpu(), 2: AdapterGpu()}), (0, 0, 1, 0))
            self.assertEqual(c._other_gpu_vram({1: {7: ProcGpu(dedicated=25 * GiB)}}, 1, 7,
                                               adapters={1: AdapterGpu(dedicated=25 * GiB),
                                                         2: AdapterGpu(dedicated=12 * GiB)}), (0, 0, 1, 0))
            # Transient PDH Local Usage failure (only engine counters present while adapter shows VRAM used).
            engine_only = ProcGpu(available={"engine"})
            self.assertEqual(c._other_gpu_vram({1: {7: ProcGpu(dedicated=25 * GiB)}, 2: {8: engine_only}}, 1, 7,
                                               adapters={1: AdapterGpu(dedicated=25 * GiB),
                                                         2: AdapterGpu(dedicated=12 * GiB)}), (0, 0, 1, 0))
            # Only a measured <1 MiB adapter dedicated total proves an omitted WDDM peer is empty.
            self.assertEqual(c._other_gpu_vram({1: {7: ProcGpu(dedicated=25 * GiB)}}, 1, 7,
                                               adapters={1: AdapterGpu(dedicated=25 * GiB),
                                                         2: AdapterGpu(dedicated=0.0)}), (0, 0, 0, 0))

        # Non-WDDM backend does not assume an adapter omitted from per_luid is empty.
        with patch("gputaskman.collector.BACKEND", "nvml"):
            self.assertEqual(c._other_gpu_vram({1: {7: ProcGpu(dedicated=25 * GiB)}}, 1, 7,
                                               adapters={1: AdapterGpu(dedicated=25 * GiB),
                                                         2: AdapterGpu(dedicated=0.0)}), (0, 0, 1, 0))

        # WDDM with TCC/MCDM peers: PDH never covers TCC/MCDM.
        c.adapters = [wddm_a, tcc_peer, mcdm_peer, igpu]
        with patch("gputaskman.collector.BACKEND", "wddm"):
            self.assertEqual(c._other_gpu_vram({1: {7: ProcGpu(dedicated=25 * GiB)}}, 1, 7,
                                               adapters={1: AdapterGpu(dedicated=25 * GiB),
                                                         10: AdapterGpu(dedicated=0.0)}), (0, 0, 2, 0))

        # TCC as the selected GPU: TccCounters reads only its own adapter, so every discrete peer is unread.
        c.adapters = [wddm_a, tcc_peer, mcdm_peer, igpu]
        c.adapter = tcc_peer
        with patch("gputaskman.collector.BACKEND", "wddm"):
            self.assertEqual(c._other_gpu_vram({10: {7: ProcGpu(dedicated=8 * GiB)}}, 10, 7,
                                               adapters={10: AdapterGpu(dedicated=8 * GiB)}), (0, 0, 2, 0))

        # Missing or fallback Local Usage counter on WDDM never treats peer as empty or budgets fallback bytes.
        c.adapters = [wddm_a, wddm_b, igpu]
        c.adapter = wddm_a
        c.counters = SimpleNamespace(dedicated_counter_missing=True, fallback_counters=set())
        with patch("gputaskman.collector.BACKEND", "wddm"):
            self.assertEqual(c._other_gpu_vram({1: {7: ProcGpu(dedicated=25 * GiB)}, 2: {}}, 1, 7,
                                               adapters={2: AdapterGpu(dedicated=0.0)}), (0, 0, 1, 0))
        c.counters = SimpleNamespace(dedicated_counter_missing=False, fallback_counters={"dedicated"})
        fallback_peer = ProcGpu(available=set(), wddm_dedicated_usage=18 * GiB)
        with patch("gputaskman.collector.BACKEND", "wddm"):
            self.assertEqual(c._other_gpu_vram({1: {}, 2: {}}, 1, 7,
                                               adapters={2: AdapterGpu(dedicated=0.0)}), (0, 0, 1, 0))
            self.assertEqual(c._other_gpu_vram({1: {}, 2: {7: fallback_peer}}, 1, 7), (0, 0, 0, 1))

        # NVML process_status failure is unread; unresolved container host_procs on a peer is unknown.
        c.counters = SimpleNamespace(process_status={2: "NVML compute process list failed"}, host_procs={})
        with patch("gputaskman.collector.BACKEND", "nvml"):
            self.assertEqual(c._other_gpu_vram({1: {}, 2: {}}, 1, 7), (0, 0, 1, 0))
        c.counters = SimpleNamespace(process_status={}, host_procs={2: {99: ProcGpu(dedicated=10 * GiB)}})
        with patch("gputaskman.collector.BACKEND", "nvml"):
            self.assertEqual(c._other_gpu_vram({1: {}, 2: {}}, 1, 7), (0, 0, 0, 1))

    def test_a_listed_peer_whose_vram_is_not_measured_is_unknown_not_absent(self):
        # NVML can hide a process's memory, and DRM can't prove a client's buffers private: the process is
        # listed on that GPU, so it may hold VRAM there. A measured 0 and an unlisted PID hold none.
        c = two_gpu_llama_collector()
        hidden = ProcGpu(attributed=False)
        hidden.available.discard("dedicated")
        for peer in (ProcGpu(attributed=False), hidden, ProcGpu(attributed=False, inferred=5 * GiB,
                                                                   inferred_by="consistent")):
            with self.subTest(peer=peer):
                per_luid = {1: {7: ProcGpu(dedicated=25 * GiB)}, 2: {7: peer}, 4: {}}
                self.assertEqual(c._other_gpu_vram(per_luid, 1, 7), (0, 0, 0, 1))
        no_dedicated = ProcGpu(dedicated=26 * GiB)
        no_dedicated.available.discard("dedicated")
        self.assertEqual(c._other_gpu_vram({1: {}, 2: {7: no_dedicated}, 4: {}}, 1, 7), (0, 0, 0, 1))
        self.assertEqual(c._other_gpu_vram({1: {}, 2: {7: ProcGpu()}, 4: {}}, 1, 7), (0, 0, 0, 0))
        self.assertEqual(c._other_gpu_vram({1: {}, 2: {8: ProcGpu(attributed=False)}, 4: {}}, 1, 7), (0, 0, 0, 0))

    def test_unread_gpus_are_named_when_this_gpu_gets_a_share(self):
        v = self.view(25 * GiB, 26 * GiB, 1, unread=1)
        self.assertIn("is not read while this GPU is shown, so it is unknown, not zero, and the weights check and "
                      "this GPU's share leave it out.", " ".join(v.notes))

    def test_unread_gpus_are_named_when_weights_do_not_fit(self):
        v = self.view(10 * GiB, 0, 0, unread=1)
        self.assertIn("This process's VRAM on 1 other GPU is not read while this GPU is shown",
                      " ".join(v.notes))
        self.assertFalse([n for n in self.view(40 * GiB, 0, 0, unread=1).notes if "not read" in n])

    def test_unknown_gpus_are_named_when_this_gpu_gets_a_share(self):
        v = self.view(25 * GiB, 26 * GiB, 1, unknown=1)
        self.assertIn("This process's VRAM on 1 other GPU is not measured (the driver hides it, or its owner is not "
                      "proven), so it is unknown, not zero, and the weights check and this GPU's share leave it "
                      "out.", v.notes)

    def test_unknown_gpus_are_named_when_weights_do_not_fit(self):
        v = self.view(10 * GiB, 0, 0, unknown=2)
        self.assertIn("This process's VRAM on 2 other GPUs is not measured (the driver hides it, or its owner is "
                      "not proven), so it is unknown, not zero, and the weights check leaves it out.", v.notes)
        self.assertFalse([n for n in self.view(40 * GiB, 0, 0, unknown=1).notes if "not measured" in n])


class SharedMemoryPressureTests(unittest.TestCase):
    """Shared (system RAM) GPU memory is often pinned or host-visible buffers; only a nearly full GPU makes it
    look like overflow."""

    def shared_notes(self, shared: float = 2.54 * GiB, **device) -> list[str]:
        v = build_view(ProcDetail(7, "llama-server.exe"), 25 * GiB, shared, None, **device)
        return [n for n in v.notes if "shared gpu memory" in n.lower()]

    def test_shared_memory_with_plenty_of_free_vram_is_a_plain_note(self):
        (note,) = self.shared_notes(vram_free=6.8 * GiB, vram_total=32 * GiB)
        self.assertFalse(note.startswith("!"))
        self.assertIn("2.54 GB is in shared GPU memory (system RAM) while 6.80 GB of VRAM is free", note)
        self.assertNotIn("unlikely", note.lower())
        self.assertIn("pinned or host-visible buffers", note)
        self.assertIn("counters cannot tell them apart", note)

    def test_significant_shared_memory_with_more_than_ten_percent_free_explains_ambiguity(self):
        # >10% free VRAM does not rule out overflow (for example a 12 GB allocation cannot fit in 6.8 GB free).
        (note,) = self.shared_notes(shared=12 * GiB, vram_free=6.8 * GiB, vram_total=32 * GiB)
        self.assertFalse(note.startswith("!"))
        self.assertIn("12.00 GB is in shared GPU memory (system RAM) while 6.80 GB of VRAM is free", note)
        self.assertNotIn("unlikely", note.lower())
        self.assertIn("pinned or host-visible buffers", note)
        self.assertIn("VRAM fallback", note)
        self.assertIn("counters cannot tell them apart", note)

    def test_shared_memory_on_a_nearly_full_gpu_is_a_warning(self):
        (note,) = self.shared_notes(vram_free=GiB, vram_total=32 * GiB)
        self.assertTrue(note.startswith("! 2.54 GB is in SHARED GPU memory (system RAM over PCIe) with "
                                        "1.00 GB of VRAM free"), note)
        self.assertNotIn("full VRAM", note)
        self.assertIn("pinned or host-visible buffers", note)

    def test_unknown_free_vram_keeps_the_warning(self):
        (note,) = self.shared_notes()
        self.assertTrue(note.startswith("! 2.54 GB is in SHARED GPU memory (system RAM over PCIe). "), note)
        self.assertIn("pinned or host-visible buffers", note)

    def test_small_shared_memory_needs_no_note(self):
        self.assertEqual(self.shared_notes(100 * MiB, vram_free=GiB, vram_total=32 * GiB), [])

    def test_snapshot_pressure_follows_free_vram(self):
        s = snapshot()  # 16 GiB card
        for used, free, pressure in ((10 * GiB, 6 * GiB, False), (15 * GiB, GiB, True), (None, None, True)):
            with self.subTest(used=used):
                s.vram_used = used
                self.assertEqual((s.vram_free, s.vram_pressure), (free, pressure))

    def test_snapshot_free_vram_uses_nvml_free_where_nvml_reports_memory(self):
        s = snapshot()
        s.backend = "nvml"
        self.assertIsNone(s.vram_free)  # NVML's used can include reserved memory: never derive free from it
        s.nv = SimpleNamespace(source="NVML", mem_free=5 * GiB)
        self.assertEqual(s.vram_free, 5 * GiB)

    def test_c2c_keeps_local_budget_peer_and_counter_requirements(self):
        c = two_gpu_llama_collector()
        c.adapter = c.adapters[0] = TccAdapter(123, "Compute", 0x10de, 32 * GiB, 0, False,
                                              (6, 0, 0), 9, "MCDM")
        c.adapter.luid = 1
        nv = NvDevice(index=1, pci_bus="00000009:06:00.0", driver_model="MCDM")
        c.nvml = Mock(ok=True, driver="", cuda_version="")
        c.nvml.sample.return_value = [nv]
        c.nvml.c2c_enabled.return_value = True
        with patch("gputaskman.collector.BACKEND", "wddm"), patch("sys.platform", "win32"), \
                patch("gputaskman.collector.build_view", return_value=LlmView()) as view:
            s = c.sample()
            self.assertEqual(view.call_args.args[1:3], (25 * GiB, 0))
            self.assertEqual(view.call_args.kwargs["other_gpu_vram"], 26 * GiB)
            self.assertEqual(view.call_args.kwargs["unknown_gpus"], 1)
            self.assertEqual(vram_tail(s), (7 * GiB, 2 * GiB))
            view.reset_mock()
            c.counters.sample.return_value[0][1][7].available.discard("shared")
            c.sample()
            view.assert_not_called()

    def test_collector_passes_free_vram_of_the_shown_gpu(self):
        with patch("gputaskman.collector.BACKEND", "wddm"), \
                patch("gputaskman.collector.build_view", return_value=LlmView()) as view:
            two_gpu_llama_collector().sample()
        self.assertEqual((view.call_args.kwargs["vram_free"], view.call_args.kwargs["vram_total"]),
                         (7 * GiB, 32 * GiB))


class IdentityTests(unittest.TestCase):
    def test_decision_name_hints_use_model_names_not_substrings(self):
        matches = [
            (r"C:\models\OpenJev-Q4_K_M.gguf", None),
            (r"C:\models\Laya-Q8_0.gguf", None),
            (r"C:\models\julia-1.gguf", None),
            (r"C:\models\LEV-Q4_K_M.gguf", None),
            (r"C:\models\kev.gguf", None),
            (r"C:\models\OpenJev\model.safetensors", None),
            (r"C:\models\blob", "ggml-org/OpenJev-GGUF"),
            (r"C:\models\blob", "openjev:latest"),
            (r"C:\models\blob", "qwen3:14b, openjev:latest"),
        ]
        misses = [
            (r"C:\models\clever.gguf", None),
            (r"C:\models\kevin.gguf", None),
            (r"C:\models\openjevish.gguf", None),
            (r"C:\Users\laya\models\qwen.gguf", None),
            (r"C:\models\model.gguf", "openjev/qwen3"),
            (r"C:\models\model.gguf", "qwen3:openjev"),
            (r"C:\models\model.gguf", "unsloth/Qwen3-GGUF"),
            (r"C:\models\jev.gguf", None),
        ]
        for cases, expected in ((matches, "decision model"), (misses, "")):
            for path, store in cases:
                with self.subTest(path=path, store=store), \
                        patch("gputaskman.procinfo.store_name", return_value=store):
                    m = make_model(native(path), 1000, 0, False, "mapped", store)
                    self.assertEqual(m.kind_hint, expected)
                    self.assertEqual(m.sources, ["mapped"])
                    self.assertEqual(m.evidence, "in use (mapped)")

    def test_specific_header_kinds_override_name_hints(self):
        kinds = [
            gguf("modern-bert", **LAYA), gguf("clip"), gguf("bert", pooling_type=1),
            gguf("bert", pooling_type=4), gguf("parakeet", **{"stt.variant": "tdt"}),
            gguf("qwen3", **{"general.type": "adapter"}),
        ]
        for g in kinds:
            with self.subTest(kind=g.kind), patch("gputaskman.procinfo.read_gguf", return_value=g):
                m = make_model("OpenJev.gguf", 1000, 0, True, "mapped", "openjev/openjev-GGUF")
            self.assertEqual(m.kind, g.kind)
            self.assertEqual(m.kind_hint, "")
            self.assertEqual(m.kind_label, g.kind)

    def test_openjev_hint_does_not_change_header_kv_or_loading_evidence(self):
        g = gguf("qwen35", block_count=2, context_length=4096, **{
            "general.name": "Snapshot_Cfg", "attention.head_count": 4,
            "attention.head_count_kv": 2, "embedding_length": 16})
        with patch("gputaskman.procinfo.read_gguf", return_value=g):
            m = make_model(os.path.abspath("OpenJev-Q4_K_M.gguf"), 1000, 0, True, "mapped", "")
        d = ProcDetail(10, "llama-server.exe", models=[m])
        self.assertEqual(classify(d, {}), "decision?")
        self.assertIn("decision?", AI_KINDS)
        self.assertEqual(m.kind, "LLM")
        self.assertEqual(m.kind_label, "likely decision model (name)")
        server = ServerInfo("llama-server", "http://127.0.0.1:1", n_ctx=4, model_path=m.path)
        with patch("gputaskman.llm.read_gguf", return_value=g):
            v = build_view(d, 1000, 0, server)
        self.assertEqual(v.label(0), "OpenJev-Q4_K_M.gguf")
        self.assertEqual(v.kind_label(0), "likely decision model (name)")
        self.assertEqual(v.files[0].evidence, "confirmed (api+mapped)")
        self.assertEqual(m.sources, ["mapped"])
        self.assertEqual(g.kind, "LLM")
        self.assertIsNone(g.decision_type)
        self.assertEqual(v.kv_per_token, 64)
        self.assertTrue(any(s.kind == "kv" for s in v.segments))
        self.assertFalse(any("Non-causal" in n for n in v.notes))
        s = snapshot()
        s.procs[0] = ProcRow(10, d.name, classify(d, {}), ProcGpu(dedicated=1000), d, v)
        data = to_dict(s)["processes"][0]
        self.assertEqual(data["kind"], "decision?")
        self.assertEqual(data["model_files"][0]["kind_hint"], "decision model")
        self.assertEqual(data["llm"]["models"][0]["kind"], "LLM")
        self.assertEqual(data["llm"]["models"][0]["kind_hint"], "decision model")
        self.assertEqual(data["llm"]["models"][0]["kind_label"], "likely decision model (name)")
        self.assertIn("likely decision model (name)", to_text(s))
        self.assertIn("confirmed (api+mapped)", to_text(s))

    def test_installed_kind_hints_do_not_classify_the_process(self):
        m = make_model("OpenJev.safetensors", 1000, 0, False, "installed", "")
        d = ProcDetail(10, "python.exe", runtimes=["PyTorch"], candidates=[m])
        self.assertEqual(m.kind_label, "likely decision model (name)")
        self.assertEqual(m.evidence, "installed, not proven loaded")
        self.assertEqual(classify(d, {}), "AI")
        row = ProcRow(10, d.name, classify(d, {}), ProcGpu(), d)
        self.assertIn("installed (unproven)", row.inside)
        self.assertIn("likely decision model (name)", row.inside)

    def test_non_gguf_hints_are_visible_in_reports(self):
        m = make_model("OpenJev.safetensors", 1000, 0, False, "mapped", "")
        d = ProcDetail(10, "python.exe", runtimes=["PyTorch"], models=[m])
        v = build_view(d, 1000, 0, None)
        s = snapshot()
        s.procs[0] = ProcRow(10, d.name, classify(d, {}), ProcGpu(dedicated=1000), d, v)
        self.assertEqual(v.models, [])
        self.assertEqual(v.other_files, [m])
        self.assertIn("likely decision model (name)", s.procs[0].inside)
        self.assertIn("likely decision model (name)", to_text(s))
        self.assertEqual(to_dict(s)["processes"][0]["model_files"][0]["kind_hint"], "decision model")

    def test_gguf_kinds_come_from_header_keys(self):
        cases = {
            "LLM": gguf("qwen3", block_count=28, context_length=40960),
            "decision model": gguf("modern-bert", **LAYA),
            "embedding model": gguf("bert", pooling_type=1),
            "reranker": gguf("bert", pooling_type=4),
            "speech model": gguf("parakeet", **{"stt.variant": "tdt"}),
            "vision projector": gguf("clip"),
            "model": gguf("modern-bert", block_count=30, context_length=8192, **{"attention.causal": False}),
        }
        for kind, info in cases.items():
            with self.subTest(kind=kind):
                self.assertEqual(info.kind, kind)
        self.assertEqual(cases["decision model"].decision_type, "laya")

    def test_store_names(self):
        digest = "ab" * 32
        with tempfile.TemporaryDirectory() as root:
            for tag_dir, tag in (("registry.ollama.ai/library/qwen3", "14b"), ("hf.co/org/thing", "latest")):
                folder = Path(root, "manifests", *tag_dir.split("/"))
                folder.mkdir(parents=True)
                (folder / tag).write_text(json.dumps({"layers": [{"digest": f"sha256:{digest}"}]}), encoding="utf-8")
            self.assertEqual(store_name(str(Path(root, "blobs", f"sha256-{digest}"))), "hf.co/org/thing:latest, qwen3:14b")
            self.assertIsNone(store_name(str(Path(root, "blobs", "sha256-" + "cd" * 32))))
            lms = Path(root, "lms")
            path = lms / "lmstudio-community" / "Qwen3-GGUF" / "Qwen3-Q4_K_M.gguf"
            self.assertEqual(store_name(str(path), [os.path.normcase(str(lms))]), "lmstudio-community/Qwen3-GGUF")
            self.assertIsNone(store_name(str(Path(root, "elsewhere", "a", "b.gguf")), [os.path.normcase(str(lms))]))
        hf = r"C:\x\hub\models--ggml-org--Laya-GGUF\snapshots\0123\Laya-Q8_0.gguf"
        self.assertEqual(store_name(hf, []), "ggml-org/Laya-GGUF")

    @staticmethod
    def _ollama_store(root: str, manifests: dict[str, str]) -> None:
        for model, text in manifests.items():
            folder = Path(root, "manifests", "registry.ollama.ai", "library", model)
            folder.mkdir(parents=True)
            (folder / "latest").write_text(text, encoding="utf-8")

    def test_store_names_skip_unusable_manifests(self):
        good, hidden = "ab" * 32, "cd" * 32
        shapes = {
            "layers null (a Go nil slice)": '{"layers": null}',
            "layers missing": '{"config": {}}',
            "layers not a list": json.dumps({"layers": {"digest": f"sha256:{hidden}"}}),
            "layers is text": json.dumps({"layers": f"sha256:{hidden}"}),
            "manifest not an object": json.dumps([{"digest": f"sha256:{hidden}"}]),
            "layer not an object": json.dumps({"layers": [None, f"sha256:{hidden}", 7]}),
            "digest not usable": json.dumps({"layers": [{"digest": None}, {"digest": 7}, {"digest": "sha256:"}, {}]}),
            "not JSON": "{not json",
            "empty file": "",
        }
        for shape, text in shapes.items():
            with self.subTest(shape), tempfile.TemporaryDirectory() as root:
                self._ollama_store(root, {"good": json.dumps({"layers": [{"digest": f"sha256:{good}"}]}), "odd": text})
                self.assertEqual(set(ollama_names(root)), {good})
                blob = make_model(str(Path(root, "blobs", f"sha256-{good}")), 1, 0, False, "cmdline")
                self.assertEqual(blob.store_name, "good:latest")
                self.assertIsNone(store_name(str(Path(root, "blobs", f"sha256-{hidden}"))))

    def test_store_names_keep_good_layers_beside_bad_ones(self):
        digest = "ef" * 32
        layers = [None, "sha256:" + "01" * 32, {"digest": 7}, {"digest": f"sha256:{digest.upper()}"}]
        with tempfile.TemporaryDirectory() as root:
            self._ollama_store(root, {"mixed": json.dumps({"layers": layers})})
            self.assertEqual(store_name(str(Path(root, "blobs", f"sha256-{digest}"))), "mixed:latest")
            self.assertEqual(set(ollama_names(root)), {digest})

    def test_lmstudio_dirs_ignores_non_string_or_blank_downloads_folder(self):
        import gputaskman.stores as stores

        for bad in (123, True, ["not", "a", "path"], {"path": "/models"}, "   "):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as home:
                settings = Path(home, ".lmstudio", "settings.json")
                settings.parent.mkdir(parents=True)
                settings.write_text(json.dumps({"downloadsFolder": bad}), encoding="utf-8")
                with patch("os.path.expanduser", return_value=home), patch.object(stores, "_lms_cache", None):
                    dirs = stores.lmstudio_dirs()
                expected = [
                    os.path.normcase(os.path.abspath(os.path.join(home, ".lmstudio", "models"))),
                    os.path.normcase(os.path.abspath(os.path.join(home, ".cache", "lm-studio", "models"))),
                ]
                self.assertEqual(dirs, expected)

    def test_store_name_matches_filesystem_root_lmstudio_dir(self):
        fs_root = os.path.abspath(os.sep)
        path = os.path.join(fs_root, "lmstudio-community", "Qwen3-GGUF", "Qwen3-Q4_K_M.gguf")
        self.assertEqual(store_name(path, [os.path.normcase(fs_root)]), "lmstudio-community/Qwen3-GGUF")

    def test_runtime_api_normalization(self):
        v1 = {"models": [
            {"type": "decision", "key": "laya", "decision_type": "laya", "quantization": {"name": "Q8_0"},
             "size_bytes": 449, "loaded_instances": [{"id": "laya", "config": {"context_length": 8192}}]},
            {"type": "llm", "key": "idle", "loaded_instances": []},
        ]}
        models, complete = lmstudio_models(v1, None)
        self.assertEqual(models, [{"name": "laya", "type": "decision (laya)", "quant": "Q8_0",
                                   "ctx": 8192, "size": 449, "size_vram": None, "path": None}])
        self.assertTrue(complete)
        v0 = {"data": [{"id": "a", "type": "llm", "state": "loaded", "quantization": "Q4_K_M", "loaded_context_length": 4096},
                       {"id": "b", "state": "not-loaded"}]}
        models, complete = lmstudio_models(None, v0)
        self.assertEqual([(m["name"], m["ctx"]) for m in models], [("a", 4096)])
        self.assertTrue(complete)
        self.assertIsNone(lmstudio_models(None, None))
        llama = {"data": [{"id": r"C:\m\Laya-Q8_0.gguf", "architecture": {"output_modalities": ["decisions"]},
                           "meta": {"ftype": "Q8_0", "n_ctx": 8192, "size": 447}}]}
        self.assertEqual(llama_server_models(llama, r"C:\m\Laya-Q8_0.gguf")[0]["type"], "decision")

    def test_runtime_api_parsers_skip_malformed_entries_and_nested_values(self):
        llama = {"data": [None, "bad", {"id": "good", "architecture": None,
                                         "meta": {"n_ctx": [], "size": {}}}]}
        llama_models = llama_server_models(llama, None)
        self.assertEqual([m["name"] for m in llama_models], ["good"])
        self.assertEqual((llama_models[0]["ctx"], llama_models[0]["size"]), (None, None))

        ollama = {"models": [None, 7, {"name": "good", "details": [], "size": 0, "size_vram": 0},
                             {"name": "bad", "size": [], "size_vram": {}}]}
        self.assertEqual(ollama_models(ollama), [
            {"name": "good", "type": "llm", "quant": None, "ctx": None, "size": 0, "size_vram": 0, "path": None},
            {"name": "bad", "type": "llm", "quant": None, "ctx": None, "size": None, "size_vram": None, "path": None},
        ])

        lmstudio = {"models": [
            None,
            {"key": "good", "quantization": [], "loaded_instances": [None, {"id": "good", "config": None}]},
            {"key": "idle", "loaded_instances": None},
        ]}
        models, complete = lmstudio_models(lmstudio, None)
        self.assertFalse(complete)
        self.assertEqual(models, [
            {"name": "good", "type": None, "quant": None, "ctx": None, "size": None, "size_vram": None, "path": None}
        ])
        models, complete = lmstudio_models(None, {"data": [None, {"state": "loaded", "id": "good"}]})
        self.assertFalse(complete)
        self.assertEqual(models, [
            {"name": "good", "type": None, "quant": None, "ctx": None, "size": None, "size_vram": None, "path": None}
        ])

    def test_malformed_llama_server_response_does_not_stop_probe(self):
        with patch("gputaskman.llm._get", side_effect=[
                {"model_path": [], "default_generation_settings": None, "n_ctx": [], "total_slots": {}},
                {"data": []},
                [{"is_processing": True}, None, 7, {"is_processing": False}],
                None,
        ]):
            server = probe_server(8080)
        self.assertEqual(server.kind, "llama-server")
        self.assertIsNone(server.n_ctx)
        self.assertEqual(server.models, [])
        self.assertEqual((server.slots_total, server.slots_busy, server.requests_running), (None, None, None))

    def test_deeply_nested_json_reply_does_not_stop_probe(self):
        # raised by hand: the real depth limit varies with Python version and stack size
        with (patch("gputaskman.llm._opener.open") as opened,
              patch("gputaskman.llm.json.loads", side_effect=RecursionError)):
            reply = opened.return_value.__enter__.return_value
            reply.status, reply.read.return_value = 200, b"[[]]"
            self.assertIsNone(_get("http://127.0.0.1:8080/props"))
        nested = Mock()  # can be shallow enough to parse, but too deep for str()
        nested.__str__ = Mock(side_effect=RecursionError)
        with patch("gputaskman.llm._get", side_effect=[{"model_path": None, "build_info": nested}, {}, None, None]):
            self.assertEqual(probe_server(8080).kind, "llama-server")

    def test_llama_server_slots_require_complete_boolean_statuses(self):
        props = {"model_path": None, "total_slots": 8}
        cases = (
            ("null entry", [None], (8, None, None)),
            ("mixed entries", [{"is_processing": True}, None], (8, None, None)),
            ("missing status", [{}], (8, None, None)),
            ("invalid status", [{"is_processing": "false"}], (8, None, None)),
            ("empty list", [], (0, 0, 0)),
        )
        for label, slots, expected in cases:
            with self.subTest(label=label), patch("gputaskman.llm._get",
                    side_effect=[props, {"data": []}, slots, None]):
                server = probe_server(8080)
            self.assertEqual((server.slots_total, server.slots_busy, server.requests_running), expected)

        metrics = "llamacpp:requests_processing 3\nllamacpp:requests_deferred 2"
        with patch("gputaskman.llm._get", side_effect=[props, {"data": []}, [None], metrics]):
            server = probe_server(8080)
        self.assertEqual((server.slots_total, server.slots_busy, server.requests_running, server.requests_waiting),
                         (8, None, 3, 2))

    def test_api_key_from_launch_arguments(self):
        self.assertEqual(api_key(["llama-server", "--api-key", "abc"]), "abc")
        self.assertEqual(api_key(["llama-server", "--api-key=abc,def"]), "abc")
        self.assertIsNone(api_key(["llama-server", "-m", "x.gguf"]))
        self.assertIsNone(api_key(["llama-server", "--api-key"]))
        with tempfile.TemporaryDirectory() as root:  # a path from another process's command line is never opened
            path = os.path.join(root, "keys.txt")
            Path(path).write_text("file-key\n", encoding="utf-8")
            self.assertIsNone(api_key(["llama-server", "--api-key-file", path]))
            self.assertIsNone(api_key(["llama-server", f"--api-key-file={path}"]))
            self.assertEqual(api_key(["llama-server", "--api-key-file", path, "--api-key", "abc"]), "abc")
        self.assertEqual(redact_cmdline(["llama-server", "--api-key", "abc", "--api-key-file=/k", "--port", "8080"]),
                         ["llama-server", "--api-key", "***", "--api-key-file=***", "--port", "8080"])
        self.assertEqual(redact_cmdline(["vllm", "serve", "m", "--api_key", "abc", "--api_key=def",
                                         "--api_key_file", "/k1", "--api_key_file=/k2"]),
                         ["vllm", "serve", "m", "--api_key", "***", "--api_key=***",
                          "--api_key_file", "***", "--api_key_file=***"])
        self.assertNotIn("api_key", str(parse_flags(["--api-key", "abc"])))

    def test_llama_server_with_api_key(self):
        """A real local HTTP server that only answers when the bearer token matches, like llama-server --api-key."""
        import http.server
        seen: list[tuple[str, str | None]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                auth = self.headers.get("Authorization")
                seen.append((self.path, auth))
                if auth != "Bearer s3cret":
                    self.send_response(401)
                    self.end_headers()
                    return
                body = {"/props": {"model_path": "/m/x.gguf", "total_slots": 2,
                                   "default_generation_settings": {"n_ctx": 4096}},
                        "/slots": [{"is_processing": True}, {"is_processing": False}]}.get(self.path)
                self.send_response(200 if body is not None else 404)
                self.end_headers()
                if body is not None:
                    self.wfile.write(json.dumps(body).encode())

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        try:
            prober = ServerProber()
            self.assertIsNone(prober.get([port]))
            self.assertEqual(prober.locked, {port})
            self.assertEqual([p for p, _ in seen], ["/props"])  # stops at the first 401, no LM Studio/Ollama probes
            seen.clear()
            s = probe_server(port, key="s3cret")
            self.assertEqual((s.kind, s.n_ctx, s.slots_busy, s.slots_total), ("llama-server", 4096, 1, 2))
            self.assertTrue(all(auth == "Bearer s3cret" for _, auth in seen))
            self.assertNotIn("s3cret", json.dumps(dataclasses.asdict(s)))
            prober._cache.clear()
            self.assertIsNotNone(prober.get([port], "s3cret"))
            self.assertEqual(prober.locked, set())
        finally:
            server.shutdown()
            server.server_close()

    def test_llama_server_metrics_and_kv_cache(self):
        import http.server

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/props":
                    body = json.dumps({"model_path": "/m/test.gguf", "total_slots": 4,
                                       "default_generation_settings": {"n_ctx": 8192}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/slots":
                    body = json.dumps([{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False},
                                       {"id": 2, "is_processing": False}, {"id": 3, "is_processing": False}]).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/metrics":
                    text = ("llamacpp:prompt_tokens_seconds 150.0\n"
                            "llamacpp:predicted_tokens_seconds 35.5\n"
                            "llamacpp:kv_cache_usage_ratio 0.425\n"
                            "llamacpp:requests_processing 1\n"
                            "llamacpp:requests_deferred 2\n")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(text.encode())
                elif self.path == "/v1/models":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"data": []}')
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        try:
            s = probe_server(port)
            self.assertIsNotNone(s)
            self.assertEqual(s.kind, "llama-server")
            self.assertEqual(s.n_ctx, 8192)
            self.assertEqual(s.slots_total, 4)
            self.assertEqual(s.slots_busy, 1)
            self.assertEqual(s.prompt_tok_s, 150.0)
            self.assertEqual(s.gen_tok_s, 35.5)
            self.assertAlmostEqual(s.kv_cache_usage, 0.425)
            self.assertEqual(s.requests_running, 1)
            self.assertEqual(s.requests_waiting, 2)
            snap = snapshot()
            attributed = snap.attributed
            row = snap.procs[0]
            row.llm = build_view(row.detail, row.gpu.dedicated, row.gpu.shared, s)
            text = to_text(snap)
            self.assertIn("llama-server (runtime-reported): requests running 1, waiting 2, "
                          "KV-cache pool 42.5%", text)
            self.assertIn("not of GPU memory", text)
            self.assertEqual(snap.attributed, attributed)
            reported = to_dict(snap)["processes"][0]["llm"]["server"]
            self.assertEqual((reported["requests_running"], reported["requests_waiting"],
                              reported["kv_cache_usage"]), (1, 2, 0.425))
        finally:
            server.shutdown()
            server.server_close()

    def test_llama_server_gauges_keep_zero_and_reject_invalid_values(self):
        for value, expected in (("0", (0, 0, 0.0)), ("2", (2, 2, None)),
                                ("1.5", (None,) * 3), ("-1", (None,) * 3),
                                ("-inf", (None,) * 3), ("NaN", (None,) * 3),
                                ("1e309", (None,) * 3), ("abc", (None,) * 3)):
            metrics = "\n".join(f"llamacpp:{name} {value}" for name in
                                ("requests_processing", "requests_deferred", "kv_cache_usage_ratio"))
            with self.subTest(value=value), patch("gputaskman.llm._get",
                    side_effect=[{"model_path": None}, {"data": []}, None, metrics]):
                server = probe_server(8080)
            self.assertEqual((server.requests_running, server.requests_waiting, server.kv_cache_usage),
                             expected)

    def test_llama_server_running_requests_fall_back_to_slots_not_zero(self):
        for metrics, expected in ((None, 1), ("llamacpp:requests_processing -inf", 1),
                                  ("llamacpp:requests_processing 0", 0)):
            with self.subTest(metrics=metrics), patch("gputaskman.llm._get",
                    side_effect=[{"model_path": None}, {"data": []},
                                 [{"is_processing": True}], metrics]):
                server = probe_server(8080)
            self.assertEqual(server.slots_busy, 1)
            self.assertEqual(server.requests_running, expected)
            self.assertIsNone(server.requests_waiting)
            self.assertIsNone(server.kv_cache_usage)

    def test_keyed_and_unkeyed_requests_do_not_follow_redirects(self):
        import http.server
        seen: dict[str, list[str | None]] = {"first": [], "other": []}

        def handler(name, redirect_to=None):
            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    seen[name].append(self.headers.get("Authorization"))
                    self.send_response(302 if redirect_to else 200)
                    if redirect_to:
                        self.send_header("Location", redirect_to)
                    self.end_headers()
                    if not redirect_to:
                        self.wfile.write(b"{}")

                def log_message(self, *args):
                    pass
            return Handler

        other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler("other"))
        first = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), handler("first", f"http://127.0.0.1:{other.server_address[1]}/props"))
        for server in (other, first):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{first.server_address[1]}/props"
            self.assertIsNone(_get(url, key="test-key"))
            self.assertEqual(seen["other"], [])
            self.assertIsNone(_get(url))
            self.assertEqual(seen["first"], ["Bearer test-key", None])
            self.assertEqual(seen["other"], [])
        finally:
            for server in (other, first):
                server.shutdown()
                server.server_close()

    def test_lmstudio_falls_back_to_v0_when_v1_is_an_error(self):
        replies = {"/api/v1/models": {"error": "Unexpected endpoint or method. (GET /api/v1/models)"},
                   "/api/v0/models": {"data": [{"id": "qwen", "state": "loaded", "max_context_length": 8192}]}}
        with patch("gputaskman.llm._get", side_effect=lambda url, **_: next(
                (v for k, v in replies.items() if url.endswith(k)), None)):
            s = probe_server(1234)
        self.assertEqual((s.kind, s.models[0]["name"]), ("lmstudio", "qwen"))

    def test_reused_pid_gets_fresh_details(self):
        inspector = ProcInspector()
        inspector._ports_time = float("inf")  # no port scan in this test
        inspector._cache[42] = ProcDetail(42, "llama-server.exe", cmdline=["-m", "old.gguf"], create_time=100.0)
        with patch("gputaskman.procinfo._create_time", return_value=100.0):
            self.assertEqual(inspector.get(42).name, "llama-server.exe")
        fresh = ProcDetail(42, "msedge.exe", create_time=200.0)
        with patch("gputaskman.procinfo._create_time", return_value=200.0), \
                patch.object(ProcInspector, "_new", return_value=fresh):
            self.assertIs(inspector.get(42), fresh)

    def test_repeated_model_arguments_do_not_duplicate_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.gguf")
            Path(path).write_bytes(b"not a GGUF")
            detail = ProcDetail(6, "llama-server.exe", cmdline=["server", "--model", path, "--mmproj", path])
            with patch("gputaskman.procinfo._memory_maps", return_value=[]):
                ProcInspector().scan(detail)
        self.assertEqual(len(detail.models), 1)
        self.assertEqual(detail.models[0].sources, ["cmdline"])

    def assert_one_model_under_two_spellings(self, mapped_path, launch_path):
        detail = ProcDetail(6, "llama-server", cmdline=["server", "-m", launch_path])
        with patch("gputaskman.procinfo._memory_maps", return_value=[SimpleNamespace(path=mapped_path, rss=0)]):
            ProcInspector().scan(detail)
        self.assertEqual([m.sources for m in detail.models], [["mapped", "cmdline"]])
        server = ServerInfo("llama-server", "http://127.0.0.1:1", model_path=launch_path)
        v = build_view(detail, 4 * MiB, 0, server)
        self.assertEqual([f.sources for f in v.files + v.other_files], [["mapped", "cmdline", "api"]])

    @unittest.skipUnless(os.name == "nt", "\\\\?\\ paths are Windows syntax")
    def test_extended_length_launch_path_does_not_duplicate_the_mapped_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.gguf")
            Path(path).write_bytes(bytes(4 * MiB))
            self.assert_one_model_under_two_spellings(path, "\\\\?\\" + path)

    def test_a_second_name_for_the_same_file_does_not_duplicate_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path, alias = str(Path(directory) / "model.gguf"), str(Path(directory) / "alias.gguf")
            Path(path).write_bytes(bytes(4 * MiB))
            try:
                os.link(path, alias)
            except OSError as error:
                self.skipTest(f"hard links are unavailable here: {error}")
            self.assert_one_model_under_two_spellings(path, alias)

    def test_different_files_are_not_merged(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = str(Path(directory) / "a.gguf"), str(Path(directory) / "b.gguf")
            for path in (first, second):
                Path(path).write_bytes(bytes(4 * MiB))  # same size and bytes, still two files
            detail = ProcDetail(6, "llama-server", cmdline=["server", "-m", second])
            with patch("gputaskman.procinfo._memory_maps", return_value=[SimpleNamespace(path=first, rss=0)]):
                ProcInspector().scan(detail)
        self.assertEqual(sorted(m.sources for m in detail.models), [["cmdline"], ["mapped"]])

    def test_file_key_is_the_file_and_falls_back_to_the_path(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = os.path.join(directory, "a.gguf"), os.path.join(directory, "b.gguf")
            for path in (a, b):
                Path(path).write_bytes(b"x")
            self.assertEqual(file_key(a), file_key(os.path.join(directory, ".", "a.gguf")))
            self.assertNotEqual(file_key(a), file_key(b))
            missing = os.path.join(directory, "missing.gguf")
            self.assertEqual(file_key(missing), os.path.normcase(os.path.abspath(missing)))  # unreadable: the path
            self.assertEqual(file_key("model\0.gguf"), os.path.normcase(os.path.abspath("model\0.gguf")))  # odd API data
            with patch("gputaskman.procinfo.os.stat", return_value=SimpleNamespace(st_ino=0, st_dev=7)):
                self.assertEqual(file_key(a), os.path.normcase(os.path.abspath(a)))  # no file id: the path

    def test_ambiguous_extensions_need_size_or_store(self):
        self.assertFalse(_is_model_file(".bin", 10 * MiB, False, None))  # e.g. a Start menu tile cache
        self.assertTrue(_is_model_file(".bin", 10 * MiB, False, "org/repo"))
        self.assertTrue(_is_model_file(".bin", 100 * MiB, False, None))
        self.assertTrue(_is_model_file(".safetensors", 10 * MiB, False, None))
        self.assertTrue(_is_model_file("", 1, True, None))
        self.assertFalse(_is_model_file(".txt", GiB, False, None))

    def test_scans_follow_memory_changes(self):
        inspector, now = ProcInspector(), 1000.0
        self.assertTrue(inspector.needs_scan(ProcDetail(1), GiB, now))
        self.assertFalse(inspector.needs_scan(ProcDetail(1, maps_time=now - 1, scan_mem=GiB), 4 * GiB, now))
        self.assertFalse(inspector.needs_scan(ProcDetail(1, maps_time=now - 10, scan_mem=GiB), GiB + 50 * MiB, now))
        self.assertTrue(inspector.needs_scan(ProcDetail(1, maps_time=now - 10, scan_mem=GiB), 2 * GiB, now))
        self.assertTrue(inspector.needs_scan(ProcDetail(1, maps_time=now - 200, scan_mem=GiB), GiB, now))
        self.assertFalse(inspector.needs_scan(ProcDetail(1, access_denied=True), GiB, now))

    def test_proc_inspector_keeps_readable_fields_on_partial_access_denied(self):
        class OtherUserProc:
            def __init__(self, pid):
                self.pid = pid

            def name(self):
                return "ollama"

            def exe(self):
                raise psutil.AccessDenied(self.pid)

            def cmdline(self):
                return ["ollama", "runner", "--ctx-size", "8192"]

            def create_time(self):
                return 1700000123.5

        class ElevatedWindowsProc:
            def __init__(self, pid):
                self.pid = pid

            def name(self):
                return "llama-server.exe"

            def exe(self):
                return r"C:\tools\llama-server.exe"

            def cmdline(self):
                raise psutil.AccessDenied(self.pid)

            def create_time(self):
                return 1700000456.25

        class GoneProc:
            def __init__(self, pid):
                self.pid = pid
                self.calls = []

            def name(self):
                return "exited"

            def exe(self):
                self.calls.append("exe")
                raise psutil.NoSuchProcess(self.pid)

            def cmdline(self):
                self.calls.append("cmdline")
                return ["should-not-run"]

            def create_time(self):
                self.calls.append("create_time")
                return 1.0

        with patch("gputaskman.procinfo.psutil.Process", OtherUserProc):
            d = ProcInspector._new(4242)
        self.assertEqual(d.name, "ollama")
        self.assertEqual(d.exe, "")
        self.assertEqual(d.cmdline, ["ollama", "runner", "--ctx-size", "8192"])
        self.assertEqual(d.create_time, 1700000123.5)
        self.assertTrue(d.access_denied)

        with patch("gputaskman.procinfo.psutil.Process", ElevatedWindowsProc):
            d = ProcInspector._new(4243)
        self.assertEqual(d.name, "llama-server.exe")
        self.assertEqual(d.exe, r"C:\tools\llama-server.exe")
        self.assertEqual(d.cmdline, [])
        self.assertEqual(d.create_time, 1700000456.25)
        self.assertTrue(d.access_denied)

        gone = GoneProc(4244)
        with patch("gputaskman.procinfo.psutil.Process", return_value=gone):
            d = ProcInspector._new(4244)
        self.assertEqual(gone.calls, ["exe"])
        self.assertEqual(d.cmdline, [])
        self.assertEqual(d.create_time, 0.0)
        self.assertTrue(d.access_denied)

    def test_decision_model_has_no_kv_cache_and_api_evidence(self):
        laya = gguf("modern-bert", **LAYA)
        path = os.path.abspath("laya.gguf")  # mapped paths are absolute; a relative API path is tested elsewhere
        d = ProcDetail(5, "llama-server.exe", models=[MappedModel(path, 1000, 0, True, kind="decision model")])
        self.assertEqual(classify(d, {}), "decision")
        server = ServerInfo("llama-server", "http://127.0.0.1:1", n_ctx=8192, model_path=path)
        with patch("gputaskman.llm.read_gguf", return_value=laya):
            v = build_view(d, 1000, 0, server)
        self.assertEqual(v.files[0].evidence, "confirmed (api+mapped)")
        self.assertEqual(d.models[0].sources, ["mapped"])  # cached detail is not mutated
        self.assertIsNone(v.kv_per_token)
        self.assertEqual([s.label for s in v.segments], ["weights", "compute buffers + runtime"])
        self.assertTrue(any("laya decision model" in n for n in v.notes))

    def test_unrelated_append_does_not_revive_old_load_log_block(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                "2026-01-01T10:00:00Z load_tensors: CUDA0 model buffer size = 900 MiB\n"
                "2026-02-01T10:00:00Z unrelated startup event\n"
                "2026-02-01T10:00:01Z llama_context: CUDA0 compute buffer size = 900 MiB\n"
                "llama_context: CUDA0 KV buffer size = 800 MiB\n",
                encoding="utf-8",
            )
            detail = ProcDetail(5, "llama-server.exe",
                                create_time=datetime(2026, 1, 2, 9, tzinfo=timezone.utc).timestamp())
            view = build_view(detail, 20 * MiB, 0, None, str(path))
        self.assertFalse(any(s.exact or "CUDA0" in s.label for s in view.segments))
        s = snapshot()
        s.procs[0] = ProcRow(detail.pid, detail.name, classify(detail, {}), ProcGpu(dedicated=20 * MiB), detail, view)
        history = to_dict(s)["processes"][0]["llm"]["log_history"]
        self.assertEqual([(r["kind"], r["bytes"], r["timestamp"]) for r in history], [
            ("weights", 900 * MiB, "2026-01-01T10:00:00Z"),
            ("compute", 900 * MiB, "2026-02-01T10:00:01Z"),
            ("kv", 800 * MiB, None),
        ])
        text = to_text(s)
        self.assertIn("Load-log history (runtime-reported; not current residency or allocation)", text)
        self.assertIn("CUDA0 weights: 900 MiB at 2026-01-01T10:00:00Z (predates this process)", text)
        self.assertIn("CUDA0 compute: 900 MiB at 2026-02-01T10:00:01Z", text)
        self.assertIn("CUDA0 kv: 800 MiB at timestamp unavailable", text)

    def test_newer_load_log_is_preserved_as_history_not_current_allocation(self):
        laya = gguf("modern-bert", **LAYA)
        detail = ProcDetail(5, "llama-server.exe",
                            create_time=datetime(2026, 1, 2, 9, tzinfo=timezone.utc).timestamp(),
                            models=[MappedModel("laya.gguf", 1000, 0, True, kind="decision model")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                "2026-01-02T10:00:00Z load_tensors: Vulkan0 model buffer size = 10 MiB\n"
                "2026-01-02T10:00:01Z load_tensors: Vulkan_Host model buffer size = 3 MiB\n"
                "2026-01-02T10:00:02Z llama_context: Vulkan0 compute buffer size = 2 MiB\n",
                encoding="utf-8",
            )
            with patch("gputaskman.llm.read_gguf", return_value=laya):
                view = build_view(detail, 20 * MiB, 0, None, str(path))
        self.assertFalse(any(s.exact for s in view.segments))
        self.assertFalse(any("Vulkan0" in s.label for s in view.segments))
        s = snapshot()
        s.procs[0] = ProcRow(detail.pid, detail.name, classify(detail, {}), ProcGpu(dedicated=20 * MiB), detail, view)
        history = to_dict(s)["processes"][0]["llm"]["log_history"]
        self.assertEqual(history[0], {"device": "Vulkan0", "tier": "gpu", "kind": "weights", "bytes": 10 * MiB,
                                      "timestamp": "2026-01-02T10:00:00Z", "timestamp_issue": None})
        self.assertEqual(history[1], {"device": "Vulkan_Host", "tier": "host", "kind": "weights", "bytes": 3 * MiB,
                                      "timestamp": "2026-01-02T10:00:01Z", "timestamp_issue": None})

    def test_untimestamped_load_log_is_not_attributed_to_current_process(self):
        detail = ProcDetail(5, "llama-server.exe",
                            create_time=datetime(2026, 1, 2, 9, tzinfo=timezone.utc).timestamp())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text("load_tensors: CUDA0 model buffer size = 10 MiB\n", encoding="utf-8")
            view = build_view(detail, 20 * MiB, 0, None, str(path))
        self.assertEqual(view.log[0].bytes, 10 * MiB)
        self.assertIsNone(view.log[0].timestamp)
        self.assertFalse(any(s.exact or "CUDA0" in s.label for s in view.segments))

    def test_timezone_free_load_log_timestamp_is_not_compared_to_process_start(self):
        detail = ProcDetail(5, "llama-server.exe",
                            create_time=datetime(2026, 1, 3, 9, tzinfo=timezone.utc).timestamp())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text("2026-01-02T10:00:00 load_tensors: CUDA0 model buffer size = 10 MiB\n",
                            encoding="utf-8")
            view = build_view(detail, 20 * MiB, 0, None, str(path))
        record = view.log[0]
        self.assertEqual(record.timestamp, "2026-01-02T10:00:00")
        self.assertIsNone(record.timestamp_epoch)
        self.assertEqual(record.timestamp_issue, "timezone-unknown")
        s = snapshot()
        s.procs[0] = ProcRow(detail.pid, detail.name, classify(detail, {}), ProcGpu(dedicated=20 * MiB), detail, view)
        text = to_text(s)
        self.assertNotIn("predates this process", text)
        self.assertIn("2026-01-02T10:00:00 (has no timezone)", text)

    def test_unrepresentable_log_timestamps_remain_history(self):
        detail = ProcDetail(5, "llama-server.exe",
                            create_time=datetime(2026, 1, 2, 9, tzinfo=timezone.utc).timestamp())
        for timestamp in ("0001-01-01T00:00:00", "9999-12-31T23:59:59"):
            with self.subTest(timestamp=timestamp), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "server.log"
                path.write_text(f"{timestamp}Z load_tensors: CUDA0 model buffer size = 10 MiB\n",
                                encoding="utf-8")
                with patch("gputaskman.llm._datetime_epoch", side_effect=OSError("unsupported timestamp")):
                    view = build_view(detail, 20 * MiB, 0, None, str(path))
                record = view.log[0]
                self.assertEqual(record.timestamp, f"{timestamp}Z")
                self.assertIsNone(record.timestamp_epoch)
                self.assertEqual(record.timestamp_issue, "unrepresentable")

    def test_installed_models_are_candidates_only(self):
        with tempfile.TemporaryDirectory() as root:
            app = Path(root, "Speechy")
            (app / "models" / "parakeet").mkdir(parents=True)
            (app / "cache").mkdir()
            exe = app / "speechy.exe"
            exe.write_bytes(b"")
            for path, size in (("models/whisper-large.bin", 70 * MiB), ("models/parakeet/encoder.onnx", 8 * MiB),
                               ("models/parakeet/decoder.onnx", 5 * MiB), ("models/tiles.bin", 5 * MiB),
                               ("cache/big.onnx", 9 * MiB)):
                with open(app / path, "wb") as f:
                    f.truncate(size)
            with patch.dict(os.environ, {"APPDATA": root, "LOCALAPPDATA": root, "SystemRoot": r"C:\Windows"}):
                found = installed_models(str(exe), now=1.0)
            self.assertEqual([(os.path.basename(m.path), m.size) for m in found],
                             [("whisper-large.bin", 70 * MiB), ("parakeet", 13 * MiB)])
            self.assertEqual(found[0].evidence, "installed, not proven loaded")
            self.assertTrue(all(m.resident is None for m in found))
            self.assertIs(installed_models(str(exe), now=2.0), found)  # cached
            d = ProcDetail(7, "speechy.exe", runtimes=["ONNX RT"], candidates=found)
            self.assertEqual(classify(d, {}), "AI")  # candidates never decide the kind
            self.assertTrue(ProcRow(7, "speechy.exe", "AI", ProcGpu(), d).inside.startswith("installed (unproven): "))

    def test_ollama_runner_shows_only_its_model(self):
        qwen = gguf("qwen3", block_count=1, context_length=4096)
        d = ProcDetail(6, "llama-server.exe", models=[MappedModel("blob", 1000, 0, True, store_name="qwen3:14b", kind="LLM")])
        host = ServerInfo("ollama", "http://127.0.0.1:11434", models=[
            {"name": "qwen3:14b", "size": GiB, "size_vram": GiB, "ctx": 4096},
            {"name": "other:1b", "size": GiB, "size_vram": 0, "ctx": 2048}])
        with patch("gputaskman.llm.read_gguf", return_value=qwen):
            v = build_view(d, GiB, 0, host)
        self.assertEqual(v.label(0), "qwen3:14b")
        self.assertIn("api", v.files[0].sources)
        self.assertEqual(v.n_ctx, 4096)
        ollama = [n for n in v.notes if n.startswith("Ollama")]
        self.assertEqual(len(ollama), 1)
        self.assertIn("qwen3:14b", ollama[0])

    def test_runner_and_host_apis_do_not_duplicate_evidence(self):
        qwen = gguf("qwen3", block_count=1, context_length=4096)
        model = MappedModel("blob", 1000, 0, True, ["cmdline"], "qwen3:4b", "LLM")
        detail = ProcDetail(6, "llama-server.exe", models=[model])
        runner = ServerInfo("llama-server", "http://127.0.0.1:1", model_path="blob")
        host = ServerInfo("ollama", "http://127.0.0.1:2", models=[{"name": "qwen3:4b", "ctx": 4096}])
        with patch("gputaskman.llm.read_gguf", return_value=qwen):
            view = build_view(detail, GiB, 0, runner, host=host)
        self.assertEqual(view.files[0].sources, ["cmdline", "api"])
        self.assertEqual(model.sources, ["cmdline"])

    def test_lmstudio_instance_without_an_identifier_does_not_correlate_a_model(self):
        models, complete = lmstudio_models({"models": [
            {"key": [], "loaded_instances": [{"id": []}]},
        ]}, None)
        self.assertFalse(complete)
        self.assertEqual(models, [])
        models, complete = lmstudio_models(None, {"data": [{"state": "loaded"}]})
        self.assertFalse(complete)
        self.assertEqual(models, [])
        model = MappedModel("m.gguf", 1000, 0, True, ["mapped"], kind="LLM")
        detail = ProcDetail(6, "llama-server.exe", models=[model])
        host = ServerInfo("lmstudio", "http://127.0.0.1:1", models=models)
        with patch("gputaskman.llm.read_gguf", return_value=gguf("qwen3", block_count=1)):
            view = build_view(detail, GiB, 0, None, host=host)
        self.assertEqual(view.files[0].sources, ["mapped"])

    def test_lmstudio_incomplete_loaded_list_cannot_correlate_as_singleton(self):
        response = {"models": [
            {"key": "qwen3", "type": "llm", "loaded_instances": [{"id": "qwen3"}]},
            {"key": "other", "type": "llm", "loaded_instances": [None]},
        ]}
        with patch("gputaskman.llm._get", side_effect=[None, None, response]):
            server = probe_server(8080)
        self.assertEqual([model["name"] for model in server.models], ["qwen3"])
        self.assertFalse(server.models_complete)

        model = MappedModel("m.gguf", 1000, 0, True, ["mapped"], kind="LLM")
        detail = ProcDetail(6, "llama-server.exe", models=[model])
        with patch("gputaskman.llm.read_gguf", return_value=gguf("qwen3", block_count=1)):
            view = build_view(detail, GiB, 0, server)
        self.assertEqual(view.files[0].sources, ["mapped"])
        snap = snapshot()
        snap.procs[0].llm = view
        server_json = to_dict(snap)["processes"][0]["llm"]["server"]
        self.assertNotIn("models_complete", server_json)
        self.assertIn("slots=n/a/n/a", to_text(snap))

    def test_lmstudio_complete_singleton_can_correlate_one_mapped_model(self):
        response = {"models": [
            {"key": "qwen3", "type": "llm", "loaded_instances": [{"id": "qwen3"}]},
        ]}
        with patch("gputaskman.llm._get", side_effect=[None, None, response]):
            server = probe_server(8080)
        self.assertTrue(server.models_complete)
        model = MappedModel("m.gguf", 1000, 0, True, ["mapped"], kind="LLM")
        detail = ProcDetail(6, "llama-server.exe", models=[model])
        with patch("gputaskman.llm.read_gguf", return_value=gguf("qwen3", block_count=1)):
            view = build_view(detail, GiB, 0, server)
        self.assertEqual(view.files[0].sources, ["mapped", "api"])

    def test_ollama_unknown_vram_usage_is_not_rendered_as_zero(self):
        for size_vram, expected in ((None, "n/a"), ([], "n/a"), (0, "0%"), (GiB, "100%")):
            with self.subTest(size_vram=size_vram):
                models = ollama_models({"models": [{"name": "qwen3:14b", "size": GiB,
                                                    "size_vram": size_vram}]})
                host = ServerInfo("ollama", "http://127.0.0.1:1", models=models)
                view = build_view(ProcDetail(6, "ollama.exe"), GiB, 0, None, host=host)
                note = next(n for n in view.notes if n.startswith("Ollama"))
                self.assertIn(f"{expected} on GPU", note)


class ChartTests(unittest.TestCase):
    def test_spark_distinguishes_zero_from_missing_and_clamps_values(self):
        self.assertEqual(spark([None, 0, 50, 100], 4), " ▁▅█")
        self.assertEqual(spark([-10, 200], 2), "▁█")
        self.assertEqual(spark([100, None, 0], 2), " ▁")

    def test_chart_palette_uses_distinct_explicit_colors_consistently(self):
        app = GpuTaskManager()
        colors = app.CHART_COLORS
        self.assertEqual(len(set(colors.values())), len(app.CHARTS))
        for index, name in enumerate(app.CHARTS):
            self.assertRegex(colors[name], r"^#[0-9a-f]{6}$")
            self.assertEqual(app.chart_series(index, None)[3], colors[name])
        s = snapshot()
        s.nv = NvDevice(index=0, util_gpu=0, util_mem=0)
        metrics = next(line for line in app.render_device(s).renderables if "Mem activity" in line.plain)
        self.assertTrue(any(span.style == colors["Mem activity"] for span in metrics.spans))


class LlmWantedTests(unittest.TestCase):
    """The LLM-breakdown gate: what measured memory a row needs on spill vs integrated GPUs."""

    def _row(self, kind="LLM", models=("m.gguf",), diffusion=False, available=("dedicated", "shared")):
        return SimpleNamespace(
            kind=kind,
            detail=ProcDetail(123, cmdline=["--diffusion-model"] if diffusion else [],
                              models=[MappedModel(m, 1, 0, True) for m in models]),
            gpu=ProcGpu(available=set(available)),
        )

    def test_spill_backend_needs_both_counters(self):
        self.assertTrue(_llm_wanted(self._row(), True))
        row = self._row(available=("dedicated",))
        self.assertFalse(_llm_wanted(row, True))  # discrete card without a spill counter: no breakdown
        row = self._row(available=("shared",))
        self.assertFalse(_llm_wanted(row, True))

    def test_integrated_gpu_needs_only_dedicated(self):
        # An integrated GPU has no spill counter; a provably private client's memory suffices.
        self.assertTrue(_llm_wanted(self._row(available=("dedicated",)), False))
        row = self._row(available=set())
        self.assertFalse(_llm_wanted(row, False))

    def test_non_ai_and_diffusion_rows_are_out(self):
        self.assertFalse(_llm_wanted(self._row(kind="3D/game"), False))
        self.assertFalse(_llm_wanted(self._row(diffusion=True), True))
        # Kind LLM alone still wants a view when its counters are measured.
        self.assertTrue(_llm_wanted(self._row(kind="LLM", models=()), True))


class UiTests(unittest.IsolatedAsyncioTestCase):
    def test_ai_video_kind_label_uses_both_kind_colors(self):
        label = kind_label("AI+video")
        self.assertEqual(label.plain, "AI+video")
        colors = {label.plain[span.start:span.end]: span.style for span in label.spans}
        self.assertEqual(colors, {"AI": "medium_purple1", "+": "grey62", "video": "yellow"})
        colors = {kind_label("compute+3D/game").plain[s.start:s.end]: s.style for s in kind_label("compute+3D/game").spans}
        self.assertEqual(colors, {"compute": "orange3", "+": "grey62", "3D/game": "green3"})
        self.assertEqual(kind_label("AI+mystery").style, "")

    def setUp(self):
        # These snapshots are NVIDIA/WDDM ones: render them with that backend's charts on every OS (macOS too).
        backend = patch("gputaskman.app.BACKEND", "wddm")
        backend.start()
        self.addCleanup(backend.stop)
        # The monitor must not query this machine's processes: a fixed sample keeps these tests hardware-independent.
        sampler = patch("gputaskman.app.HostSampler")
        sampler.start().return_value.sample.return_value = HostSample(
            cpu_pct=10.0, per_core=[10.0], logical=1, physical=1, ram_total=16 * GiB, ram_used=4 * GiB,
            ram_available=12 * GiB, swap_total=0, swap_used=0)
        self.addCleanup(sampler.stop)

    async def wait_for_snapshots(self, app, pilot, count, timeout=10.0):
        # Polling runs in a worker thread; a slow CI runner can take well over a second for the first sample.
        deadline = time.monotonic() + timeout
        while len(app.snapshots) < count and time.monotonic() < deadline:
            await pilot.pause(0.05)
        self.assertEqual(len(app.snapshots), count)

    def chart_text(self, app):
        widget = app.query_one("#charts", Static)
        output = io.StringIO()
        Console(file=output, width=widget.content_size.width, color_system=None).print(widget.content)
        return output.getvalue()

    async def test_llama_server_gauges_label_runtime_pool_in_inspector(self):
        snap = snapshot()
        row = snap.procs[0]
        server = ServerInfo("llama-server", "http://127.0.0.1:8080",
                            requests_running=0, requests_waiting=0, kv_cache_usage=0.0)
        row.llm = build_view(row.detail, row.gpu.dedicated, row.gpu.shared, server)
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("llama-server (runtime-reported): requests running 0, waiting 0, "
                              "KV-cache pool 0.0%", text)
                self.assertIn("not of GPU memory", text)

    async def test_shared_memory_is_red_only_when_vram_is_nearly_full(self):
        for used, c2c, red in ((10 * GiB, None, False), (15 * GiB, False, True), (15 * GiB, True, False)):
            with self.subTest(used=used, c2c=c2c), patch.object(GpuTaskManager, "poll"):
                snap = snapshot()
                snap.vram_used = used
                snap.c2c_enabled, snap.shared_is_spill = c2c, not c2c
                app = GpuTaskManager()
                app.selected_key = "10"
                async with app.run_test(size=(180, 50)) as pilot:
                    app.apply(snap)
                    await pilot.pause()
                    cell = app.query_one("#procs").get_cell("10", "Shared")
                    header = app.query_one("#inspector", Static).content.renderables[0]
                    self.assertEqual(cell.plain, "1.00 GB")
                    if c2c:
                        output = io.StringIO()
                        Console(file=output, width=180).print(app.render_device(snap))
                        self.assertIn("NVLink-C2C", output.getvalue())
                    self.assertEqual(cell.style == "bold red", red)
                    self.assertEqual(any(span.style == "bold red" for span in header.spans), red)

    async def test_inspector_model_table_labels_gpu_weight_estimates(self):
        model = gguf("qwen3", block_count=2, context_length=4096)
        model.layer_bytes = {0: 15 * GiB, 1: 15 * GiB}
        for other, flags, expected in ((0, [], "on GPU (est)"), (26 * GiB, [], "all GPUs (est)"),
                                       (26 * GiB, ["--split-mode=none"], "model estimate")):
            with self.subTest(other=other, flags=flags), patch.object(GpuTaskManager, "poll"), \
                    patch("gputaskman.llm.read_gguf", return_value=model):
                snap = snapshot()
                row = snap.procs[0]
                row.gpu.dedicated = 25 * GiB
                row.detail = ProcDetail(10, "llama-server.exe", cmdline=["llama-server.exe", *flags],
                                        models=[MappedModel("m.gguf", 30 * GiB, None, True, ["mapped"])])
                row.llm = build_view(row.detail, 25 * GiB, 0, None, other_gpu_vram=other,
                                     other_gpus=1 if other else 0)
                app = GpuTaskManager()
                app.selected_key = "10"
                async with app.run_test(size=(180, 50)) as pilot:
                    app.apply(snap)
                    await pilot.pause()
                    renderables = app.query_one("#inspector", Static).content.renderables
                    tables = [r for r in renderables if hasattr(r, "columns")]
                    headers = [c.header for c in tables[0].columns]
                    self.assertIn(expected, headers)
                    text = "\n".join(str(r) for r in renderables if not hasattr(r, "columns"))
                    if flags:
                        self.assertIn("VRAM breakdown unknown", text)
                        self.assertNotIn("this GPU's share", text)
                        saved = next(p for p in to_dict(snap)["processes"] if p["pid"] == row.pid)
                        self.assertEqual(saved["vram_bytes"], 25 * GiB)
                        self.assertEqual([(s["kind"], s["bytes"]) for s in saved["llm"]["segments"]],
                                         [("unknown", 25 * GiB)])
                    elif other:
                        self.assertIn("this GPU's share (est.)", text)
                        self.assertNotIn("on GPU (est)", headers)
                    else:
                        self.assertNotIn("all GPUs (est)", headers)

    async def test_inspector_displays_buffer_values_only_in_log_history(self):
        snap = snapshot()
        row = snap.procs[0]
        row.detail.create_time = datetime(2026, 2, 1, tzinfo=timezone.utc).timestamp()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                'time=2026-01-01T10:00:00Z level=INFO msg="model weights" device=CUDA0 size="900 MiB"\n'
                'time=2026-02-01T10:00:00Z level=INFO msg="server started"\n'
                'msg="compute graph" device=CUDA0 size="20 MiB"\n',
                encoding="utf-8",
            )
            row.llm = build_view(row.detail, row.gpu.dedicated, row.gpu.shared, None, str(path))
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                before, after = text.split("Load-log history (runtime-reported; not current residency or allocation)")
                self.assertNotIn("CUDA0", before)
                self.assertIn("CUDA0 weights: 900 MiB at 2026-01-01T10:00:00Z (predates this process)", after)
                self.assertIn("CUDA0 compute: 20 MiB at timestamp unavailable", after)

    async def test_inspector_labels_unknown_busy_slots_when_total_is_known(self):
        snap = snapshot()
        row = snap.procs[0]
        server = ServerInfo("llama-server", "http://127.0.0.1:8080", slots_total=4)
        row.llm = build_view(row.detail, row.gpu.dedicated, row.gpu.shared, server)
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("slots busy n/a/4", text)

    async def test_monitoring_toggle_hides_diagnostics_without_changing_live_state(self):
        s = snapshot()
        s.driver, s.cuda = "621.01", "13.5"
        s.nv = NvDevice(index=0, name="Test GPU", driver_model="WDDM", pci_bus="00000000:01:00.0",
                        util_gpu=47, util_mem=44, temp=59, power_w=126, power_limit_w=300,
                        sm_clock=2595, sm_clock_max=3090, mem_clock=15801, video_clock=2242,
                        pstate=1, pcie_gen=5, pcie_width=8, compute_cap="12.0",
                        pcie_rx_kbs=35 * 1024, pcie_tx_kbs=31 * 1024, throttle=["thermal"])
        s.counter_status = "Counters unavailable for one protected process"
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(s)
                await pilot.pause()
                device = app.query_one("#device", Static)
                full = "\n".join(line.plain for line in device.content.renderables)
                self.assertFalse(app.monitoring)
                self.assertEqual(str(device.border_title), "Full diagnostics")
                for diagnostic in ("driver 621.01", "CUDA 13.5", "WDDM", "00000000:01:00.0",
                                   "PCIe gen5 x8", "CC 12.0", "126/300 W", "P1",
                                   "2595/3090 MHz", "mem 15801 MHz", "video 2242 MHz"):
                    self.assertIn(diagnostic, full)
                await pilot.press("down", "p")
                selected = app.selected_key
                histories = list(app.hist_util)
                table = app.query_one("#procs")
                row_count = table.row_count
                charts = self.chart_text(app)
                inspector = app.query_one("#inspector", Static).content
                await pilot.press("m")
                await pilot.pause()
                slim = "\n".join(line.plain for line in device.content.renderables)
                self.assertTrue(app.monitoring)
                self.assertEqual(str(device.border_title), "Slim monitoring")
                for hidden in ("621.01", "13.5", "WDDM", "00000000:01:00.0", "PCIe gen", "CC ",
                               "/300 W", "P1", "/3090", "mem 15801", "video 2242"):
                    self.assertNotIn(hidden, slim)
                for live in ("Test GPU", "VRAM", "10.00 GB / 16.00 GB", "shared(RAM) 1.00 GB",
                             "GPU 47%", "Mem activity 44%", "PCIe↓", "59°C", "126 W", "SM 2595 MHz",
                             "throttle: thermal", s.counter_status, "[PAUSED]"):
                    self.assertIn(live, slim)
                self.assertEqual(app.selected_key, selected)
                self.assertEqual(list(app.hist_util), histories)
                self.assertEqual(table.row_count, row_count)
                self.assertEqual(self.chart_text(app), charts)
                self.assertIs(app.query_one("#inspector", Static).content, inspector)
                await pilot.press("m")
                await pilot.pause()
                restored = "\n".join(line.plain for line in device.content.renderables)
                self.assertEqual(restored.replace("   [PAUSED]", ""), full)

    async def test_monitoring_applies_to_every_gpu_and_survives_new_samples(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(140, 42)) as pilot:
                await pilot.press("m")
                first, second = snapshot(), snapshot()
                first.driver = second.driver = "test-driver"
                first.nv = NvDevice(index=0, name="First GPU", util_gpu=10)
                second.nv = NvDevice(index=1, name="Second GPU", util_gpu=80)
                app.apply_all([first, second])
                await pilot.pause()
                device = app.query_one("#device", Static)
                rendered = io.StringIO()
                Console(file=rendered, width=140).print(device.content)
                for name in ("GPU 0", "GPU 1", "First GPU", "Second GPU"):
                    self.assertIn(name, rendered.getvalue())
                self.assertNotIn("test-driver", rendered.getvalue())
                self.assertNotIn("PCIe gen", rendered.getvalue())
                self.assertEqual(app.query_one("#procs").row_count, 4)
                self.assertEqual(list(app._histories[0]["util"]), [10])
                self.assertEqual(list(app._histories[1]["util"]), [80])
                first.nv.util_gpu = 20
                app.apply_all([first, second])
                await pilot.pause()
                self.assertTrue(app.monitoring)
                self.assertEqual(list(app._histories[0]["util"]), [10, 20])
                self.assertEqual(list(app._histories[1]["util"]), [80, 80])
                await pilot.resize_terminal(80, 24)
                await pilot.pause()
                self.assertGreaterEqual(app.query_one("#procs").region.height, 4)
                self.assertLessEqual(app.query_one("#procs").region.bottom, app.query_one(Footer).region.y)
                screenshot = "".join(ET.fromstring(app.export_screenshot()).itertext())
                self.assertIn("Slim/Full", screenshot)
                await pilot.press("m")
                await pilot.pause()
                rendered = io.StringIO()
                Console(file=rendered, width=140).print(device.content)
                self.assertIn("test-driver", rendered.getvalue())

    async def test_monitoring_keeps_missing_values_and_backend_provenance(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(140, 42)) as pilot:
                await pilot.press("m")
                for backend in ("wddm", "wsl", "nvml", "metal"):
                    with self.subTest(backend=backend):
                        s = snapshot()
                        s.backend, s.driver = backend, "hidden-driver"
                        s.vram_used = None
                        s.nv = NvDevice(index=0, util_gpu=0)
                        s.counter_status = "Counter pairing unavailable"
                        app.apply(s)
                        await pilot.pause()
                        lines = "\n".join(line.plain for line in app.render_device(s).renderables)
                        self.assertNotIn("hidden-driver", lines)
                        self.assertIn("N/A / 16.00 GB", lines)
                        self.assertIn("GPU 0%", lines)
                        self.assertIn(s.counter_status, lines)
                        self.assertNotIn("None", lines)
                        if backend != "metal":
                            self.assertIn("N/A  N/A W  SM N/A MHz", lines)
                s = snapshot()
                s.nv = NvDevice(index=0, source="AMD ADL", util_gpu=25, gfx_clock=2200,
                                power_w=115, power_kind="ASIC")
                app.apply(s)
                await pilot.pause()
                lines = "\n".join(line.plain for line in app.render_device(s).renderables)
                self.assertIn("AMD gfx 25%", lines)
                self.assertIn("gfx 2200 MHz", lines)
                self.assertIn("115 W ASIC", lines)
                s.nv = None
                app.apply(s)
                await pilot.pause()
                self.assertIn("VRAM", "\n".join(line.plain for line in app.render_device(s).renderables))

    async def test_wsl_sort_selection_and_bar_use_inferred_vram_without_double_counting(self):
        s = snapshot()
        s.backend, s.host_status = "wsl", "ok"
        small = ProcRow(10, "small", "LLM", ProcGpu(attributed=False, inferred=2 * GiB, inferred_by="order"),
                        ProcDetail(10, "small"), LlmView())
        large = ProcRow(20, "large", "LLM", ProcGpu(attributed=False, inferred=8 * GiB, inferred_by="order"),
                        ProcDetail(20, "large"), LlmView())
        vm = ProcRow(30, "WSL VM", "wsl-vm", ProcGpu(dedicated=10 * GiB), ProcDetail(30, "WSL VM"),
                     host=True, origin="windows")
        host = ProcRow(40, "browser.exe", "browser", ProcGpu(dedicated=3 * GiB), ProcDetail(40, "browser.exe"),
                       host=True, origin="windows")
        s.procs = [small, large, host, vm]
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.stacked_bar", wraps=stacked_bar) as bar:
            app = GpuTaskManager()
            async with app.run_test(size=(180, 42)) as pilot:
                app.apply(s)
                await pilot.pause()
                self.assertEqual(app.selected_key, large.key)
                self.assertEqual([r.key for r in app.visible_rows(s)], [vm.key, large.key, small.key, host.key])
                self.assertEqual(bar.call_args.args[1], 8 * GiB)
                table = app.query_one("#procs")
                self.assertEqual(table.get_cell(large.key, "VRAM").plain, "8.00 GB?")
                for column in ("GPU%", "3D", "Copy", "Video"):
                    self.assertEqual(table.get_cell(large.key, column).plain, "n/a")
                self.assertEqual(s.attributed, 13 * GiB)

    async def test_native_hidden_vram_keeps_engine_reading_in_ui(self):
        s = snapshot()
        s.backend = "nvml"
        s.procs = [ProcRow(10, "python3", "AI", ProcGpu(attributed=False, engines={"compute": 65}),
                           ProcDetail(10, "python3"))]
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 42)) as pilot:
                app.apply(s)
                await pilot.pause()
                self.assertEqual(app.query_one("#procs").get_cell("10", "GPU%").plain, "65")
                hdr = app.query_one("#inspector", Static).content.renderables[0].plain
                self.assertIn("compute 65%", hdr)
                self.assertIn("shared(RAM) n/a", hdr)

    async def test_container_guess_keeps_host_measurement_separate_in_ui(self):
        s = snapshot()
        s.backend = "nvml"
        local = ProcGpu(attributed=False, inferred=3 * GiB, inferred_by="order", available=set(),
                        engine_reason="NVML engines are measured for a host PID; its local owner is unresolved.")
        detail = ProcDetail(10, "python3", models=[MappedModel("m.gguf", GiB, None, True)])
        with patch("gputaskman.llm.read_gguf",
                   return_value=GgufInfo("m.gguf", GiB, 3, tensor_bytes=GiB)):
            view = build_view(detail, 0, 0, None, attributed=False)
        s.procs = [ProcRow(10, "python3", "AI", local, detail, view),
                   ProcRow(9000, "(unresolved host PID)", "external",
                           ProcGpu(dedicated=3 * GiB, engines={"compute": 75}),
                           ProcDetail(9000, "(unresolved host PID)"), host=True, origin="nvml")]
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"), \
                patch("gputaskman.app.stacked_bar", wraps=stacked_bar) as bar:
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(220, 50)) as pilot:
                app.apply(s)
                await pilot.pause()
                table = app.query_one("#procs")
                self.assertEqual(table.get_cell("10", "VRAM").plain, "3.00 GB?")
                self.assertEqual(table.get_cell("10", "GPU%").plain, "n/a")
                self.assertEqual(table.get_cell("n9000", "VRAM").plain, "3.00 GB")
                self.assertEqual(table.get_cell("n9000", "GPU%").plain, "75")
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("local owner is unresolved", text)
                self.assertIn("VRAM total is unknown", text)
                self.assertEqual(bar.call_args.args[1], GiB)  # estimates, not the guessed 3 GiB budget
                self.assertEqual(s.attributed, 3 * GiB)

    async def test_unknown_process_memory_preserves_unattributed_adapter_usage(self):
        s = snapshot()
        s.procs[0].gpu.dedicated = 2 * GiB
        unknown = ProcGpu(attributed=False, engines={"3d": 20})
        unknown.available.clear()
        s.procs.append(ProcRow(30, "unknown", "app", unknown, ProcDetail(30, "unknown")))
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.stacked_bar", wraps=stacked_bar) as bar:
            app = GpuTaskManager()
            async with app.run_test(size=(180, 42)) as pilot:
                app.apply(s)
                await pilot.pause()
                self.assertIsNone(s.attributed)
                self.assertTrue(any((6 * GiB, "grey35") in call.args[0] for call in bar.call_args_list))

    async def test_windows_fallback_is_explained_without_attribution(self):
        s = snapshot()
        s.vram_used = 512 * MiB
        gpu = ProcGpu(available={"committed", "engine"}, committed=GiB,
                      engines={"3d": 20}, wddm_dedicated_usage=512 * MiB,
                      wddm_shared_usage=0)
        s.procs = [ProcRow(10, "dwm.exe", "compositor", gpu, ProcDetail(10, "dwm.exe"))]
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.stacked_bar", wraps=stacked_bar) as bar:
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 42)) as pilot:
                app.apply(s)
                await pilot.pause()
                table = app.query_one("#procs")
                self.assertEqual(table.get_cell("10", "VRAM").plain, "n/a")
                self.assertEqual(table.get_cell("10", "GPU%").plain, "20")
                content = app.query_one("#inspector", Static).content.renderables
                self.assertIn("Dedicated Usage", " ".join(str(x) for x in content))
                self.assertTrue(any((512 * MiB, "grey35") in call.args[0] for call in bar.call_args_list))

    async def test_eighth_chart_records_sm_clock_with_scale_and_missing_readings(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(117, 59)) as pilot:
                self.assertEqual(len(app.CHARTS), 8)
                index = app.CHARTS.index("SM clock")
                s = snapshot()
                s.nv = NvDevice(index=0, sm_clock=1500, sm_clock_max=3003)
                app.apply(s)
                await pilot.pause()
                self.assertIn("1500 MHz", self.chart_text(app))
                self.assertIn("SM clock 0–3003 MHz", str(app.query_one("#chart-note", Static).content))
                self.assertEqual(app.chart_series(index, s.nv)[1:3], (3003, " MHz"))
                self.assertEqual(len(app.query_one("#charts", Static).content.rows), 4)

                s.nv.sm_clock = 0
                app.apply(s)
                s.nv.sm_clock = None
                s.nv.sm_clock_max = None
                app.apply(s)
                self.assertEqual(list(app.hist_clock), [1500, 0, None])
                self.assertEqual(app.chart_series(index, s.nv)[1], 1500)
                app.query_one("#chart-mode", Select).value = index
                await pilot.pause()
                self.assertIn("N/A", self.chart_text(app))
                self.assertIn("█▁ ", self.chart_text(app))

                s.nv = None
                app.apply(s)
                self.assertEqual(list(app.hist_clock), [1500, 0, None, None])
                app.hist_clock.clear()
                self.assertEqual(app.chart_series(index, None)[1], 1)

    async def test_chart_selection_changed_after_shutdown_is_ignored(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(117, 59)) as pilot:
                app.apply(snapshot())
                await pilot.pause()
            event = SimpleNamespace(select=SimpleNamespace(id="chart-mode"),
                                    value=app.CHARTS.index("SM clock"))
            app.on_select_changed(event)

    async def test_intel_gt_clock_labels_update_with_selected_gpu(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(117, 59)) as pilot:
                index = app.CHARTS.index("SM clock")
                selector = app.query_one("#chart-mode", Select)
                selector.value = index

                intel = snapshot()
                intel.adapter = Adapter(0, "Intel GPU", 0x8086, 8 * GiB, 0, False)
                intel.nv = NvDevice(index=0, source="Intel sysfs", sm_clock=1200, sm_clock_max=2400)
                app.apply(intel)
                await pilot.pause()
                self.assertEqual(next(label for label, value in selector._options if value == index), "GT clock")
                self.assertIn("GT 1200/2400 MHz", "\n".join(
                    line.plain for line in app.render_device(intel).renderables))
                self.assertIn("GT clock", self.chart_text(app))
                self.assertIn("GT clock 0–2400 MHz", str(app.query_one("#chart-note", Static).content))

                amd = snapshot()
                amd.adapter = Adapter(1, "AMD GPU", 0x1002, 8 * GiB, 0, False)
                amd.nv = NvDevice(index=1, source="AMD sysfs", gfx_clock=900, sm_clock_max=1800)
                app.apply(amd)
                await pilot.pause()
                self.assertEqual(next(label for label, value in selector._options if value == index), "GFX clock")
                self.assertIn("GFX clock", self.chart_text(app))
                self.assertIn("GFX clock 0–1800 MHz", str(app.query_one("#chart-note", Static).content))

                nvidia = snapshot()
                nvidia.adapter = Adapter(2, "NVIDIA GPU", 0x10DE, 8 * GiB, 0, False)
                nvidia.nv = NvDevice(index=2, source="NVML", sm_clock=1500, sm_clock_max=3000)
                app.apply(nvidia)
                await pilot.pause()
                self.assertEqual(next(label for label, value in selector._options if value == index), "SM clock")
                self.assertIn("SM clock", self.chart_text(app))
                self.assertIn("SM clock 0–3000 MHz", str(app.query_one("#chart-note", Static).content))

    async def test_row_highlight_after_the_inspector_is_gone_is_ignored(self):
        # During teardown a queued RowHighlighted can arrive after the inspector was removed
        # (observed on Windows 3.11 CI). It must not raise NoMatches out of run_test.
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(140, 42)) as pilot:
                app.apply(snapshot())
                await pilot.pause()
                app.query_one("#inspector").remove()
                await pilot.pause()
                app.render_inspector()

    async def test_unavailable_device_metrics_render_as_na(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(140, 42)):
                s = snapshot()
                s.nv = NvDevice(index=0, util_mem=0, power_w=2.4, pcie_tx_kbs=0)
                app.apply(s)
                lines = "\n".join(line.plain for line in app.render_device(s).renderables)
                self.assertIn("2/N/A W", lines)
                self.assertIn("P N/A", lines)
                self.assertIn("PCIe↓  N/A", lines)
                self.assertNotIn("None", lines)
                self.assertIsNone(app.hist_util[-1])
                self.assertEqual(app.hist_bw[-1], 0)

    async def test_chart_cycle_shows_selected_metric_and_preserves_gaps(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(180, 42)) as pilot:
                s = snapshot()
                s.nv = NvDevice(index=0, util_gpu=50, util_mem=0, temp=49, power_w=72,
                                power_limit_w=150, enc=None, dec=0, video_clock=656)
                app.apply(s)
                await pilot.pause()
                self.assertEqual(app.chart_idx, -1)
                self.assertEqual(app.query_one("#chart-mode", Select).value, -1)
                for name in app.CHARTS:
                    self.assertIn(name, self.chart_text(app))
                for expected in app.CHARTS:
                    await pilot.press("c")
                    await pilot.pause()
                    self.assertEqual(app.CHARTS[app.chart_idx], expected)
                    rendered = self.chart_text(app)
                    self.assertIn(expected, rendered)
                    self.assertEqual(len(app.query_one("#charts", Static).content.columns), 1)
                    if expected == "Encoder":
                        self.assertIn("N/A", rendered)
                        screenshot = ET.fromstring(app.export_screenshot())
                        self.assertIn("Encoder", "".join(screenshot.itertext()))
                await pilot.press("c")
                self.assertEqual(app.chart_idx, -1)
                device = "\n".join(line.plain for line in app.render_device(s).renderables)
                self.assertIn("video 656 MHz", device)
                self.assertIsNone(app.hist_enc[-1])
                self.assertEqual(app.hist_dec[-1], 0)
                self.assertIn("0%", rendered)
                self.assertIn("▁", rendered)

    async def test_chart_dropdown_is_clickable_and_keyboard_accessible(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(117, 59)) as pilot:
                app.apply(snapshot())
                await pilot.pause()
                self.assertIs(app.focused, app.query_one("#procs"))
                await pilot.click("#chart-mode", offset=(2, 0))
                selector = app.query_one("#chart-mode", Select)
                self.assertTrue(selector.expanded)
                overlay = selector.query_one("SelectOverlay")
                self.assertEqual(overlay.styles.border_top[0], "solid")
                self.assertEqual(overlay.styles.padding.left, 1)
                await pilot.press("down", "down", "enter")
                await pilot.pause()
                self.assertEqual(selector.value, 1)
                self.assertEqual(app.chart_idx, 1)
                self.assertIn(app.CHARTS[1], self.chart_text(app))
                await pilot.press("enter", "home", "enter")
                await pilot.pause()
                self.assertEqual(selector.value, -1)
                for name in app.CHARTS:
                    self.assertIn(name, self.chart_text(app))

    async def test_multi_gpu_rows_histories_and_selection_stay_separate(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(140, 42)) as pilot:
                first, second = snapshot(), snapshot()
                first.nv = NvDevice(index=0, util_gpu=10)
                second.nv = NvDevice(index=1, util_gpu=80)
                second.procs[0].gpu.dedicated = 3 * GiB
                second.procs[0].gpu.available = {"dedicated"}
                app.apply_all([first, second])
                await pilot.pause()
                table = app.query_one("#procs")
                self.assertEqual(table.row_count, 5)  # GPU 1 adds an unattributed row: 10 GB used, 5 GB measured
                self.assertEqual(table.get_cell("~summary-1-0", "GPU").plain, "1")
                self.assertEqual(table.get_cell("~summary-1-0", "VRAM").plain, "5.00 GB")
                self.assertEqual(table.get_cell("0:10", "GPU").plain, "0")
                self.assertEqual(table.get_cell("1:10", "GPU").plain, "1")
                self.assertEqual(table.get_cell("1:10", "VRAM").plain, "3.00 GB")
                self.assertEqual(table.get_cell("1:10", "GPU%").plain, "n/a")
                self.assertEqual(list(app._histories[0]["util"]), [10])
                self.assertEqual(list(app._histories[1]["util"]), [80])
                self.assertIn("GPU 0", self.chart_text(app))
                self.assertIn("GPU 1", self.chart_text(app))
                app.selected_key = "1:10"
                app.render_inspector()
                self.assertEqual(app.selected_pid, 10)
                self.assertIn("GPU 1", str(app.query_one("#inspector").border_title))
                app.apply_all([first, second])
                await pilot.pause()
                self.assertEqual(app.selected_key, "1:10")
                await pilot.press("c", "p")
                await pilot.pause()
                await pilot.resize_terminal(80, 24)
                await pilot.pause()
                self.assertIn("GPU 1", self.chart_text(app))
                self.assertEqual(list(app._histories[1]["util"]), [80, 80])
                self.assertGreaterEqual(table.region.height, 4)
                app.apply(first)
                await pilot.pause()
                self.assertNotIn("GPU", table.columns)
                self.assertEqual(table.row_count, 2)

    async def test_poll_collects_all_adapters_and_closes_each_collector(self):
        adapters = [Adapter(1, "first", 0x10DE, 16 * GiB, 0, False),
                    Adapter(2, "second", 0x10DE, 8 * GiB, 0, False)]
        with patch("gputaskman.app.enumerate_adapters", return_value=adapters), \
                patch("gputaskman.app.Collector") as factory:
            factory.SCAN_BUDGET = 0.15
            collectors = [Mock(), Mock()]
            closed = [threading.Event(), threading.Event()]
            for collector, event in zip(collectors, closed):
                collector.sample.side_effect = snapshot
                collector.close.side_effect = event.set
            factory.side_effect = collectors
            app = GpuTaskManager(interval=0.05)
            async with app.run_test(size=(140, 42)) as pilot:
                await self.wait_for_snapshots(app, pilot, 2)
                self.assertEqual(factory.call_args_list[0].args, (0,))
                self.assertEqual(factory.call_args_list[1].args, (1,))
                self.assertEqual(factory.call_args_list[0].kwargs["scan_budget"], 0.075)
            for collector, event in zip(collectors, closed):
                self.assertTrue(await asyncio.to_thread(event.wait, 10))
                collector.close.assert_called_once()

    async def test_explicit_gpu_keeps_single_device_layout(self):
        adapters = [Adapter(1, "first", 0x10DE, 16 * GiB, 0, False),
                    Adapter(2, "second", 0x10DE, 8 * GiB, 0, False)]
        with patch("gputaskman.app.enumerate_adapters", return_value=adapters), \
                patch("gputaskman.app.Collector") as factory:
            factory.SCAN_BUDGET = 0.15
            factory.return_value.sample.side_effect = snapshot
            closed = threading.Event()
            factory.return_value.close.side_effect = closed.set
            app = GpuTaskManager(gpu_index=1, interval=0.05)
            async with app.run_test(size=(140, 42)) as pilot:
                await self.wait_for_snapshots(app, pilot, 1)
                self.assertNotIn("GPU", app.query_one("#procs").columns)
                self.assertEqual(factory.call_args.args, (1,))
            self.assertTrue(await asyncio.to_thread(closed.wait, 10))
            factory.return_value.close.assert_called_once()

    async def test_multi_gpu_wsl_does_not_claim_process_device_ownership(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(140, 42)) as pilot:
                first, second = snapshot(), snapshot()
                for s in (first, second):
                    s.backend = "wsl"
                    for row in s.procs:
                        row.gpu = ProcGpu(attributed=False)
                app.apply_all([first, second])
                await pilot.pause()
                table = app.query_one("#procs")
                self.assertEqual(table.row_count, 2)
                self.assertEqual(table.get_cell("0:10", "GPU").plain, "?")
                self.assertEqual(table.get_cell("0:10", "VRAM").plain, "n/a")
                app.selected_key = "0:10"
                app.render_inspector()
                self.assertIn("GPU unknown", str(app.query_one("#inspector").border_title))

    async def test_chart_layout_reflows_while_paused_and_keeps_processes_visible(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(180, 50)) as pilot:
                s = snapshot()
                s.nv = NvDevice(index=0, util_gpu=50, temp=49, power_w=200, power_limit_w=150)
                app.apply(s)
                await pilot.pause()
                await pilot.press("down", "p")
                history = list(app.hist_util)
                for width, height, columns in ((180, 50, 3), (117, 59, 2), (80, 40, 1),
                                               (60, 24, 1), (80, 24, 1), (180, 50, 3)):
                    with self.subTest(width=width, height=height):
                        await pilot.resize_terminal(width, height)
                        await pilot.pause()
                        grid = app.query_one("#charts", Static).content
                        self.assertIsInstance(grid, Table)
                        self.assertEqual(len(grid.columns), columns)
                        self.assertEqual(len(grid.rows), (len(app.CHARTS) + columns - 1) // columns)
                        self.assertEqual(list(app.hist_util), history)
                        self.assertEqual(app.selected_pid, 20)
                        self.assertTrue(app.paused)
                        processes = app.query_one("#procs")
                        footer = app.query_one(Footer)
                        self.assertGreaterEqual(processes.region.height, 4)
                        self.assertLessEqual(processes.region.bottom, footer.region.y)
                        self.assertLessEqual(app.query_one("#inspector").region.bottom, footer.region.y)
                        self.assertLessEqual(footer.region.bottom, height)
                        for name in app.CHARTS:
                            self.assertIn(name, self.chart_text(app))
                        if height == 24:
                            dashboard = app.query_one("#dashboard")
                            self.assertGreater(dashboard.max_scroll_y, 0)
                            dashboard.scroll_end(animate=False)
                            await pilot.pause()
                            screenshot = "".join(ET.fromstring(app.export_screenshot()).itertext())
                            self.assertIn("Decoder", screenshot)
                            if width == 60:
                                note = app.query_one("#chart-note", Static)
                                self.assertGreaterEqual(note.region.height, 2)
                self.assertIn("0–200 W", str(app.query_one("#chart-note", Static).content))

    async def test_inspector_bar_follows_a_resize_while_paused(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snapshot())
                await pilot.pause()
                await pilot.press("p")
                for width, bar_width in ((80, 72), (180, 100), (60, 52)):
                    with self.subTest(width=width):
                        await pilot.resize_terminal(width, 50)
                        await pilot.pause()
                        bar = next(line for line in app.query_one("#inspector", Static).content.renderables
                                   if getattr(line, "plain", "") and set(line.plain) <= {"█", "░"})
                        self.assertEqual(len(bar.plain), bar_width)
                        self.assertTrue(app.paused)

    async def test_all_charts_work_without_nvml_or_vram_capacity(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(117, 59)) as pilot:
                s = snapshot()
                s.vram_total = 0
                app.apply(s)
                await pilot.pause()
                self.assertIsNone(app.hist_vram[-1])
                self.assertIsNone(app.hist_util[-1])
                rendered = self.chart_text(app)
                self.assertEqual(rendered.count("N/A"), len(app.CHARTS))
                self.assertNotIn("▁", rendered)

    async def test_handy_evidence_is_explicit_in_inspector(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(180, 42)) as pilot:
                s = snapshot()
                s.procs[0] = ProcRow(
                    10, "handy.exe", "AI", ProcGpu(dedicated=GiB), ProcDetail(10, "handy.exe"),
                    handy=HandyEvidence("handy-computer/nemotron/model.gguf", "model.gguf", "loaded",
                                        "2026-11-02T23:01:00+00:00"),
                )
                app.apply(s)
                await pilot.pause()
                await pilot.press("down")
                await pilot.pause()
                text = " ".join(ET.fromstring(app.export_screenshot()).itertext()).replace("\u00a0", " ")
                self.assertIn("Handy selected (settings; not load proof)", text)
                self.assertIn("runtime-reported history, not current GPU residency", text)

    async def test_likely_kind_is_explicit_in_process_and_inspector(self):
        g = gguf("qwen35", block_count=2, context_length=4096, **{"general.name": "Snapshot_Cfg"})
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(240, 50)) as pilot:
                for ext in ("gguf", "safetensors"):
                    with self.subTest(format=ext):
                        with patch("gputaskman.procinfo.read_gguf", return_value=g):
                            m = make_model(f"OpenJev.{ext}", 1000, 0, ext == "gguf", "mapped", "")
                        d = ProcDetail(10, "llama-server.exe", models=[m])
                        with patch("gputaskman.llm.read_gguf", return_value=g):
                            v = build_view(d, GiB, 0, None)
                        s = snapshot()
                        s.procs[0] = ProcRow(10, d.name, classify(d, {}), ProcGpu(dedicated=GiB), d, v)
                        app.apply(s)
                        await pilot.pause()
                        self.assertEqual(app.query_one("#procs").get_row("10")[2].plain, "decision?")
                        text = " ".join(ET.fromstring(app.export_screenshot()).itertext()).replace("\u00a0", " ")
                        self.assertIn("likely decision model (name)", text)
                        self.assertIn("in use (mapped)", text)

    async def test_path_argument_is_explicit_without_an_llm_view(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(220, 50)) as pilot:
                s = snapshot()
                detail = ProcDetail(10, "custom-server", models=[
                    MappedModel("custom.gguf", 5 * GiB, None, True, ["path-arg"])])
                s.procs[0] = ProcRow(10, detail.name, "compute", ProcGpu(dedicated=8 * GiB), detail)
                app.apply(s)
                await pilot.pause()
                self.assertEqual(app.query_one("#procs").get_row("10")[2].plain, "compute")
                text = " ".join(ET.fromstring(app.export_screenshot()).itertext()).replace("\u00a0", " ")
                self.assertIn("path-arg (unproven): custom.gguf", text)
                self.assertIn("path-arg (not proven loaded)", text)
                self.assertNotIn("on GPU (est)", text)

    async def test_hidden_unmeasured_memory_is_distinct_from_measured_zero(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(220, 50)) as pilot:
                for available, expected in (({"engines"}, "N/A"), ({"dedicated", "engines"}, "0 MB")):
                    s = snapshot()
                    gpu = ProcGpu(available=available, engines={"compute": 0.5})
                    s.procs.append(ProcRow(30, "tiny.exe", "graphics", gpu, ProcDetail(30, "tiny.exe")))
                    app.apply(s)
                    await pilot.pause()
                    self.assertEqual(app.query_one("#procs").get_row("~summary-0-0")[4].plain, expected)

    async def test_summary_rows_explain_hidden_and_unowned_vram(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(220, 50)) as pilot:
                s = snapshot()
                s.vram_used = 11 * GiB
                s.procs.append(ProcRow(30, "tiny.exe", "graphics", ProcGpu(dedicated=8 * MiB), ProcDetail(30, "tiny.exe")))
                app.apply(s)
                await pilot.pause()
                table = app.query_one("#procs")
                self.assertEqual(table.row_count, 4)
                hidden, unowned = table.get_row("~summary-0-0"), table.get_row("~summary-0-1")
                self.assertEqual(hidden[1].plain, "1 small process (hidden)")
                self.assertEqual(hidden[4].plain, gb(8 * MiB))
                self.assertEqual(unowned[1].plain, "unattributed (no owner)")
                self.assertEqual(unowned[4].plain, gb(GiB - 8 * MiB))
                await pilot.press("a")
                await pilot.pause()
                self.assertEqual(table.row_count, 4)  # tiny.exe is listed; only the unowned row remains
                self.assertEqual(table.get_row("~summary-0-0")[1].plain, "unattributed (no owner)")
                await pilot.press("down", "down", "down")
                await pilot.pause()
                self.assertIsNone(app.selected_pid)

    async def test_navigation_sort_pause_and_help(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(140, 42)) as pilot:
                app.apply(snapshot())
                await pilot.pause()
                self.assertEqual(app.query_one("#procs").row_count, 2)
                await pilot.press("down")
                await pilot.pause()
                self.assertEqual(app.selected_pid, 20)
                app.apply(snapshot())
                await pilot.pause()
                self.assertEqual(app.selected_pid, 20)
                for _ in app.sorts:
                    await pilot.press("s")
                self.assertEqual(app.sort_idx, 0)
                await pilot.press("a", "p")
                self.assertTrue(app.show_all)
                self.assertTrue(app.paused)
                await pilot.press("question_mark")
                self.assertEqual(len(app.screen_stack), 2)
                await pilot.press("escape", "p")
                self.assertEqual(len(app.screen_stack), 1)
                self.assertFalse(app.paused)

    async def test_sort_header_marks_the_active_column(self):
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            async with app.run_test(size=(140, 42)) as pilot:
                app.apply(snapshot())
                await pilot.pause()
                table = app.query_one("#procs")

                def underlined():
                    return [k for k, c in table.columns.items()
                            if c.label.plain == k and c.label.style == "underline"]

                self.assertEqual(underlined(), ["VRAM"])
                for sort_name, column in GpuTaskManager.SORT_COLUMNS.items():
                    if column not in table.columns:
                        continue
                    self.assertEqual(underlined(), [column])
                    self.assertEqual(table.border_subtitle.split("  ·")[0], f"sort: {sort_name}")
                    await pilot.press("s")
                    await pilot.pause()
                self.assertEqual(app.sort_idx, 0)
                self.assertEqual(underlined(), ["VRAM"])

    async def test_every_column_header_is_clickable_for_sorting(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(200, 42)) as pilot:
                app.apply(snapshot())
                await pilot.pause()
                table = app.query_one("#procs")
                sort_names = [name for name, _ in app.sorts]
                column_sorts = {col: name for name, col in GpuTaskManager.SORT_COLUMNS.items()
                                if name in sort_names and col in table.columns}
                self.assertEqual(set(table.columns), set(column_sorts))
                for column, sort_name in column_sorts.items():
                    x = 0
                    for col in table.ordered_columns:
                        if col.key.value == column:
                            break
                        x += col.get_render_width(table)
                    await pilot.click("#procs", offset=(x + 1, 0))
                    await pilot.pause()
                    self.assertEqual(app.sorts[app.sort_idx][0], sort_name)
                    self.assertEqual(table.border_subtitle.split("  ·")[0], f"sort: {sort_name}")
                    self.assertEqual(
                        [k for k, c in table.columns.items()
                         if c.label.plain == k and c.label.style == "underline"],
                        [column],
                    )

    async def test_s_cycles_left_to_right_starting_from_vram(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(200, 42)) as pilot:
                s1, s2 = snapshot(), snapshot()
                app.apply_all([s1, s2])
                await pilot.pause()
                expected = [name for name, _ in app.sorts]
                self.assertEqual(expected[:4], ["VRAM", "Shared", "paged", "GPU%"])
                seen = []
                for _ in expected:
                    seen.append(app.sorts[app.sort_idx][0])
                    await pilot.press("s")
                    await pilot.pause()
                self.assertEqual(seen, expected)
                self.assertEqual(app.sort_idx, 0)
                self.assertEqual(app.sorts[app.sort_idx][0], "VRAM")

    async def test_refresh_keeps_horizontal_scroll(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(80, 30)) as pilot:
                s = snapshot()
                app.apply(s)
                await pilot.pause()
                table = app.query_one("#procs")
                self.assertGreater(table.max_scroll_x, 30)
                table.scroll_to(x=30, animate=False, force=True)
                await pilot.pause()
                self.assertEqual(table.scroll_x, 30)
                app.apply(s)
                await pilot.pause()
                self.assertEqual(table.scroll_x, 30)
                app.render_table(s)
                await pilot.pause()
                self.assertEqual(table.scroll_x, 30)

    async def test_s_scrolls_the_active_column_into_view(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(80, 30)) as pilot:
                app.apply(snapshot())
                await pilot.pause()
                table = app.query_one("#procs")
                self.assertGreater(table.max_scroll_x, 0)
                for _ in app.sorts:
                    await pilot.press("s")
                    await pilot.pause()
                    column = GpuTaskManager.SORT_COLUMNS[app.sorts[app.sort_idx][0]]
                    key = next((key for key in table.columns if str(key.value) == column), None)
                    self.assertIsNotNone(key, column)
                    region = table._get_column_region(table.get_column_index(key))
                    viewport = table.scrollable_content_region.width
                    self.assertGreaterEqual(region.x, table.scroll_x, column)
                    self.assertLessEqual(region.x + region.width, table.scroll_x + viewport, column)
                self.assertEqual(app.sorts[app.sort_idx][0], "VRAM")

    async def test_clicking_the_sorted_column_reverses_the_order(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(200, 42)) as pilot:
                s = snapshot()
                app.apply(s)
                await pilot.pause()
                table = app.query_one("#procs")

                async def click(column):
                    x = 0
                    for col in table.ordered_columns:
                        if col.key.value == column:
                            break
                        x += col.get_render_width(table)
                    await pilot.click("#procs", offset=(x + 1, 0))
                    await pilot.pause()

                await click("Process")
                self.assertEqual(app.sorts[app.sort_idx][0], "name")
                self.assertFalse(app.sort_reverse)
                self.assertEqual([r.pid for r in app.visible_rows(s)], [20, 10])
                await click("Process")
                self.assertTrue(app.sort_reverse)
                self.assertEqual([r.pid for r in app.visible_rows(s)], [10, 20])

                await click("PID")
                self.assertEqual(app.sorts[app.sort_idx][0], "PID")
                self.assertFalse(app.sort_reverse)
                self.assertEqual([r.pid for r in app.visible_rows(s)], [10, 20])
                await click("PID")
                self.assertTrue(app.sort_reverse)
                self.assertEqual([r.pid for r in app.visible_rows(s)], [20, 10])

                await pilot.press("s")
                await pilot.pause()
                self.assertEqual(app.sorts[app.sort_idx][0], "name")
                self.assertFalse(app.sort_reverse)

    async def test_multi_gpu_column_header_is_clickable_for_sorting(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(200, 42)) as pilot:
                s1, s2 = snapshot(), snapshot()
                s2.procs[0].gpu.dedicated = 4 * GiB
                app.apply_all([s1, s2])
                await pilot.pause()
                table = app.query_one("#procs")
                self.assertIn("GPU", table.columns)
                x = sum(col.get_render_width(table) for col in table.ordered_columns
                        if col.key.value != "GPU")
                await pilot.click("#procs", offset=(x + 1, 0))
                await pilot.pause()
                self.assertEqual(app.sorts[app.sort_idx][0], "GPU")
                self.assertEqual(table.border_subtitle.split("  ·")[0], "sort: GPU")
                self.assertEqual(
                    [k for k, c in table.columns.items()
                     if c.label.plain == k and c.label.style == "underline"],
                    ["GPU"],
                )
                await pilot.click("#procs", offset=(x + 1, 0))
                await pilot.pause()
                self.assertTrue(app.sort_reverse)
                app.apply(s1)
                await pilot.pause()
                self.assertNotIn("GPU", table.columns)
                self.assertEqual(app.sorts[app.sort_idx][0], "VRAM")
                self.assertFalse(app.sort_reverse)
                self.assertEqual(table.columns["VRAM"].label.style, "underline")
                await pilot.press("s")
                await pilot.pause()
                self.assertEqual(app.sorts[app.sort_idx][0], "Shared")

    async def test_multi_gpu_sort_preserves_direction_and_keeps_unknowns_last(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            async with app.run_test(size=(200, 42)) as pilot:
                first, second = snapshot(), snapshot()
                first.procs[0].gpu.available.remove("engine")
                second.procs[0].gpu.engines["copy"] = 20
                app.apply(first)
                await pilot.pause()
                table = app.query_one("#procs")
                await pilot.press("s", "s", "s")
                await pilot.pause()
                app.sort_reverse = True
                app.apply_all([first, second])
                await pilot.pause()
                self.assertEqual([cell.plain for cell in table.get_column("GPU%")][:4],
                                 ["", "", "20", "n/a"])
                app.sort_idx = next(i for i, (name, _) in enumerate(app.sorts) if name == "PID")
                app.apply(first)
                await pilot.pause()
                self.assertEqual(table.columns["PID"].label.style, "underline")
                self.assertTrue(app.sort_reverse)

    async def test_unknowns_follow_zero_in_both_sort_directions(self):
        app = GpuTaskManager()
        app.show_all = True
        s = snapshot()
        s.procs = [
            ProcRow(1, "", "", ProcGpu(available=set()), ProcDetail(1, "")),
            ProcRow(2, "alpha", "browser", ProcGpu(), ProcDetail(2, "alpha", runtimes=["cuda"])),
            ProcRow(3, "zulu", "video", ProcGpu(dedicated=1, shared=1, committed=3,
                    engines={"compute": 1, "copy": 1, "decode": 1}), ProcDetail(3, "zulu", runtimes=["onnx"])),
        ]
        for index, (name, _) in enumerate(app.sorts):
            if name in ("PID", "GPU", "RAM", "CPU%"):
                continue
            app.sort_idx = index
            text = name in ("name", "Kind", "Runtime", "inside")
            for reverse in (False, True):
                with self.subTest(name=name, reverse=reverse):
                    app.sort_reverse = reverse
                    expected = [2, 3, 1] if text != reverse else [3, 2, 1]
                    self.assertEqual([r.pid for r in app.visible_rows(s)], expected)

    async def test_added_sort_keys_order_values_and_rank_unknowns_last(self):
        def make(pid, name, kind, engines=None, available=None, runtimes=()):
            gpu = ProcGpu(dedicated=GiB)
            if engines is not None:
                gpu.engines.update(engines)
            if available is not None:
                gpu.available = set(available)
            return ProcRow(pid, name, kind, gpu, ProcDetail(pid, name, runtimes=list(runtimes)))

        with patch("gputaskman.app.BACKEND", "wddm"):
            app = GpuTaskManager()
            s = snapshot()
            zero = make(1, "zero", "LLM", engines={})
            high = make(2, "high", "video", engines={"compute": 60, "copy": 90, "decode": 80},
                        runtimes=["onnx"])
            low = make(3, "low", "compositor", engines={"3d": 5, "copy": 10, "encode": 5},
                       runtimes=["cuda"])
            unknown = make(4, "unknown", "other", engines={"copy": 100},
                           available={"dedicated", "shared", "committed"})
            s.procs = [unknown, low, zero, high]

            def order(name):
                app.sort_idx = next(i for i, (key, _) in enumerate(app.sorts) if key == name)
                return [r.pid for r in app.visible_rows(s)]

            for key in ("3D", "Copy", "Video"):
                self.assertEqual(order(key), [2, 3, 1, 4], key)
            self.assertEqual(order("PID"), [1, 2, 3, 4])
            self.assertEqual(order("Kind"), [3, 1, 4, 2])
            self.assertEqual(order("Runtime"), [3, 2, 4, 1])
            self.assertEqual(order("inside"), [3, 2, 4, 1])



class ExplainTests(unittest.TestCase):
    def row(self, name, kind, origin=""):
        return ProcRow(1, name, kind, ProcGpu(), ProcDetail(1, name), host=bool(origin), origin=origin)

    def test_windows_only_wording_stays_on_windows_rows(self):
        for backend, row in (("wddm", self.row("dwm.exe", "compositor")),
                             ("wsl", self.row("dwm.exe", "compositor", origin="windows"))):
            with self.subTest(backend=backend), patch("gputaskman.app.BACKEND", backend):
                self.assertIn("Local Usage", explain(row))
                self.assertIn("PIX", explain(self.row("game.exe", "3D/game", row.origin)))

    def test_linux_and_macos_compositors_get_no_windows_counter_story(self):
        for backend, name in (("nvml", "Hyprland"), ("nvml", "Xwayland"), ("wsl", "weston"),
                              ("metal", "WindowServer")):
            with self.subTest(backend=backend, name=name), patch("gputaskman.app.BACKEND", backend):
                for kind in ("compositor", "3D/game"):
                    text = explain(self.row(name, kind))
                    self.assertTrue(text)
                    for windows_only in ("Windows", "dwm", "Dedicated Usage", "Local Usage", "PIX"):
                        self.assertNotIn(windows_only, text)


def stat_denied_at(path):
    """Deny stat for this path. Windows may hand the same file back under another spelling."""
    real_stat = os.stat
    denied = os.path.normcase(os.path.normpath(os.fspath(path)))
    tail = os.path.normcase(os.path.join(path.parent.name, path.name))

    def stat_with_denial(candidate, *args, **kwargs):
        if isinstance(candidate, (str, os.PathLike)):
            text = os.path.normcase(os.path.normpath(os.fspath(candidate)))
            if text == denied or text.endswith(os.sep + tail):
                raise PermissionError(os.fspath(candidate))
        return real_stat(candidate, *args, **kwargs)

    return patch("gputaskman.procinfo.os.stat", new=stat_with_denial)


class MlxModelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.blob = b"\0" * (4 * MiB)

    def scan(self, detail, maps):
        with patch("gputaskman.procinfo._memory_maps", return_value=list(maps)), \
                patch("gputaskman.procinfo.read_gguf") as header:
            ProcInspector().scan(detail)
        header.assert_not_called()
        return detail

    def test_mapped_weights_are_named_from_the_folder_and_a_repo_id_confirms_them(self):
        folder = self.root / "hub" / "models--mlx-community--Tiny" / "snapshots" / "abc"
        folder.mkdir(parents=True)
        weights = folder / "model.safetensors"
        shard = folder / "model-00001-of-00002.safetensors"
        weights.write_bytes(self.blob)
        shard.write_bytes(self.blob)
        lib = self.root / "libmlx.dylib"
        detail = ProcDetail(123, "python3", exe=str(self.root / "python3"), cmdline=[
            "python3", "-u", "-m", "mlx_lm.generate", "--model", "mlx-community/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)):
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=10),
                               SimpleNamespace(path=str(shard), rss=0),
                               SimpleNamespace(path=str(lib), rss=0)])
        self.assertEqual(detail.runtimes, ["MLX"])
        self.assertEqual(detail.mlx_arg, "")
        self.assertEqual(len(detail.models), 2)
        for model in detail.models:
            self.assertEqual(model.store_name, "mlx-community/Tiny")
            self.assertEqual(model.sources, ["mapped", "cmdline"])
            self.assertEqual(model.evidence, "confirmed (mapped+cmdline)")
            self.assertEqual((model.kind, model.kind_hint, model.gguf), ("", "", False))
        self.assertEqual(classify(detail, {}), "AI")
        view = build_view(detail, 0, 0, None)
        self.assertEqual([f.store_name for f in view.other_files], ["mlx-community/Tiny", "mlx-community/Tiny"])
        self.assertEqual(view.models, [])
        self.assertFalse(any(seg.kind == "weights" for seg in view.segments))
        row = ProcRow(123, "python3", "AI", ProcGpu(), detail, view)
        self.assertEqual(row.inside, "mlx-community/Tiny")
        s = snapshot()
        s.procs[0] = row
        data = to_dict(s)["processes"][0]
        self.assertNotIn("mlx_model", data)
        text = to_text(s)
        self.assertIn("confirmed (mapped+cmdline)", text)
        self.assertNotIn("launch arg:", text)
        from gputaskman.replay import _model_label
        self.assertEqual(_model_label(data), "mlx-community/Tiny")

    def test_model_directory_names_the_mapped_file_it_contains(self):
        folder = self.root / "Llama-3.2-1B-4bit"
        folder.mkdir()
        weights = folder / "weights.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "mlx_lm.generate", cmdline=["mlx_lm.generate", f"--model={folder}"])
        self.scan(detail, [SimpleNamespace(path=str(weights), rss=4)])
        self.assertEqual(detail.models[0].store_name, "Llama-3.2-1B-4bit")
        self.assertEqual(detail.models[0].sources, ["mapped", "cmdline"])
        self.assertEqual(detail.mlx_arg, "")
        named_file = folder / "model.safetensors"
        named_file.write_bytes(self.blob)
        named = ProcDetail(123, "mlx_lm.server", cmdline=["mlx_lm.server", "--model", str(named_file)])
        self.scan(named, [])
        self.assertEqual(named.models[0].store_name, "Llama-3.2-1B-4bit")
        self.assertEqual(named.models[0].sources, ["cmdline"])
        self.assertEqual(named.models[0].evidence, "launch arg")
        self.assertIsNone(named.models[0].resident)
        self.assertEqual(named.mlx_arg, "")

    def test_a_parent_directory_does_not_claim_the_models_inside_it(self):
        folder = self.root / "models" / "Llama-3.2-1B-4bit"
        folder.mkdir(parents=True)
        weights = folder / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "mlx_lm.generate", cmdline=["mlx_lm.generate", "--model", str(self.root / "models")])
        self.scan(detail, [SimpleNamespace(path=str(weights), rss=1)])
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.models[0].evidence, "in use (mapped)")
        self.assertEqual(detail.models[0].store_name, "Llama-3.2-1B-4bit")
        self.assertEqual(detail.mlx_arg, "models")

    def test_same_basename_in_another_repository_does_not_identify_weights(self):
        from gputaskman.stores import hf_weight_name

        repo = self.root / "hub" / "models--org--Tiny"
        snap = repo / "snapshots" / "rev"
        snap.mkdir(parents=True)
        other = repo.parent / "models--org--Other" / "blobs" / "abc123"
        blob = repo / "blobs" / other.name
        for path in (other, blob):
            path.parent.mkdir(parents=True)
            path.write_bytes(self.blob)
        (snap / "model.safetensors").symlink_to(os.path.relpath(other, snap))
        self.assertIsNone(hf_weight_name(str(blob)))

    def test_a_mapped_cache_blob_is_named_from_the_snapshot_symlink(self):
        repo = self.root / "hub" / "models--mlx-community--Tiny"
        weights = repo / "blobs" / "abc123"
        shard = repo / "blobs" / "shard789"
        token = repo / "blobs" / "tok456"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(self.blob)
        shard.write_bytes(self.blob)
        token.write_bytes(self.blob)
        snap = repo / "snapshots" / "rev"
        snap.mkdir(parents=True)
        (snap / "model.safetensors").symlink_to(os.path.relpath(weights, snap))
        (snap / "model-00001-of-00002.safetensors").symlink_to(os.path.relpath(shard, snap))
        (snap / "tokenizer.json").symlink_to(os.path.relpath(token, snap))
        detail = ProcDetail(123, "mlx_lm.generate", cmdline=["mlx_lm.generate", "--model", "mlx-community/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)), \
                patch("gputaskman.procinfo.is_gguf", return_value=False) as magic:
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=8),
                               SimpleNamespace(path=str(shard), rss=4),
                               SimpleNamespace(path=str(token), rss=1)])
        self.assertNotIn(str(weights), [call.args[0] for call in magic.call_args_list])
        self.assertNotIn(str(shard), [call.args[0] for call in magic.call_args_list])
        self.assertEqual(sorted(m.path for m in detail.models), sorted((str(weights), str(shard))))
        for model in detail.models:
            self.assertEqual(model.store_name, "mlx-community/Tiny")
            self.assertEqual(model.sources, ["mapped", "cmdline"])
            self.assertEqual(model.evidence, "confirmed (mapped+cmdline)")
            self.assertFalse(model.gguf)
        self.assertEqual(detail.mlx_arg, "")

    def test_a_symlinked_model_directory_matches_the_mapped_file(self):
        real = self.root / "Llama-3.2-1B-4bit"
        real.mkdir()
        link = self.root / "current"
        link.symlink_to(real, target_is_directory=True)
        weights = real / "weights.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "mlx_lm.generate", cmdline=["mlx_lm.generate", "--model", str(link)])
        self.scan(detail, [SimpleNamespace(path=str(weights), rss=1)])
        self.assertEqual(detail.models[0].sources, ["mapped", "cmdline"])
        self.assertEqual(detail.models[0].store_name, "current")
        self.assertEqual(detail.mlx_arg, "")

    def test_an_unsearchable_local_folder_does_not_confirm_a_repo_id(self):
        cache = self.root / "hub" / "models--mlx-community--Tiny" / "snapshots" / "abc"
        cache.mkdir(parents=True)
        weights = cache / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "mlx_lm.generate", cmdline=["mlx_lm.generate", "--model", "mlx-community/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)), \
                stat_denied_at(self.root / "mlx-community" / "Tiny"):
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=1)])
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.models[0].evidence, "in use (mapped)")
        self.assertEqual(detail.mlx_arg, "mlx-community/Tiny")

    def test_an_unreadable_cwd_does_not_confirm_a_repo_id(self):
        folder = self.root / "hub" / "models--mlx-community--Tiny" / "snapshots" / "abc"
        folder.mkdir(parents=True)
        weights = folder / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "mlx_lm.generate", cmdline=["mlx_lm.generate", "--model", "mlx-community/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=""):
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=1)])
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.models[0].evidence, "in use (mapped)")
        self.assertEqual(detail.mlx_arg, "mlx-community/Tiny")

    def test_joined_python_flags_still_reach_the_module(self):
        for flags in (["-Xfrozen_modules=off", "-Wignore"], ["-X", "frozen_modules=off", "-W", "ignore"]):
            detail = ProcDetail(123, "python3", cmdline=[
                "python3", *flags, "-m", "mlx_lm.generate", "--model", "mlx-community/Tiny"])
            self.scan(detail, [])
            self.assertEqual(detail.mlx_arg, "mlx-community/Tiny")

    def test_a_snapshot_listing_error_does_not_raise(self):
        class Broken:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                raise OSError("listing failed")

        blob = self.root / "hub" / "models--org--Repo" / "blobs" / "abc"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(self.blob)
        from gputaskman.stores import _hf_blob_cache, hf_weight_name
        _hf_blob_cache.clear()
        with patch("gputaskman.stores.os.scandir", return_value=Broken()):
            self.assertIsNone(hf_weight_name(str(blob)))

    def test_a_local_folder_does_not_confirm_a_cached_copy_with_the_same_name(self):
        (self.root / "mlx-community" / "Tiny").mkdir(parents=True)
        cache = self.root / "hub" / "models--mlx-community--Tiny" / "snapshots" / "abc"
        cache.mkdir(parents=True)
        cached = cache / "model.safetensors"
        cached.write_bytes(self.blob)
        detail = ProcDetail(123, "mlx_lm.server", cmdline=["mlx_lm.server", "--model", "mlx-community/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)):
            self.scan(detail, [SimpleNamespace(path=str(cached), rss=1)])
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.models[0].evidence, "in use (mapped)")
        self.assertEqual(detail.models[0].store_name, "mlx-community/Tiny")
        self.assertEqual(detail.mlx_arg, "mlx-community/Tiny")

    def test_the_last_model_argument_is_the_one_that_counts(self):
        first = self.root / "hub" / "models--org--B" / "snapshots" / "abc" / "model.safetensors"
        second = self.root / "hub" / "models--mlx-community--Tiny" / "snapshots" / "abc" / "model.safetensors"
        first.parent.mkdir(parents=True)
        second.parent.mkdir(parents=True)
        first.write_bytes(self.blob)
        second.write_bytes(self.blob)
        detail = ProcDetail(123, "mlx_lm.server", cmdline=[
            "mlx_lm.server", "--model", "org/B", "--model", "mlx-community/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)):
            self.scan(detail, [SimpleNamespace(path=str(first), rss=1), SimpleNamespace(path=str(second), rss=1)])
        by_name = {m.store_name: m.sources for m in detail.models}
        self.assertEqual(by_name, {"org/B": ["mapped"], "mlx-community/Tiny": ["mapped", "cmdline"]})
        self.assertEqual(detail.mlx_arg, "")

    def test_a_named_file_is_not_repeated_as_a_sizeless_launch_argument(self):
        other = self.root / "encoder.onnx"
        other.write_bytes(b"onnx")
        detail = ProcDetail(123, "mlx_lm.generate", cmdline=["mlx_lm.generate", "--model", str(other)])
        self.scan(detail, [])
        self.assertEqual(detail.mlx_arg, "")
        self.assertEqual([(m.sources, m.store_name) for m in detail.models], [(["cmdline"], None)])

    def test_unmatched_model_argument_has_no_size_and_a_path_arg_stays_unproven(self):
        folder = self.root / "MyModel"
        folder.mkdir()
        weights = folder / "model.safetensors"
        weights.write_bytes(self.blob)
        (folder / "tiny.safetensors").write_bytes(b"\0" * 32)
        detail = ProcDetail(123, "python3", exe=str(self.root / "python3"), cmdline=[
            "python3", "-m", "mlx_vlm.generate", "--model", "mlx-community/Tiny", str(weights)])
        with patch("gputaskman.procinfo.installed_models", return_value=[]) as installed:
            self.scan(detail, [SimpleNamespace(path=str(self.root / "libmlx.0.dylib"), rss=0),
                               SimpleNamespace(path=str(folder / "tiny.safetensors"), rss=1)])
        installed.assert_called_once()
        self.assertEqual([m.path for m in detail.models], [str(weights)])
        self.assertEqual(detail.models[0].sources, ["path-arg"])
        self.assertIsNone(detail.models[0].store_name)
        self.assertEqual(detail.models[0].evidence, "path-arg (not proven loaded)")
        self.assertEqual(detail.mlx_arg, "mlx-community/Tiny")
        self.assertEqual(classify(detail, {}), "AI")
        row = ProcRow(123, "python3", "AI", ProcGpu(), detail)
        self.assertEqual(row.inside, "path-arg (unproven): model.safetensors, mlx-community/Tiny (launch arg)")
        s = snapshot()
        s.procs[0] = row
        s.procs[0].llm = None
        text = to_text(s)
        self.assertIn("   launch arg: mlx-community/Tiny", text.splitlines())
        data = to_dict(s)["processes"][0]
        self.assertEqual(data["mlx_model"], "mlx-community/Tiny")
        from gputaskman.replay import _model_label
        self.assertEqual(_model_label(data), "path-arg (unproven): model.safetensors, mlx-community/Tiny (launch arg)")

    def test_mlx_launch_argument_is_not_also_a_pytorch_argument(self):
        detail = ProcDetail(123, "mlx_lm.generate", cmdline=["mlx_lm.generate", "--model", "org/Tiny"])
        self.scan(detail, [SimpleNamespace(path=str(self.root / "libmlx.dylib"), rss=0),
                           SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.runtimes, ["PyTorch", "MLX"])
        self.assertEqual(detail.mlx_arg, "org/Tiny")
        self.assertEqual(detail.torch_arg, "")
        s = snapshot()
        s.procs[0] = ProcRow(123, detail.name, "AI", ProcGpu(), detail)
        data = to_dict(s)["processes"][0]
        self.assertEqual(data["mlx_model"], "org/Tiny")
        self.assertNotIn("torch_model", data)
        data["torch_model"] = data["mlx_model"]
        from gputaskman.replay import _model_label
        self.assertEqual(_model_label(data), "org/Tiny (launch arg)")

    def test_other_runtimes_and_other_commands_are_unchanged(self):
        folder = self.root / "MyModel"
        folder.mkdir()
        weights = folder / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py", "--model", "mlx-community/Tiny"])
        self.scan(detail, [SimpleNamespace(path=str(weights), rss=1),
                           SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.models[0].store_name, "MyModel")
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.mlx_arg, "")
        self.assertEqual(detail.torch_arg, "mlx-community/Tiny")
        self.assertEqual(detail.runtimes, ["PyTorch"])
        untouched = ProcDetail(123, "llama-server", cmdline=["llama-server", "--model", "org/name"])
        self.scan(untouched, [])
        self.assertEqual(untouched.models, [])
        self.assertEqual(untouched.mlx_arg, "")


class TorchModelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.blob = b"\0" * (4 * MiB)

    def scan(self, detail, maps):
        with patch("gputaskman.procinfo._memory_maps", return_value=list(maps)), \
                patch("gputaskman.procinfo.read_gguf") as header:
            ProcInspector().scan(detail)
        header.assert_not_called()
        return detail

    def test_mapped_weights_are_named_from_the_folder(self):
        folder = self.root / "Tiny"
        folder.mkdir()
        weights = folder / "model.safetensors"
        other = folder / "pytorch_model.safetensors"
        weights.write_bytes(self.blob)
        other.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py"])
        self.scan(detail, [SimpleNamespace(path=str(weights), rss=1),
                           SimpleNamespace(path=str(other), rss=1),
                           SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.runtimes, ["PyTorch"])
        self.assertEqual(detail.torch_arg, "")
        self.assertEqual([m.store_name for m in detail.models], ["Tiny", "Tiny"])
        self.assertTrue(all(m.sources == ["mapped"] for m in detail.models))
        row = ProcRow(123, "python3", "AI", ProcGpu(), detail)
        self.assertEqual(row.inside, "Tiny")

    def test_a_repo_id_confirms_a_mapped_cache_blob(self):
        repo = self.root / "hub" / "models--org--Tiny"
        weights = repo / "blobs" / "abc123"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(self.blob)
        snap = repo / "snapshots" / "rev"
        snap.mkdir(parents=True)
        (snap / "pytorch_model.bin").symlink_to(os.path.relpath(weights, snap))
        detail = ProcDetail(123, "python3", cmdline=[
            "python3", "train.py", "--model_name_or_path", "org/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)), \
                patch("gputaskman.procinfo.is_gguf", return_value=False) as magic:
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=8),
                               SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertNotIn(str(weights), [call.args[0] for call in magic.call_args_list])
        self.assertEqual(detail.models[0].store_name, "org/Tiny")
        self.assertEqual(detail.models[0].sources, ["mapped", "cmdline"])
        self.assertEqual(detail.models[0].evidence, "confirmed (mapped+cmdline)")
        self.assertEqual(detail.torch_arg, "")

    def test_an_unreadable_cwd_does_not_confirm_a_repo_id(self):
        folder = self.root / "hub" / "models--org--Tiny" / "snapshots" / "abc"
        folder.mkdir(parents=True)
        weights = folder / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=[
            "python3", "train.py", "--pretrained_model_name_or_path", "org/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=""):
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=1),
                               SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.models[0].store_name, "org/Tiny")
        self.assertEqual(detail.torch_arg, "org/Tiny")

    def test_an_unsearchable_local_folder_does_not_confirm_a_repo_id(self):
        cache = self.root / "hub" / "models--org--Tiny" / "snapshots" / "abc"
        cache.mkdir(parents=True)
        weights = cache / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py", "--model", "org/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)), \
                stat_denied_at(self.root / "org" / "Tiny"):
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=1),
                               SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.models[0].store_name, "org/Tiny")
        self.assertEqual(detail.torch_arg, "org/Tiny")

    def test_an_architecture_name_is_left_unused(self):
        folder = self.root / "Tiny"
        folder.mkdir()
        weights = folder / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py", "--model", "resnet50"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)):
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=1),
                               SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.models[0].store_name, "Tiny")
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.torch_arg, "")

    def test_a_parent_directory_does_not_claim_the_models_inside_it(self):
        folder = self.root / "models" / "Tiny"
        folder.mkdir(parents=True)
        weights = folder / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py", "--model", str(self.root / "models")])
        self.scan(detail, [SimpleNamespace(path=str(weights), rss=1),
                           SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.models[0].store_name, "Tiny")
        self.assertEqual(detail.torch_arg, "models")

    def test_a_local_folder_does_not_confirm_a_cached_copy(self):
        (self.root / "org" / "Tiny").mkdir(parents=True)
        cache = self.root / "hub" / "models--org--Tiny" / "snapshots" / "abc"
        cache.mkdir(parents=True)
        cached = cache / "model.safetensors"
        cached.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py", "--model", "org/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)):
            self.scan(detail, [SimpleNamespace(path=str(cached), rss=1),
                               SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.models[0].sources, ["mapped"])
        self.assertEqual(detail.models[0].store_name, "org/Tiny")
        self.assertEqual(detail.torch_arg, "org/Tiny")

    def test_torchrun_reads_a_model_before_libtorch_is_loaded(self):
        for cmdline in (
            ["torchrun", "--nproc_per_node=1", "train.py", "--model", "org/Tiny"],
            ["python3", "-Xfrozen_modules=off", "-m", "torch.distributed.run", "train.py", "--model", "org/Tiny"],
            ["accelerate", "launch", "train.py", "--pretrained-model-name-or-path", "org/Tiny"],
            ["python3", "-m", "torch.distributed.launch", "train.py", "--model-name-or-path", "org/Tiny"],
            ["python3", "-m", "accelerate.commands.launch", "train.py", "--model_name_or_path", "org/Tiny"],
        ):
            detail = ProcDetail(123, os.path.basename(cmdline[0]), cmdline=cmdline)
            self.scan(detail, [])
            self.assertEqual(detail.torch_arg, "org/Tiny")
            self.assertEqual(detail.models, [])
            self.assertNotIn("PyTorch", detail.runtimes)

    def test_the_last_real_model_argument_wins(self):
        detail = ProcDetail(123, "torchrun", cmdline=[
            "torchrun", "train.py", "--model_name_or_path", "org/A", "--model", "resnet50",
            "--model", "org/Tiny"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)):
            self.scan(detail, [])
        self.assertEqual(detail.torch_arg, "org/Tiny")

    def test_a_later_repo_id_does_not_confirm_the_earlier_model_file(self):
        weights = self.root / "old" / "model.safetensors"
        weights.parent.mkdir()
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=[
            "python3", "train.py", "--model", str(weights), "--model", "org/New"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)):
            self.scan(detail, [SimpleNamespace(path=str(weights), rss=1),
                               SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual([(m.path, m.sources) for m in detail.models], [(str(weights), ["mapped"])])
        self.assertEqual(detail.torch_arg, "org/New")

    def test_unmapped_files_passed_to_model_path_flags_are_only_launch_arguments(self):
        weights = self.root / "model.safetensors"
        weights.write_bytes(self.blob)
        torch = SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)
        for flag in ("--model_name_or_path", "--model-name-or-path",
                     "--pretrained_model_name_or_path", "--pretrained-model-name-or-path"):
            for args in ([flag, str(weights)], [f"{flag}={weights}"]):
                for exe, maps, label, sources in (
                        ("python3", [torch], weights.name, []),
                        ("torchrun", [], weights.name, []),
                        ("python3", [], "", [["path-arg"]])):
                    with self.subTest(args=args, exe=exe, label=label):
                        detail = ProcDetail(123, exe, cmdline=[exe, "train.py", *args])
                        self.scan(detail, maps)
                        self.assertEqual([m.sources for m in detail.models], sources)
                        self.assertEqual(detail.torch_arg, label)

    def test_a_positional_path_hint_does_not_hide_the_same_file_as_a_launch_argument(self):
        weights = self.root / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "torchrun", cmdline=[
            "torchrun", "train.py", "--model-name-or-path", str(weights), str(weights)])
        self.scan(detail, [])
        self.assertEqual([(m.path, m.sources) for m in detail.models], [(str(weights), ["path-arg"])])
        self.assertEqual(detail.torch_arg, weights.name)

    def test_an_unmatched_repo_id_has_no_size(self):
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py", "--model", "org/Tiny"])
        self.scan(detail, [SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.models, [])
        self.assertEqual(detail.torch_arg, "org/Tiny")
        row = ProcRow(123, "python3", "AI", ProcGpu(), detail)
        self.assertEqual(row.inside, "org/Tiny (launch arg)")
        s = snapshot()
        s.procs[0] = row
        data = to_dict(s)["processes"][0]
        self.assertEqual(data["torch_model"], "org/Tiny")
        self.assertNotIn("mlx_model", data)
        text = to_text(s)
        self.assertIn("   launch arg: org/Tiny", text.splitlines())
        from gputaskman.replay import _model_label
        self.assertEqual(_model_label(data), "org/Tiny (launch arg)")

    def test_a_path_argument_stays_unproven(self):
        folder = self.root / "Tiny"
        folder.mkdir()
        weights = folder / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=[
            "python3", "train.py", "--model_name_or_path", "org/Other", str(weights)])
        self.scan(detail, [SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual(detail.models[0].sources, ["path-arg"])
        self.assertIsNone(detail.models[0].store_name)
        self.assertEqual(detail.torch_arg, "org/Other")

    def test_a_numbered_bin_shard_blob_is_named_from_the_snapshot(self):
        repo = self.root / "hub" / "models--org--Tiny"
        first = repo / "blobs" / "shard-a"
        second = repo / "blobs" / "shard-b"
        first.parent.mkdir(parents=True)
        first.write_bytes(self.blob)
        second.write_bytes(self.blob)
        snap = repo / "snapshots" / "rev"
        snap.mkdir(parents=True)
        (snap / "pytorch_model-00001-of-00002.bin").symlink_to(os.path.relpath(first, snap))
        (snap / "pytorch_model-00002-of-00002.bin").symlink_to(os.path.relpath(second, snap))
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py"])
        self.scan(detail, [SimpleNamespace(path=str(first), rss=1),
                           SimpleNamespace(path=str(second), rss=1),
                           SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual([m.store_name for m in detail.models], ["org/Tiny", "org/Tiny"])
        self.assertTrue(all(m.sources == ["mapped"] for m in detail.models))
        row = ProcRow(123, "python3", "AI", ProcGpu(), detail)
        self.assertEqual(row.inside, "org/Tiny")

    def test_a_small_pytorch_model_bin_is_not_listed(self):
        folder = self.root / "Tiny"
        folder.mkdir()
        small = folder / "pytorch_model.bin"
        weights = folder / "model.safetensors"
        small.write_bytes(self.blob)
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py"])
        self.scan(detail, [SimpleNamespace(path=str(small), rss=1),
                           SimpleNamespace(path=str(weights), rss=1),
                           SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual([m.path for m in detail.models], [str(weights)])

    def test_a_mapped_file_the_flag_names_keeps_cmdline_evidence(self):
        weights = self.root / "foo.gguf"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=["python3", "train.py", "--model", str(weights)])
        self.scan(detail, [SimpleNamespace(path=str(weights), rss=1),
                           SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual([(m.path, m.sources) for m in detail.models], [(str(weights), ["mapped", "cmdline"])])
        self.assertEqual(detail.models[0].evidence, "confirmed (mapped+cmdline)")
        self.assertEqual(detail.torch_arg, "")

    def test_torchrun_keeps_an_unmapped_model_file_as_a_launch_argument(self):
        weights = self.root / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "torchrun", cmdline=["torchrun", "train.py", "--model", str(weights)])
        self.scan(detail, [])
        self.assertEqual(detail.models, [])
        self.assertEqual(detail.torch_arg, weights.name)

    def test_a_later_pytorch_flag_replaces_an_earlier_model_file(self):
        earlier, later = self.root / "old.safetensors", self.root / "new.safetensors"
        earlier.write_bytes(self.blob)
        later.write_bytes(self.blob)
        detail = ProcDetail(123, "torchrun", cmdline=[
            "torchrun", "train.py", "--model", str(earlier), "--model_name_or_path", str(later)])
        self.scan(detail, [])
        self.assertEqual(detail.models, [])
        self.assertEqual(detail.torch_arg, later.name)
        mapped = ProcDetail(123, "python3", cmdline=[
            "python3", "train.py", "--model", str(earlier), "--model", str(later)])
        self.scan(mapped, [SimpleNamespace(path=str(earlier), rss=1),
                           SimpleNamespace(path=str(later), rss=1),
                           SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual({m.path: m.sources for m in mapped.models},
                         {str(earlier): ["mapped"], str(later): ["mapped", "cmdline"]})
        self.assertEqual(mapped.torch_arg, "")

    def test_a_custom_app_keeps_a_pytorch_flag_as_a_path_argument(self):
        weights = self.root / "model.safetensors"
        weights.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=[
            "python3", "app.py", "--model-name-or-path", str(weights)])
        self.scan(detail, [])
        self.assertEqual([(m.path, m.sources) for m in detail.models], [(str(weights), ["path-arg"])])
        self.assertEqual(detail.torch_arg, "")

    def test_an_unsearchable_file_argument_stays_a_launch_argument(self):
        hidden = self.root / "hidden" / "weights.safetensors"
        hidden.parent.mkdir()
        hidden.write_bytes(self.blob)
        cache = self.root / "hub" / "models--org--Tiny" / "snapshots" / "abc"
        cache.mkdir(parents=True)
        mapped = cache / "model.safetensors"
        mapped.write_bytes(self.blob)
        detail = ProcDetail(123, "python3", cmdline=[
            "python3", "train.py", "--model", "hidden/weights.safetensors"])
        with patch("gputaskman.procinfo._process_cwd", return_value=str(self.root)), stat_denied_at(hidden):
            self.scan(detail, [SimpleNamespace(path=str(mapped), rss=1),
                               SimpleNamespace(path=str(self.root / "libtorch_cpu.dylib"), rss=0)])
        self.assertEqual([(m.path, m.sources) for m in detail.models], [(str(mapped), ["mapped"])])
        self.assertEqual(detail.models[0].store_name, "org/Tiny")
        self.assertEqual(detail.torch_arg, "weights.safetensors")


class GbTests(unittest.TestCase):
    def test_moves_up_a_unit_when_rounding_reaches_it(self):
        for n, text in [(GiB - MiB // 2 - 1, "1023 MB"), (GiB - MiB // 2, "1.00 GB"), (GiB, "1.00 GB"),
                        (-(GiB - MiB // 4), "-1.00 GB"), (512 * MiB, "512 MB")]:
            with self.subTest(n=n):
                self.assertEqual(gb(n), text)

    def test_overflowed_average_still_formats(self):
        # Summing finite readings in a saved recording can overflow before division.
        self.assertEqual(gb(float("inf")), "inf GB")


class FormatMetricTests(unittest.TestCase):
    """Device metrics render as integers by default; explicit specs and the JSON path are unaffected."""

    def test_intel_style_float_shows_no_decimals(self):
        from gputaskman.nvml import format_metric

        self.assertEqual(format_metric(98.06775140236023, unit="%"), "98%")

    def test_explicit_spec_and_n_none_untouched(self):
        from gputaskman.nvml import format_metric

        self.assertEqual(format_metric(98.06775140236023, ".1f", "%"), "98.1%")  # caller asked for a decimal
        self.assertEqual(format_metric(3, unit="C"), "3C")  # int stays int
        self.assertEqual(format_metric(None), "N/A")


class BufferTierAndLlamaOffloadTests(unittest.TestCase):
    def test_buffer_tier_classifies_gpu_host_remote_and_unknown(self):
        for dev in ("CUDA0", "CUDA1", "Vulkan0", "ROCm0", "HIP0", "Metal", "Metal0_Mapped", "SYCL0", "CANN0"):
            with self.subTest(gpu=dev):
                self.assertEqual(buffer_tier(dev), "gpu")
                self.assertTrue(is_gpu_device(dev))
        for dev in ("CPU", "CPU_Mapped", "CPU_REPACK", "CPU_AARCH64", "CUDA_Host", "Vulkan_Host",
                    "ROCm_Host", "HIP_Host", "SYCL_Host", "CANN_Host", "MMAP"):
            with self.subTest(host=dev):
                self.assertEqual(buffer_tier(dev), "host")
                self.assertFalse(is_gpu_device(dev))
        for dev in ("RPC[10.0.0.2:50052]", "rpc[node1:50052]"):
            with self.subTest(remote=dev):
                self.assertEqual(buffer_tier(dev), "remote")
                self.assertFalse(is_gpu_device(dev))
        self.assertEqual(buffer_tier(""), "unknown")
        self.assertFalse(is_gpu_device(""))

    def test_parse_load_log_records_tiers_including_host_kv_and_lora(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                "2026-12-17T10:00:00Z load_tensors:        CUDA0 model buffer size = 12000.00 MiB\n"
                "2026-12-17T10:00:00Z load_tensors:    CUDA_Host model buffer size = 48000.00 MiB\n"
                "2026-12-17T10:00:00Z load_tensors:   CPU_Mapped model buffer size = 16000.00 MiB\n"
                "2026-12-17T10:00:00Z load_tensors:   CPU_REPACK model buffer size =  4096.00 MiB\n"
                "2026-12-17T10:00:00Z load_tensors: RPC[10.0.0.2:50052] model buffer size = 8192.00 MiB\n"
                "2026-12-17T10:00:01Z llama_context:       CUDA0 KV buffer size =  2048.00 MiB\n"
                "2026-12-17T10:00:01Z llama_context:   CUDA_Host KV buffer size =  4096.00 MiB\n"
                "2026-12-17T10:00:01Z llama_adapter:       CUDA0 LoRA buffer size =    64.00 MiB\n",
                encoding="utf-8",
            )
            records = parse_load_log(str(path))
        self.assertEqual(
            [(r.device, r.tier, r.kind, r.bytes // MiB) for r in records],
            [
                ("CUDA0", "gpu", "weights", 12000),
                ("CUDA_Host", "host", "weights", 48000),
                ("CPU_Mapped", "host", "weights", 16000),
                ("CPU_REPACK", "host", "weights", 4096),
                ("RPC[10.0.0.2:50052]", "remote", "weights", 8192),
                ("CUDA0", "gpu", "kv", 2048),
                ("CUDA_Host", "host", "kv", 4096),
                ("CUDA0", "gpu", "lora", 64),
            ],
        )
        line = log_buffer_text(records[1], datetime(2026, 12, 17, 9, 59, tzinfo=timezone.utc).timestamp())
        self.assertEqual(line, "[host] CUDA_Host weights: 48000 MiB at 2026-12-17T10:00:00Z")
        self.assertEqual(LoggedBuffer("CUDA_Host", "kv", 512 * MiB, None, None, "missing").tier, "host")

    def test_llama_offload_flags_parse_and_stay_quiet_when_absent(self):
        self.assertIsNone(parse_llama_offload(["llama-server", "-m", "m.gguf", "-c", "8192", "-ngl", "all"]))
        self.assertIsNone(parse_llama_offload(["llama-server", "-m", "m.gguf", "-ngl", "99"], total_layers=32))
        self.assertIsNone(parse_llama_offload(["llama-server", "-m", "m.gguf", "-ngl", "20"]))
        self.assertIsNone(parse_llama_offload(["llama-server", "--api-key", "-cmoe"]))

        cmd = [
            "llama-server", "-m", "qwen3-moe.gguf", "--n-gpu-layers=20", "--cpu-moe",
            "-ncmoe", "12", "--n-cpu-ffn=4", "--moe-cache-mib", "4096", "--moe-cache-fit",
            "--no-kv-offload", "-ot", r"\.ffn_.*_exps\.=CUDA_Host,token_embd=CPU",
            r"--override-tensor=blk\.0\.ffn_down=CUDA0",
        ]
        parsed = parse_llama_offload(cmd, total_layers=32)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.runtime, "llama.cpp")
        self.assertEqual(parsed.n_gpu_layers, 20)
        self.assertTrue(parsed.cpu_moe)
        self.assertEqual(parsed.n_cpu_moe, 12)
        self.assertEqual(parsed.n_cpu_ffn, 4)
        self.assertEqual(parsed.moe_cache_mib, 4096)
        self.assertTrue(parsed.moe_cache_fit)
        self.assertFalse(parsed.kv_offload)
        self.assertEqual(parsed.tensor_overrides, [
            TensorOverride(r"\.ffn_.*_exps\.", "CUDA_Host", "host"),
            TensorOverride("token_embd", "CPU", "host"),
            TensorOverride(r"blk\.0\.ffn_down", "CUDA0", "gpu"),
        ])
        text = offload_text(parsed)
        self.assertIn("runtime-configured, launch flags; not measured residency", text)
        self.assertIn("MoE experts on CPU (all)", text)
        self.assertIn("KV cache on CPU (--no-kv-offload)", text)
        self.assertIn(r"\.ffn_.*_exps\.=CUDA_Host [host]", text)

        self.assertTrue(parse_llama_offload(["llama-server", "-nkvo", "--kv-offload"]).kv_offload)
        partial = parse_llama_offload(["llama-server", "-ncmoe", "-nkvo", "--moe-cache-mib=-10", "-ot", "badentry"])
        self.assertIsNone(partial.n_cpu_moe)
        self.assertIsNone(partial.moe_cache_mib)
        self.assertFalse(partial.kv_offload)
        self.assertEqual(partial.tensor_overrides, [])

        entries = ",".join(f"blk.{i}.ffn=CPU" for i in range(MAX_TENSOR_OVERRIDES + 5))
        bounded = parse_llama_offload(["llama-server", "-ot", entries])
        self.assertEqual(len(bounded.tensor_overrides), MAX_TENSOR_OVERRIDES)
        self.assertTrue(bounded.tensor_overrides_truncated)
        self.assertIn("(+more)", offload_text(bounded))

    def test_build_view_nkvo_omits_kv_from_gpu_segments_and_surfaces_offload_in_report(self):
        model = gguf("qwen3moe", block_count=32, context_length=32768,
                     **{"attention.head_count": 32, "attention.head_count_kv": 8,
                        "attention.key_length": 128, "attention.value_length": 128})
        model.layer_bytes = {i: 512 * MiB for i in range(32)}
        model.tensor_bytes = 32 * 512 * MiB
        d = ProcDetail(
            7, "llama-server",
            cmdline=["llama-server", "-m", "model.gguf", "-c", "8192", "--no-kv-offload", "-cmoe"],
            models=[MappedModel("model.gguf", 16 * GiB, None, True, ["mapped"])],
        )
        with patch("gputaskman.llm.read_gguf", return_value=model):
            view = build_view(d, 20 * GiB, 0, None)
        self.assertFalse(any(s.kind == "kv" for s in view.segments))
        self.assertIn(("compute + runtime (KV offload off)", "unknown"), [(s.label, s.kind) for s in view.segments])
        self.assertTrue(any("--no-kv-offload" in n for n in view.notes))
        self.assertTrue(any("MoE experts on host memory" in n for n in view.notes))
        self.assertEqual(sum(s.bytes for s in view.segments), 20 * GiB)
        s = snapshot()
        s.procs[0] = ProcRow(d.pid, d.name, classify(d, {}), ProcGpu(dedicated=20 * GiB), d, view)
        data = to_dict(s)["processes"][0]["llm"]["offload"]
        self.assertEqual(data["runtime"], "llama.cpp")
        self.assertEqual(data["provenance"], "runtime-configured")
        self.assertTrue(data["cpu_moe"])
        self.assertFalse(data["kv_offload"])
        self.assertIn("Offload settings (runtime-configured, launch flags; not measured residency):", to_text(s))


class LlamaOffloadUiTests(unittest.IsolatedAsyncioTestCase):
    async def test_inspector_renders_llama_offload_and_tiered_log_history(self):
        snap = snapshot()
        row = snap.procs[0]
        row.detail = ProcDetail(
            10, "llama-server",
            cmdline=["llama-server", "-m", "m.gguf", "-cmoe", "-nkvo", "-ot", r"\.ffn_.*_exps\.=CUDA_Host"],
            create_time=datetime(2026, 12, 17, 9, 59, tzinfo=timezone.utc).timestamp(),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            path.write_text(
                "2026-12-17T10:00:00Z load_tensors: CUDA0 model buffer size = 1000 MiB\n"
                "2026-12-17T10:00:00Z load_tensors: CUDA_Host model buffer size = 4000 MiB\n"
                "2026-12-17T10:00:01Z llama_context: CPU KV buffer size = 512 MiB\n",
                encoding="utf-8",
            )
            row.llm = build_view(row.detail, row.gpu.dedicated, row.gpu.shared, None, str(path))
        with patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
        self.assertIn("Offload settings (runtime-configured, launch flags; not measured residency):", text)
        self.assertIn("MoE experts on CPU (all)", text)
        self.assertIn("[gpu] CUDA0 weights: 1000 MiB", text)
        self.assertIn("[host] CUDA_Host weights: 4000 MiB", text)
        self.assertIn("[host] CPU kv: 512 MiB", text)
