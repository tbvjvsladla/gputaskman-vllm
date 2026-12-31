from __future__ import annotations

import contextlib
import datetime
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
from textual.widgets import Static

from gputaskman.app import GpuTaskManager
from gputaskman.collector import Collector, Snapshot
from gputaskman.config import AppConfig, VllmConfig, VllmEndpointConfig
from gputaskman.llm import (ServerInfo, ServerProber, TokenSample, VllmInitProfile, VllmMemoryBreakdown,
                            build_view, parse_vllm_init_log, probe_server, probe_vllm_url,
                            vllm_cache_config, vllm_metrics, vllm_models, vllm_rate_text,
                            vllm_token_counters, vllm_token_rates)
from gputaskman.pdh import AdapterGpu, ProcGpu
from gputaskman.procinfo import MappedModel, ProcDetail, ProcInspector, classify, vllm_launch_info
from gputaskman.llm import (MAX_OFFLOAD_PARAMS, UNAUTHORIZED, offload_dict, offload_text, parse_vllm_offload)
from gputaskman.report import to_dict, to_text
from gputaskman.record import make_sample
from gputaskman.vllm_endpoints import EndpointSampler, endpoint_mappings

MiB = 1 << 20
LAUNCH = ["vllm", "serve", "org/model"]
# Title/layout fixtures follow vllm-project/vllm at 499a3d1e1e338e3e866c0719cfe1f429e2b0b762:
# utils/system_utils.py:set_process_title, v1/executor/multiproc_executor.py:setup_proc_title_and_log_prefix,
# entrypoints/cli/serve.py:cmd, and entrypoints/launchers/api_server/entry.py:run_server.
# PP and PP/TP suffixes follow multiproc_executor.py at bbeefbde4d0914d96e92674cce4458e0bcce4b22.

# Constructed (not captured from a live server) from vllm/v1/metrics/loggers.py PrometheusStatLogger:
# gauges and counters labelled model_name/engine; prometheus_client adds _total and _created to counters.
METRICS = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="org/model"} 3.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="org/model"} 0.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="org/model",reason="capacity"} 0.0
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="org/model"} 0.42
# TYPE vllm:prompt_tokens counter
vllm:prompt_tokens_total{engine="0",model_name="org/model"} 1234.0
vllm:prompt_tokens_created{engine="0",model_name="org/model"} 1.7e+09
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{engine="0",le="0.3",model_name="org/model"} 1.0
vllm:e2e_request_latency_seconds_count{engine="0",model_name="org/model"} 2.0
"""
NO_GAUGES = {"requests_running": None, "requests_waiting": None, "kv_cache_usage": None}


@contextlib.contextmanager
def listener(*, locked=False, redirect=False, metrics=None, model_id="org/model"):
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if self.path == "/metrics" and metrics is not None:
                body = (metrics() if callable(metrics) else metrics).encode()
            else:
                body = json.dumps({"data": [{"id": model_id, "root": "/not/a/model/file",
                                             "max_model_len": 8192, "size": 999999}]}).encode()
            status = 401 if locked and not self.headers.get("Authorization") else 302 if redirect else 200
            self.send_response(status)
            self.send_header("Content-Length", str(len(body) if status == 200 else 0))
            if redirect:
                self.send_header("Location", "/elsewhere")
            self.end_headers()
            if status == 200:
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield server.server_address[1], seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def collector(details, ports):
    c = Collector.__new__(Collector)
    c.adapter, c.adapters = None, []
    c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
    c.nvml = Mock(ok=False)
    c.counters = Mock(host_procs={})
    c.counters.sample.return_value = (
        {0: {10: ProcGpu(dedicated=512 * MiB, shared=0, engines={"compute": 10})}},
        {0: AdapterGpu(dedicated=512 * MiB, shared=0)})
    c.inspector = ProcInspector()
    c.inspector._cache = details
    c.inspector._ports = ports
    c.inspector._ports_time = float("inf")
    c.inspector.needs_scan = Mock(return_value=False)
    c.inspector.prune = Mock()
    c.prober = ServerProber()
    return c


def chain(details, parents):
    nodes = {pid: Mock(pid=pid) for pid in details}
    for pid, node in nodes.items():
        node.create_time.return_value = details[pid].create_time
        node.parent.return_value = nodes.get(parents.get(pid))
    return nodes


class VllmEndpointTests(unittest.TestCase):
    def setUp(self):
        namespace = patch("gputaskman.linux.in_child_pid_namespace", return_value=False)
        self.namespace = namespace.start()
        self.addCleanup(namespace.stop)
        process = patch("gputaskman.vllm_endpoints.psutil.Process")
        self.process = process.start()
        self.addCleanup(process.stop)
        self.process.return_value = Mock(create_time=Mock(return_value=12.0),
                                         is_running=Mock(return_value=True), status=Mock(return_value="running"))

    def test_rejects_non_loopback_and_duplicate_mappings(self):
        self.assertEqual(endpoint_mappings(["1=http://127.0.0.1:8000", "2=http://127.0.0.1:8001/"]),
                         {1: 8000, 2: 8001})
        for values in (["0=http://127.0.0.1:8000"], ["1=http://localhost:8000"],
                       ["1=http://127.0.0.1:65536"], ["1=http://127.0.0.1:8000/metrics"],
                       ["1=http://127.0.0.1:8000@elsewhere"], ["1=https://127.0.0.1:8000"],
                       ["1=http://127.0.0.1:8000", "1=http://127.0.0.1:8001"],
                       ["1=http://127.0.0.1:8000", "2=http://127.0.0.1:08000"]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                endpoint_mappings(values)

    def test_multiple_endpoints_keep_telemetry_separate_from_gpu_bytes(self):
        with listener(metrics=METRICS) as (first, seen_first), listener(
                metrics=METRICS.replace("3.0", "5.0")) as (second, seen_second):
            sampler = EndpointSampler({10: first, 20: second})
            s = Snapshot(1, None, [], None, "", "", 1000, 321, None)
            baseline = to_dict(s)
            recorded = make_sample(lambda: s, vllm_endpoints=sampler)()
            readings = recorded.pop("vllm_endpoints")
            self.assertEqual(recorded, baseline)
            self.assertEqual([r["host_pid"] for r in readings], [10, 20])
            self.assertEqual([r["server"]["requests_running"] for r in readings], [3, 5])
            for r in readings:
                self.assertEqual(r["association"], "user-supplied")
                self.assertIsNone(r["unavailable_reason"])
                self.assertEqual(r["server"]["requests_waiting"], 0)
            self.assertEqual(to_dict(s)["vllm_endpoints"], readings)
            self.assertIn("user-supplied association", to_text(s))
            rendered = "\n".join(line.plain for line in GpuTaskManager().render_device(s).renderables)
            self.assertIn("user-supplied association", rendered)
            self.assertIn("runtime-reported", rendered)
            sampler.sample()  # cached success makes no additional GETs
        self.assertEqual(seen_first, [("/v1/models", None), ("/metrics", None)])
        self.assertEqual(seen_second, seen_first)

    def test_failed_models_prevents_metrics_and_failed_metrics_stays_unknown(self):
        models = {"data": [{"id": "org/model"}]}
        cases = [
            ([None], "unreachable"),
            ([UNAUTHORIZED], "/v1/models returned HTTP 401"),
            ([{"data": []}], "usable model IDs"),
            ([models, UNAUTHORIZED], "/metrics returned HTTP 401"),
            ([models, None], "/metrics is unreachable"),
            ([models, METRICS.replace("org/model", "other")], "single advertised model"),
        ]
        for responses, expected in cases:
            with self.subTest(expected=expected), patch("gputaskman.llm._get", side_effect=responses) as get:
                reading, = EndpointSampler({10: 8000}).sample()
                self.assertIn(expected, reading.unavailable_reason)
                if len(responses) == 1:
                    get.assert_called_once_with("http://127.0.0.1:8000/v1/models")
                    self.assertIsNone(reading.server)
                else:
                    self.assertEqual(get.call_count, 2)
                    self.assertIsNone(reading.server.requests_running)
                    self.assertIsNone(reading.server.kv_cache_usage)

    def test_refuses_gone_and_reused_pid_even_with_cached_result(self):
        sampler = EndpointSampler({10: 8000})
        with patch("gputaskman.llm._get", side_effect=[{"data": [{"id": "org/model"}]}, METRICS]) as get:
            self.assertIsNotNone(sampler.sample()[0].server)
            self.process.side_effect = psutil.NoSuchProcess(10)
            self.assertEqual(sampler.sample()[0].unavailable_reason, "process is gone")
            self.process.side_effect = None
            self.process.return_value.create_time.return_value = 13.0
            self.assertIn("PID was reused", sampler.sample()[0].unavailable_reason)
            self.assertEqual(get.call_count, 2)

    def test_initially_gone_mapping_stays_invalid_but_access_denied_can_recover(self):
        for condition in ("missing", "zombie", "denied"):
            sampler = EndpointSampler({10: 8000})
            with self.subTest(condition=condition), patch("gputaskman.llm._get", return_value=None) as get:
                if condition == "zombie":
                    self.process.return_value.status.return_value = psutil.STATUS_ZOMBIE
                else:
                    self.process.side_effect = psutil.NoSuchProcess(10) if condition == "missing" else psutil.AccessDenied(10)
                self.assertIsNone(sampler.sample()[0].server)
                get.assert_not_called()
                self.process.side_effect = None
                self.process.return_value.status.return_value = "running"
                self.process.return_value.create_time.return_value += 1
                reason = sampler.sample()[0].unavailable_reason
                if condition == "denied":
                    get.assert_called_once()
                else:
                    self.assertIn("PID was reused", reason)
                    get.assert_not_called()

    def test_refuses_to_resolve_host_pid_in_another_namespace(self):
        with patch("gputaskman.vllm_endpoints.sys.platform", "linux"), patch("gputaskman.llm._get") as get:
            self.namespace.return_value = True
            self.assertIn("host PID namespace unavailable", EndpointSampler({10: 8000}).sample()[0].text())
        self.process.assert_not_called()
        get.assert_not_called()


class VllmTests(unittest.TestCase):
    def test_vllm_topology_flags_are_value_aware(self):
        # vllm/engine/arg_utils.py aliases (-dp, -n, -r, -tp, -pp); vllm/utils/argparse_utils.py
        # FlexibleArgumentParser maps underscores to dashes and keeps argparse prefix matching.
        allowed = [
            [],
            ["--data-parallel-size", "1"], ["--data-parallel-size=1"], ["-dp", "1"], ["-dp=1"],
            ["--api-server-count", "1"], ["--api-server-count=1"],
            ["--distributed-executor-backend", "mp"], ["--distributed-executor-backend=mp"],
            ["--nnodes", "1"], ["--nnodes=1"], ["-n", "1"], ["-n=1"],
            ["--data_parallel_size", "1"], ["--api_server_count=1"], ["--distributed_executor_backend", "mp"],
            ["--tensor-parallel-size", "2"], ["-tp", "2"],
            ["--pipeline-parallel-size", "1"], ["--pipeline-parallel-size=1"], ["-pp", "1"], ["-pp=1"],
            ["--pipeline_parallel_size=1"],
            ["--data-parallel-size=1", "--api-server-count=1", "--distributed-executor-backend=mp"],
        ]
        rejected = [
            ["--data-parallel-size", "2"], ["--data-parallel-size=2"], ["-dp", "2"], ["-dp=2"],
            ["-dp2"], ["-dpn", "0"], ["-dpl", "2"],
            ["--data-parallel-rank", "0"], ["--data-parallel-size-local", "1"],
            ["--data-parallel-external-lb"],
            ["--api-server-count", "2"], ["--api-server-count=0"],
            ["--distributed-executor-backend", "ray"],
            ["--distributed-executor-backend=external_launcher"],
            ["--nnodes", "2"], ["--nnodes=2"], ["-n", "2"], ["-n2"],
            ["--node-rank", "0"], ["--node-rank=0"], ["-r", "0"], ["-r0"],
            ["--headless"], ["--config", "launch.yaml"], ["--config=launch.yaml"],
            ["--data_parallel_size", "2"], ["--api_server_count=2"], ["--distributed_executor_backend", "ray"],
            ["--node_rank", "0"], ["--data_parallel_rank=0"],
            ["--api-server", "2"], ["--nnode", "2"], ["--distributed-executor", "ray"], ["--head"],
            ["--conf", "launch.yaml"], ["--node-r", "0"],
            ["--pipeline-parallel-size", "2"], ["--pipeline-parallel-size=2"],
            ["-pp", "2"], ["-pp=2"], ["-pp2"],
            ["--pipeline-parallel", "1"], ["--pipeline-parallel=1"],
            ["--data-parallel-size"], ["-dp"], ["--api-server-count"],
            ["--distributed-executor-backend"], ["--nnodes"], ["--pipeline-parallel-size"],
            ["--data-parallel-size", "--api-server-count", "1"],
            ["--data-parallel-size=1", "--config", "launch.yaml"],
            ["-dp", "2", "--api-server-count", "1"],
        ]
        for args in allowed:
            with self.subTest(allowed=args):
                self.assertFalse(ProcDetail(10, "python", cmdline=LAUNCH + args).vllm_ambiguous)
        for args in rejected:
            with self.subTest(rejected=args):
                self.assertTrue(ProcDetail(10, "python", cmdline=LAUNCH + args).vllm_ambiguous)

    def test_signatures_are_hints_even_without_mapped_models_or_titles(self):
        cases = [
            ("vllm", LAUNCH, "server"),
            ("python3", ["/env/bin/python3", "/env/bin/vllm", "serve", "org/model"], "server"),
            ("python", ["python", "-u", "-m", "vllm.entrypoints.openai.api_server", "--model", "org/model"], "server"),
            ("VLLM::EngineCore", [], "worker"),
            ("VLLM::Worker", [], "worker"),
            ("VLLM::Worker_TP12", [], "worker"),
            ("python", ["VLLM::Worker_TP0"], "worker"),
            ("python", LAUNCH, "server"),  # inherited command line when setproctitle is absent
            ("vllm", ["vllm", "bench", "serve"], ""),
            ("python", ["python", "script.py", "-m", "vllm.entrypoints.openai.api_server"], ""),
            ("echo", ["echo", "-m", "vllm.entrypoints.openai.api_server"], ""),
            ("VLLM::Worker_TP0-extra", [], ""),
            ("VLLM::EngineCore_DP0", [], ""),
            ("VLLM::Worker_DP0_TP0", [], ""),
            ("VLLM::Worker_PP", [], ""),
            ("VLLM::Worker_PP-1", [], ""),
            ("VLLM::Worker_PP\uff10", [], ""),
            ("VLLM::Worker_PP0_TP", [], ""),
            ("VLLM::Worker_TP0_PP1", [], ""),
            ("VLLM::Worker_DP0_PP0_TP1", [], ""),
            ("python", ["VLLM::Worker_PP0_TP1-extra"], ""),
            ("python", ["python", "VLLM::Worker_PP0"], ""),
            ("VLLM::APIServer_0", [], ""),
            ("vllm-helper", [], ""),
        ]
        for name, cmd, role in cases:
            with self.subTest(name=name, cmd=cmd):
                d = ProcDetail(10, name, cmdline=cmd)
                self.assertEqual(d.vllm_role, role)
                self.assertEqual(classify(d, {}), "LLM" if role else "app")

    def test_pipeline_worker_titles_only_classify(self):
        for title in ("VLLM::Worker_PP0", "VLLM::Worker_PP12", "VLLM::Worker_PP0_TP0", "VLLM::Worker_PP1_TP12"):
            for name, cmd in ((title, []), ("python", [title]), (title, LAUNCH)):
                with self.subTest(name=name, cmd=cmd):
                    d = ProcDetail(10, name, cmdline=cmd, runtimes=["PyTorch", "CUDA"])
                    self.assertEqual(classify(d, {}), "LLM")
                    self.assertEqual(d.vllm_role, "pipeline-worker")
                    self.assertFalse(d.has_model_evidence)

    def test_models_are_full_identifiers_only(self):
        for bad in (None, [], {}, {"data": None}, {"data": {}}, {"data": [None]},
                    {"data": [{"id": 5}]}, {"data": [{"id": ""}]}, {"data": [{"id": "  "}]}):
            with self.subTest(response=bad):
                self.assertIsNone(vllm_models(bad))
        self.assertEqual(vllm_models({"data": []}), [])
        model = vllm_models({"data": [{"id": "org/model", "size": 100, "max_model_len": 200}]})[0]
        self.assertEqual(model["name"], "org/model")
        self.assertTrue(all(value is None for key, value in model.items() if key != "name"))

    def test_one_endpoint_cache_origin_and_credential_isolation(self):
        with listener(locked=True) as (port, seen):
            p = ServerProber()
            own = ("process", 1, 100)
            parent = ("parent", ((1, 100),))
            self.assertIsNotNone(p.get([port], "private-key", kind="vllm", origin=own))
            self.assertIsNotNone(p.get([port], "private-key", kind="vllm", origin=own))
            self.assertEqual(len(seen), 2)  # /v1/models, then a keyless /metrics
            self.assertIsNone(p.get([port], kind="vllm", origin=parent))
            self.assertIsNone(p.get([port], kind="vllm", origin=parent))
            self.assertEqual(p.locked_port([port], kind="vllm", origin=parent), port)
            self.assertIsNone(p.locked_port([port], "private-key", kind="vllm", origin=own))
            self.assertEqual(len(seen), 3)  # a 401 on /v1/models stops before /metrics
            self.assertIsNone(seen[-1][1])
            self.assertIsNotNone(p.get([port], "different-key", kind="vllm", origin=own))
            self.assertEqual(len(seen), 5)  # changed keys do not use the previous cache
            self.assertIsNotNone(p.get([port], "private-key", kind="vllm", origin=("process", 1, 101)))
            self.assertEqual(len(seen), 7)  # reused PID/port does not use old identity
            self.assertEqual({path for path, _ in seen}, {"/v1/models", "/metrics"})
            self.assertTrue(all(auth is None for path, auth in seen if path == "/metrics"))
            self.assertNotIn("private-key", repr(vars(p)))
            with patch("gputaskman.llm.time.time", return_value=time.time() + 31):
                self.assertIsNone(p.get([port], kind="vllm", origin=parent))
            self.assertEqual(len(seen), 8)
            self.assertEqual(p.locked_port([port], kind="vllm", origin=parent), port)

    def test_metrics_gauges_zero_stays_zero(self):
        self.assertEqual(vllm_metrics(METRICS, ["org/model"]),
                         {"requests_running": 3, "requests_waiting": 0, "kv_cache_usage": 0.42})

    def test_metrics_served_model_aliases(self):
        # vLLM labels metrics with the first --served-model-name; /v1/models lists every alias.
        text = METRICS.replace('model_name="org/model"', 'model_name="production-llm"')
        self.assertEqual(vllm_metrics(text, ["production-llm", "my-model"])["requests_running"], 3)
        self.assertEqual(vllm_metrics(text, ["my-model", "production-llm"])["requests_running"], 3)
        self.assertEqual(vllm_metrics(text, ["org/model"]), NO_GAUGES)

    def test_metrics_identity_must_be_one_engine_and_one_model(self):
        cases = {
            "second engine": METRICS + 'vllm:num_requests_running{engine="1",model_name="org/model"} 1\n',
            "second model": METRICS + 'vllm:num_requests_running{engine="0",model_name="other"} 1\n',
            "no model label": METRICS.replace(',model_name="org/model"} 3.0', "} 3.0"),
            "no engine label anywhere": METRICS.replace('engine="0",', ""),
            "one sample without engine": METRICS.replace('engine="0",model_name="org/model"} 3.0',
                                                         'model_name="org/model"} 3.0'),
            "empty engine label": METRICS.replace('engine="0"', 'engine=""'),
            "empty model label": METRICS.replace('model_name="org/model"', 'model_name=""'),
            "malformed labels": METRICS.replace('engine="0",model_name="org/model"} 3.0', 'engine=0} 3.0'),
            "no gauges": "# nothing here\nvllm:prompt_tokens_total{engine=\"0\",model_name=\"org/model\"} 1\n",
            "empty": "",
        }
        for reason, text in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(vllm_metrics(text, ["org/model", "other"]), NO_GAUGES)

    def test_metrics_invalid_samples_stay_unknown_individually(self):
        run = 'vllm:num_requests_running{engine="0",model_name="org/model"} 3.0'
        kv = 'vllm:kv_cache_usage_perc{engine="0",model_name="org/model"} 0.42'
        cases = [
            (METRICS.replace(run, run + "\n" + run), "requests_running"),  # duplicate sample
            (METRICS.replace(run, run.replace("3.0", "-1")), "requests_running"),
            (METRICS.replace(run, run.replace("3.0", "2.5")), "requests_running"),
            (METRICS.replace(run, run.replace("3.0", "abc")), "requests_running"),
            (METRICS.replace(run + "\n", ""), "requests_running"),  # missing
            (METRICS.replace(kv, kv.replace("0.42", "NaN")), "kv_cache_usage"),
            (METRICS.replace(kv, kv.replace("0.42", "+Inf")), "kv_cache_usage"),
            (METRICS.replace(kv, kv.replace("0.42", "42")), "kv_cache_usage"),  # a percent, not a fraction
            (METRICS.replace(kv, kv.replace("0.42", "-0.1")), "kv_cache_usage"),
        ]
        for text, key in cases:
            with self.subTest(text=text.splitlines()[2:3], key=key):
                gauges = vllm_metrics(text, ["org/model"])
                self.assertIsNone(gauges[key])
                self.assertEqual(gauges["requests_waiting"], 0)  # other gauges are unaffected

    def test_metrics_exposition_details(self):
        cases = [
            METRICS.replace('engine="0",model_name="org/model"}', 'engine="0",model_name="org/model",}'),
            METRICS.replace('"org/model"} 3.0', '"org/model"} 3.0 1700000000000'),  # timestamp
            METRICS.replace('engine="0",model_name="org/model"', 'model_name="org/model",engine="0"'),
        ]
        for text in cases:
            with self.subTest(text=text.splitlines()[2]):
                self.assertEqual(vllm_metrics(text, ["org/model"])["requests_running"], 3)
        quoted = METRICS.replace('model_name="org/model"', r'model_name="org/\"q\"\\x"')
        self.assertEqual(vllm_metrics(quoted, ['org/"q"\\x'])["kv_cache_usage"], 0.42)

    def test_metrics_probe_is_keyless_and_only_after_models(self):
        with listener(metrics=METRICS) as (port, seen):
            server = probe_server(port, key="own-key", kind="vllm")
        self.assertEqual(seen, [("/v1/models", "Bearer own-key"), ("/metrics", None)])
        self.assertEqual((server.requests_running, server.requests_waiting, server.kv_cache_usage), (3, 0, 0.42))
        with listener(locked=True, metrics=METRICS) as (port, seen):
            server = probe_server(port, key="own-key", kind="vllm")
        self.assertEqual(server.models[0]["name"], "org/model")  # a locked /metrics keeps the model IDs
        self.assertEqual((server.requests_running, server.requests_waiting, server.kv_cache_usage), (None,) * 3)
        with listener(metrics=METRICS) as (port, seen), patch("gputaskman.llm.vllm_models", return_value=None):
            self.assertIsNone(probe_server(port, kind="vllm"))
        self.assertEqual([path for path, _ in seen], ["/v1/models"])

    def test_metrics_reported_with_provenance_and_no_memory_change(self):
        with listener(metrics=METRICS) as (port, _):
            details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = self.sample(details, {20: [port]}, {10: 20})
        row = snap.procs[0]
        self.assertEqual(snap.attributed, 512 * MiB)
        self.assertEqual([(s.kind, s.bytes) for s in row.llm.segments], [("unknown", 512 * MiB)])
        server = to_dict(snap)["processes"][0]["llm"]["server"]
        self.assertEqual((server["requests_running"], server["requests_waiting"], server["kv_cache_usage"]),
                         (3, 0, 0.42))
        text = to_text(snap)
        self.assertIn("vLLM /metrics (runtime-reported): requests running 3, waiting 0, KV-cache pool 42.0%", text)
        self.assertIn("not of GPU memory", text)
        self.assertIn("server source: parent process", text)

    def test_unknown_gauges_are_null_and_not_displayed(self):
        with listener() as (port, _):  # /metrics answers JSON, not Prometheus text
            details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = self.sample(details, {20: [port]}, {10: 20})
        server = to_dict(snap)["processes"][0]["llm"]["server"]
        self.assertEqual({k: server[k] for k in NO_GAUGES}, NO_GAUGES)
        text = to_text(snap)
        self.assertNotIn("vLLM /metrics", text)
        self.assertNotIn("KV-cache pool", text)
        self.assertNotIn("token rates", text)
        self.assertNotIn("token_sample", json.dumps(to_dict(snap)))

    def test_token_counters_need_one_verified_identity(self):
        gen = 'vllm:generation_tokens_total{engine="0",model_name="org/model"} 4000.0\n'
        text = METRICS + gen
        self.assertEqual(vllm_token_counters(text, ["org/model"], 5.0),
                         TokenSample(5.0, ("0", "org/model"), 1234.0, 4000.0))
        rejected = {
            "second engine": text + gen.replace('engine="0"', 'engine="1"'),
            "no engine": text.replace('vllm:generation_tokens_total{engine="0",', "vllm:generation_tokens_total{"),
            "unadvertised model": text.replace('model_name="org/model"', 'model_name="other"'),
            "no counters": METRICS.replace("vllm:prompt_tokens_total", "vllm:prompt_tokens_other"),
        }
        for reason, bad in rejected.items():
            with self.subTest(reason=reason):
                self.assertIsNone(vllm_token_counters(bad, ["org/model"], 5.0))
        for bad_value in ("-1", "NaN", "abc"):
            with self.subTest(value=bad_value):
                sample = vllm_token_counters(text.replace("4000.0", bad_value), ["org/model"], 5.0)
                self.assertEqual((sample.prompt, sample.generation), (1234.0, None))
        sample = vllm_token_counters(text + gen, ["org/model"], 5.0)  # duplicated series
        self.assertEqual((sample.prompt, sample.generation), (1234.0, None))

    def test_token_rates_between_two_readings(self):
        identity = ("0", "org/model")
        before = TokenSample(100.0, identity, 10000.0, 4000.0)
        self.assertEqual(vllm_token_rates(before, TokenSample(103.0, identity, 10600.0, 4300.0)), (200.0, 100.0))
        self.assertEqual(vllm_token_rates(before, TokenSample(103.0, identity, 10000.0, 4000.0)), (0.0, 0.0))
        cases = {
            "first reading": (None, TokenSample(103.0, identity, 10600.0, 4300.0), (None, None)),
            "other engine": (before, TokenSample(103.0, ("1", "org/model"), 10600.0, 4300.0), (None, None)),
            "other model": (before, TokenSample(103.0, ("0", "other"), 10600.0, 4300.0), (None, None)),
            "no time passed": (before, TokenSample(100.0, identity, 10600.0, 4300.0), (None, None)),
            "clock backwards": (before, TokenSample(99.0, identity, 10600.0, 4300.0), (None, None)),
            "stale baseline": (before, TokenSample(160.5, identity, 10600.0, 4300.0), (None, None)),
            "prompt reset": (before, TokenSample(103.0, identity, 50.0, 4300.0), (None, 100.0)),
            "missing generation": (before, TokenSample(103.0, identity, 10600.0, None), (200.0, None)),
            "missing baseline": (TokenSample(100.0, identity, None, 4000.0),
                                 TokenSample(103.0, identity, 10600.0, 4300.0), (None, 100.0)),
        }
        for reason, (a, b, expected) in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(vllm_token_rates(a, b), expected)

    def test_token_rates_across_cached_probes(self):
        counts = {"prompt": 10000, "generation": 4000}
        clock = [100.0]

        def metrics():
            return (METRICS.replace("vllm:prompt_tokens_total{engine=\"0\",model_name=\"org/model\"} 1234.0",
                                    f'vllm:prompt_tokens_total{{engine="0",model_name="org/model"}} {counts["prompt"]}')
                    + f'vllm:generation_tokens_total{{engine="0",model_name="org/model"}} {counts["generation"]}\n')

        def probe(origin=("process", 1, 100), step=3.0, **new_counts):
            clock[0] += step
            counts.update(new_counts)
            return p.get([port], kind="vllm", origin=origin)

        with listener(metrics=metrics) as (port, seen), \
                patch("gputaskman.llm.time.monotonic", side_effect=lambda: clock[0]), \
                patch("gputaskman.llm.time.time", side_effect=lambda: clock[0]):
            p = ServerProber()
            first = probe(step=0.0)
            self.assertEqual((first.prompt_tok_s, first.gen_tok_s), (None, None))  # one reading: --once stays null
            self.assertIsNone(vllm_rate_text(first))
            self.assertIs(probe(step=1.0), first)  # cached: no new reading, no rate from refreshes
            busy = probe(step=2.0, prompt=10600, generation=4300)
            self.assertEqual((busy.prompt_tok_s, busy.gen_tok_s), (200.0, 100.0))
            idle = probe()
            self.assertEqual((idle.prompt_tok_s, idle.gen_tok_s), (0.0, 0.0))
            self.assertEqual(vllm_rate_text(idle), "vLLM token rates (derived from /metrics counters): "
                                                   "prompt 0.0 tok/s, generation 0.0 tok/s")
            reset = probe(prompt=50, generation=20)
            self.assertEqual((reset.prompt_tok_s, reset.gen_tok_s), (None, None))
            after = probe(prompt=350, generation=170)
            self.assertEqual((after.prompt_tok_s, after.gen_tok_s), (100.0, 50.0))
            restarted = probe(origin=("process", 1, 101), prompt=650, generation=320)
            self.assertEqual((restarted.prompt_tok_s, restarted.gen_tok_s), (None, None))
            stale = probe(step=61.0, prompt=950, generation=470)
            self.assertEqual((stale.prompt_tok_s, stale.gen_tok_s), (None, None))
        self.assertEqual(sum(path == "/metrics" for path, _ in seen), 7)

    def test_token_rates_keep_provenance_and_stay_out_of_json(self):
        server = ServerInfo("vllm", "http://127.0.0.1:8000", models=[{"name": "org/model"}],
                            prompt_tok_s=200.0, gen_tok_s=None,
                            token_sample=TokenSample(1.0, ("0", "org/model"), 10.0, None))
        self.assertEqual(vllm_rate_text(server), "vLLM token rates (derived from /metrics counters): "
                                                 "prompt 200.0 tok/s, generation n/a tok/s")
        view = build_view(ProcDetail(10, "VLLM::EngineCore"), 512 * MiB, 0, server)
        notes = " ".join(view.notes)
        self.assertIn("derived from two /metrics counter readings", notes)
        self.assertIn("neither submitted nor computed prefill tokens", notes)
        self.assertEqual([(s.kind, s.bytes) for s in view.segments], [("unknown", 512 * MiB)])
        from gputaskman.report import _server_dict
        data = _server_dict(server)
        self.assertNotIn("token_sample", data)
        self.assertEqual((data["prompt_tok_s"], data["gen_tok_s"]), (200.0, None))
        json.dumps(data)
        self.assertIsNone(vllm_rate_text(ServerInfo("llama-server", "u", gen_tok_s=5.0)))

    def test_unauthenticated_parent_redirect_is_not_followed(self):
        with listener(redirect=True) as (port, seen):
            self.assertIsNone(probe_server(port, kind="vllm"))
            self.assertEqual(seen, [("/v1/models", None)])

    def sample(self, details, ports, parents, *, nodes=None, prober=None):
        c = collector(details, ports)
        if prober is not None:
            c.prober = prober
        nodes = nodes or chain(details, parents)
        with patch("gputaskman.collector.BACKEND", "nvml"), \
                patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes[pid]), \
                patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details[pid].create_time):
            return c, c.sample()

    def test_collector_two_hops_no_files_no_invented_memory(self):
        with listener() as (port, seen):
            details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=3),
                       20: ProcDetail(20, "VLLM::EngineCore", create_time=2),
                       30: ProcDetail(30, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = self.sample(details, {30: [port]}, {10: 20, 20: 30})
        row = snap.procs[0]
        self.assertEqual(row.kind, "LLM")
        self.assertEqual(row.llm.server_source, "parent")
        self.assertEqual(row.llm.server.models[0]["name"], "org/model")
        self.assertIn("reported (parent API): org/model", row.inside)
        self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])
        self.assertEqual(row.gpu.dedicated, 512 * MiB)
        self.assertEqual(snap.attributed, 512 * MiB)
        self.assertEqual([(s.kind, s.bytes) for s in row.llm.segments], [("unknown", 512 * MiB)])
        self.assertEqual(row.llm.models, [])
        self.assertEqual(row.llm.files, [])
        self.assertIsNone(row.llm.kv_per_token)
        self.assertIsNone(row.llm.n_ctx)
        data = to_dict(snap)["processes"][0]["llm"]
        self.assertEqual(data["server_source"], "parent")
        self.assertEqual(data["server"]["models"][0]["name"], "org/model")
        text = to_text(snap)
        self.assertIn("parent process", text)
        self.assertIn("API-reported model ID: org/model", text)
        self.assertIn("do not prove this process's model residency", text)

    def test_upstream_default_single_gpu_and_tp_layouts(self):
        # Default CLI calls run_server in the launcher process (no set_process_title there).
        # APIServer_<index> titles belong to APIServerProcessManager's multi-API worker path.
        with listener() as (port, seen):
            for name in ("VLLM::EngineCore", "VLLM::Worker", "VLLM::Worker_TP0", "VLLM::Worker_TP1"):
                with self.subTest(name=name):
                    details = {10: ProcDetail(10, name, create_time=3),
                               20: ProcDetail(20, "VLLM::EngineCore", create_time=2),
                               30: ProcDetail(30, "python", cmdline=LAUNCH, create_time=1)}
                    parents = {10: 30} if name == "VLLM::EngineCore" else {10: 20, 20: 30}
                    _, snap = self.sample(details, {30: [port]}, parents)
                    self.assertEqual(snap.procs[0].llm.server_source, "parent")
                    self.assertEqual(snap.procs[0].llm.server.models[0]["name"], "org/model")
            self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)] * 4)

    def test_pipeline_workers_never_probe_own_or_parent_listeners(self):
        # The server command may omit the pipeline size. Even a single exclusive port is insufficient.
        mapped = MappedModel("weights.safetensors", 1024, None, False)
        for name, cmd, models in (("VLLM::Worker_PP0", LAUNCH + ["--log-file", "server.log"], []),
                                  ("VLLM::Worker_PP0", LAUNCH + ["--log-file", "/server.log", "-c", "512",
                                                                 "--no-kv-offload"], [mapped]),
                                  ("python", ["VLLM::Worker_PP1_TP0"], [mapped])):
            for listener_pid in (10, 30):
                with self.subTest(name=name, cmd=cmd, listener_pid=listener_pid):
                    details = {10: ProcDetail(10, name, cmdline=cmd, models=models, create_time=3),
                               20: ProcDetail(20, "VLLM::EngineCore", create_time=2),
                               30: ProcDetail(30, "python", cmdline=LAUNCH, create_time=1)}
                    with patch("gputaskman.llm.probe_server") as probe, patch("gputaskman.llm.parse_load_log") as log:
                        _, snap = self.sample(details, {listener_pid: [8000]}, {10: 20, 20: 30})
                    probe.assert_not_called()
                    log.assert_not_called()
                    row = snap.procs[0]
                    self.assertEqual(row.kind, "LLM")
                    self.assertEqual(snap.attributed, 512 * MiB)
                    self.assertIn("vLLM pipeline worker", to_text(snap))
                    item = to_dict(snap)["processes"][0]
                    if models:
                        self.assertIn("API discovery skipped", " ".join(item["llm"]["notes"]))
                        self.assertIn("API discovery skipped", " ".join(row.llm.notes))
                        self.assertIsNone(row.llm.server)
                        self.assertIsNone(row.llm.server_source)
                        self.assertEqual(row.llm.other_files, [mapped])
                        self.assertEqual(row.llm.flags, {})
                        self.assertIsNone(item["llm"]["offload"])
                    else:
                        self.assertIsNone(row.llm)
                        self.assertNotIn("llm", item)
                        self.assertIn("API discovery skipped", item["vllm_note"])

    def test_worker_launch_arguments_are_not_llama_settings(self):
        inherited = LAUNCH + ["--log-file", os.path.abspath("launcher.log"), "-c", "512", "--no-kv-offload",
                              "--cpu-offload-gb", "4"]
        for name in ("VLLM::EngineCore", "VLLM::Worker", "VLLM::Worker_TP0"):
            with self.subTest(name=name), patch("gputaskman.llm.parse_load_log") as log:
                d = ProcDetail(10, name, cmdline=inherited)
                view = build_view(d, 512 * MiB, 0, None)
                log.assert_not_called()
                self.assertEqual(view.flags, {})
                self.assertIsNone(view.n_ctx)
                self.assertIsNone(view.offload)

    def test_inherited_model_argument_is_not_worker_model_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.safetensors")
            with open(path, "wb") as f:
                f.truncate(4 * MiB)
            for name in ("VLLM::Worker_TP0", "VLLM::Worker_PP0"):
                with self.subTest(name=name):
                    d = ProcDetail(10, name, cmdline=LAUNCH + ["--model", path, "--diffusion-model", path])
                    inspector = ProcInspector()
                    with patch("gputaskman.procinfo._memory_maps", return_value=[]):
                        inspector.scan(d)
                    self.assertFalse(d.has_model_evidence)
                    self.assertEqual(classify(d, {}), "LLM")
                    maps = [SimpleNamespace(path=path, rss=1), SimpleNamespace(path="libtorch_cpu.so", rss=0)]
                    with patch("gputaskman.procinfo._memory_maps", return_value=maps):
                        inspector.scan(d)
                    self.assertEqual([(m.path, m.sources) for m in d.models], [(path, ["mapped"])])

    def test_pipeline_parent_cannot_link_a_worker_to_a_server(self):
        details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=3),
                   20: ProcDetail(20, "VLLM::Worker_PP0", cmdline=LAUNCH, create_time=2),
                   30: ProcDetail(30, "python", cmdline=LAUNCH + ["--cpu-offload-gb", "8"], create_time=1)}
        with patch("gputaskman.llm.probe_server") as probe:
            _, snap = self.sample(details, {30: [8000]}, {10: 20, 20: 30})
        probe.assert_not_called()
        self.assertIsNone(snap.procs[0].llm.offload)

    def test_ambiguous_listeners_do_not_hide_verified_parent_settings(self):
        details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=2),
                   20: ProcDetail(20, "python", cmdline=LAUNCH + ["--cpu-offload-gb", "8"], create_time=1)}
        nodes = chain(details, {10: 20})
        with patch("gputaskman.llm.probe_server") as probe:
            _, snap = self.sample(details, {20: [8000, 8001]}, {}, nodes=nodes)
        probe.assert_not_called()
        nodes[10].parent.assert_called_once_with()
        self.assertEqual(snap.procs[0].llm.offload.source, "parent")
        self.assertEqual(snap.procs[0].llm.offload.cpu_offload_gb, 8)

    def test_unclear_ancestry_or_listeners_never_probe(self):
        for reason in ("two servers", "shared port", "two ports", "unrelated parent",
                       "newer parent", "reused parent", "reused worker", "unknown start", "cycle",
                       "distributed parent", "distributed worker", "protected parent", "no parent",
                       "own and parent", "worker listener"):
            with self.subTest(reason=reason):
                details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=3),
                           20: ProcDetail(20, "python", cmdline=list(LAUNCH), create_time=2),
                           30: ProcDetail(30, "python", cmdline=list(LAUNCH), create_time=1)}
                ports, parents = {20: [8000]}, {10: 20}
                if reason == "two servers":
                    ports[30], parents[20] = [8001], 30
                elif reason == "shared port":
                    ports[30] = [8000]
                elif reason == "two ports":
                    ports[20] = [8000, 8001]
                elif reason == "unrelated parent":
                    details[20].cmdline = ["python", "unrelated.py"]
                elif reason == "newer parent":
                    details[20].create_time = 4
                elif reason == "unknown start":
                    details[20].create_time = 0
                elif reason == "cycle":
                    parents[20] = 10
                elif reason.startswith("distributed"):
                    details[20 if reason.endswith("parent") else 10].cmdline += ["--data-parallel-size", "2"]
                elif reason == "no parent":
                    parents = {}
                elif reason == "own and parent":
                    ports[10] = [8001]
                elif reason == "worker listener":
                    details[20].name, details[20].cmdline = "VLLM::EngineCore", []
                nodes = chain(details, parents)
                if reason in ("reused parent", "reused worker"):
                    nodes[20 if reason.endswith("parent") else 10].create_time.return_value = 99
                if reason == "protected parent":
                    nodes[10].parent.side_effect = psutil.AccessDenied(10)
                with patch("gputaskman.llm.probe_server") as probe:
                    _, snap = self.sample(details, ports, parents, nodes=nodes)
                probe.assert_not_called()
                self.assertIsNone(snap.procs[0].llm.server)

    def test_parent_401_does_not_receive_worker_key_or_use_authenticated_cache(self):
        with listener(locked=True) as (port, seen):
            details = {10: ProcDetail(10, "VLLM::EngineCore",
                                      cmdline=LAUNCH + ["--api-key", "private-worker-key"], create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH + ["--api-key", "private-worker-key"],
                                      create_time=1)}
            prober = ServerProber()
            self.assertIsNotNone(prober.get([port], "private-worker-key", kind="vllm", origin=("process", 20, 1)))
            c, snap = self.sample(details, {20: [port]}, {10: 20}, prober=prober)
        self.assertIsNone(snap.procs[0].llm.server)
        self.assertIn("Parent-process API locked (401)", " ".join(snap.procs[0].llm.notes))
        self.assertEqual([path for path, _ in seen], ["/v1/models", "/metrics", "/v1/models"])
        self.assertIsNotNone(seen[0][1])
        self.assertIsNone(seen[1][1])  # /metrics never receives a key, even on the own port
        self.assertIsNone(seen[2][1])
        self.assertNotIn("private-worker-key", json.dumps(to_dict(snap)))
        self.assertNotIn("private-worker-key", to_text(snap))
        self.assertNotIn("private-worker-key", repr(vars(c.prober)))

    def test_own_listener_keeps_own_provenance(self):
        with listener() as (port, seen):
            details = {10: ProcDetail(10, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = self.sample(details, {10: [port]}, {})
        self.assertEqual(snap.procs[0].llm.server_source, "process")
        self.assertIn("reported (API): org/model", snap.procs[0].inside)
        self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])

    def test_api_unavailable_does_not_change_measured_memory(self):
        for response in (None, {"error": "disabled"}, {"data": [None]}):
            with self.subTest(response=response):
                details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                           20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
                with patch("gputaskman.llm._get", return_value=response):
                    _, snap = self.sample(details, {20: [8000]}, {10: 20})
                self.assertIsNone(snap.procs[0].llm.server)
                self.assertEqual(snap.attributed, 512 * MiB)

    def test_real_child_ancestry_and_http_through_collector(self):
        """Real cheap processes/listener, not a vLLM runtime or a synthetic ancestry lookup."""
        with listener() as (port, seen):
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                c = collector({}, {})
                c.inspector = ProcInspector()
                original_new = c.inspector._new

                def details(pid):
                    d = original_new(pid)
                    if pid == os.getpid():
                        d.cmdline = LAUNCH
                    elif pid == child.pid:
                        d.cmdline = LAUNCH  # no setproctitle; inherited launch signature
                    return d

                c.inspector._new = details
                c.inspector.needs_scan = Mock(return_value=False)
                c.counters.sample.return_value = (
                    {0: {child.pid: ProcGpu(dedicated=512 * MiB, shared=0)}},
                    {0: AdapterGpu(dedicated=512 * MiB, shared=0)})
                connections = [SimpleNamespace(status=psutil.CONN_LISTEN, pid=os.getpid(),
                                               laddr=SimpleNamespace(port=port))]
                with patch("gputaskman.collector.BACKEND", "nvml"), \
                        patch("gputaskman.procinfo.psutil.net_connections", return_value=connections):
                    snap = c.sample()
                    again = c.sample()
                self.assertEqual(snap.procs[0].llm.server_source, "parent")
                self.assertEqual(again.procs[0].llm.server.models[0]["name"], "org/model")
                self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])
            finally:
                child.terminate()
                child.wait(timeout=5)


class VllmUiTests(unittest.IsolatedAsyncioTestCase):
    async def test_pipeline_title_explains_why_discovery_was_skipped(self):
        details = {10: ProcDetail(10, "VLLM::Worker_PP0", create_time=2)}
        _, snap = VllmTests().sample(details, {}, {})
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("vLLM pipeline worker", text)
                self.assertIn("API discovery skipped", text)

    async def test_parent_report_in_table_inspector_and_json(self):
        with listener() as (port, _):
            details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = VllmTests().sample(details, {20: [port]}, {10: 20})
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("parent process; API report, not worker residency", text)
                self.assertIn("API-reported model ID: org/model", text)
                self.assertNotIn("vLLM /metrics", text)

    async def test_metrics_gauges_in_inspector(self):
        with listener(metrics=METRICS) as (port, _):
            details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = VllmTests().sample(details, {20: [port]}, {10: 20})
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("vLLM /metrics (runtime-reported): requests running 3, waiting 0, "
                              "KV-cache pool 42.0%", text)

    async def test_offload_settings_in_inspector_for_verified_parent_worker(self):
        parent_cmd = LAUNCH + ["--tensor-parallel-size", "2", "--cpu-offload-gb", "64",
                               "--cpu-offload-params", "experts", "--kv-offloading-size", "128",
                               "--kv-offloading-backend", "native"]
        details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=2),
                   20: ProcDetail(20, "python", cmdline=parent_cmd, create_time=1)}
        _, snap = VllmTests().sample(details, {}, {10: 20})
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("Offload settings (runtime-configured, parent process launch flags; "
                              "not measured residency):", text)
                self.assertIn("CPU weight offload 64 GiB/GPU (params: experts)", text)
                self.assertIn("KV offload 128 GiB total (native)", text)


class VllmOffloadTests(unittest.TestCase):
    def test_no_offload_flags_returns_none_even_with_config(self):
        self.assertIsNone(parse_vllm_offload(LAUNCH))
        self.assertIsNone(parse_vllm_offload(LAUNCH + ["--config", "launch.yaml"]))

    def test_parses_uva_prefetch_kv_and_swap_with_underscores_and_equals(self):
        cmd = LAUNCH + [
            "--offload_backend=uva",
            "--cpu_offload_gb", "32.5",
            "--cpu-offload-params", "experts", "w2_weight",
            "--offload-group-size=8",
            "--offload_num_in_group", "2",
            "--offload-prefetch-step", "1",
            "--offload_params", "mlp.experts",
            "--kv_offloading_size=64",
            "--kv-offloading-backend", "lmcache",
            "--swap_space", "8",
            "--config", "serve.yaml",
        ]
        parsed = parse_vllm_offload(cmd, source="process")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.runtime, "vllm")
        self.assertEqual(parsed.offload_backend, "uva")
        self.assertEqual(parsed.cpu_offload_gb, 32.5)
        self.assertEqual(parsed.cpu_offload_params, ["experts", "w2_weight"])
        self.assertEqual(parsed.offload_group_size, 8)
        self.assertEqual(parsed.offload_num_in_group, 2)
        self.assertEqual(parsed.offload_prefetch_step, 1)
        self.assertEqual(parsed.offload_params, ["mlp.experts"])
        self.assertEqual(parsed.kv_offloading_size_gib, 64.0)
        self.assertEqual(parsed.kv_offloading_backend, "lmcache")
        self.assertEqual(parsed.swap_space_gib, 8.0)
        self.assertTrue(parsed.config_file_present)

        data = offload_dict(parsed)
        self.assertEqual(data["provenance"], "runtime-configured")
        self.assertEqual(data["runtime"], "vllm")
        self.assertNotIn("n_cpu_moe", data)
        text = offload_text(parsed)
        self.assertIn("CPU weight offload 32.5 GiB/GPU (params: experts, w2_weight)", text)
        self.assertIn("prefetch group 8 layers (2/group, prefetch 1, params: mlp.experts)", text)
        self.assertIn("KV offload 64 GiB total (lmcache)", text)
        self.assertIn("KV swap space 8 GiB/GPU", text)
        self.assertIn("--config file not read", text)

    def test_rejects_invalid_values_and_preserves_explicit_zero(self):
        bad = parse_vllm_offload(LAUNCH + [
            "--cpu-offload-gb", "NaN",
            "--kv-offloading-size", "inf",
            "--swap-space", "-4",
            "--offload-num-in-group", "0",
            "--offload-group-size", "-2",
            "--api-key", "--cpu-offload-gb",
        ])
        self.assertIsNone(bad)
        explicit_zero = parse_vllm_offload(LAUNCH + ["--cpu-offload-gb", "0"])
        self.assertIsNotNone(explicit_zero)
        self.assertEqual(explicit_zero.cpu_offload_gb, 0.0)
        missing_val = parse_vllm_offload(LAUNCH + ["--cpu-offload-gb", "--kv-offloading-size", "16"])
        self.assertIsNone(missing_val.cpu_offload_gb)
        self.assertEqual(missing_val.kv_offloading_size_gib, 16.0)
        many = parse_vllm_offload(LAUNCH + ["--cpu-offload-params"] + [f"p{i}" for i in range(MAX_OFFLOAD_PARAMS + 5)])
        self.assertEqual(len(many.cpu_offload_params), MAX_OFFLOAD_PARAMS)

    def test_worker_inherits_offload_only_from_verified_unambiguous_parent(self):
        parent_cmd = LAUNCH + ["--tensor-parallel-size", "2", "--cpu-offload-gb", "64", "--kv-offloading-size", "128"]
        details = {
            10: ProcDetail(10, "VLLM::Worker_TP0", create_time=2.0),
            20: ProcDetail(20, "python", cmdline=parent_cmd, create_time=1.0),
        }
        _, snap = VllmTests().sample(details, {}, {10: 20})
        self.assertEqual(snap.attributed, 512 * MiB)
        data = to_dict(snap)["processes"][0]["llm"]["offload"]
        self.assertEqual(data["source"], "parent")
        self.assertEqual(data["provenance"], "runtime-configured")
        self.assertEqual(data["cpu_offload_gb"], 64.0)
        self.assertEqual(data["kv_offloading_size_gib"], 128.0)
        text = to_text(snap)
        self.assertIn("parent process launch flags; not measured residency", text)
        self.assertIn("CPU weight offload 64 GiB/GPU", text)
        self.assertIn("KV offload 128 GiB total", text)

        ambig_details = {
            10: ProcDetail(10, "VLLM::Worker_TP0", create_time=2.0),
            20: ProcDetail(20, "python", cmdline=parent_cmd + ["--data-parallel-size", "2"], create_time=1.0),
        }
        _, snap_ambig = VllmTests().sample(ambig_details, {}, {10: 20})
        self.assertIsNone(to_dict(snap_ambig)["processes"][0]["llm"]["offload"])

        nodes = chain(details, {10: 20})
        nodes[20].create_time.return_value = 99.0
        _, snap_recycled = VllmTests().sample(details, {}, {10: 20}, nodes=nodes)
        self.assertIsNone(to_dict(snap_recycled)["processes"][0]["llm"]["offload"])


GiB = 1 << 30
CACHE_CONFIG_METRIC = (
    'vllm:cache_config_info{block_size="16",cache_dtype="auto",enable_prefix_caching="True",'
    'engine="0",gpu_memory_utilization="0.9",kv_cache_memory_bytes="None",'
    'kv_cache_size_tokens="32768",num_cpu_blocks="128",num_gpu_blocks="2048"} 1.0\n'
)


class VllmStrategyBTests(unittest.TestCase):
    def test_vllm_launch_info_extracts_safe_fields_only(self):
        info = vllm_launch_info([
            "vllm", "serve", "Qwen/Qwen2.5-0.5B", "--port", "8000",
            "--served-model-name", "qwen-prod", "qwen-alias",
            "--log-file", "/var/log/vllm.log", "--api-key", "secret-val",
        ])
        self.assertEqual(info["port"], 8000)
        self.assertEqual(info["model"], "Qwen/Qwen2.5-0.5B")
        self.assertEqual(info["served_model_names"], ["qwen-prod", "qwen-alias"])
        self.assertEqual(info["log_file"], "/var/log/vllm.log")
        self.assertNotIn("secret-val", repr(info))

        api_info = vllm_launch_info([
            "python3", "-u", "-m", "vllm.entrypoints.openai.api_server",
            "--model=org/model", "--port=8001", "--log_file=/tmp/vllm.log",
            "--served_model_name=my-model",
        ])
        self.assertEqual(api_info["port"], 8001)
        self.assertEqual(api_info["model"], "org/model")
        self.assertEqual(api_info["served_model_names"], ["my-model"])
        self.assertEqual(api_info["log_file"], "/tmp/vllm.log")

        py_serve = vllm_launch_info(["/env/bin/python", "/env/bin/vllm", "serve", "org/m2", "-p", "8002"])
        self.assertEqual(py_serve["model"], "org/m2")
        self.assertEqual(py_serve["port"], 8002)

    def test_parse_vllm_init_log_v1_info_and_debug(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "vllm.log"
            now_iso = "2026-11-24T12:00:10+00:00"
            log.write_text("\n".join([
                f"{now_iso} INFO vLLM API server version 0.8.5",
                f"{now_iso} INFO Initializing a V1 LLM engine (v0.8.5) with config: ...",
                f"{now_iso} INFO [model_runner.py:462] Model loading took 1.50 GiB memory and 2.345678 seconds",
                f"{now_iso} DEBUG [mem_utils.py:233] Memory profiling takes 1.12 seconds. "
                "Total non KV cache memory: 2.10GiB; torch peak memory increase: 0.40GiB; "
                "non-torch forward increase memory: 0.10 GiB; total consumed (from mem_get_info): 2.20GiB; "
                "weights memory: 1.50GiB.",
                f"{now_iso} INFO [gpu_worker.py:863] Available KV cache memory: 3.00 GiB",
                f"{now_iso} INFO [kv_cache_utils.py:1124] GPU KV cache size: 49,152 tokens, "
                "Maximum concurrency for 4,096 tokens per request: 12.00x",
                f"{now_iso} INFO [model_runner.py:1248] Graph capturing finished in 4 secs, took 0.25 GiB",
                f"{now_iso} INFO [entry.py:139] Starting vLLM server on http://0.0.0.0:8000",
            ]), encoding="utf-8")
            profile = parse_vllm_init_log(str(log), process_start=1795435200.0)
        self.assertIsNotNone(profile)
        self.assertEqual(profile.weights_bytes, round(1.50 * GiB))
        self.assertEqual(profile.kv_allocated_bytes, round(3.00 * GiB))
        self.assertEqual(profile.kv_cache_size_tokens, 49152)
        self.assertEqual(profile.torch_peak_increase_bytes, round(0.40 * GiB))
        self.assertEqual(profile.non_torch_increase_bytes, round(0.10 * GiB))
        self.assertEqual(profile.activation_peak_bytes, round(0.40 * GiB) + round(0.10 * GiB))
        self.assertEqual(profile.cuda_graph_bytes, round(0.25 * GiB))
        self.assertFalse(profile.stale)

    def test_parse_vllm_init_log_v0_info_and_json_lines(self):
        with tempfile.TemporaryDirectory() as td:
            v0_log = Path(td) / "v0.log"
            v0_log.write_text("\n".join([
                "2026-11-24 12:00:05,123 INFO Loading model weights took 2.00 GB",
                "2026-11-24 12:00:08,000 INFO model weights take 2.00GiB; non_torch_memory takes 0.15GiB; "
                "PyTorch activation peak memory takes 0.85GiB; the rest of the memory reserved for KV Cache is 4.00GiB.",
                "2026-11-24 12:00:09,000 INFO # GPU blocks: 1024, # CPU blocks: 256",
            ]), encoding="utf-8")
            p0 = parse_vllm_init_log(str(v0_log))
            self.assertIsNotNone(p0)
            self.assertEqual(p0.weights_bytes, 2 * GiB)
            self.assertEqual(p0.kv_allocated_bytes, 4 * GiB)
            self.assertEqual(p0.activation_peak_bytes, round(0.85 * GiB) + round(0.15 * GiB))
            self.assertEqual(p0.num_gpu_blocks, 1024)

            json_log = Path(td) / "json.log"
            json_log.write_text("\n".join([
                json.dumps({"asctime": "2026-11-24T12:00:01Z",
                            "message": "Model loading took 1.25 GiB memory and 1.500000 seconds"}),
                json.dumps({"timestamp": 1795435210.0,
                            "msg": "Available KV cache memory: 2.50 GiB"}),
                json.dumps({"ts": 1795435212000,
                            "message": "GPU KV cache size: 16,384 tokens, Maximum concurrency for 2,048 tokens per request: 8.00x"}),
            ]), encoding="utf-8")
            pj = parse_vllm_init_log(str(json_log), process_start=1795435200.0)
            self.assertIsNotNone(pj)
            self.assertEqual(pj.weights_bytes, round(1.25 * GiB))
            self.assertEqual(pj.kv_allocated_bytes, round(2.50 * GiB))
            self.assertEqual(pj.kv_cache_size_tokens, 16384)
            self.assertFalse(pj.stale)

    def test_parse_vllm_init_log_restart_takes_last_block_and_stale_detection(self):
        t_run2 = datetime.datetime(2026, 11, 24, 12, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "restart.log"
            log.write_text("\n".join([
                "2026-11-24T10:00:00Z INFO Initializing a V1 LLM engine (v0.8.5)",
                "2026-11-24T10:00:02Z INFO Model loading took 4.00 GiB memory and 3.000000 seconds",
                "2026-11-24T10:00:04Z DEBUG Memory profiling takes 1.00 seconds. Total non KV cache memory: 4.50GiB; "
                "torch peak memory increase: 0.75GiB; total consumed (from mem_get_info): 4.60GiB; weights memory: 4.00GiB.",
                "2026-11-24T10:00:05Z INFO Available KV cache memory: 2.00 GiB",
                "2026-11-24T10:00:06Z INFO Starting vLLM server on http://0.0.0.0:8000",
                # Second run without DEBUG profiling
                "2026-11-24T12:00:00Z INFO Initializing a V1 LLM engine (v0.8.5)",
                "2026-11-24T12:00:02Z INFO Model loading took 1.00 GiB memory and 1.000000 seconds",
                "2026-11-24T12:00:04Z INFO Available KV cache memory: 5.00 GiB",
                "2026-11-24T12:00:05Z INFO Starting vLLM server on http://0.0.0.0:8000",
            ]), encoding="utf-8")
            fresh = parse_vllm_init_log(str(log), process_start=t_run2 - 10)
            self.assertIsNotNone(fresh)
            self.assertEqual(fresh.weights_bytes, 1 * GiB)
            self.assertEqual(fresh.kv_allocated_bytes, 5 * GiB)
            self.assertIsNone(fresh.activation_peak_bytes)  # no contamination from run 1 DEBUG peak
            self.assertFalse(fresh.stale)

            stale = parse_vllm_init_log(str(log), process_start=t_run2 + 3600)
            self.assertIsNotNone(stale)
            self.assertTrue(stale.stale)
            self.assertIn("timestamp", stale.stale_reason)

            # Bannerless restart via duplicate Model loading took also clears old DEBUG peak
            dup_log = Path(td) / "dup.log"
            dup_log.write_text("\n".join([
                "2026-11-24T10:00:02Z INFO Model loading took 3.00 GiB memory and 2.000000 seconds",
                "2026-11-24T10:00:03Z DEBUG Memory profiling takes 1.00 seconds. Total non KV cache memory: 3.50GiB; "
                "torch peak memory increase: 0.50GiB; total consumed (from mem_get_info): 3.60GiB; weights memory: 3.00GiB.",
                "2026-11-24T12:00:02Z INFO Model loading took 1.25 GiB memory and 1.000000 seconds",
                "2026-11-24T12:00:03Z INFO Available KV cache memory: 4.50 GiB",
            ]), encoding="utf-8")
            dup_prof = parse_vllm_init_log(str(dup_log), process_start=t_run2 - 10)
            self.assertEqual(dup_prof.weights_bytes, round(1.25 * GiB))
            self.assertEqual(dup_prof.kv_allocated_bytes, round(4.50 * GiB))
            self.assertIsNone(dup_prof.activation_peak_bytes)

            # Short timestamp without year falls back to file mtime, and mtime cache invalidates on update
            short_log = Path(td) / "short.log"
            short_log.write_text("INFO 11-24 12:00:00 [model_runner.py:462] Model loading took 1.00 GiB memory and 1.000000 seconds\n",
                                 encoding="utf-8")
            os.utime(short_log, (1700000000.0, 1700000000.0))
            short_stale = parse_vllm_init_log(str(short_log), process_start=1700000100.0)
            self.assertIsNotNone(short_stale)
            self.assertTrue(short_stale.stale)
            self.assertIn("mtime", short_stale.stale_reason)

            short_log.write_text("INFO 11-24 12:00:00 [model_runner.py:462] Model loading took 2.00 GiB memory and 1.000000 seconds\n",
                                 encoding="utf-8")
            os.utime(short_log, (1700000110.0, 1700000110.0))
            short_fresh = parse_vllm_init_log(str(short_log), process_start=1700000100.0)
            self.assertEqual(short_fresh.weights_bytes, 2 * GiB)
            self.assertFalse(short_fresh.stale)

    def test_parse_vllm_init_log_naive_iso_timestamp_falls_back_to_mtime_regardless_of_tz(self):
        utc_ts = datetime.datetime(2026, 11, 24, 3, 30, 0, tzinfo=datetime.timezone.utc).timestamp()
        for tz_name in ("UTC-9", "UTC+5", "UTC"):
            with self.subTest(tz=tz_name):
                try:
                    with patch.dict(os.environ, {"TZ": tz_name}):
                        if hasattr(time, "tzset"):
                            time.tzset()
                        with tempfile.TemporaryDirectory() as td:
                            log = Path(td) / "docker_utc.log"
                            log.write_text("\n".join([
                                "2026-11-24 03:30:05,000 INFO Model loading took 1.50 GiB memory and 1.200000 seconds",
                                "2026-11-24 03:30:08,000 INFO Available KV cache memory: 3.00 GiB",
                            ]), encoding="utf-8")
                            # Fresh mtime (UTC epoch 8s after process_start) must not be marked stale even on UTC+9 hosts.
                            os.utime(log, (utc_ts + 8.0, utc_ts + 8.0))
                            with patch("gputaskman.llm._datetime_epoch",
                                       side_effect=AssertionError("naive timestamp must not use local epoch")):
                                fresh = parse_vllm_init_log(str(log), process_start=utc_ts)
                            self.assertIsNotNone(fresh)
                            self.assertEqual(fresh.timestamp, "2026-11-24 03:30:08,000")
                            self.assertIsNone(fresh.timestamp_epoch)
                            self.assertFalse(fresh.stale)
                            self.assertIsNone(fresh.stale_reason)

                            # Stale mtime (UTC epoch 600s before process_start) must be marked stale even on UTC-5 hosts.
                            os.utime(log, (utc_ts - 600.0, utc_ts - 600.0))
                            stale = parse_vllm_init_log(str(log), process_start=utc_ts)
                            self.assertIsNotNone(stale)
                            self.assertIsNone(stale.timestamp_epoch)
                            self.assertTrue(stale.stale)
                            self.assertIn("mtime", stale.stale_reason)

                            # JSON line with naive ISO asctime also falls back to file_mtime.
                            jlog = Path(td) / "docker_utc_json.log"
                            jlog.write_text(json.dumps({
                                "asctime": "2026-11-24 03:30:08,000",
                                "message": "Available KV cache memory: 2.00 GiB",
                            }) + "\n", encoding="utf-8")
                            os.utime(jlog, (utc_ts + 8.0, utc_ts + 8.0))
                            jfresh = parse_vllm_init_log(str(jlog), process_start=utc_ts)
                            self.assertIsNotNone(jfresh)
                            self.assertEqual(jfresh.timestamp, "2026-11-24 03:30:08,000")
                            self.assertIsNone(jfresh.timestamp_epoch)
                            self.assertFalse(jfresh.stale)
                finally:
                    if hasattr(time, "tzset"):
                        time.tzset()

    def test_parse_vllm_init_log_large_log_beyond_512k_tail(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "long_running.log"
            filler_line = 'INFO:     127.0.0.1:54780 - "GET /metrics HTTP/1.1" 200 OK\n'
            # Append ~1.5 MiB of serving logs after the init block (far beyond the old 512 KiB tail limit).
            init_lines = "\n".join([
                "(EngineCore pid=414165) INFO 11-24 16:05:29 [model_runner.py:441] Model loading took 0.93 GiB memory and 3.55 seconds",
                "(EngineCore pid=414165) DEBUG 11-24 16:05:35 [gpu_worker.py:794] Memory profiling takes 5.17 seconds. Total non KV cache memory: 1.4GiB; torch peak memory increase: 0.26GiB; total consumed (from mem_get_info): 1.18GiB; weights memory: 0.93GiB.",
                "(EngineCore pid=414165) INFO 11-24 16:05:35 [gpu_worker.py:795] Available KV cache memory: 3.79 GiB",
                "(EngineCore pid=414165) INFO 11-24 16:05:38 [model_runner.py:1216] Graph capturing finished in 1 secs, took 0.09 GiB",
                "(EngineCore pid=414165) INFO 11-24 16:05:39 [kv_cache_utils.py:1168] GPU KV cache size: 307,200 tokens, Maximum concurrency for 2,048 tokens per request: 150.00x",
                "",
            ])
            log.write_text(init_lines + (filler_line * 26000), encoding="utf-8")
            self.assertGreater(log.stat().st_size, 1_400_000)

            prof = parse_vllm_init_log(str(log))
            self.assertIsNotNone(prof)
            self.assertEqual(prof.weights_bytes, round(0.93 * GiB))
            self.assertEqual(prof.activation_peak_bytes, round(0.26 * GiB))
            self.assertEqual(prof.kv_allocated_bytes, round(3.79 * GiB))
            self.assertEqual(prof.cuda_graph_bytes, round(0.09 * GiB))
            self.assertEqual(prof.kv_cache_size_tokens, 307_200)

    def test_parse_vllm_init_log_multi_restart_large_log_picks_latest(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "restarted.log"
            filler_line = '(APIServer pid=413915) DEBUG 11-24 17:56:12 [loggers.py:335] Running: 0 reqs, Waiting: 0 reqs\n'
            run1 = "\n".join([
                "INFO 11-24 13:47:57 Model loading took 0.93 GiB memory and 4.72 seconds",
                "DEBUG 11-24 13:48:04 torch peak memory increase: 0.07GiB",
                "INFO 11-24 13:48:04 Available KV cache memory: 4.12 GiB",
                "INFO 11-24 13:48:11 GPU KV cache size: 327,680 tokens",
                "",
            ])
            run2 = "\n".join([
                "INFO 11-24 16:05:29 Model loading took 1.15 GiB memory and 3.55 seconds",
                "DEBUG 11-24 16:05:35 torch peak memory increase: 0.26GiB",
                "INFO 11-24 16:05:35 Available KV cache memory: 3.79 GiB",
                "INFO 11-24 16:05:38 Graph capturing finished in 1 secs, took 0.09 GiB",
                "INFO 11-24 16:05:39 GPU KV cache size: 307,200 tokens",
                "",
            ])
            # Run 1 at start, ~600 KiB of run1 traffic, Run 2 in middle, ~1.5 MiB of run2 traffic.
            log.write_text(run1 + (filler_line * 6500) + run2 + (filler_line * 16500), encoding="utf-8")

            prof = parse_vllm_init_log(str(log))
            self.assertIsNotNone(prof)
            self.assertEqual(prof.weights_bytes, round(1.15 * GiB))
            self.assertEqual(prof.activation_peak_bytes, round(0.26 * GiB))
            self.assertEqual(prof.kv_allocated_bytes, round(3.79 * GiB))
            self.assertEqual(prof.cuda_graph_bytes, round(0.09 * GiB))
            self.assertEqual(prof.kv_cache_size_tokens, 307_200)

    def test_parse_vllm_init_log_append_only_cache_and_restart_or_truncate(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "append.log"
            log.write_text(
                "INFO 11-24 16:05:29 Model loading took 0.93 GiB memory and 3.55 seconds\n"
                "INFO 11-24 16:05:35 Available KV cache memory: 3.79 GiB\n",
                encoding="utf-8",
            )
            p1 = parse_vllm_init_log(str(log))
            self.assertIsNotNone(p1)
            self.assertEqual(p1.kv_allocated_bytes, round(3.79 * GiB))

            # Append serving traffic only: fast path must reuse cached profile without full rescan.
            with open(log, "a", encoding="utf-8") as fh:
                fh.write('INFO: 127.0.0.1 - "GET /metrics HTTP/1.1" 200 OK\n' * 50)
            with patch("gputaskman.llm._read_latest_vllm_init_lines",
                       side_effect=AssertionError("steady-state append should not rescan entire file")):
                p2 = parse_vllm_init_log(str(log))
            self.assertIsNotNone(p2)
            self.assertEqual(p2.kv_allocated_bytes, round(3.79 * GiB))

            # Append a new restart init block: must detect and update immediately.
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(
                    "INFO 11-24 18:10:00 Model loading took 1.50 GiB memory and 2.10 seconds\n"
                    "INFO 11-24 18:10:05 Available KV cache memory: 2.50 GiB\n"
                )
            p3 = parse_vllm_init_log(str(log))
            self.assertIsNotNone(p3)
            self.assertEqual(p3.weights_bytes, round(1.50 * GiB))
            self.assertEqual(p3.kv_allocated_bytes, round(2.50 * GiB))

            # Truncate and rewrite with smaller file: must reset and parse fresh content.
            log.write_text(
                "INFO 11-24 18:20:00 Model loading took 0.50 GiB memory and 1.00 seconds\n"
                "INFO 11-24 18:20:01 Available KV cache memory: 5.00 GiB\n",
                encoding="utf-8",
            )
            p4 = parse_vllm_init_log(str(log))
            self.assertIsNotNone(p4)
            self.assertEqual(p4.weights_bytes, round(0.50 * GiB))
            self.assertEqual(p4.kv_allocated_bytes, round(5.00 * GiB))

    def test_parse_vllm_init_log_head_fallback_when_exceeding_max_scan(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "huge.log"
            filler_line = 'INFO:     127.0.0.1:54780 - "GET /metrics HTTP/1.1" 200 OK\n'
            init_lines = (
                "INFO 11-24 10:00:00 Model loading took 2.00 GiB memory and 4.00 seconds\n"
                "INFO 11-24 10:00:05 Available KV cache memory: 4.50 GiB\n"
            )
            log.write_text(init_lines + (filler_line * 26000), encoding="utf-8")
            self.assertGreater(log.stat().st_size, 1_400_000)
            # Shrink _VLLM_LOG_MAX_SCAN below file size so reverse scan misses offset 0 and exercises head fallback.
            with patch("gputaskman.llm._VLLM_LOG_MAX_SCAN", 512 << 10):
                prof = parse_vllm_init_log(str(log))
            self.assertIsNotNone(prof)
            self.assertEqual(prof.weights_bytes, 2 * GiB)
            self.assertEqual(prof.kv_allocated_bytes, round(4.50 * GiB))

    def test_vllm_cache_config_engine_only_labels(self):
        cfg = vllm_cache_config(METRICS + CACHE_CONFIG_METRIC)
        self.assertEqual(cfg, {
            "engine": "0",
            "block_size": 16,
            "num_gpu_blocks": 2048,
            "num_cpu_blocks": 128,
            "gpu_memory_utilization": 0.9,
            "cache_dtype": "auto",
            "enable_prefix_caching": True,
            "kv_cache_memory_bytes": None,
            "kv_cache_size_tokens": 32768,
        })
        # Explicit kv_cache_memory_bytes
        explicit = CACHE_CONFIG_METRIC.replace('kv_cache_memory_bytes="None"', 'kv_cache_memory_bytes="2147483648"')
        self.assertEqual(vllm_cache_config(explicit)["kv_cache_memory_bytes"], 2 * GiB)
        # Missing or multi-engine samples return None
        self.assertIsNone(vllm_cache_config(METRICS))
        self.assertIsNone(vllm_cache_config(CACHE_CONFIG_METRIC + CACHE_CONFIG_METRIC.replace('engine="0"', 'engine="1"')))

        with listener(metrics=METRICS + CACHE_CONFIG_METRIC) as (port, _):
            srv = probe_vllm_url(f"http://127.0.0.1:{port}")
        self.assertIsNotNone(srv)
        self.assertEqual(srv.cache_config["num_gpu_blocks"], 2048)
        self.assertIsNotNone(srv.probed_at)
        from gputaskman.report import _server_dict
        self.assertNotIn("probed_at", _server_dict(srv))

    def test_vllm_breakdown_provenance_segments_and_invariants(self):
        server = ServerInfo(
            "vllm", "http://127.0.0.1:8000", models=[{"name": "org/model"}],
            requests_running=2, requests_waiting=1, kv_cache_usage=0.25,
            cache_config={"engine": "0", "block_size": 16, "num_gpu_blocks": 1024,
                          "cache_dtype": "auto", "enable_prefix_caching": True,
                          "gpu_memory_utilization": 0.9, "kv_cache_memory_bytes": None,
                          "kv_cache_size_tokens": 16384},
            probed_at=1795435220.0,
        )
        profile = VllmInitProfile(
            path="/tmp/vllm.log",
            weights_bytes=2 * GiB,
            kv_allocated_bytes=4 * GiB,
            kv_cache_size_tokens=16384,
            torch_peak_increase_bytes=512 * MiB,
            non_torch_increase_bytes=128 * MiB,
            activation_peak_bytes=640 * MiB,
            cuda_graph_bytes=256 * MiB,
            timestamp="2026-11-24T12:00:10Z",
            timestamp_epoch=1795435210.0,
            stale=False,
        )
        view = build_view(
            ProcDetail(10, "VLLM::EngineCore", create_time=1795435200.0),
            7 * GiB, 0, server, attributed=True, server_source="parent",
            vllm_init_profile=profile, gpu_id="gpu:0",
            device_vram_used=7 * GiB + 256 * MiB, device_vram_total=8 * GiB,
            vram_measured=True, sample_time=1795435225.0,
        )
        bd = view.vllm_breakdown
        self.assertIsInstance(bd, VllmMemoryBreakdown)
        self.assertEqual(bd.weights_bytes, 2 * GiB)
        self.assertEqual(bd.kv_allocated_bytes, 4 * GiB)
        self.assertEqual(bd.other_runtime_bytes, 1 * GiB)
        self.assertEqual(bd.activation_peak_bytes, 640 * MiB)
        self.assertIsNone(bd.activation_current_bytes)
        self.assertIsNone(bd.kv_active_request_bytes)
        self.assertEqual(bd.kv_pool_occupied_bytes, 1 * GiB)
        self.assertEqual(bd.kv_pool_available_bytes, 3 * GiB)
        self.assertEqual(bd.measurement_confidence["total_vram_used_bytes"], "measured")
        self.assertEqual(bd.measurement_confidence["weights_bytes"], "init_profile")
        self.assertEqual(bd.measurement_confidence["kv_allocated_bytes"], "init_profile")
        self.assertEqual(bd.measurement_confidence["other_runtime_bytes"], "derived")
        self.assertEqual(bd.measurement_confidence["kv_pool_occupied_bytes"], "derived")
        self.assertEqual(bd.measurement_confidence["activation_current_bytes"], "unavailable")
        self.assertEqual(bd.measurement_confidence["kv_active_request_bytes"], "unavailable")
        self.assertEqual(
            [(s.kind, s.bytes) for s in view.segments],
            [("weights", 2 * GiB), ("kv", 4 * GiB), ("runtime", 1 * GiB)],
        )
        self.assertEqual(sum(s.bytes for s in view.segments), 7 * GiB)

        # Never estimate kv_allocated from gpu_memory_utilization * total_vram
        view_no_log = build_view(
            ProcDetail(10, "VLLM::EngineCore"), 7 * GiB, 0, server,
            gpu_id="gpu:0", device_vram_total=8 * GiB, vram_measured=True,
        )
        self.assertIsNone(view_no_log.vllm_breakdown.kv_allocated_bytes)
        self.assertIsNone(view_no_log.vllm_breakdown.kv_pool_occupied_bytes)
        self.assertEqual([(s.kind, s.bytes) for s in view_no_log.segments], [("unknown", 7 * GiB)])

        # Explicit cache_config.kv_cache_memory_bytes is accepted when init log lacks KV
        server_explicit_kv = ServerInfo(
            "vllm", "http://127.0.0.1:8000", models=[{"name": "org/model"}],
            kv_cache_usage=0.5,
            cache_config={"engine": "0", "kv_cache_memory_bytes": 2 * GiB},
            probed_at=1795521620.0,
        )
        view_explicit = build_view(
            ProcDetail(10, "VLLM::EngineCore"), 5 * GiB, 0, server_explicit_kv, vram_measured=True,
        )
        self.assertEqual(view_explicit.vllm_breakdown.kv_allocated_bytes, 2 * GiB)
        self.assertEqual(view_explicit.vllm_breakdown.kv_pool_occupied_bytes, 1 * GiB)
        self.assertEqual(view_explicit.vllm_breakdown.kv_pool_available_bytes, 1 * GiB)
        self.assertEqual([(s.kind, s.bytes) for s in view_explicit.segments], [("kv", 2 * GiB), ("unknown", 3 * GiB)])

        # Reconciliation mismatch (weights + kv > total)
        view_mismatch = build_view(
            ProcDetail(10, "VLLM::EngineCore"), 5 * GiB, 0, server,
            vllm_init_profile=profile, vram_measured=True,
        )
        self.assertIsNone(view_mismatch.vllm_breakdown.other_runtime_bytes)
        self.assertTrue(any("Reconciliation mismatch" in n for n in view_mismatch.vllm_breakdown.notes))
        self.assertEqual([(s.kind, s.bytes) for s in view_mismatch.segments], [("unknown", 5 * GiB)])

        # Stale profile excluded from segments & derived totals
        stale_profile = VllmInitProfile(
            path="/tmp/old.log", weights_bytes=2 * GiB, kv_allocated_bytes=4 * GiB,
            stale=True, stale_reason="init log timestamp predates process start",
        )
        view_stale = build_view(
            ProcDetail(10, "VLLM::EngineCore"), 7 * GiB, 0, server,
            vllm_init_profile=stale_profile, vram_measured=True,
        )
        self.assertTrue(view_stale.vllm_breakdown.stale)
        self.assertIsNone(view_stale.vllm_breakdown.other_runtime_bytes)
        self.assertIsNone(view_stale.vllm_breakdown.kv_pool_occupied_bytes)
        self.assertEqual([(s.kind, s.bytes) for s in view_stale.segments], [("unknown", 7 * GiB)])

        # Unproven container / WSL: total_vram_used_bytes stays None and no segments budgeted
        view_unproven = build_view(
            ProcDetail(10, "VLLM::EngineCore"), 0, 0, server, attributed=False,
            vllm_init_profile=profile, device_vram_used=7 * GiB, device_vram_total=8 * GiB,
            vram_measured=False,
        )
        self.assertIsNone(view_unproven.vllm_breakdown.total_vram_used_bytes)
        self.assertIsNone(view_unproven.vllm_breakdown.other_runtime_bytes)
        self.assertEqual(view_unproven.vllm_breakdown.device_vram_used_bytes, 7 * GiB)
        self.assertEqual(view_unproven.segments, [])

    def test_collector_depth_4_ppid_chain(self):
        with listener(metrics=METRICS + CACHE_CONFIG_METRIC) as (port, seen):
            details = {
                10: ProcDetail(10, "VLLM::Worker_TP0", create_time=4),
                20: ProcDetail(20, "VLLM::Worker", create_time=3),
                30: ProcDetail(30, "VLLM::EngineCore", create_time=2),
                40: ProcDetail(40, "python", cmdline=LAUNCH, create_time=1),
            }
            _, snap = VllmTests().sample(details, {40: [port]}, {10: 20, 20: 30, 30: 40})
        row = snap.procs[0]
        self.assertEqual(row.llm.server_source, "parent")
        self.assertEqual(row.llm.server.models[0]["name"], "org/model")
        self.assertEqual(row.llm.vllm_breakdown.kv_num_gpu_blocks, 2048)
        self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])

    def test_collector_config_yaml_matching_auth_and_api_failure_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "vllm.log"
            log.write_text(
                "2026-11-24T12:00:05Z INFO Model loading took 0.10 GiB memory and 1.000000 seconds\n"
                "2026-11-24T12:00:06Z INFO Available KV cache memory: 0.20 GiB\n",
                encoding="utf-8",
            )
            with listener(locked=True, metrics=METRICS + CACHE_CONFIG_METRIC) as (port, seen):
                # 1) match_pid on non-vllm_role VLLM::EngineCore_DP0 + auto_detect=False + api_key_env
                cfg = AppConfig(vllm=VllmConfig(
                    auto_detect=False,
                    endpoints=[
                        VllmEndpointConfig(
                            url=f"http://127.0.0.1:{port}",
                            name="local-qwen",
                            log_path=str(log),
                            api_key_env="TEST_VLLM_KEY",
                            gpu_index=0,
                            match_pid=10,
                        ),
                        VllmEndpointConfig(
                            url="http://127.0.0.1:9999",
                            name="other-gpu",
                            gpu_index=1,
                        ),
                    ],
                ))
                details = {10: ProcDetail(10, "VLLM::EngineCore_DP0", create_time=1795435200.0)}
                c = collector(details, {10: [port]})
                c.config = cfg
                nodes = chain(details, {})
                with patch.dict(os.environ, {"TEST_VLLM_KEY": "cfg-secret-key"}), \
                        patch("gputaskman.collector.BACKEND", "nvml"), \
                        patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes[pid]), \
                        patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details[pid].create_time):
                    snap = c.sample()
                row = snap.procs[0]
                self.assertEqual(row.llm.server_source, "config")
                self.assertIn("reported (config API): org/model", row.inside)
                self.assertEqual(row.llm.vllm_breakdown.endpoint_name, "local-qwen")
                self.assertEqual(row.llm.vllm_breakdown.weights_bytes, round(0.10 * GiB))
                self.assertEqual(row.llm.vllm_breakdown.kv_allocated_bytes, round(0.20 * GiB))
                self.assertIsNotNone(row.llm.vllm_breakdown.other_runtime_bytes)
                self.assertEqual(seen, [("/v1/models", "Bearer cfg-secret-key"), ("/metrics", None)])
                self.assertNotIn("cfg-secret-key", repr(vars(c.prober)))

            # 2) match_model disambiguation across two endpoints
            with listener(metrics=METRICS) as (port_a, _), listener(metrics=METRICS) as (port_b, _):
                cfg_m = AppConfig(vllm=VllmConfig(
                    auto_detect=False,
                    endpoints=[
                        VllmEndpointConfig(url=f"http://127.0.0.1:{port_a}", name="ep-a", match_model="org/other"),
                        VllmEndpointConfig(url=f"http://127.0.0.1:{port_b}", name="ep-b", match_model="org/model"),
                    ],
                ))
                details_m = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                             20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
                c_m = collector(details_m, {})
                c_m.config = cfg_m
                nodes_m = chain(details_m, {10: 20})
                with patch("gputaskman.collector.BACKEND", "nvml"), \
                        patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes_m[pid]), \
                        patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details_m[pid].create_time):
                    snap_m = c_m.sample()
                # A model name can filter virtual rows, but cannot establish PID ownership.
                self.assertIsNone(snap_m.procs[0].llm)
                self.assertEqual([r.llm.vllm_breakdown.endpoint_name for r in snap_m.procs if r.host], ["ep-b"])

            # 3) API unreachable fallback still yields init-log + NVML breakdown
            cfg_down = AppConfig(vllm=VllmConfig(
                auto_detect=False,
                log_paths=[str(log)],
                endpoints=[VllmEndpointConfig(url="http://127.0.0.1:1", name="down-ep", match_pid=10, timeout_s=0.1)],
            ))
            details_d = {10: ProcDetail(10, "VLLM::EngineCore", create_time=1795435200.0)}
            c_d = collector(details_d, {})
            c_d.config = cfg_down
            nodes_d = chain(details_d, {})
            with patch("gputaskman.llm._get", return_value=None), \
                    patch("gputaskman.collector.BACKEND", "nvml"), \
                    patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes_d[pid]), \
                    patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details_d[pid].create_time):
                snap_d = c_d.sample()
            row_d = snap_d.procs[0]
            self.assertIsNone(row_d.llm.server)
            self.assertEqual(row_d.llm.vllm_breakdown.endpoint_name, "down-ep")
            self.assertEqual(row_d.llm.vllm_breakdown.weights_bytes, round(0.10 * GiB))
            self.assertEqual(row_d.llm.vllm_breakdown.kv_allocated_bytes, round(0.20 * GiB))
            self.assertEqual(row_d.llm.vllm_breakdown.total_vram_used_bytes, 512 * MiB)
            self.assertTrue(any("unreachable" in n for n in row_d.llm.notes))

            # 4) Unproven container/WSL row keeps total_vram_used_bytes=None
            c_u = collector(details_d, {})
            c_u.config = cfg_down
            c_u.counters.sample.return_value = (
                {0: {10: ProcGpu(dedicated=0, shared=0, inferred=512 * MiB, inferred_by="order",
                                 attributed=False, available=set())}},
                {0: AdapterGpu(dedicated=512 * MiB, shared=0)},
            )
            with patch("gputaskman.llm._get", return_value=None), \
                    patch("gputaskman.collector.BACKEND", "nvml"), \
                    patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes_d[pid]), \
                    patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details_d[pid].create_time):
                snap_u = c_u.sample()
            self.assertIsNone(snap_u.procs[0].llm.vllm_breakdown.total_vram_used_bytes)
            self.assertEqual(snap_u.procs[0].llm.vllm_breakdown.device_vram_used_bytes, 512 * MiB)
            self.assertEqual(snap_u.procs[0].llm.segments, [])

            # 5) 401 on configured endpoint records locked note without leaking secret; multiple ambiguous endpoints stay unmatched
            with listener(locked=True, metrics=METRICS) as (port_lock, _):
                cfg_lock = AppConfig(vllm=VllmConfig(
                    auto_detect=False,
                    endpoints=[VllmEndpointConfig(url=f"http://127.0.0.1:{port_lock}", name="locked-ep", match_pid=10)],
                ))
                c_l = collector(details_d, {})
                c_l.config = cfg_lock
                with patch("gputaskman.collector.BACKEND", "nvml"), \
                        patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes_d[pid]), \
                        patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details_d[pid].create_time):
                    snap_l = c_l.sample()
                self.assertIsNone(snap_l.procs[0].llm.server)
                self.assertTrue(any("401" in n for n in snap_l.procs[0].llm.notes))

                cfg_amb = AppConfig(vllm=VllmConfig(
                    auto_detect=False,
                    endpoints=[
                        VllmEndpointConfig(url=f"http://127.0.0.1:{port_lock}", name="a"),
                        VllmEndpointConfig(url="http://127.0.0.1:9998", name="b"),
                    ],
                ))
                c_a = collector(details_d, {})
                c_a.config = cfg_amb
                with patch("gputaskman.collector.BACKEND", "nvml"), \
                        patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes_d[pid]), \
                        patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details_d[pid].create_time):
                    snap_a = c_a.sample()
                self.assertIsNone(snap_a.procs[0].llm)

    def test_vllm_metrics_and_tokens_match_hf_snapshot_and_launch_model_path(self):
        hf_snap = "/cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167"
        hf_metrics = (
            METRICS.replace('model_name="org/model"', f'model_name="{hf_snap}"')
            + f'vllm:generation_tokens_total{{engine="0",model_name="{hf_snap}"}} 500.0\n'
        )
        # (b) Standard HF Hub cache snapshot path matches served <org>/<repo>
        self.assertEqual(
            vllm_metrics(hf_metrics, ["Qwen/Qwen2.5-0.5B-Instruct"]),
            {"requests_running": 3, "requests_waiting": 0, "kv_cache_usage": 0.42},
        )
        t1 = vllm_token_counters(hf_metrics, ["Qwen/Qwen2.5-0.5B-Instruct"], 10.0)
        self.assertEqual(t1, TokenSample(10.0, ("0", hf_snap), 1234.0, 500.0))
        t2 = vllm_token_counters(
            hf_metrics.replace("1234.0", "1534.0").replace("500.0", "650.0"),
            ["Qwen/Qwen2.5-0.5B-Instruct"],
            13.0,
        )
        self.assertEqual(vllm_token_rates(t1, t2), (100.0, 50.0))

        # Repo containing '--' preserves everything after the first '--' separator
        dashed_snap = "/cache/hub/models--my-org--my--repo/snapshots/rev123/"
        dashed_metrics = METRICS.replace('model_name="org/model"', f'model_name="{dashed_snap}"')
        self.assertEqual(vllm_metrics(dashed_metrics, ["my-org/my--repo"])["requests_running"], 3)

        # Unrelated HF snapshot repo or unrelated alias stays rejected
        self.assertEqual(vllm_metrics(hf_metrics, ["Other/Model"]), NO_GAUGES)
        self.assertIsNone(vllm_token_counters(hf_metrics, ["Other/Model"], 10.0))
        unrelated = METRICS.replace('model_name="org/model"', 'model_name="production-llm"')
        self.assertEqual(vllm_metrics(unrelated, ["org/model"]), NO_GAUGES)

        # (c) Caller-supplied launch --model path (non-HF local dir) matches when /v1/models advertises a model
        local_dir = "/mnt/weights/custom-qwen"
        local_metrics = (
            METRICS.replace('model_name="org/model"', f'model_name="{local_dir}"')
            + f'vllm:generation_tokens_total{{engine="0",model_name="{local_dir}"}} 250.0\n'
        )
        self.assertEqual(vllm_metrics(local_metrics, ["custom-alias"]), NO_GAUGES)
        self.assertEqual(
            vllm_metrics(local_metrics, ["custom-alias"], extra_model_ids=[local_dir + "/"]),
            {"requests_running": 3, "requests_waiting": 0, "kv_cache_usage": 0.42},
        )
        self.assertEqual(
            vllm_token_counters(local_metrics, ["custom-alias"], 5.0, extra_model_ids=[local_dir]),
            TokenSample(5.0, ("0", local_dir), 1234.0, 250.0),
        )
        # Empty /v1/models never accepts metrics even with extra_model_ids
        self.assertEqual(vllm_metrics(local_metrics, [], extra_model_ids=[local_dir]), NO_GAUGES)

        # End-to-end probe_vllm_url with HF snapshot metrics and served model ID
        with listener(metrics=hf_metrics + CACHE_CONFIG_METRIC, model_id="Qwen/Qwen2.5-0.5B-Instruct") as (port, _):
            srv = probe_vllm_url(f"http://127.0.0.1:{port}")
        self.assertIsNotNone(srv)
        self.assertEqual(srv.models[0]["name"], "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual((srv.requests_running, srv.requests_waiting, srv.kv_cache_usage), (3, 0, 0.42))
        self.assertEqual(srv.cache_config["num_gpu_blocks"], 2048)

    def test_collector_ephemeral_zmq_worker_ports_still_probe_parent_server(self):
        hf_snap = "/cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae55760"
        hf_metrics = METRICS.replace('model_name="org/model"', f'model_name="{hf_snap}"') + CACHE_CONFIG_METRIC
        zmq_ports = [33273, 38365, 39287, 44623, 45009, 46845]

        # 1) Single-GPU vLLM V1: VLLM::EngineCore has multiple ephemeral ZMQ ports -> still probes parent server
        with listener(metrics=hf_metrics, model_id="Qwen/Qwen2.5-0.5B-Instruct") as (port, seen):
            details = {
                10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                20: ProcDetail(
                    20, "python",
                    cmdline=["vllm", "serve", hf_snap, "--served-model-name", "Qwen/Qwen2.5-0.5B-Instruct"],
                    create_time=1,
                ),
            }
            _, snap = VllmTests().sample(details, {10: zmq_ports, 20: [port]}, {10: 20})
        row = snap.procs[0]
        self.assertEqual(row.llm.server_source, "parent")
        self.assertEqual(row.llm.server.models[0]["name"], "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual((row.llm.server.requests_running, row.llm.server.requests_waiting, row.llm.server.kv_cache_usage),
                         (3, 0, 0.42))
        self.assertEqual(row.llm.vllm_breakdown.kv_num_gpu_blocks, 2048)
        self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])

        # 2) Multi-hop TP layout: VLLM::Worker_TP0 -> VLLM::EngineCore (ephemeral ZMQ ports) -> vllm serve
        local_dir = "/mnt/weights/local-qwen"
        local_metrics = METRICS.replace('model_name="org/model"', f'model_name="{local_dir}"')
        with listener(metrics=local_metrics, model_id="local-alias") as (port, seen):
            details_tp = {
                10: ProcDetail(10, "VLLM::Worker_TP0", create_time=3),
                20: ProcDetail(20, "VLLM::EngineCore", create_time=2),
                30: ProcDetail(
                    30, "python",
                    cmdline=["vllm", "serve", local_dir, "--served-model-name", "local-alias"],
                    create_time=1,
                ),
            }
            _, snap_tp = VllmTests().sample(
                details_tp,
                {10: [41000, 41001], 20: zmq_ports, 30: [port]},
                {10: 20, 20: 30},
            )
        row_tp = snap_tp.procs[0]
        self.assertEqual(row_tp.llm.server_source, "parent")
        self.assertEqual(row_tp.llm.server.models[0]["name"], "local-alias")
        self.assertEqual(row_tp.llm.server.requests_running, 3)
        self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])

        # 3) Negative guards: mixed low+ephemeral worker ports, multi-ephemeral server, or ambiguous worker never probe
        neg_cases = [
            ("mixed worker ports", {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                                    20: ProcDetail(20, "python", cmdline=list(LAUNCH), create_time=1)},
             {10: [8001, 40000], 20: [8000]}, {10: 20}),
            ("multi-ephemeral server", {10: ProcDetail(10, "python", cmdline=list(LAUNCH), create_time=1)},
             {10: [40000, 40001]}, {}),
            ("ambiguous ephemeral worker",
             {10: ProcDetail(10, "VLLM::EngineCore", cmdline=list(LAUNCH) + ["--data-parallel-size", "2"], create_time=2),
              20: ProcDetail(20, "python", cmdline=list(LAUNCH), create_time=1)},
             {10: zmq_ports, 20: [8000]}, {10: 20}),
        ]
        for label, neg_details, neg_ports, neg_parents in neg_cases:
            with self.subTest(case=label), patch("gputaskman.llm.probe_server") as probe:
                _, neg_snap = VllmTests().sample(neg_details, neg_ports, neg_parents)
            probe.assert_not_called()
            self.assertIsNone(neg_snap.procs[0].llm.server)


class VllmReportAndCompatTests(unittest.TestCase):
    def _vllm_snapshot(
        self,
        *,
        taken: float = 1795435225.0,
        vram_used: int = 7 * GiB,
        kv_usage: float | None = 0.25,
        with_init_profile: bool = True,
        stale: bool = False,
        attributed: bool = True,
        running: int | None = 2,
        waiting: int | None = 1,
    ):
        from gputaskman.collector import ProcRow, Snapshot

        server = ServerInfo(
            "vllm",
            "http://127.0.0.1:8000",
            models=[{"name": "org/model"}],
            requests_running=running,
            requests_waiting=waiting,
            kv_cache_usage=kv_usage,
            cache_config={
                "engine": "0",
                "block_size": 16,
                "num_gpu_blocks": 1024,
                "cache_dtype": "auto",
                "enable_prefix_caching": True,
                "gpu_memory_utilization": 0.9,
                "kv_cache_memory_bytes": None,
                "kv_cache_size_tokens": 16384,
            },
            probed_at=taken - 5.0,
        )
        profile = (
            VllmInitProfile(
                path="/tmp/vllm.log",
                weights_bytes=2 * GiB,
                kv_allocated_bytes=4 * GiB,
                kv_cache_size_tokens=16384,
                torch_peak_increase_bytes=512 * MiB,
                non_torch_increase_bytes=128 * MiB,
                activation_peak_bytes=640 * MiB,
                cuda_graph_bytes=256 * MiB,
                timestamp="2026-11-24T12:00:10Z",
                timestamp_epoch=1795435210.0,
                stale=stale,
                stale_reason="init log timestamp predates process start" if stale else None,
            )
            if with_init_profile
            else None
        )
        vllm_detail = ProcDetail(10, "VLLM::EngineCore", create_time=1795435200.0)
        vllm_gpu = ProcGpu(
            dedicated=vram_used if attributed else 0,
            shared=0,
            attributed=attributed,
            available={"dedicated", "engine"} if attributed else set(),
            engines={"compute": 35.0} if attributed else {},
        )
        vllm_view = build_view(
            vllm_detail,
            vram_used if attributed else 0,
            0,
            server,
            attributed=attributed,
            server_source="config",
            vllm_init_profile=profile,
            vllm_endpoint_url="http://127.0.0.1:8000",
            vllm_endpoint_name="local-qwen",
            gpu_id="gpu:0",
            device_vram_used=vram_used + 256 * MiB,
            device_vram_total=8 * GiB,
            vram_measured=attributed,
            sample_time=taken,
        )
        vllm_row = ProcRow(10, "VLLM::EngineCore", "LLM", vllm_gpu, vllm_detail, llm=vllm_view)

        llama_detail = ProcDetail(20, "llama-server", cmdline=["llama-server", "-c", "4096"], create_time=1795435100.0)
        llama_server = ServerInfo("llama-server", "http://127.0.0.1:8080", n_ctx=4096, slots_busy=1, slots_total=4)
        llama_view = build_view(llama_detail, 1 * GiB, 0, llama_server, attributed=True)
        llama_row = ProcRow(20, "llama-server", "LLM", ProcGpu(dedicated=1 * GiB, shared=0), llama_detail, llm=llama_view)

        app_row = ProcRow(30, "desktop-app", "app", ProcGpu(dedicated=256 * MiB, shared=0), ProcDetail(30, "desktop-app"))

        return Snapshot(
            taken=taken,
            adapter=None,
            adapters=[],
            nv=None,
            driver="570.00",
            cuda="12.8",
            vram_total=8 * GiB,
            vram_used=vram_used + 256 * MiB,
            shared_used=0,
            procs=[vllm_row, llama_row, app_row],
            backend="nvml",
        )

    def test_report_to_dict_additive_vllm_memory_and_non_vllm_unchanged(self):
        snap = self._vllm_snapshot()
        data = to_dict(snap)
        encoded = json.dumps(data)
        self.assertNotIn("token_sample", encoded)
        self.assertNotIn("probed_at", encoded)

        vllm_proc, llama_proc, app_proc = data["processes"]
        self.assertIn("vllm_memory", vllm_proc["llm"])
        vm = vllm_proc["llm"]["vllm_memory"]
        self.assertEqual(vm["endpoint_name"], "local-qwen")
        self.assertEqual(vm["endpoint_url"], "http://127.0.0.1:8000")
        self.assertEqual(vm["weights_bytes"], 2 * GiB)
        self.assertEqual(vm["kv_allocated_bytes"], 4 * GiB)
        self.assertEqual(vm["other_runtime_bytes"], 1 * GiB)
        self.assertEqual(vm["activation_peak_bytes"], 640 * MiB)
        self.assertIsNone(vm["activation_current_bytes"])
        self.assertEqual(vm["kv_pool_usage_ratio"], 0.25)
        self.assertEqual(vm["kv_pool_occupied_bytes"], 1 * GiB)
        self.assertEqual(vm["kv_pool_available_bytes"], 3 * GiB)
        self.assertIsNone(vm["kv_active_request_bytes"])
        self.assertEqual(vm["running_requests"], 2)
        self.assertEqual(vm["waiting_requests"], 1)
        self.assertFalse(vm["stale"])
        self.assertIsNone(vm["stale_reason"])
        self.assertEqual(vm["data_sources"]["total_vram_used_bytes"], "NVML")
        self.assertEqual(vm["data_sources"]["weights_bytes"], "init_log:/tmp/vllm.log")
        self.assertEqual(vm["data_sources"]["kv_pool_usage_ratio"], "vllm:/metrics:kv_cache_usage_perc")
        self.assertEqual(vm["measurement_confidence"]["total_vram_used_bytes"], "measured")
        self.assertEqual(vm["measurement_confidence"]["weights_bytes"], "init_profile")
        self.assertEqual(vm["measurement_confidence"]["kv_pool_occupied_bytes"], "derived")
        self.assertEqual(vm["measurement_confidence"]["activation_current_bytes"], "unavailable")
        self.assertEqual(vm["measurement_confidence"]["kv_active_request_bytes"], "unavailable")
        self.assertIsNotNone(vm["measurement_timestamps"]["total_vram_used_bytes"])
        self.assertEqual(vm["measurement_timestamps"]["weights_bytes"], "2026-11-24T12:00:10Z")
        self.assertIsNotNone(vm["measurement_timestamps"]["kv_pool_usage_ratio"])

        # Existing additive contract: non-vLLM LLM rows and regular apps stay untouched
        self.assertIn("llm", llama_proc)
        self.assertNotIn("vllm_memory", llama_proc["llm"])
        self.assertEqual(llama_proc["llm"]["server"]["kind"], "llama-server")
        self.assertNotIn("llm", app_proc)

    def test_report_to_text_vllm_breakdown_and_fallbacks(self):
        # 1) Full Strategy B breakdown
        text = to_text(self._vllm_snapshot())
        self.assertIn("vLLM Memory Breakdown  local-qwen (http://127.0.0.1:8000)  [config]", text)
        self.assertIn("GPU Used: 7.00 GB / 8.00 GB  [NVML]", text)
        self.assertIn("Weights: 2.00 GB  [Init profile]", text)
        self.assertIn("Activation Peak: 640 MB  [Init peak, NOT current]", text)
        self.assertIn("Activation Current: N/A  [requires instrumentation]", text)
        self.assertIn("CUDA Graph: 256 MB  [Init profile]", text)
        self.assertIn("KV Cache Allocated: 4.00 GB  [Init profile]", text)
        self.assertIn("KV Pool Occupied: 1.00 GB (25.0%)  [derived; includes prefix cache]", text)
        self.assertIn("KV Pool Available: 3.00 GB  [derived]", text)
        self.assertIn("Active Requests KV: N/A  [requires instrumentation]", text)
        self.assertIn("Other/Unattributed: 1.00 GB  [NVML diff, derived]", text)
        self.assertIn("Running / Waiting: 2 / 1", text)
        self.assertIn("Sources: NVML, Init Profile, Metrics", text)
        self.assertEqual(text.count("vLLM Memory Breakdown"), 1)

        # 2) Unknown gauges + missing init log must not emit 'vLLM /metrics', 'KV-cache pool', or 'token rates'
        unknown_text = to_text(self._vllm_snapshot(
            kv_usage=None, with_init_profile=False, running=None, waiting=None,
        ))
        self.assertIn("Weights: N/A  [init log unavailable]", unknown_text)
        self.assertIn("Activation Peak: N/A  [init DEBUG log unavailable]", unknown_text)
        self.assertIn("KV Cache Allocated: N/A  [init log / engine config unavailable]", unknown_text)
        self.assertIn("KV Pool Occupied: N/A  [metrics unavailable]", unknown_text)
        self.assertIn("Other/Unattributed: N/A  [requires reconciliation]", unknown_text)
        self.assertIn("Running / Waiting: N/A / N/A", unknown_text)
        self.assertNotIn("vLLM /metrics", unknown_text)
        self.assertNotIn("KV-cache pool", unknown_text)
        self.assertNotIn("token rates", unknown_text)

        # 3) Stale init profile warning
        stale_text = to_text(self._vllm_snapshot(stale=True))
        self.assertIn("[STALE]", stale_text)
        self.assertIn("[Init peak, NOT current, STALE]", stale_text)
        self.assertIn("Other/Unattributed: N/A  [requires reconciliation]", stale_text)
        self.assertIn("! STALE init log: init log timestamp predates process start", stale_text)

        # 4) Unattributed process VRAM (WSL/container) reports device VRAM separately
        unattr_text = to_text(self._vllm_snapshot(attributed=False))
        self.assertIn("GPU Used: N/A  [unattributed]", unattr_text)
        self.assertIn("Device VRAM: 7.25 GB / 8.00 GB  [NVML device-wide]", unattr_text)
        self.assertIn("Other/Unattributed: N/A  [requires reconciliation]", unattr_text)

    def test_record_diff_summary_replay_roundtrip_with_vllm_memory(self):
        from gputaskman import diff as diffmod
        from gputaskman import record as recordmod
        from gputaskman import replay as replaymod
        from gputaskman import summary as summarymod

        snaps = [
            self._vllm_snapshot(taken=1795435220.0, vram_used=6 * GiB + 512 * MiB, kv_usage=0.10, running=1, waiting=0),
            self._vllm_snapshot(taken=1795435222.0, vram_used=7 * GiB, kv_usage=0.50, running=3, waiting=1),
        ]
        it = iter(snaps)
        clock_now = [1000.0]

        def clock():
            return clock_now[0]

        def sleep(sec):
            clock_now[0] += sec

        with tempfile.TemporaryDirectory() as td:
            rec_path = os.path.join(td, "vllm.jsonl")
            with recordmod.append_to(rec_path) as out:
                count = recordmod.run(
                    recordmod.make_sample(lambda: next(it)),
                    out,
                    interval=1.0,
                    duration=2.0,
                    clock=clock,
                    sleep=sleep,
                )
            self.assertEqual(count, 2)

            with open(rec_path, encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["processes"][0]["llm"]["vllm_memory"]["kv_pool_usage_ratio"], 0.10)
            self.assertEqual(lines[1]["processes"][0]["llm"]["vllm_memory"]["kv_pool_usage_ratio"], 0.50)
            self.assertNotIn("vllm_memory", lines[0]["processes"][1]["llm"])

            # diff compatibility
            before_path = os.path.join(td, "before.json")
            after_path = os.path.join(td, "after.json")
            Path(before_path).write_text(json.dumps(lines[0]), encoding="utf-8")
            Path(after_path).write_text(json.dumps(lines[1]), encoding="utf-8")
            d = diffmod.diff(diffmod.load(before_path), diffmod.load(after_path))
            self.assertEqual(d["device"]["vram_used"]["delta"], 512 * MiB)
            vllm_diff = next(p for p in d["processes"] if p["name"] == "VLLM::EngineCore")
            self.assertEqual(vllm_diff["measured"]["vram_bytes"]["delta"], 512 * MiB)
            self.assertEqual(vllm_diff["runtime"]["segments"]["weights"]["after"], 2 * GiB)
            self.assertIn("VLLM::EngineCore", diffmod.to_text(d))

            # summary compatibility
            samples, skipped = summarymod.load(rec_path)
            self.assertEqual((len(samples), skipped), (2, 0))
            summ = summarymod.summarize(samples, skipped)
            self.assertEqual(len(summ["runs"]), 1)
            run_procs = {p["name"]: p for p in summ["runs"][0]["processes"]}
            self.assertEqual(run_procs["VLLM::EngineCore"]["peak_vram_bytes"], 7 * GiB)
            self.assertIn("VLLM::EngineCore", summarymod.to_text(summ))

            # replay compatibility
            with replaymod.load_recording(rec_path) as rec:
                self.assertEqual(rec.count, 2)
                self.assertTrue(rec.timed)
                self.assertEqual(rec.warnings, [])
                pb = replaymod.Playback(rec.count, rec.taken, timed=rec.timed)
                snap0 = rec.snapshot(0)
                self.assertEqual(snap0["processes"][0]["llm"]["vllm_memory"]["weights_bytes"], 2 * GiB)
                desc = replaymod.describe(rec, pb, snap0)
                self.assertIn("GPU Session Replay", desc)
                rows, _ = replaymod.process_rows(snap0)
                self.assertTrue(any(r[1] == "VLLM::EngineCore" for r in rows))
                self.assertEqual(replaymod.peak_memory_index(rec.frames, 0), 1)

    def test_vllm_fd_log_autodiscovery_without_config(self):
        import tempfile
        from pathlib import Path
        from gputaskman.collector import ProcRow

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "vllm_stdout.log"
            log_path.write_text(
                "INFO 11-24 13:47:57 [model_runner.py:441] Model loading took 0.93 GiB memory and 4.7 seconds\n"
                "DEBUG 11-24 13:48:04 [gpu_worker.py:794] Memory profiling takes 6.1 seconds. "
                "torch peak memory increase: 0.07GiB\n"
                "INFO 11-24 13:48:04 [gpu_worker.py:795] Available KV cache memory: 4.12 GiB\n",
                encoding="utf-8",
            )
            detail = ProcDetail(10, "VLLM::EngineCore", create_time=time.time() - 60)
            row = ProcRow(10, "VLLM::EngineCore", "LLM", ProcGpu(dedicated=0, shared=0, attributed=False), detail)
            c = collector({10: detail}, {})

            def fake_readlink(p: str) -> str:
                if p == "/proc/10/fd/1":
                    return str(log_path)
                raise OSError("not found")

            with patch("gputaskman.collector.sys.platform", "linux"), patch("gputaskman.collector.os.readlink", side_effect=fake_readlink):
                profile = c._resolve_vllm_init_profile(row, None, {})
            self.assertIsNotNone(profile)
            self.assertEqual(profile.path, str(log_path))
            self.assertAlmostEqual(profile.weights_bytes / (1 << 30), 0.93, places=2)
            self.assertAlmostEqual(profile.kv_allocated_bytes / (1 << 30), 4.12, places=2)
            self.assertAlmostEqual(profile.activation_peak_bytes / (1 << 30), 0.07, places=2)

    def test_unmatched_docker_or_remote_config_endpoint_synthesizes_row(self):
        import tempfile
        from pathlib import Path
        from gputaskman import diff as diffmod

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "docker_vllm.log"
            log_path.write_text(
                "INFO 11-24 13:47:57 [model_runner.py:441] Model loading took 1.50 GiB memory and 3.0 seconds\n"
                "DEBUG 11-24 13:48:04 [gpu_worker.py:794] Memory profiling takes 5.0 seconds. "
                "torch peak memory increase: 0.25GiB\n"
                "INFO 11-24 13:48:04 [gpu_worker.py:795] Available KV cache memory: 3.00 GiB\n",
                encoding="utf-8",
            )
            with listener(metrics=METRICS) as (port, _):
                # No local vLLM PID in /proc (simulates Docker container / sidecar / remote vLLM).
                c = collector({}, {})
                c.counters.sample.return_value = ({0: {}}, {0: AdapterGpu(dedicated=6 * (1 << 30), shared=0)})
                c.config = AppConfig(
                    vllm=VllmConfig(
                        auto_detect=True,
                        endpoints=[
                            VllmEndpointConfig(
                                url=f"http://127.0.0.1:{port}",
                                name="docker-qwen",
                                log_path=str(log_path),
                                gpu_index=0,
                            ),
                            VllmEndpointConfig(
                                url="http://127.0.0.1:9999",
                                name="other-gpu",
                                gpu_index=1,
                            ),
                        ],
                    )
                )
                with patch("gputaskman.collector.BACKEND", "nvml"):
                    snap = c.sample()

            self.assertEqual(len(snap.procs), 1)
            row = snap.procs[0]
            self.assertTrue(row.host)
            self.assertEqual(row.origin, "config")
            self.assertEqual(row.pid_label, "C:1")
            self.assertEqual(row.name, "docker-qwen")
            self.assertEqual(row.kind, "LLM")
            # Synthesized config row must NEVER inflate measured Snapshot.attributed.
            self.assertFalse(row.gpu.attributed)
            self.assertEqual(snap.attributed, 0)
            self.assertIsNotNone(row.llm)
            self.assertIsNotNone(row.llm.vllm_breakdown)
            bd = row.llm.vllm_breakdown
            self.assertEqual(bd.match_source, "config")
            self.assertAlmostEqual(bd.weights_bytes / (1 << 30), 1.50, places=2)
            self.assertAlmostEqual(bd.kv_allocated_bytes / (1 << 30), 3.00, places=2)
            self.assertAlmostEqual(bd.activation_peak_bytes / (1 << 30), 0.25, places=2)
            self.assertAlmostEqual(bd.kv_pool_usage_ratio, 0.42, places=3)
            self.assertIsNone(bd.activation_current_bytes)
            self.assertIsNone(bd.kv_active_request_bytes)
            self.assertIn("reported (config API): org/model", row.inside)

            # JSON, plain text, and diff must all work cleanly on synthesized config rows.
            d = to_dict(snap)
            self.assertEqual(d["processes"][0]["host"], "config")
            self.assertIsNone(d["processes"][0]["vram_bytes"])
            self.assertEqual(d["processes"][0]["llm"]["vllm_memory"]["endpoint_name"], "docker-qwen")
            txt = to_text(snap)
            self.assertIn("C:1", txt)
            self.assertIn("vLLM Memory Breakdown", txt)
            cmp = diffmod.diff(d, d)
            self.assertIn("processes", cmp)

    def test_vllm_info_peak_activation_and_cudagraph_without_debug_log(self):
        import tempfile
        from pathlib import Path
        from gputaskman.llm import parse_vllm_init_log

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "vllm_info.log"
            log.write_text(
                "(EngineCore pid=227) INFO 12-01 21:11:29 [core.py:153] Initializing a V1 LLM engine (v0.34.0)\n"
                "(EngineCore pid=227) INFO 12-01 21:13:32 [model_runner.py:441] Model loading took 55.83 GiB memory and 122.99 seconds\n"
                "(EngineCore pid=227) INFO 12-01 21:14:35 [gpu_worker.py:795] Available KV cache memory: 34.31 GiB\n"
                "(EngineCore pid=227) INFO 12-01 21:14:35 [kv_cache_utils.py:1168] GPU KV cache size: 6,406,042 tokens, Maximum concurrency for 32,768 tokens per request: 195.50x\n"
                "(EngineCore pid=227) INFO 12-01 21:15:41 [gpu_worker.py:1175] Free memory on device (112.06/121.69 GiB) on startup. "
                "Actual usage is 59.18 GiB for consumed memory (weights + non-torch), 3.86 GiB for peak activation, and 0.61 GiB for CUDAGraph memory. "
                "Current kv cache memory in use is 34.31 GiB.\n",
                encoding="utf-8",
            )
            profile = parse_vllm_init_log(str(log), process_start=0.0)
            self.assertIsNotNone(profile)
            self.assertAlmostEqual(profile.weights_bytes / (1 << 30), 55.83, places=2)
            self.assertAlmostEqual(profile.kv_allocated_bytes / (1 << 30), 34.31, places=2)
            self.assertAlmostEqual(profile.activation_peak_bytes / (1 << 30), 3.86, places=2)
            self.assertAlmostEqual(profile.cuda_graph_bytes / (1 << 30), 0.61, places=2)
            self.assertEqual(profile.kv_cache_size_tokens, 6406042)

    def test_docker_container_logs_parsing_and_caching(self):
        import subprocess
        from gputaskman import llm as llm_mod
        from gputaskman.llm import parse_vllm_docker_logs

        llm_mod._vllm_docker_log_cache.clear()
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if cmd[:2] == ["docker", "inspect"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="cid12345 2026-12-01T12:11:10.000000Z\n", stderr="")
            if cmd[:2] == ["docker", "logs"]:
                payload = (
                    b"(EngineCore pid=227) INFO 12-01 21:13:32 [model_runner.py:441] Model loading took 55.83 GiB memory and 120.0 seconds\n"
                    b"(EngineCore pid=227) INFO 12-01 21:14:35 [gpu_worker.py:795] Available KV cache memory: 34.31 GiB\n"
                    b"(EngineCore pid=227) INFO 12-01 21:15:41 [gpu_worker.py:1175] Actual usage is 59.18 GiB for consumed memory (weights + non-torch), 3.86 GiB for peak activation, and 0.61 GiB for CUDAGraph memory.\n"
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr=b"")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="err")

        with patch("gputaskman.llm.subprocess.run", side_effect=fake_run):
            p1 = parse_vllm_docker_logs("cs3-weave", process_start=0.0)
            p2 = parse_vllm_docker_logs("cs3-weave", process_start=0.0)

        self.assertIsNotNone(p1)
        self.assertEqual(p1.path, "docker://cs3-weave")
        self.assertAlmostEqual(p1.weights_bytes / (1 << 30), 55.83, places=2)
        self.assertAlmostEqual(p1.kv_allocated_bytes / (1 << 30), 34.31, places=2)
        self.assertAlmostEqual(p1.activation_peak_bytes / (1 << 30), 3.86, places=2)
        self.assertIs(p1, p2)
        # Second call hit TTL cache without spawning docker again.
        self.assertEqual(len(calls), 2)

        # Verify Collector wires endpoint.docker_container into vllm_breakdown.
        from gputaskman.config import AppConfig, VllmConfig, VllmEndpointConfig
        with listener(metrics=METRICS) as (port, _), \
                patch("gputaskman.llm.subprocess.run", side_effect=fake_run), \
                patch("gputaskman.collector.BACKEND", "nvml"):
            c = collector({}, {})
            c.counters.sample.return_value = ({0: {}}, {0: AdapterGpu(dedicated=0, shared=0)})
            c.config = AppConfig(vllm=VllmConfig(
                auto_detect=False,
                endpoints=[VllmEndpointConfig(
                    url=f"http://127.0.0.1:{port}",
                    name="glimmer-30b-weave",
                    docker_container="cs3-weave",
                    gpu_index=0,
                )],
            ))
            snap = c.sample()
        bd = snap.procs[0].llm.vllm_breakdown
        self.assertIsNotNone(bd)
        self.assertAlmostEqual(bd.weights_bytes / (1 << 30), 55.83, places=2)
        self.assertAlmostEqual(bd.activation_peak_bytes / (1 << 30), 3.86, places=2)

        # Missing docker binary must fail quietly with None.
        llm_mod._vllm_docker_log_cache.clear()
        with patch("gputaskman.llm.subprocess.run", side_effect=FileNotFoundError("docker")):
            self.assertIsNone(parse_vllm_docker_logs("cs3-weave", process_start=0.0))

    def test_gb10_unified_memory_rendering_charts_and_compact_inside(self):
        from gputaskman.app import GpuTaskManager, _compact_inside, _unified_ram_total, render_vllm_breakdown
        from gputaskman.collector import ProcRow, Snapshot
        from gputaskman.host import HostSample
        from gputaskman.llm import LlmView, Segment, VllmMemoryBreakdown
        from gputaskman.nvml import NvDevice
        from gputaskman.pdh import ProcGpu
        from gputaskman.report import to_dict

        ram_total = 130661007360  # 121.69 GiB (NVIDIA GB10)
        proc_vram = 103509377024  # 96.40 GiB
        host_sample = HostSample(
            cpu_pct=1.4,
            per_core=[1.0],
            logical=20,
            physical=20,
            ram_total=ram_total,
            ram_used=115559022592,
            ram_available=15101984768,
            swap_total=0,
            swap_used=0,
        )
        bd = VllmMemoryBreakdown(
            gpu_id="gpu:0",
            endpoint_url="http://127.0.0.1:8000",
            endpoint_name="glimmer-30b-weave",
            match_source="config",
            total_vram_used_bytes=proc_vram,
            total_vram_capacity_bytes=None,
        )
        view = LlmView(
            segments=[Segment("KV cache + compute + runtime", proc_vram, "unknown", False)],
            vllm_breakdown=bd,
        )
        row = ProcRow(
            pid=3799422,
            name="VLLM::EngineCore",
            gpu=ProcGpu(dedicated=proc_vram, attributed=True, available={"dedicated"}),
            detail=ProcDetail(3799422, "VLLM::EngineCore"),
            kind="LLM",
            llm=view,
        )
        snap = Snapshot(
            taken=1796183570.0,
            adapter=None,
            adapters=[],
            nv=NvDevice(index=0, name="NVIDIA GB10", mem_total=None, mem_used=None, source="NVML"),
            driver="580.178.04",
            cuda="13.2",
            vram_total=0,
            vram_used=None,
            shared_used=None,
            procs=[row],
            backend="nvml",
        )

        # Provenance invariant: JSON must keep vram_total/device.mem_total as None.
        d = to_dict(snap)
        self.assertIsNone(d["vram_total"])
        self.assertIsNone(d["device"]["mem_total"])
        self.assertEqual(_unified_ram_total(snap, host_sample), ram_total)

        # Charts VRAM history uses unified RAM ratio when NVML mem_total is unsupported.
        app = GpuTaskManager(interval=1.0, system=True)
        app.host_sample = host_sample
        app._record_sample(snap)
        self.assertIsNotNone(app.hist_vram[-1])
        self.assertAlmostEqual(app.hist_vram[-1], 100.0 * proc_vram / ram_total, places=1)

        # Fallback bar without init log shows unified denominator & non-empty bar suffix.
        lines = [t.plain for t in render_vllm_breakdown(bd, view, 90, unified_ram_total=ram_total)]
        joined = "\n".join(lines)
        self.assertIn("[NVML / OS unified RAM]", joined)
        self.assertIn("96.40 GB / 121.69 GB (unified)", joined)

        # Compact table inside text preserves model ID without truncation prefix.
        self.assertEqual(_compact_inside("reported (config API): glimmer-30b-weave"), "config: glimmer-30b-weave")
        self.assertEqual(_compact_inside("reported (API): org/model"), "API: org/model")
        self.assertEqual(_compact_inside("desktop back buffers"), "desktop back buffers")


class MultiServerTests(unittest.IsolatedAsyncioTestCase):
    @contextlib.contextmanager
    def pair(self, same_model=False):
        with contextlib.ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            details, ports, endpoints, requests = {}, {}, [], []
            for i, pid in enumerate((10, 20)):
                name = "org/model" if same_model else f"org/model-{pid}"
                metrics = METRICS.replace("org/model", name).replace("0.42", str(0.25 + i * 0.5))
                port, seen = stack.enter_context(listener(metrics=metrics, model_id=name))
                requests.append(seen)
                log = root / f"{pid}.log"
                log.write_text(
                    f"2026-11-24T12:00:05Z INFO Model loading took {1 + i}.00 GiB memory and 1.0 seconds\n"
                    "2026-11-24T12:00:06Z DEBUG Memory profiling takes 1.12 seconds. "
                    "Total non KV cache memory: 2.10GiB; torch peak memory increase: 0.40GiB; "
                    f"non-torch forward increase memory: 0.10 GiB; weights memory: {1+i}.00GiB.\n"
                    "2026-11-24T12:00:07Z INFO Available KV cache memory: 2.00 GiB\n",
                    encoding="utf-8")
                details[pid] = ProcDetail(pid, "python", create_time=1,
                                          cmdline=["vllm", "serve", name, "--port", str(port), "--log-file", str(log)])
                ports[pid] = [port]
                endpoints.append(VllmEndpointConfig(url=f"http://127.0.0.1:{port}", log_path=str(log)))
            c = collector(details, ports)
            c.counters.sample.return_value = (
                {0: {pid: ProcGpu(dedicated=6 * GiB, shared=0) for pid in details}},
                {0: AdapterGpu(dedicated=12 * GiB, shared=0)})
            nodes = chain(details, {})
            stack.enter_context(patch("gputaskman.collector.BACKEND", "nvml"))
            stack.enter_context(patch("gputaskman.procinfo._create_time", return_value=1))
            stack.enter_context(patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes[pid]))
            yield c, endpoints, requests

    async def test_switch_servers_preserves_model_log_metrics_and_colors(self):
        colors = ["dodger_blue2", "#60afff", "spring_green3", "#8e6202", "grey58"]
        labels = ["Model Weights", "Activation Peak Budget", "KV Cache Used", "KV Cache Unused", "Other / Runtime"]
        for explicit in (False, True):
            with self.subTest(explicit=explicit), self.pair() as (c, endpoints, requests):
                if explicit:
                    c.config = AppConfig(vllm=VllmConfig(auto_detect=True, endpoints=endpoints))
                snap = c.sample()
                again = c.sample()
                for snapshot in (snap, again):
                    for row in snapshot.procs:
                        idx = int(row.pid == 20)
                        bd = row.llm.vllm_breakdown
                        self.assertEqual(bd.endpoint_url, endpoints[idx].url)
                        self.assertEqual(bd.model_names, [f"org/model-{row.pid}"])
                        self.assertEqual(bd.weights_bytes, (idx + 1) * GiB)
                        self.assertEqual(bd.kv_pool_usage_ratio, 0.25 + 0.5 * idx)
                        self.assertEqual(bd.activation_peak_bytes, 512 * MiB)
                self.assertEqual(requests, [[("/v1/models", None), ("/metrics", None)]] * 2)
                with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
                    app = GpuTaskManager(config=c.config)
                    async with app.run_test(size=(200, 55)) as pilot:
                        app.apply(snap)
                        await pilot.pause()
                        for pid in (10, 20, 10):
                            app.selected_key = str(pid)
                            app.render_inspector()
                            await pilot.pause()
                            lines = app.query_one("#inspector", Static).content.renderables
                            text = "\n".join(line.plain for line in lines)
                            self.assertIn(f"org/model-{pid}", text)
                            self.assertNotIn(f"org/model-{30-pid}", text)
                            bar = next(line for line in lines if line.plain.startswith("VRAM █"))
                            self.assertEqual([s.style for s in bar.spans if "█" in bar.plain[s.start:s.end]], colors)
                            legend = next(line for line in lines if "Activation Peak Budget" in line.plain)
                            self.assertEqual([s.style for s in legend.spans], colors)
                            for span, label in zip(legend.spans, labels):
                                self.assertTrue(legend.plain[span.end:].startswith(label))
                            for label, color in zip(labels[:3] + ["KV Cache Unused", "Other/Unattributed"], colors):
                                detail = next(line for line in lines if line.plain.startswith("  ■ " + label.removesuffix(" Budget")))
                                self.assertEqual(detail.spans[0].style, color)
                                self.assertEqual(detail.spans[1].style, "grey70" if color == "grey58" else "bold " + color)

    def test_launch_port_cannot_restore_missing_shared_or_ambiguous_listener(self):
        for ports in ({20: [8000], 30: [8000]}, {20: [8000, 8001]}, {30: [8000]}, {}):
            with self.subTest(ports=ports):
                details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                           20: ProcDetail(20, "python", create_time=1, cmdline=LAUNCH + ["--port", "8000"])}
                c = collector(details, ports)
                ep = VllmEndpointConfig(url="http://127.0.0.1:8000")
                c.config = AppConfig(vllm=VllmConfig(endpoints=[ep]))
                nodes = chain(details, {10: 20})
                with patch("gputaskman.collector.BACKEND", "nvml"), \
                        patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes[pid]), \
                        patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details[pid].create_time), \
                        patch("gputaskman.llm._get", side_effect=[{"data": [{"id": "org/model"}]}, METRICS]):
                    snap = c.sample()
                self.assertIsNone(snap.procs[0].llm)
                self.assertEqual(snap.procs[1].origin, "config")
                self.assertIsNone(snap.procs[1].llm.vllm_breakdown.total_vram_used_bytes)

    def test_yaml_same_model_never_follows_unselected_server(self):
        with self.pair(same_model=True) as (c, endpoints, requests):
            c.config = AppConfig(vllm=VllmConfig(auto_detect=True, endpoints=endpoints[:1]))
            with patch("gputaskman.collector.parse_vllm_init_log", wraps=parse_vllm_init_log) as logs:
                snap = c.sample()
                self.assertEqual(snap.attributed, 12 * GiB)
                self.assertEqual(snap.vram_used, 12 * GiB)
                self.assertEqual(to_text(snap).count("vLLM Memory Breakdown"), 1)
                for data in (to_dict(snap), make_sample(c.sample)()):
                    excluded = next(p for p in data["processes"] if p["pid"] == 20)
                    self.assertNotIn("llm", excluded)
                    self.assertEqual(excluded["inside"], "")
                    self.assertEqual(excluded["vram_bytes"], 6 * GiB)
                c.counters.sample.return_value[0][0].pop(10)
                remaining = c.sample()
                self.assertIsNone(next(p for p in remaining.procs if p.pid == 20).llm)
                self.assertEqual({call.args[0] for call in logs.call_args_list}, {endpoints[0].log_path})
            self.assertEqual(requests, [[("/v1/models", None), ("/metrics", None)], []])
