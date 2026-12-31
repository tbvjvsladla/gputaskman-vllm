"""Multi-stage (vLLM-Omni) servers: startup logs, stage metrics, stage workers and container VRAM.

Log and metric lines are trimmed from a real two-stage TTS server; container IDs are made up.
"""

from __future__ import annotations

import builtins
import dataclasses
import datetime
import io
import itertools
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from textual.widgets import DataTable, Static

from gputaskman import llm
from gputaskman.app import GpuTaskManager
from gputaskman.collector import Collector
from gputaskman.config import AppConfig, VllmConfig, VllmEndpointConfig
from gputaskman.llm import ServerProber, parse_vllm_init_log
from gputaskman.pdh import AdapterGpu, ProcGpu
from gputaskman.procinfo import ProcDetail, ProcInspector, VllmRole, classify
from gputaskman.report import to_dict, to_text

MiB = 1 << 20
GiB = 1 << 30
MODEL = "Qwen3-TTS-12Hz-1.7B-CustomVoice"
TTS_ID, ASR_ID = "a1" * 32, "b2" * 32
_names = itertools.count()


def gib(value):
    return round(value * GiB)


def started_ago(seconds):
    """A docker StartedAt value that many seconds in the past."""
    when = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=seconds)
    return when.strftime("%Y-%m-%dT%H:%M:%S.%f123Z")


def line(stage, clock, source, message, replica=0):
    return (f"\x1b[0;36m(StageEngineCoreProc_stage{stage}_replica{replica} pid={252 + stage})\x1b[0;0m "
            f"\x1b[32mINFO\x1b[0m \x1b[90m12-31 {clock}\x1b[0m \x1b[90m[{source}]\x1b[0m {message}\n")


def banner(stage, replica=0):
    return line(stage, "02:49:23", "core.py:162", "Initializing a V1 LLM engine (v0.36.1) with config: model='m'", replica)


def loaded(stage, value, replica=0):
    return line(stage, "02:49:28", "model_runner.py:472",
                f"Model loading took {value:.2f} GiB memory and 5.07 seconds", replica)


def kv_memory(stage, value, replica=0):
    return line(stage, "02:49:34", "base.py:547",
                f"Available KV cache memory: {value:.2f} GiB (device-level profiling)", replica)


API_LINE = ("\x1b[0;36m(APIServer pid=175)\x1b[0;0m \x1b[32mINFO\x1b[0m \x1b[90m12-31 02:50:07\x1b[0m "
            "\x1b[90m[api_server.py:603]\x1b[0m Starting vLLM API server 0 on http://0.0.0.0:8000\n")
TTS_LOG = (banner(0) + loaded(0, 4.13) + kv_memory(0, 1.59)
           + line(0, "02:49:52", "kv_cache_utils.py:1200", "GPU KV cache size: 13,312 tokens")
           + banner(1) + loaded(1, 0.22) + API_LINE)


def metrics(*, usage0="0.024154589371980673", usage1="0.0", omni=True):
    def stage_sample(name, stage, value):
        return f'vllm:{name}{{model_name="{MODEL}",replica="0",stage="{stage}"}} {value}\n'

    text = "".join((
        stage_sample("num_requests_running", 0, "1.0"), stage_sample("num_requests_running", 1, "0.0"),
        stage_sample("num_requests_waiting", 0, "0.0"), stage_sample("num_requests_waiting", 1, "1.0"),
        stage_sample("kv_cache_usage_perc", 0, usage0), stage_sample("kv_cache_usage_perc", 1, usage1),
    ))
    if omni:
        label = f'{{model_name="/app/models/{MODEL}"}}'
        text = (f"vllm_omni:num_requests_running{label} 2.0\n"
                f"vllm_omni:num_requests_waiting{label} 0.0\n") + text
    return text


def parse(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "server.log"
        path.write_text(text, encoding="utf-8")
        return parse_vllm_init_log(str(path))


def stages(profile):
    return {(s["stage"], s["replica"]): s for s in dataclasses.asdict(profile).get("stages", [])}


class Server:
    """One configured endpoint backed by a fake container."""

    def __init__(self, name, container_id, log=TTS_LOG, metrics_text=None, model=MODEL, port=8001):
        self.container = f"{name}-{next(_names)}"  # unique: docker results are cached by name
        self.container_id, self.log, self.model = container_id, log, model
        self.metrics = metrics() if metrics_text is None else metrics_text
        self.url = f"http://127.0.0.1:{port}"
        self.endpoint = VllmEndpointConfig(url=self.url, name=name, docker_container=self.container)


def sample(servers, procs=(), cgroups=None, docker_down=False):
    """Run one Collector sample. procs: (pid, MiB); cgroups: pid -> container ID, or None when unreadable."""
    details = {pid: ProcDetail(pid, "VLLM::EngineCore", create_time=2.0) for pid, _ in procs}
    collector = Collector.__new__(Collector)
    collector.adapter, collector.adapters = None, []
    collector.gpu_index, collector.scan_budget, collector.host, collector.host_status = 0, None, None, ""
    collector.nvml = Mock(ok=False)
    total = sum(size for _, size in procs) * MiB
    collector.counters = Mock(host_procs={})
    collector.counters.sample.return_value = (
        {0: {pid: ProcGpu(dedicated=size * MiB, shared=0, engines={"compute": 10}) for pid, size in procs}},
        {0: AdapterGpu(dedicated=total, shared=0)})
    collector.inspector = ProcInspector()
    collector.inspector._cache = details
    collector.inspector._ports = {}
    collector.inspector._ports_time = float("inf")
    collector.inspector.needs_scan = Mock(return_value=False)
    collector.inspector.prune = Mock()
    collector.prober = ServerProber()
    collector.config = AppConfig(vllm=VllmConfig(auto_detect=False, endpoints=[s.endpoint for s in servers]))
    nodes = {pid: Mock(pid=pid) for pid in details}
    for node in nodes.values():
        node.create_time.return_value = 2.0
        node.parent.return_value = None

    def get(url, *args, **kwargs):
        for server in servers:
            if url == server.url + "/v1/models":
                return {"data": [{"id": server.model, "root": f"/app/models/{server.model}"}]}
            if url == server.url + "/metrics":
                return server.metrics
        return None

    def run(command, *args, **kwargs):
        server = next((s for s in servers if s.container == command[-1]), None)
        text, code = "", 1
        if server is not None and not docker_down:
            code = 0
            if command[1] == "logs":
                text = server.log
            elif any("StartedAt" in part for part in command):
                text = f"{server.container_id} 1970-01-01T00:00:01Z\n"
            else:
                text = server.container_id + "\n"
        binary = not (kwargs.get("text") or kwargs.get("universal_newlines"))
        return subprocess.CompletedProcess(command, code, text.encode() if binary else text, b"" if binary else "")

    real_open, real_io_open = builtins.open, io.open

    def opener(real):
        def fake(file, mode="r", *args, **kwargs):
            parts = str(file).split("/")
            if len(parts) == 4 and parts[1] == "proc" and parts[3] == "cgroup":
                container = (cgroups or {}).get(int(parts[2]))
                if container is None:
                    raise PermissionError(13, "denied", str(file))
                data = f"0::/system.slice/docker-{container}.scope\n"
                return io.BytesIO(data.encode()) if "b" in mode else io.StringIO(data)
            return real(file, mode, *args, **kwargs)
        return fake

    with patch("gputaskman.llm._get", side_effect=get), \
            patch("subprocess.run", side_effect=run), \
            patch("builtins.open", opener(real_open)), patch("io.open", opener(real_io_open)), \
            patch("gputaskman.collector.BACKEND", "nvml"), \
            patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes[pid]), \
            patch("gputaskman.procinfo._create_time", side_effect=lambda pid: 2.0):
        llm._vllm_docker_log_cache.clear()
        snap = collector.sample()
        data = to_dict(snap)
    return snap, data


def config_rows(data):
    """Endpoint name -> the JSON row synthesized for that configured server."""
    return {row["name"]: row for row in data["processes"] if row["host"] == "config"}


def memory(data, name="tts"):
    return config_rows(data)[name]["llm"]["vllm_memory"]


class DockerLog:
    """`docker logs` of one container whose output grows between reads; every read happens past the TTL."""

    def __init__(self, text="", old_run=""):
        self.text, self.old_run = text, old_run  # old_run: printed before this start, so --since leaves it out
        self.reads, self.clock, self.fails = 0, 1000.0, False
        self.container_id, self.started, self.since = TTS_ID, started_ago(60), None

    def run(self, command, *args, **kwargs):
        if command[1] != "logs":
            return subprocess.CompletedProcess(command, 0, f"{self.container_id} {self.started}\n", "")
        self.reads += 1
        self.since = command[command.index("--since") + 1] if "--since" in command else None
        text = self.text if "--since" in command else self.old_run + self.text
        return subprocess.CompletedProcess(command, int(self.fails), text.encode(), b"")

    def read(self):
        self.clock += 3600
        with patch("subprocess.run", side_effect=self.run), \
                patch("gputaskman.llm.time.monotonic", lambda: self.clock):
            return llm.parse_vllm_docker_logs("tts", process_start=0.0)


PLAIN_RUN = ("INFO 12-31 03:00:00 [core.py:1] Initializing a V1 LLM engine\n"
             "INFO 12-31 03:00:01 [model_runner.py:2] Model loading took 1.00 GiB memory\n"
             "INFO 12-31 03:00:02 [base.py:3] Available KV cache memory: 2.00 GiB\n")


class C1StageLogTests(unittest.TestCase):
    def setUp(self):
        llm._vllm_docker_log_cache.clear()

    def assert_tts(self, profile):
        self.assertEqual(profile.weights_bytes, gib(4.13) + gib(0.22))
        self.assertEqual(profile.kv_allocated_bytes, gib(1.59))
        units = stages(profile)
        self.assertEqual(sorted(units), [(0, 0), (1, 0)])
        self.assertEqual(units[0, 0]["weights_bytes"], gib(4.13))
        self.assertEqual(units[0, 0]["kv_allocated_bytes"], gib(1.59))
        self.assertEqual(units[1, 0]["weights_bytes"], gib(0.22))
        self.assertIsNone(units[1, 0]["kv_allocated_bytes"])  # not reported is N/A, never 0

    def test_stage_values_are_summed_and_kept_apart(self):
        self.assert_tts(parse(TTS_LOG))

    def test_colored_lines_keep_their_time(self):
        self.assertRegex(parse(TTS_LOG).timestamp or "", r"^12-31 02:49:")

    def test_full_restart_counts_only_the_last_run(self):
        self.assert_tts(parse(TTS_LOG + TTS_LOG))

    def test_partial_restart_drops_every_earlier_stage(self):
        profile = parse(TTS_LOG + banner(0) + loaded(0, 3.0))
        self.assertEqual(profile.weights_bytes, gib(3.0))
        self.assertIsNone(profile.kv_allocated_bytes)
        self.assertNotIn((1, 0), stages(profile))

    def test_replicas_of_one_stage_are_separate(self):
        profile = parse(banner(0) + loaded(0, 4.13) + banner(0, 1) + loaded(0, 4.13, 1))
        self.assertEqual(profile.weights_bytes, 2 * gib(4.13))
        self.assertEqual(sorted(stages(profile)), [(0, 0), (0, 1)])

    def test_reported_stage_counts_reach_json(self):
        bd = memory(sample([Server("tts", TTS_ID)])[1])
        self.assertEqual(bd.get("stages_total"), 2)
        self.assertEqual(bd.get("weights_stages_reported"), 2)
        self.assertEqual(bd.get("kv_stages_reported"), 1)

    def test_single_engine_restart_is_unchanged(self):
        run = ("INFO 12-31 02:00:00 [core.py:1] Initializing a V1 LLM engine\n"
               "INFO 12-31 02:00:01 [model_runner.py:2] Model loading took 1.00 GiB memory\n"
               "INFO 12-31 02:00:02 [base.py:3] Available KV cache memory: 2.00 GiB\n")
        profile = parse(run + run.replace("1.00 GiB", "1.50 GiB"))
        self.assertEqual((profile.weights_bytes, profile.kv_allocated_bytes), (gib(1.5), gib(2.0)))
        self.assertEqual(stages(profile), {})

    def test_docker_log_read_during_startup_is_read_again(self):
        for first in (banner(0) + loaded(0, 4.13), "(APIServer pid=1) INFO boot\n"):
            with self.subTest(first=first[:20]):
                llm._vllm_docker_log_cache.clear()
                log = DockerLog(first)
                log.read()
                log.text = TTS_LOG
                self.assert_tts(log.read())

    def test_finished_startup_is_not_read_again(self):
        for text in (TTS_LOG, PLAIN_RUN + "(APIServer pid=1) INFO Starting vLLM server on http://0.0.0.0:8000\n"):
            with self.subTest(text=text[:20]):
                llm._vllm_docker_log_cache.clear()
                log = DockerLog(text)
                first = log.read()
                self.assertIs(log.read(), first)
                self.assertEqual(log.reads, 1)

    def test_an_earlier_start_of_the_container_is_not_read(self):
        log = DockerLog("(APIServer pid=1) INFO boot\n", old_run=TTS_LOG)
        self.assertIsNone(log.read())
        log.text += banner(0) + loaded(0, 3.0)
        self.assertEqual(log.read().weights_bytes, gib(3.0))

    def test_failed_reread_keeps_what_was_read(self):
        log = DockerLog(banner(0) + loaded(0, 4.13))
        first = log.read()
        log.fails = True
        self.assertIs(log.read(), first)
        log.fails, log.text = False, "(APIServer pid=1) INFO the startup lines are gone\n"
        self.assertIs(log.read(), first)

    def test_log_past_the_scan_limit_is_not_read_again(self):
        log = DockerLog(banner(0) + loaded(0, 4.13))
        with patch("gputaskman.llm._VLLM_LOG_MAX_SCAN", 64):
            first = log.read()
            self.assertIs(log.read(), first)
        self.assertEqual(log.reads, 1)

    def test_an_hour_after_the_start_what_was_read_is_kept(self):
        for output in (banner(0) + loaded(0, 4.13), ""):
            with self.subTest(output=output[:20]):
                llm._vllm_docker_log_cache.clear()
                log = DockerLog(output)
                log.started = started_ago(7200)
                first = log.read()
                self.assertIs(log.read(), first)
                self.assertEqual(log.reads, 1)

    def test_unreadable_start_time_keeps_reading(self):
        log = DockerLog(banner(0) + loaded(0, 4.13))
        log.started = "2026-12-31 00:00:00.5 +0000 UTC"
        log.read()
        log.read()
        self.assertEqual(log.reads, 2)

    def test_a_new_start_after_a_finished_one_is_read(self):
        for change in ({"started": started_ago(5)}, {"container_id": ASR_ID}):
            with self.subTest(change=list(change)):
                llm._vllm_docker_log_cache.clear()
                log = DockerLog(TTS_LOG)
                log.read()
                self.assertEqual(log.since, log.started)
                vars(log).update(change)
                log.text = "(APIServer pid=1) INFO boot\n"
                self.assertIsNone(log.read())
                self.assertEqual(log.since, log.started)

    def test_later_single_engine_run_replaces_the_stage_run(self):
        profile = parse(TTS_LOG + PLAIN_RUN)
        self.assertEqual((profile.weights_bytes, profile.kv_allocated_bytes), (gib(1.0), gib(2.0)))
        self.assertEqual(stages(profile), {})

    def test_api_version_line_between_stage_lines_keeps_the_stages(self):
        version = "(APIServer pid=175) INFO 12-31 02:49:30 [utils.py:1] vLLM API server version 0.36.1\n"
        self.assert_tts(parse(banner(0) + loaded(0, 4.13) + kv_memory(0, 1.59) + version
                              + banner(1) + loaded(1, 0.22) + API_LINE))


class C2StageMetricTests(unittest.TestCase):
    def breakdown(self, **kwargs):
        return memory(sample([Server("tts", TTS_ID, metrics_text=metrics(**kwargs))])[1])

    def test_stage_labels_identify_samples(self):
        units = {(s["stage"], s["replica"]): s for s in self.breakdown().get("stages", [])}
        self.assertEqual(sorted(units), [(0, 0), (1, 0)])
        self.assertAlmostEqual(units[0, 0]["kv_pool_usage_ratio"], 0.024154589371980673)
        self.assertEqual(units[1, 0]["kv_pool_usage_ratio"], 0)
        self.assertEqual((units[0, 0]["running_requests"], units[0, 0]["waiting_requests"]), (1, 0))
        self.assertEqual((units[1, 0]["running_requests"], units[1, 0]["waiting_requests"]), (0, 1))

    def test_server_occupancy_is_allocation_times_usage(self):
        bd = self.breakdown()
        self.assertEqual(bd["kv_pool_occupied_bytes"], round(gib(1.59) * 0.024154589371980673))
        self.assertAlmostEqual(bd["kv_pool_usage_ratio"], 0.024154589371980673, places=6)

    def test_server_requests_come_from_the_pipeline_metric(self):
        bd = self.breakdown()
        self.assertEqual((bd["running_requests"], bd["waiting_requests"]), (2, 0))  # not the stage sum

    def test_without_the_pipeline_metric_server_requests_are_unknown(self):
        bd = self.breakdown(omni=False)
        self.assertEqual(len(bd.get("stages", [])), 2)
        self.assertIsNone(bd["running_requests"])
        self.assertIsNone(bd["waiting_requests"])

    def test_usage_of_a_stage_without_allocation_makes_occupancy_unknown(self):
        bd = self.breakdown(usage1="0.5")
        self.assertEqual(len(bd.get("stages", [])), 2)
        self.assertIsNone(bd["kv_pool_occupied_bytes"])
        self.assertIsNone(bd["kv_pool_usage_ratio"])


class C3StageWorkerTests(unittest.TestCase):
    def test_stage_engine_titles_are_workers(self):
        for title in ("VLLM::StageEngineCoreProc_stage0_replica0_DP0",
                      "VLLM::StageEngineCoreProc_stage1_replica0_DP0",
                      "VLLM::StageEngineCoreProc_stage12_replica3"):
            for detail in (ProcDetail(1, title), ProcDetail(1, "VLLM::StageEngi", cmdline=[title])):
                with self.subTest(title=title, name=detail.name):
                    self.assertIs(detail.vllm_role, VllmRole.WORKER)
                    self.assertEqual(classify(detail, {}), "LLM")

    def test_similar_titles_are_rejected(self):
        for title in ("VLLM::StageEngineCoreProc", "VLLM::StageEngineCoreProc_stage_replica0",
                      "VLLM::StageEngineCoreProcX_stage0_replica0",
                      "VLLM::StageEngineCoreProc_stage0_replica0_DPx",
                      "StageEngineCoreProc_stage0_replica0_DP0"):
            with self.subTest(title=title):
                self.assertIs(ProcDetail(1, title).vllm_role, VllmRole.NONE)


class C4ContainerVramTests(unittest.TestCase):
    PROCS = ((100, 6233), (101, 735), (200, 2671))
    CGROUPS = {100: TTS_ID, 101: TTS_ID, 200: ASR_ID}

    def servers(self):
        return [Server("tts", TTS_ID),
                Server("asr", ASR_ID, log="", metrics_text="", model="whisper-large-v3-turbo", port=8002)]

    def assert_unknown(self, data, name="tts"):
        bd = memory(data, name)
        self.assertIsNone(bd["total_vram_used_bytes"])
        self.assertEqual(bd.get("container_pids", []), [])

    def test_each_server_sums_only_its_container_processes(self):
        _, data = sample(self.servers(), self.PROCS, self.CGROUPS)
        self.assertEqual(memory(data)["total_vram_used_bytes"], (6233 + 735) * MiB)
        self.assertEqual(memory(data, "asr")["total_vram_used_bytes"], 2671 * MiB)
        self.assertEqual(sorted(memory(data).get("container_pids", [])), [100, 101])
        self.assertEqual(memory(data, "asr").get("container_pids"), [200])

    def test_gpu_total_counts_each_process_once(self):
        snap, data = sample(self.servers(), self.PROCS, self.CGROUPS)
        self.assertEqual(memory(data)["total_vram_used_bytes"], (6233 + 735) * MiB)
        self.assertEqual(snap.attributed, (6233 + 735 + 2671) * MiB)
        self.assertEqual(sum(row["vram_bytes"] or 0 for row in data["processes"]), snap.attributed)
        self.assertTrue(all(row["vram_bytes"] is None for row in config_rows(data).values()))

    def test_other_container_id_is_unknown(self):
        _, data = sample([Server("tts", "c3" * 32)], self.PROCS, self.CGROUPS)
        self.assert_unknown(data)

    def test_unreadable_cgroup_never_gives_a_partial_sum(self):
        _, data = sample(self.servers(), self.PROCS, {**self.CGROUPS, 101: None})
        self.assert_unknown(data)

    def test_docker_failure_is_unknown(self):
        _, data = sample([Server("tts", TTS_ID)], self.PROCS, self.CGROUPS, docker_down=True)
        self.assert_unknown(data)

    def test_one_container_behind_two_servers_is_unknown(self):
        servers = [Server("tts", TTS_ID), Server("again", TTS_ID, port=8002)]
        _, data = sample(servers, self.PROCS, self.CGROUPS)
        self.assert_unknown(data)
        self.assert_unknown(data, "again")


def pool_snapshot(blocks, configured, used_mib=17715):
    """One engine with 15.94 GiB of weights whose log has no KV line; blocks=1 means it made no KV pool."""
    label = f'{{engine="0",model_name="{MODEL}"}}'
    text = (f'vllm:cache_config_info{{block_size="16",engine="0",kv_cache_memory_bytes="{configured}",'
            f'kv_cache_size_tokens="None",num_gpu_blocks="{blocks}"}} 1.0\n'
            f"vllm:num_requests_running{label} 0.0\nvllm:num_requests_waiting{label} 0.0\n"
            f"vllm:kv_cache_usage_perc{label} 0.0\n")
    log = ("(EngineCore pid=1) INFO 12-31 02:49:28 [m.py:1] Model loading took 15.94 GiB memory\n"
           "(EngineCore pid=1) INFO 12-31 02:49:39 [m.py:2] Graph capturing finished in 11 secs, took 0.72 GiB\n")
    return sample([Server("tts", TTS_ID, log=log, metrics_text=text)], ((100, used_mib),), {100: TTS_ID})[0]


class C5UnallocatedKvTests(unittest.IsolatedAsyncioTestCase):
    """A model without a KV cache: vLLM reports one (null) block and echoes the configured bytes."""

    REASON = "the engine created no KV pool"

    def snapshot(self, blocks, configured):
        return pool_snapshot(blocks, configured)

    def assert_no_pool(self, snap):
        bd = memory(to_dict(snap))
        for key in ("kv_allocated_bytes", "kv_pool_occupied_bytes", "kv_pool_available_bytes"):
            self.assertIsNone(bd[key], key)
        return bd

    def test_configured_bytes_are_not_an_allocation_without_a_pool(self):
        snap = self.snapshot(1, 4 * GiB)
        bd = self.assert_no_pool(snap)
        self.assertTrue(any("4.00 GB" in note and self.REASON in note for note in bd["notes"]), bd["notes"])
        text = to_text(snap)
        for label in ("KV Cache Allocated", "KV Pool Occupied", "KV Pool Available"):
            self.assertIn(f"{label}: N/A  [{self.REASON}]", text)
        self.assertIn("is not counted", text)

    def test_a_model_configured_with_no_bytes_stays_unknown(self):
        snap = self.snapshot(1, 0)
        bd = self.assert_no_pool(snap)
        self.assertFalse(any("is not counted" in note for note in bd["notes"]), bd["notes"])
        self.assertIn(f"KV Cache Allocated: N/A  [{self.REASON}]", to_text(snap))

    def test_an_engine_with_a_pool_keeps_the_configured_bytes(self):
        bd = memory(to_dict(self.snapshot(409, 4 * GiB)))
        self.assertEqual((bd["kv_allocated_bytes"], bd["kv_pool_occupied_bytes"]), (4 * GiB, 0))

    async def test_inspector_gives_the_reason(self):
        snap = self.snapshot(1, 4 * GiB)
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "c1"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
        for label in ("KV Cache Allocated", "KV Cache Used", "KV Cache Unused"):
            self.assertRegex(text, rf"{label} +N/A  \[{self.REASON}\]")
        self.assertIn("is not counted", text)


class C6NoKvPoolRemainderTests(unittest.IsolatedAsyncioTestCase):
    """Without a KV pool, all measured VRAM beyond the weights is the remainder."""

    def test_remainder_is_the_vram_beyond_the_weights(self):
        for configured in (4 * GiB, 0):
            with self.subTest(configured=configured):
                snap = pool_snapshot(1, configured)
                bd = memory(to_dict(snap))
                self.assertIsNone(bd["kv_allocated_bytes"])
                self.assertEqual(bd["other_runtime_bytes"], 17715 * 1024**2 - bd["weights_bytes"])
                self.assertEqual(bd["measurement_confidence"]["other_runtime_bytes"], "derived")
                self.assertEqual(bd["data_sources"]["other_runtime_bytes"], "derived:nvml_used-weights")
                self.assertIn("Other/Unattributed: 1.36 GB  [NVML diff, derived]", to_text(snap))

    def test_summary_segments_treat_the_remainder_as_runtime(self):
        row = next(p for p in to_dict(pool_snapshot(1, 4 * GiB))["processes"] if p["host"] == "config")
        self.assertEqual([(s["label"], s["kind"]) for s in row["llm"]["segments"]],
                         [("weights (init)", "weights"), ("other / unattributed", "runtime")])

    def test_a_pool_of_unknown_size_leaves_the_remainder_unknown(self):
        for blocks in (409, None):
            with self.subTest(blocks=blocks):
                snap = pool_snapshot(blocks, None)
                bd = memory(to_dict(snap))
                self.assertIsNotNone(bd["weights_bytes"])
                self.assertIsNotNone(bd["total_vram_used_bytes"])
                self.assertEqual((bd["kv_allocated_bytes"], bd["other_runtime_bytes"]), (None, None))
                self.assertIn("Other/Unattributed: N/A  [requires reconciliation]", to_text(snap))

    def test_weights_beyond_the_measured_vram_are_a_mismatch(self):
        bd = memory(to_dict(pool_snapshot(1, 0, used_mib=10000)))
        self.assertIsNone(bd["other_runtime_bytes"])
        self.assertTrue(any("exceeds measured process VRAM" in note for note in bd["notes"]), bd["notes"])

    async def test_inspector_bar_includes_the_remainder(self):
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "c1"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(pool_snapshot(1, 4 * GiB))
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
        self.assertIn("■ Model Weights 15.94 GB  ■ Other / Runtime 1.36 GB", text)
        self.assertNotIn("■ CUDA Graph", text)
        self.assertRegex(text, r"Other/Unattributed +1\.36 GB  \[NVML diff, derived\]")
        self.assertRegex(text, r"CUDA Graph +737 MB")


class StageDisplayTests(unittest.IsolatedAsyncioTestCase):
    STAGE0 = "Stage 0 replica 0: weights 4.13 GB · KV 1.59 GB · KV usage 2.4% · running/waiting 1/0"
    STAGE1 = "Stage 1 replica 0: weights 225 MB · KV N/A · KV usage 0.0% · running/waiting 0/1"

    def snapshot(self):
        return sample([Server("tts", TTS_ID)], C4ContainerVramTests.PROCS[:2], {100: TTS_ID, 101: TTS_ID})[0]

    def test_text_report_marks_the_sum_and_shows_each_stage(self):
        text = to_text(self.snapshot())
        row = next(line for line in text.splitlines() if line.lstrip().startswith("C:1 "))
        self.assertIn("Σ 6.80 GB", row)
        self.assertIn("(1 of 2 stages reported)", text)
        self.assertIn(self.STAGE0, text)
        self.assertIn(self.STAGE1, text)

    def test_text_report_says_why_occupancy_is_unknown(self):
        snap, _ = sample([Server("tts", TTS_ID, metrics_text=metrics(usage1="0.5"))])
        text = to_text(snap)
        self.assertIn("KV Pool Occupied: N/A  [a stage's KV allocation or usage is unknown]", text)

    def large_snapshot(self):
        return sample([Server("tts", TTS_ID)], ((100, 12000), (101, 735)), {100: TTS_ID, 101: TTS_ID})[0]

    def test_text_report_heading_and_columns_show_the_sum(self):
        lines = to_text(self.large_snapshot()).splitlines()
        self.assertIn("== tts (C:1)  VRAM Σ 12.44 GB", lines)
        header = next(line for line in lines if line.lstrip().startswith("PID "))
        row = next(line for line in lines if line.lstrip().startswith("C:1 "))
        self.assertEqual(row.index("Σ 12.44 GB") + len("Σ 12.44 GB"), header.index("VRAM") + len("VRAM"))

    def test_note_of_a_confirmed_row_does_not_deny_local_processes(self):
        confirmed = self.snapshot().procs
        row = next(p for p in confirmed if p.origin == "config")
        self.assertNotIn("no local PID matched", " ".join(row.llm.notes))
        unconfirmed = next(p for p in sample([Server("tts", TTS_ID)])[0].procs if p.origin == "config")
        self.assertIn("no local PID matched", " ".join(unconfirmed.llm.notes))

    async def test_inspector_heading_shows_the_sum(self):
        snap = self.large_snapshot()
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "c1"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                heading = app.query_one("#inspector", Static).content.renderables[0].plain
                self.assertTrue(heading.startswith("VRAM Σ 12.44 GB "), heading)

    async def test_table_and_inspector(self):
        snap = self.snapshot()
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "c1"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                table = app.query_one("#procs", DataTable)
                self.assertEqual(table.get_cell("c1", "VRAM").plain, "Σ 6.80 GB")
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("(1 of 2 stages reported)", text)
                self.assertIn(self.STAGE0, text)
                self.assertIn(self.STAGE1, text)


if __name__ == "__main__":
    unittest.main()
