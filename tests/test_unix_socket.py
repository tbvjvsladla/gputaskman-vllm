"""llama-server on a Unix socket instead of a port."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

from gputaskman.llm import UNAUTHORIZED, ServerInfo, _get, build_view, probe_server
from gputaskman.pdh import AdapterGpu, ProcGpu
from gputaskman.procinfo import ProcDetail, ProcInspector, unix_sockets
from gputaskman.report import to_dict, to_text
from test_vllm import collector, listener as tcp_listener

MiB = 1 << 20
RESPONSES = {"/props": {"default_generation_settings": {"n_ctx": 4096}, "total_slots": 1},
             "/v1/models": {"data": [{"id": "x"}]}, "/slots": [{"id": 0, "is_processing": True}]}


@contextlib.contextmanager
def listener(name="my llm:1.sock", *, key=None, redirect=None):
    """A real local server on a Unix socket, and the requests it has seen."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            auth = self.headers.get("Authorization")
            seen.append((self.path, auth))
            status = (400 if self.headers["Host"] != "localhost" else  # as llama-server does for a path
                      302 if redirect else 401 if key and auth != f"Bearer {key}" else
                      200 if self.path in RESPONSES else 404)
            body = json.dumps(RESPONSES[self.path]).encode() if status == 200 else b""
            self.send_response(status)
            if redirect:
                self.send_header("Location", redirect)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, name)
        with socketserver.UnixStreamServer(path, Handler) as server:
            threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
            try:
                yield path, seen
            finally:
                server.shutdown()


@unittest.skipUnless(sys.platform == "linux", "found and opened through /proc")
class UnixSocketTests(unittest.TestCase):
    def sample(self, cmdline):
        """This process as the llama-server, with only its GPU memory made up."""
        pid = os.getpid()
        c = collector({pid: ProcDetail(pid, "llama-server", cmdline=cmdline, create_time=1.0, parents=[])}, {})
        c.counters.sample.return_value = ({0: {pid: ProcGpu(dedicated=512 * MiB, shared=0)}},
                                          {0: AdapterGpu(dedicated=512 * MiB, shared=0)})
        with patch("gputaskman.collector.BACKEND", "nvml"), \
                patch("gputaskman.procinfo._create_time", return_value=1.0):
            return c, c.sample()

    def test_details_reach_text_and_json_without_the_key(self):
        with listener(key="private-key") as (path, seen):
            c, snap = self.sample(["llama-server", "--host", path, "--api-key", "private-key"])
        url = f"unix:///proc/{os.getpid()}/root{path}"
        self.assertIn(f"server: llama-server {url} ctx=4096 slots=1/1", to_text(snap))
        server = to_dict(snap)["processes"][0]["llm"]["server"]
        self.assertEqual((server["url"], server["n_ctx"], server["slots_busy"]), (url, 4096, 1))
        self.assertEqual({auth for _, auth in seen}, {"Bearer private-key"})
        for shown in (to_text(snap), json.dumps(to_dict(snap)), repr(vars(c.prober))):
            self.assertNotIn("private-key", shown)

    def test_locked_server_gets_one_request_and_a_reason_is_shown(self):
        with listener(key="private-key") as (path, seen):
            _, snap = self.sample(["llama-server", f"--host={path}"])
        self.assertIsNone(snap.procs[0].llm.server)
        self.assertEqual(seen, [("/props", None)])
        self.assertIn("Local API on its Unix socket wants an API key", to_text(snap))

    def test_only_the_socket_named_by_host_is_probed(self):
        with listener() as (path, seen), listener("other.sock") as (_, other_seen):
            for cmdline in (["llama-server"], ["llama-server", "--host", path.replace(".sock", "x.sock")]):
                with self.subTest(cmdline=cmdline):
                    _, snap = self.sample(cmdline)
                    self.assertIsNone(snap.procs[0].llm.server)
            self.assertEqual((seen, other_seen), ([], []))
            _, snap = self.sample(["llama-server", "--host", path])
        self.assertEqual(snap.procs[0].llm.server.n_ctx, 4096)
        self.assertEqual(other_seen, [])

    def test_socket_lookup_is_cached_per_process(self):
        inspector = ProcInspector()
        with patch("gputaskman.procinfo.unix_sockets", return_value=["unix://x.sock"]) as lookup:
            for _ in range(3):
                self.assertEqual(inspector.unix_sockets(7, 1.0, "/x.sock"), ["unix://x.sock"])
            inspector.unix_sockets(7, 2.0, "/x.sock")  # a reused PID is looked up again
            self.assertEqual(lookup.call_count, 2)
            inspector.prune(set())
            inspector.unix_sockets(7, 1.0, "/x.sock")
            self.assertEqual(lookup.call_count, 3)

    def test_nothing_is_sent_when_another_process_answers_at_the_path(self):
        with listener() as (_, seen), \
                subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE) as other:
            address, = unix_sockets(os.getpid())
            self.assertEqual(unix_sockets(other.pid), [])  # sees the same socket in /proc, but does not hold it
            taken_over = address.replace(str(os.getpid()), str(other.pid), 1)
            self.assertIsNone(probe_server(taken_over, key="private-key"))
            self.assertEqual(seen, [])
            other.communicate(b"\n")

    def test_redirects_are_not_followed(self):
        with tcp_listener() as (port, other_seen), listener(redirect=f"http://127.0.0.1:{port}/props") as (_, seen):
            address, = unix_sockets(os.getpid())
            self.assertIsNone(_get(address + "/props", key="private-key"))
        self.assertEqual((len(seen), other_seen), (1, []))

    def test_lookup_ignores_other_names_and_other_systems(self):
        with listener("line\nbreak"), listener("escape\x9b.sock"), listener("not utf-8 \udcff"):
            self.assertEqual(unix_sockets(os.getpid()), [])
        with listener():
            address, = unix_sockets(os.getpid())
            with patch("sys.platform", "win32"):
                self.assertEqual(unix_sockets(os.getpid()), [])
        self.assertIsNone(probe_server(address))  # nobody is listening any more

    def test_a_model_path_in_a_container_is_not_looked_up_on_the_host(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model:
            server = ServerInfo("llama-server", "unix:///proc/1/root/llm.sock", model_path=model.name)
            detail = ProcDetail(os.getpid(), "llama-server")
            self.assertEqual([f.sources for f in build_view(detail, MiB, 0, server).other_files], [["api"]])
            with patch("gputaskman.llm.file_key", side_effect=str):  # the container has another file at this path
                view = build_view(detail, MiB, 0, server)
            self.assertEqual((view.files, view.other_files), ([], []))

    def test_lookup_reads_the_network_namespace_of_the_process(self):
        with patch("builtins.open", side_effect=PermissionError) as opened:
            self.assertEqual(unix_sockets(7), [])
        self.assertEqual(opened.call_args.args[0], "/proc/7/net/unix")

    def test_a_server_that_never_answers_does_not_block(self):
        with tempfile.TemporaryDirectory() as folder, socket.socket(socket.AF_UNIX) as silent:
            silent.bind(os.path.join(folder, "llm.sock"))
            silent.listen()
            address, = unix_sockets(os.getpid())
            self.assertIsNone(_get(address + "/props", timeout=0.05))


class PortFirstTests(unittest.TestCase):
    def test_a_port_is_used_before_a_socket(self):
        for ports, expected in (({}, "unix://x.sock"), ({10: [8080]}, 8080)):
            detail = ProcDetail(10, "llama-server", cmdline=["llama-server", "--host", "/x.sock"], create_time=1.0,
                                parents=[])
            with self.subTest(ports=ports), patch("gputaskman.collector.BACKEND", "wddm"), \
                    patch("gputaskman.procinfo._create_time", return_value=1.0), \
                    patch("gputaskman.procinfo.unix_sockets", return_value=["unix://x.sock"]), \
                    patch("gputaskman.llm.probe_server", return_value=UNAUTHORIZED) as probe:
                collector({10: detail}, ports).sample()
                self.assertEqual(probe.call_args_list[0].args[0], expected)


if __name__ == "__main__":
    unittest.main()
