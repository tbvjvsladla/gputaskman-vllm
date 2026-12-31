"""Regression tests for Windows path normalization, Handy pre-1970 timestamps, vllm_role casing, and ProcRow.key."""

import os
import unittest
from unittest.mock import patch

from gputaskman import stores
from gputaskman.collector import ProcRow
from gputaskman.handy import HandyEvidence
from gputaskman.pdh import ProcGpu
from gputaskman.procinfo import ProcDetail, VllmRole


class WindowsAndProcEdgeCaseTests(unittest.TestCase):
    def test_store_name_normalizes_caller_lmstudio_root(self):
        root = os.path.join(os.path.abspath(os.sep), "Users", "Me", ".lmstudio", "models")
        model = os.path.join(root, "Pub", "Repo", "model.gguf")
        self.assertEqual(stores.store_name(model, lmstudio=[root]), "Pub/Repo")

    def test_root_level_hf_and_ollama_paths_preserve_leading_separator(self):
        with patch.object(stores, "_hf_weight_blobs", return_value={"abc": "org/repo"}) as mock_hf:
            self.assertEqual(stores.hf_weight_name("/models--org--repo/blobs/abc"), "org/repo")
            self.assertTrue(mock_hf.call_args.args[0].startswith(os.sep))
        with patch.object(stores, "ollama_names", return_value={"a" * 64: ["m:latest"]}) as mock_ol:
            self.assertEqual(stores.store_name("/blobs/sha256-" + "a" * 64), "m:latest")
            self.assertEqual(mock_ol.call_args.args[0], os.sep)

    def test_handy_last_event_local_handles_pre_1970_timestamp(self):
        ev = HandyEvidence(last_event_at="1969-12-31T23:59:59+00:00")
        self.assertIsInstance(ev.last_event_local, str)
        self.assertTrue(ev.last_event_local)

    def test_vllm_role_matches_windows_mixed_case_executables(self):
        d1 = ProcDetail(1, "Python.exe", cmdline=[r"C:\Python312\Python.exe", "-m", "vllm.entrypoints.openai.api_server"])
        d2 = ProcDetail(2, "VLLM.EXE", cmdline=["VLLM.EXE", "serve", "org/model"])
        self.assertEqual(d1.vllm_role, VllmRole.SERVER)
        self.assertEqual(d2.vllm_role, VllmRole.SERVER)

    def test_proc_row_key_handles_empty_origin_when_host_true(self):
        row = ProcRow(123, "app", "app", ProcGpu(), ProcDetail(123, "app"), host=True)
        self.assertEqual(row.key, "h123")


if __name__ == "__main__":
    unittest.main()
