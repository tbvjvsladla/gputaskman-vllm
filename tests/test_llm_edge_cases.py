"""Regression tests for llm.py flag parsing, asymmetric KV cache sizing, label types, and spread division."""

import unittest

from gputaskman import llm
from gputaskman.gguf import GgufInfo
from gputaskman.procinfo import MappedModel, ProcDetail


class LlmEdgeCaseTests(unittest.TestCase):
    def test_parse_flags_rejects_negative_ctx_and_skips_consumed_and_secret_values(self):
        self.assertNotIn("ctx", llm.parse_flags(["llama-server", "-c", "-4096"]))
        self.assertNotIn("no_mmap", llm.parse_flags(["llama-server", "--api-key", "--no-mmap"]))
        flags = llm.parse_flags(["llama-server", "--log-file", "--port", "8080"])
        self.assertEqual(flags.get("log_file"), "--port")
        self.assertNotIn("port", flags)
        self.assertEqual(llm.parse_flags(["llama-server", "-ngl", "-1"]).get("ngl"), -1)

    def test_asymmetric_kv_cache_bytes_per_token(self):
        g = GgufInfo(
            path="m.gguf",
            file_size=1024,
            version=3,
            metadata={
                "general.architecture": "deepseek2",
                "deepseek2.block_count": 32,
                "deepseek2.attention.head_count": 8,
                "deepseek2.attention.head_count_kv": 8,
                "deepseek2.attention.key_length": 192,
                "deepseek2.attention.value_length": 128,
            },
        )
        self.assertEqual(g.kv_bytes_per_token(4, 2), 32 * 8 * (192 * 4 + 128 * 2))

    def test_build_view_handles_sub_byte_other_gpu_vram_without_zero_division(self):
        view = llm.build_view(
            ProcDetail(1, "llama-server"),
            vram=0,
            shared=0,
            server=None,
            other_gpu_vram=0.5,
            other_gpus=1,
        )
        self.assertFalse(view.spread)

    def test_merge_api_ignores_empty_ollama_model_name(self):
        files = [MappedModel("local.gguf", 1024, None, True, sources=["mapped"], kind="LLM", store_name=None)]
        srv = llm.ServerInfo("ollama", "http://127.0.0.1:11434", models=llm.ollama_models({"models": [{"name": ""}]}))
        matched = llm._merge_api(files, srv, None)
        self.assertEqual(matched, [])
        self.assertEqual(files[0].sources, ["mapped"])

    def test_llm_view_label_ignores_non_string_basename(self):
        g = GgufInfo(path="m.gguf", file_size=1024, version=3, metadata={"general.basename": 42})
        view = llm.LlmView(models=[g], files=[MappedModel("m.gguf", 1024, None, True)])
        self.assertEqual(view.label(0), "m.gguf")


if __name__ == "__main__":
    unittest.main()
