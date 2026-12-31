import os
import struct
import tempfile
import unittest

from gputaskman.gguf import GgufInfo, _read_cached, merge_split, read_gguf, split_key

U16, I32, STRING = 2, 5, 8


def gguf_bytes(kvs: list[tuple[bytes, bytes]]) -> bytes:
    """A v3 GGUF header with string key/values and no tensors."""
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs))
    for key, value in kvs:
        out += struct.pack("<Q", len(key)) + key + struct.pack("<I", STRING) + struct.pack("<Q", len(value)) + value
    return out


def gguf_model(meta: dict, tensors: list[tuple[str, int]]) -> bytes:
    """A whole v3 GGUF file: typed metadata, then tensors of the given byte sizes (zero-filled data).

    Values are str, or (type, int) for numbers, e.g. (U16, 2) for split.count. Sizes are multiples of the
    default 32-byte alignment, so each tensor's size is the gap to the next offset, as in a real file.
    """
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        out += struct.pack("<Q", len(key)) + key.encode()
        if isinstance(value, str):
            out += struct.pack("<IQ", STRING, len(value.encode())) + value.encode()
        else:
            vtype, number = value
            out += struct.pack("<I", vtype) + struct.pack({U16: "<H", I32: "<i"}[vtype], number)
    offset = 0
    for name, nbytes in tensors:
        out += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<IQIQ", 1, nbytes, 0, offset)
        offset += nbytes
    out += b"\0" * (-len(out) % 32)
    return out + b"\0" * offset


LLM_META = {"general.architecture": "test", "test.block_count": (I32, 2), "test.context_length": (I32, 4096)}


class GgufFileTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = os.path.join(directory.name, "model.gguf")

    def read(self, data: bytes, size: int | None = None):
        with open(self.path, "wb") as f:
            f.write(data)
            if size:
                f.truncate(size)
        st = os.stat(self.path)
        _read_cached.cache_clear()  # rewrites of one path can keep its size and mtime
        return _read_cached(self.path, st.st_size, st.st_mtime)


class GgufHeaderTests(GgufFileTestCase):
    def test_reads_string_metadata(self):
        info = self.read(gguf_bytes([(b"general.architecture", b"llama"), (b"general.name", b"Tiny")]))
        self.assertIsNone(info.error)
        self.assertEqual((info.arch, info.name), ("llama", "Tiny"))

    def test_corrupt_key_length_is_an_error_not_a_huge_read(self):
        # A key claiming 8 MiB inside a 9 MiB file: no real key is that long, so stop instead of reading it.
        header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 8 << 20)
        info = self.read(header, size=9 << 20)
        self.assertIsNotNone(info.error)
        self.assertEqual(info.metadata, {})

    def test_huge_string_value_is_skipped_and_parsing_continues(self):
        big = b"x" * (2 << 20)  # e.g. an embedded tokenizer.json
        info = self.read(gguf_bytes([(b"tokenizer.huggingface.json", big), (b"general.name", b"Tiny")]))
        self.assertIsNone(info.error)
        self.assertEqual(info.name, "Tiny")
        self.assertEqual(info.metadata["tokenizer.huggingface.json"], f"<string[{len(big)} bytes]>")

    def test_split_keys_that_are_not_part_numbers_are_an_error(self):
        # The reader keeps any value type; a split.count that is not a number must not break the caller later.
        for key in ("split.count", "split.no"):
            with self.subTest(key):
                info = self.read(gguf_model({**LLM_META, key: "two"}, [("blk.0.attn_q.weight", 1024)]))
                self.assertIn(key, info.error)

    def test_string_cut_short_is_truncation(self):
        header = gguf_bytes([(b"general.name", b"Tiny")])
        info = self.read(header[:-2])
        self.assertIn("EOFError", info.error)


class GgufWeightTests(GgufFileTestCase):
    """Which tensors llama.cpp puts on the GPU, from the tensor table alone."""

    def test_per_layer_token_embeddings_stay_on_the_cpu(self):
        # Gemma 3n / Qwen4 per-layer embeddings (PLE) are an input table (LLM_TENSOR_LAYER_INPUT), like token_embd.
        info = self.read(gguf_model(LLM_META, [
            ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024), ("token_embd.weight", 512),
            ("output.weight", 256), ("per_layer_token_embd.weight", 8192)]))
        self.assertIsNone(info.error)
        self.assertEqual(info.ple_bytes, 8192)
        self.assertEqual(info.gpu_weight_bytes(), 1024 + 1024 + 256)

    def test_tied_embeddings_copy_token_embd_but_not_the_per_layer_table(self):
        # No output.weight: llama.cpp puts a copy of token_embd on the GPU as the output head, never the PLE table.
        info = self.read(gguf_model(LLM_META, [
            ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024), ("token_embd.weight", 512),
            ("per_layer_token_embd.weight", 8192)]))
        self.assertEqual(info.gpu_weight_bytes(), 1024 + 1024 + 512)

    def test_per_layer_embedding_only_file_puts_nothing_on_the_gpu(self):
        # llama.cpp loads a GGUF holding only per_layer_token_embd.weight as an external PLE table (#31185).
        info = self.read(gguf_model({}, [("per_layer_token_embd.weight", 8192)]))
        self.assertEqual(info.kind, "per-layer embeddings")
        self.assertEqual(info.gpu_weight_bytes(), 0)

    def test_split_part_without_layers_is_not_a_whole_non_transformer_model(self):
        # A later part of a split model can hold no blk.N tensors; that does not make everything in it GPU weights.
        info = self.read(gguf_model({"split.no": (U16, 2), "split.count": (U16, 3), "split.tensors.count": (I32, 9)},
                                    [("token_embd.weight", 4096)]))
        self.assertEqual(info.gpu_weight_bytes(), 0)

    def test_non_transformer_files_still_count_every_tensor(self):
        info = self.read(gguf_model({"general.architecture": "clip", "general.type": "mmproj"},
                                    [("v.blk.0.attn_q.weight", 1024), ("mm.0.weight", 512)]))
        self.assertEqual(info.kind, "vision projector")
        self.assertEqual(info.gpu_weight_bytes(), 1536)


    def test_parameter_count_moves_up_a_unit_when_rounding_reaches_it(self):
        for n, label in [(999_400_000, "999M"), (999_600_000, "1.0B"), (1_000_000_000, "1.0B"),
                         (999_999, "999999"), (7_241_732_096, "7.2B")]:
            with self.subTest(n=n):
                self.assertEqual(GgufInfo("m.gguf", 0, 3, n_params=n).params_label, label)


def split_meta(no: int, count: int, tensors: int) -> dict:
    return {"split.no": (U16, no), "split.count": (U16, count), "split.tensors.count": (I32, tensors)}


class SplitModelTests(unittest.TestCase):
    """gguf-split writes the model's metadata into part 1 only; llama.cpp loads every part from part 1's name."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name

    def part(self, no: int, count: int, data: bytes, prefix: str = "Qwen4-UD-Q4_K_XL") -> str:
        path = os.path.join(self.dir, f"{prefix}-{no:05d}-of-{count:05d}.gguf")
        with open(path, "wb") as f:
            f.write(data)
        return path

    def write_qwen4_split(self) -> tuple[str, str]:
        """Like unsloth's Qwen4 split: the per-layer embedding table alone in part 2."""
        first = self.part(1, 2, gguf_model({**LLM_META, "general.name": "Qwen4", **split_meta(0, 2, 5)}, [
            ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024), ("token_embd.weight", 512),
            ("output.weight", 256)]))
        second = self.part(2, 2, gguf_model(split_meta(1, 2, 5), [("per_layer_token_embd.weight", 8192)]))
        return first, second

    def test_parts_merge_into_one_model_with_part_one_metadata(self):
        first, second = self.write_qwen4_split()
        model = merge_split(read_gguf(first))
        self.assertIsNone(model.error)
        self.assertEqual((model.path, model.split_parts), (first, [first, second]))
        self.assertEqual((model.name, model.kind, model.n_layers), ("Qwen4", "LLM", 2))
        self.assertEqual(model.file_size, os.path.getsize(first) + os.path.getsize(second))
        self.assertEqual(model.tensor_bytes, 1024 + 1024 + 512 + 256 + 8192)
        self.assertEqual(model.ple_bytes, 8192)
        self.assertEqual(model.gpu_weight_bytes(), 1024 + 1024 + 256)

    def test_any_part_gives_the_same_whole_model(self):
        first, second = self.write_qwen4_split()
        a, b = merge_split(read_gguf(first)), merge_split(read_gguf(second))
        self.assertEqual((a.path, a.split_parts, a.n_params, a.gpu_weight_bytes()),
                         (b.path, b.split_parts, b.n_params, b.gpu_weight_bytes()))

    def test_output_head_in_another_part_is_not_a_tied_copy(self):
        first = self.part(1, 2, gguf_model({**LLM_META, **split_meta(0, 2, 4)}, [
            ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024), ("token_embd.weight", 512)]))
        self.part(2, 2, gguf_model(split_meta(1, 2, 4), [("output.weight", 256)]))
        self.assertEqual(merge_split(read_gguf(first)).gpu_weight_bytes(), 1024 + 1024 + 256)

    def test_missing_part_keeps_the_parts_found(self):
        first, second = self.write_qwen4_split()
        os.remove(second)
        model = merge_split(read_gguf(first))
        self.assertEqual((model.split_parts, model.split_count), ([first], 2))
        self.assertEqual(model.gpu_weight_bytes(), 1024 + 1024 + 256)

    def test_incomplete_split_does_not_add_speculative_tied_output_copy(self):
        first = self.part(1, 2, gguf_model({**LLM_META, **split_meta(0, 2, 4)}, [
            ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024), ("token_embd.weight", 512)]))
        model = merge_split(read_gguf(first))  # part 2 is absent and might hold output.weight
        self.assertFalse(model.split_complete)
        self.assertEqual(model.output_bytes, 0)
        self.assertEqual(model.gpu_weight_bytes(), 2048)

    def test_missing_or_unreadable_part_one_does_not_borrow_later_part_metadata(self):
        first = self.part(1, 2, b"not-a-gguf")
        second = self.part(2, 2, gguf_model({**LLM_META, **split_meta(1, 2, 3)}, [
            ("blk.16.attn_q.weight", 1024), ("blk.17.attn_q.weight", 1024), ("token_embd.weight", 512)]))
        model = merge_split(read_gguf(second))
        self.assertTrue(model.split_first_missing)
        self.assertEqual(model.split_unreadable, [first])
        self.assertEqual((model.arch, model.n_layers, model.quant, model.ctx_train), ("?", 0, "?", None))
        self.assertIsNone(model.kv_bytes_per_token())
        self.assertEqual(model.output_bytes, 0)
        self.assertEqual((model.gpu_weight_bytes(), model.gpu_weight_bytes(0)), (2048, 0))
        os.remove(first)
        missing = merge_split(read_gguf(second))
        self.assertTrue(missing.split_first_missing)
        self.assertEqual(missing.split_unreadable, [])
        self.assertEqual((missing.arch, missing.n_layers, missing.gpu_weight_bytes()), ("?", 0, 2048))

    def test_incomplete_three_part_splits_preserve_partial_tensors_for_missing_and_unreadable_parts(self):
        # Unreadable part 1 with valid parts 2 and 3: sums both later parts and counts real output.weight,
        # without borrowing metadata from part 2 or 3.
        p1 = self.part(1, 3, b"corrupt", "tri1")
        p2 = self.part(2, 3, gguf_model({**LLM_META, **split_meta(1, 3, 4)}, [
            ("blk.10.attn_q.weight", 1024), ("token_embd.weight", 512)]), "tri1")
        p3 = self.part(3, 3, gguf_model(split_meta(2, 3, 4), [
            ("blk.11.attn_q.weight", 1024), ("output.weight", 256)]), "tri1")
        model = merge_split(read_gguf(p2))
        self.assertTrue(model.split_first_missing)
        self.assertEqual(model.split_unreadable, [p1])
        self.assertEqual(model.split_parts, [p2, p3])
        self.assertEqual((model.arch, model.n_layers, model.output_bytes), ("?", 0, 256))
        self.assertEqual(model.gpu_weight_bytes(), 1024 + 1024 + 256)

        # Valid part 1 with unreadable part 2 and valid part 3: keeps part 1 metadata and partial tensors
        # from parts 1 and 3, and does not assume tied output while part 2 is unreadable.
        q1 = self.part(1, 3, gguf_model({**LLM_META, **split_meta(0, 3, 4)}, [
            ("blk.0.attn_q.weight", 1024), ("token_embd.weight", 512)]), "tri2")
        q2 = self.part(2, 3, b"corrupt", "tri2")
        q3 = self.part(3, 3, gguf_model(split_meta(2, 3, 4), [("blk.1.attn_q.weight", 1024)]), "tri2")
        partial = merge_split(read_gguf(q1))
        self.assertFalse(partial.split_first_missing)
        self.assertEqual(partial.split_unreadable, [q2])
        self.assertEqual(partial.split_parts, [q1, q3])
        self.assertEqual((partial.arch, partial.n_layers, partial.output_bytes), ("test", 2, 0))
        self.assertEqual(partial.gpu_weight_bytes(), 2048)

    def test_missing_part_one_with_ple_only_later_part_is_not_classified_as_external_ple(self):
        second = self.part(2, 2, gguf_model(split_meta(1, 2, 2), [("per_layer_token_embd.weight", 4096)]), "ple")
        model = merge_split(read_gguf(second))
        self.assertTrue(model.split_first_missing)
        self.assertNotEqual(model.kind, "per-layer embeddings")
        self.assertEqual(model.ple_bytes, 4096)

    def test_complete_split_of_a_non_transformer_counts_every_tensor(self):
        # A vision projector's layers are v.blk.N, not blk.N: with every part read, all of it goes up, as from one file.
        meta = {"general.architecture": "clip", "general.type": "mmproj"}
        first = self.part(1, 2, gguf_model({**meta, **split_meta(0, 2, 2)}, [("v.blk.0.attn_q.weight", 1024)]),
                          "mmproj")
        second = self.part(2, 2, gguf_model(split_meta(1, 2, 2), [("v.blk.1.attn_q.weight", 1024)]), "mmproj")
        self.assertEqual(merge_split(read_gguf(first)).gpu_weight_bytes(), 2048)
        os.remove(second)
        self.assertEqual(merge_split(read_gguf(first)).gpu_weight_bytes(), 0)  # a part missing: not the whole model

    def test_file_at_a_part_path_that_is_not_that_part_is_left_out(self):
        cases = {"no split keys": {}, "another part's number": split_meta(0, 2, 5),
                 "another split's count": split_meta(1, 3, 5)}
        for i, (case, meta) in enumerate(cases.items()):
            with self.subTest(case):
                prefix = f"case{i}"
                first = self.part(1, 2, gguf_model({**LLM_META, **split_meta(0, 2, 5)}, [
                    ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024)]), prefix)
                second = self.part(2, 2, gguf_model(meta, [("blk.0.attn_k.weight", 4096)]), prefix)
                model = merge_split(read_gguf(first))
                self.assertEqual((model.split_parts, model.split_mismatched), ([first], [second]))
                self.assertEqual(model.tensor_bytes, 2048)

    def test_part_whose_name_and_number_disagree_is_not_merged(self):
        first, _second = self.write_qwen4_split()
        beyond = os.path.join(self.dir, "Qwen4-UD-Q4_K_XL-00003-of-00002.gguf")
        renamed = os.path.join(self.dir, "Other-00002-of-00002.gguf")
        for path, meta in ((beyond, split_meta(2, 2, 5)), (renamed, split_meta(0, 2, 5))):
            with self.subTest(os.path.basename(path)):
                with open(path, "wb") as f:
                    f.write(gguf_model({**LLM_META, **meta}, [("blk.0.attn_q.weight", 1024)]))
                info = read_gguf(path)
                self.assertIs(merge_split(info), info)
        self.assertEqual(merge_split(read_gguf(first)).split_parts[0], first)

    def test_merged_model_is_cached_until_a_part_changes(self):
        first, second = self.write_qwen4_split()
        self.assertIs(merge_split(read_gguf(first)), merge_split(read_gguf(second)))
        with open(second, "ab") as f:
            f.write(b"\0" * 32)
        self.assertEqual(merge_split(read_gguf(first)).file_size,
                         os.path.getsize(first) + os.path.getsize(second))

    def test_split_key_names_the_first_part_without_reading_the_others(self):
        first, second = self.write_qwen4_split()
        info = read_gguf(second)
        os.remove(first)
        self.assertEqual(split_key(info), first)
        path = os.path.join(self.dir, "model.gguf")
        with open(path, "wb") as f:
            f.write(gguf_model(LLM_META, [("blk.0.attn_q.weight", 1024)]))
        self.assertIsNone(split_key(read_gguf(path)))

    def test_single_file_is_unchanged(self):
        path = os.path.join(self.dir, "model.gguf")
        with open(path, "wb") as f:
            f.write(gguf_model(LLM_META, [("blk.0.attn_q.weight", 1024)]))
        info = read_gguf(path)
        self.assertIs(merge_split(info), info)
        self.assertFalse(info.split_part)


class GgufMalformedMetadataTests(GgufFileTestCase):
    def test_non_scalar_or_bool_metadata_does_not_crash_properties(self):
        cases = [
            {"general.file_type": [1, 2], "general.architecture": [1], "general.name": 42},
            {"general.file_type": True, "general.architecture": True, "general.name": False},
            {"general.architecture": "llama", "llama.block_count": "bad"},
            {"general.architecture": "llama", "llama.block_count": True},
            {"general.architecture": "llama", "llama.block_count": -4},
        ]
        for meta in cases:
            with self.subTest(meta=meta):
                info = GgufInfo(path=self.path, file_size=0, version=3, metadata=meta)
                self.assertEqual(info.quant, "?")
                self.assertEqual(info.name, "model.gguf")
                self.assertEqual(info.n_layers, 0)
                if not isinstance(meta.get("general.architecture"), str):
                    self.assertEqual(info.arch, "?")
                    self.assertIsNone(info.meta("block_count"))

    def test_malformed_kv_metadata_returns_none(self):
        base = {
            "general.architecture": "llama",
            "llama.block_count": 4,
            "llama.embedding_length": 4096,
            "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 8,
        }
        bad_overrides = [
            {"llama.embedding_length": "bad"},
            {"llama.embedding_length": True},
            {"llama.attention.head_count": "bad"},
            {"llama.attention.head_count": [True, "x"]},
            {"llama.attention.head_count": [32, True, 32, 32]},
            {"llama.attention.head_count": [32, 32]},
            {"llama.attention.head_count_kv": [8, 8]},
            {"llama.attention.head_count_kv": [8] * 5},
            {"llama.attention.head_count_kv": "bad"},
            {"llama.attention.head_count_kv": True},
            {"llama.attention.head_count_kv": [8, -1, 8, 8]},
            {"llama.attention.head_count_kv": [8, True, 8, 8]},
            {"llama.attention.key_length": "bad"},
            {"llama.attention.value_length": False},
        ]
        for override in bad_overrides:
            with self.subTest(override=override):
                info = GgufInfo(path=self.path, file_size=0, version=3, metadata={**base, **override})
                self.assertIsNone(info.kv_bytes_per_token())

        base.update({"llama.attention.head_count": [32, 0, 32, 32],
                     "llama.attention.head_count_kv": [8, 0, 8, 8]})
        info = GgufInfo(path=self.path, file_size=0, version=3, metadata=base)
        self.assertEqual(info.kv_bytes_per_token(), 3 * 8 * 128 * 2 * 2)

    def test_invalid_general_alignment_sets_error(self):
        # 0 (ZeroDivisionError), -32 (corrupt data_start), and bool True (type 7) must all fail cleanly.
        for label, vtype, payload in (
            ("zero", I32, struct.pack("<i", 0)),
            ("negative", I32, struct.pack("<i", -32)),
            ("bool", 7, struct.pack("<?", True)),
            ("string", STRING, struct.pack("<Q", 2) + b"32"),
        ):
            with self.subTest(label):
                key = b"general.alignment"
                raw = (
                    b"GGUF"
                    + struct.pack("<IQQ", 3, 0, 1)
                    + struct.pack("<Q", len(key)) + key
                    + struct.pack("<I", vtype) + payload
                )
                info = self.read(raw)
                self.assertIsNotNone(info.error)
                self.assertIn("general.alignment", info.error)

    def test_deeply_nested_array_fails_cleanly_without_recursion_error(self):
        # Build 16 levels of nested single-element arrays (ARRAY = 9), exceeding _MAX_ARRAY_DEPTH.
        key = b"evil.nested"
        nested = b""
        for _ in range(16):
            nested += struct.pack("<IQ", 9, 1)
        nested += struct.pack("<IQ", 4, 0)  # innermost empty uint32 array
        raw = (
            b"GGUF"
            + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(key)) + key
            + struct.pack("<I", 9) + nested
        )
        info = self.read(raw)
        self.assertIsNotNone(info.error)
        self.assertIn("nesting", info.error)


if __name__ == "__main__":
    unittest.main()
