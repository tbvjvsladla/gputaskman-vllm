"""Regression tests for GGUF header EOF checks and OOB tensor offset clamping."""

import os
import struct
import tempfile
import unittest

from gputaskman import gguf


class GgufBoundsTests(unittest.TestCase):
    def test_oob_tensor_offsets_are_clamped_to_file_payload(self):
        with tempfile.NamedTemporaryFile("wb", delete=False, suffix=".gguf") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 2, 0))
            for name, off in ((b"blk.0.weight", 0), (b"blk.1.weight", 10_000_000_000)):
                f.write(struct.pack("<Q", len(name)) + name)
                f.write(struct.pack("<I", 1) + struct.pack("<Q", 16) + struct.pack("<IQ", 0, off))
            f.write(b"\x00" * 128)
            path = f.name
        try:
            info = gguf.read_gguf(path)
            self.assertIsNone(info.error)
            self.assertLessEqual(info.tensor_bytes, info.file_size)
            self.assertEqual(info.tensors[1][2], 0)
        finally:
            os.unlink(path)

    def test_truncated_skipped_string_or_array_reports_eof_error(self):
        # Truncated oversized string (> _MAX_STRING)
        with tempfile.NamedTemporaryFile("wb", delete=False, suffix=".gguf") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
            f.write(struct.pack("<Q", 1) + b"k")
            f.write(struct.pack("<IQ", 8, 2_000_000))
            path1 = f.name
        # Truncated oversized scalar array (> 4096 elements)
        with tempfile.NamedTemporaryFile("wb", delete=False, suffix=".gguf") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
            f.write(struct.pack("<Q", 1) + b"a")
            f.write(struct.pack("<IIQ", 9, 4, 10_000))
            path2 = f.name
        try:
            info1 = gguf.read_gguf(path1)
            info2 = gguf.read_gguf(path2)
            self.assertIsNotNone(info1.error)
            self.assertIn("EOFError", info1.error)
            self.assertIsNotNone(info2.error)
            self.assertIn("EOFError", info2.error)
        finally:
            os.unlink(path1)
            os.unlink(path2)


if __name__ == "__main__":
    unittest.main()
