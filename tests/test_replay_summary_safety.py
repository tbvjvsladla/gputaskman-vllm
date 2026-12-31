"""Regression tests for replay peak-memory bounds and deeply nested summary JSON."""

import os
import tempfile
import unittest

from gputaskman import summary
from gputaskman.replay import Recording, ReplayApp


class ReplayAndSummarySafetyTests(unittest.TestCase):
    def test_action_peak_memory_handles_empty_frames(self):
        rec = Recording("x.jsonl", [(0, 2)], [1.0], False, [], 1, None, "utf-8", texts=['{"processes":[]}'])
        app = ReplayApp(rec)
        app.action_peak_memory()
        self.assertTrue(app._notice)

    def test_summary_load_skips_deeply_nested_json_line(self):
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".jsonl") as f:
            f.write('{"taken": 1.0, "processes": []}\n')
            f.write("[" * 5000 + "]" * 5000 + "\n")
            f.write('{"taken": 2.0, "processes": []}\n')
            path = f.name
        try:
            samples, skipped = summary.load(path)
            self.assertEqual(len(samples), 2)
            self.assertEqual(skipped, 1)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
