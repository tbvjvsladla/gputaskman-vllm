"""One-shot VRAM spike capture: retain a bounded pre-trigger window, then stream through the post-trigger deadline.

Hardware-independent: snapshots are synthetic dicts and sample times come from a fake monotonic clock.
"""

from __future__ import annotations

import json
import math
import unittest

from gputaskman.capture import HISTORY_LIMIT, Capture, encode, threshold_bytes

GiB = 1 << 30


def sample(taken, used, marker=None):
    data = {"taken": taken, "vram_used": used, "processes": []}
    if marker is not None:
        data["marker"] = marker
    return data


def used_bytes(gib):
    if gib is None:
        return None
    return int(gib * GiB) if gib == int(gib) else gib * GiB


class CaptureTests(unittest.TestCase):
    def feed(self, capture, series):
        emitted = []
        for at, used, *rest in series:
            marker = rest[0] if rest else at
            taken = rest[1] if len(rest) > 1 else at
            emitted.extend(capture.observe(at, sample(taken, used_bytes(used) if not isinstance(used, dict) else used,
                                                      marker=marker)))
        return emitted

    def payloads(self, lines):
        return [json.loads(line) for line in lines]

    def times(self, lines):
        return [row["taken"] for row in self.payloads(lines)]

    def test_history_limit_is_64_mib(self):
        self.assertEqual(HISTORY_LIMIT, 64 << 20)

    def test_threshold_bytes_keeps_whole_and_fractional_gib(self):
        self.assertEqual(threshold_bytes(0), 0)
        self.assertEqual(threshold_bytes(14), 14 * GiB)
        self.assertEqual(threshold_bytes(1.5), 1.5 * GiB)

    def test_the_brief_regression_keeps_the_window_and_the_null_reading(self):
        capture = Capture(14 * GiB, 60, 30)
        series = [(0, 9), (1, 10), (2, 11), (20, None), (61, 14), (62, 15), (63, 16),
                  (87, 12), (92, 11), (93, 10)]
        lines = self.feed(capture, series)
        rows = self.payloads(lines)
        self.assertEqual(self.times(lines), [2, 20, 61, 62, 63, 87, 92])
        self.assertIsNone(rows[1]["vram_used"])
        self.assertEqual(rows[1]["marker"], 20)
        self.assertEqual([row["marker"] for row in rows].count(62), 1)
        self.assertEqual(rows[3]["vram_used"], 15 * GiB)
        self.assertTrue(capture.done)
        self.assertEqual(capture.observe(94, sample(94, 16 * GiB)), [])

    def test_equality_does_not_trigger_and_one_byte_above_does(self):
        capture = Capture(14 * GiB, 60, 0)
        self.assertEqual(capture.observe(0, sample(0, 14 * GiB)), [])
        lines = capture.observe(1, sample(1, 14 * GiB + 1))
        self.assertEqual(self.times(lines), [0, 1])
        self.assertTrue(capture.done)

    def test_the_first_sample_can_trigger(self):
        capture = Capture(14 * GiB, 60, 30)
        lines = capture.observe(0, sample(0, 15 * GiB, marker="first"))
        self.assertEqual(len(lines), 1)
        self.assertEqual(self.payloads(lines)[0]["marker"], "first")
        later = capture.observe(30, sample(30, 9 * GiB))
        self.assertEqual(self.times(later), [30])
        self.assertEqual(capture.observe(30.1, sample(30.1, 9 * GiB)), [])
        self.assertTrue(capture.done)

    def test_a_fractional_threshold_uses_unrounded_bytes(self):
        threshold = 1.5 * GiB
        capture = Capture(threshold, 0, 0)
        self.assertEqual(capture.observe(0, sample(0, threshold)), [])
        lines = capture.observe(1, sample(1, threshold + 1))
        self.assertEqual(self.payloads(lines)[0]["vram_used"], threshold + 1)
        self.assertTrue(capture.done)

    def test_zero_windows_keep_only_the_trigger(self):
        capture = Capture(0, 0, 0)
        self.assertEqual(capture.observe(0, sample(0, 0)), [])
        lines = capture.observe(1, sample(1, 1, marker="hit"))
        self.assertEqual(len(lines), 1)
        self.assertEqual(self.payloads(lines)[0]["marker"], "hit")
        self.assertTrue(capture.done)
        self.assertEqual(capture.observe(2, sample(2, 2)), [])

    def test_no_matching_sample_emits_nothing(self):
        capture = Capture(14 * GiB, 60, 30)
        series = [(0, 9), (1, 14), (2, None), (3, 0)]
        self.assertEqual(self.feed(capture, series), [])
        self.assertFalse(capture.done)
        self.assertFalse(capture.triggered)

    def test_irregular_intervals_use_the_sample_clock(self):
        capture = Capture(14 * GiB, 60, 30)
        series = [(0, 9), (10, 10), (59, 11), (70, 15), (99, 12), (100, 11), (101, 10)]
        self.assertEqual(self.times(self.feed(capture, series)), [10, 59, 70, 99, 100])

    def test_a_backwards_wall_clock_does_not_change_the_window(self):
        capture = Capture(14 * GiB, 60, 30)
        series = [
            (0, 9, 0, 1000),
            (2, 11, 2, 999),
            (20, None, 20, 998),
            (62, 15, 62, 500),
            (92, 11, 92, 400),
            (93, 10, 93, 300),
        ]
        lines = self.feed(capture, series)
        self.assertEqual(self.times(lines), [999, 998, 500, 400])

    def test_size_eviction_drops_the_oldest_payloads_and_warns_once(self):
        warnings = []
        old = sample(0, 9 * GiB, marker="old")
        mid = sample(1, 9 * GiB, marker="mid")
        limit = len(encode(old).encode("utf-8"))
        self.assertEqual(len(encode(mid).encode("utf-8")), limit)
        capture = Capture(14 * GiB, 60, 0, history_limit=limit, warn=warnings.append)
        capture.observe(0, old)
        self.assertEqual(capture.retained_bytes, limit)
        capture.observe(1, mid)
        self.assertEqual(capture.retained_bytes, limit)
        self.assertEqual(len(warnings), 1)
        lines = capture.observe(2, sample(2, 15 * GiB, marker="hit"))
        self.assertEqual([row["marker"] for row in self.payloads(lines)], ["mid", "hit"])
        self.assertEqual(len(warnings), 1)
        self.assertTrue(capture.history_shortened)

    def test_an_oversize_pre_trigger_record_is_not_kept(self):
        warnings = []
        capture = Capture(14 * GiB, 60, 0, history_limit=80, warn=warnings.append)
        huge = sample(0, 1 * GiB, marker="H" * 200)
        self.assertGreater(len(encode(huge).encode("utf-8")), 80)
        capture.observe(0, huge)
        self.assertEqual(capture.retained_bytes, 0)
        lines = capture.observe(1, sample(1, 15 * GiB, marker="hit"))
        self.assertEqual([row["marker"] for row in self.payloads(lines)], ["hit"])
        self.assertEqual(len(warnings), 1)

    def test_the_trigger_is_written_even_when_it_exceeds_the_history_limit(self):
        capture = Capture(14 * GiB, 60, 0, history_limit=40)
        huge = sample(0, 15 * GiB, marker="T" * 200)
        self.assertGreater(len(encode(huge).encode("utf-8")), 40)
        lines = capture.observe(0, huge)
        self.assertEqual(len(lines), 1)
        self.assertEqual(self.payloads(lines)[0]["marker"], "T" * 200)

    def test_mutating_a_sample_after_observe_does_not_change_history(self):
        capture = Capture(14 * GiB, 60, 0)
        early = sample(0, 9 * GiB, marker="keep")
        capture.observe(0, early)
        early["marker"] = "changed"
        early["vram_used"] = 99 * GiB
        early["processes"].append({"name": "mutated"})
        lines = capture.observe(1, sample(1, 15 * GiB, marker="hit"))
        rows = self.payloads(lines)
        self.assertEqual(rows[0]["marker"], "keep")
        self.assertEqual(rows[0]["vram_used"], 9 * GiB)
        self.assertEqual(rows[0]["processes"], [])

    def test_invalid_readings_cannot_trigger_and_stay_in_the_window(self):
        capture = Capture(14 * GiB, 60, 0)
        invalid = [None, -1, True, False, "15000000000", math.nan, math.inf, -math.inf]
        at = 0
        for value in invalid:
            self.assertEqual(capture.observe(at, {"taken": at, "vram_used": value, "processes": []}), [])
            at += 1
        capture.observe(at, {"taken": at, "device": {"vram_used": 20 * GiB}, "processes": []})
        at += 1
        capture.observe(at, {"taken": at, "vram_used": 9 * GiB,
                             "processes": [{"vram_bytes": 20 * GiB, "vram_inferred_bytes": 20 * GiB}]})
        at += 1
        lines = capture.observe(at, sample(at, 15 * GiB, marker="hit"))
        rows = self.payloads(lines)
        self.assertEqual(len(rows), len(invalid) + 3)
        for row, value in zip(rows, invalid):
            if isinstance(value, float) and math.isnan(value):
                self.assertTrue(math.isnan(row["vram_used"]))
            elif isinstance(value, float) and math.isinf(value):
                self.assertEqual(row["vram_used"], value)
            else:
                self.assertEqual(row["vram_used"], value)
        self.assertEqual(rows[-1]["marker"], "hit")

    def test_a_measured_zero_is_valid_and_a_zero_threshold_needs_a_positive_reading(self):
        capture = Capture(0, 10, 0)
        self.assertEqual(capture.observe(0, sample(0, 0)), [])
        lines = capture.observe(1, sample(1, 1))
        self.assertEqual([row["vram_used"] for row in self.payloads(lines)], [0, 1])

    def test_stale_history_expires_after_a_long_gap(self):
        capture = Capture(14 * GiB, 60, 0)
        capture.observe(0, sample(0, 9 * GiB, marker="stale"))
        capture.observe(100, sample(100, 10 * GiB, marker="fresh"))
        lines = capture.observe(101, sample(101, 15 * GiB, marker="hit"))
        self.assertEqual([row["marker"] for row in self.payloads(lines)], ["fresh", "hit"])

    def test_a_later_high_reading_does_not_extend_the_window(self):
        capture = Capture(14 * GiB, 0, 30)
        capture.observe(0, sample(0, 15 * GiB))
        capture.observe(10, sample(10, 16 * GiB))
        self.assertEqual(self.times(capture.observe(30, sample(30, 20 * GiB))), [30])
        self.assertEqual(capture.observe(31, sample(31, 20 * GiB)), [])
        self.assertTrue(capture.done)

    def test_before_zero_keeps_no_history(self):
        capture = Capture(14 * GiB, 0, 5)
        capture.observe(0, sample(0, 9 * GiB, marker="drop"))
        lines = capture.observe(1, sample(1, 15 * GiB, marker="hit"))
        self.assertEqual([row["marker"] for row in self.payloads(lines)], ["hit"])

    def test_history_is_released_after_the_trigger(self):
        capture = Capture(14 * GiB, 60, 5)
        capture.observe(0, sample(0, 9 * GiB))
        capture.observe(1, sample(1, 15 * GiB))
        self.assertEqual(capture.retained_bytes, 0)
        self.assertEqual(len(capture.history), 0)


if __name__ == "__main__":
    unittest.main()
