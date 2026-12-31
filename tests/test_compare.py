"""Offline comparison of two recorded runs."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from gputaskman.cli import main
from gputaskman.compare import compare_paths, to_text

GiB = 1 << 30
_MISSING = object()
_ADAPTER = {"luid": 1, "name": "RTX", "vendor_id": 0x10DE, "dedicated_vram": 16 * GiB,
            "shared_system": 0, "software": False, "pci_address": [1, 0, 0]}


def proc(pid, name, vram=_MISSING, host=None, inferred=None, swapped=None):
    row = {"pid": pid, "host": host, "name": name, "vram_bytes": None if vram is _MISSING else vram,
           "vram_inferred_bytes": inferred, "graphics_swapped_bytes": swapped, "shared_bytes": None}
    return row


def snap(taken, used=_MISSING, procs=(), gpu="RTX", backend="wddm", adapter=_ADAPTER):
    return {"taken": taken, "gpu": gpu, "backend": backend, "driver": None, "cuda": None, "adapter": adapter,
            "vram_total": 16 * GiB, "vram_used": None if used is _MISSING else used, "shared_used": None,
            "attributed": None, "device": None, "processes": list(procs)}


def write(path, samples, truncated=False):
    with open(path, "w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample) + "\n")
        if truncated:
            handle.write(json.dumps(snap(99, used=GiB))[:40])
    return path


def series(gibs, **kwargs):
    return [snap(t, None if g is None else g * GiB, **kwargs) for t, g in zip((0, 2, 5, 9), gibs)]


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def test_a_mid_run_spike_shows_when_both_runs_finish_level(self):
        baseline = write(self.path("baseline.jsonl"), series([6, 7, 6, 6]))
        candidate = write(self.path("candidate.jsonl"), series([6, 10, 6, 6]))
        out = io.StringIO()
        with patch("sys.argv", ["gputaskman", "compare", baseline, candidate, "--vram-above-gib", "8"]), \
                contextlib.redirect_stdout(out):
            main()
        text = out.getvalue()
        self.assertRegex(text, r"Peak device VRAM\s+7\.00 GB\s+10\.00 GB\s+\+3\.00 GB")
        self.assertRegex(text, r"Average device VRAM\s+6\.25 GB\s+7\.00 GB\s+\+768 MB")
        self.assertRegex(text, r"Estimated time above 8 GiB\s+0 s\s+3 s\s+\+3 s")
        self.assertRegex(text, r"Usable VRAM coverage\s+9 s\s+9 s\s+0 s")
        self.assertIn("4 sample(s) over 9s", text)
        self.assertNotIn("Warning:", text)

        out = io.StringIO()
        with patch("sys.argv", ["gtm", "compare", baseline, candidate, "--vram-above-gib", "8", "--json"]), \
                contextlib.redirect_stdout(out):
            main()
        data = json.loads(out.getvalue())
        metrics = {m["name"]: m for m in data["metrics"]}
        self.assertEqual(metrics["peak_device_vram_bytes"]["change"], 3 * GiB)
        self.assertEqual(metrics["average_device_vram_bytes"]["baseline"], 6.25 * GiB)
        self.assertEqual(metrics["average_device_vram_bytes"]["candidate"], 7 * GiB)
        self.assertEqual(metrics["average_device_vram_bytes"]["change"], 0.75 * GiB)
        self.assertEqual((metrics["seconds_above"]["baseline"], metrics["seconds_above"]["candidate"],
                          metrics["seconds_above"]["change"]), (0, 3, 3))
        self.assertEqual((metrics["coverage_seconds"]["baseline"], metrics["coverage_seconds"]["change"]), (9, 0))
        self.assertEqual(data["threshold_bytes"], 8 * GiB)
        self.assertEqual(data["baseline"]["samples"], 4)
        self.assertIsNone(data["adapter_note"])
        self.assertEqual(data["warnings"], [])

    def test_threshold_rows_stay_out_until_the_flag_is_set(self):
        baseline = write(self.path("baseline.jsonl"), series([6, 7, 6, 6]))
        candidate = write(self.path("candidate.jsonl"), series([6, 10, 6, 6]))
        data = compare_paths(baseline, candidate)
        self.assertEqual([m["name"] for m in data["metrics"]],
                         ["peak_device_vram_bytes", "average_device_vram_bytes"])
        self.assertNotIn("threshold_bytes", data)

    def test_missing_vram_is_not_zero_and_a_gap_is_not_bridged(self):
        baseline = write(self.path("baseline.jsonl"), [snap(0, used=0), snap(4)])
        candidate = write(self.path("candidate.jsonl"), [snap(0), snap(4, used=float("nan"))])
        peak = {m["name"]: m for m in compare_paths(baseline, candidate)["metrics"]}["peak_device_vram_bytes"]
        self.assertEqual((peak["baseline"], peak["candidate"], peak["change"]), (0, None, None))

        # 10 GiB, no reading, 10 GiB must not become one 5 s interval.
        broken = write(self.path("broken.jsonl"), [snap(0, 10 * GiB), snap(2), snap(5, 10 * GiB)])
        above, cover = _times(compare_paths(broken, broken, threshold_gib=1))
        self.assertEqual((above["baseline"], cover["baseline"]), (None, 0))

    def test_exact_threshold_does_not_count_and_intervals_keep_their_own_length(self):
        exact = write(self.path("exact.jsonl"), [snap(0, 8 * GiB), snap(4, 0)])
        above, cover = _times(compare_paths(exact, exact, threshold_gib=8))
        self.assertEqual((above["baseline"], cover["baseline"]), (0, 4))

        # The high reading lasts 9 s, not 1 s, because that interval is the long one.
        uneven = write(self.path("uneven.jsonl"), [snap(0, 0), snap(1, 10 * GiB), snap(10, 0)])
        above, cover = _times(compare_paths(uneven, uneven, threshold_gib=8))
        self.assertEqual((above["candidate"], cover["candidate"]), (9, 10))

    def test_groups_follow_summary_identity_and_a_one_sided_group_has_no_delta(self):
        baseline = write(self.path("baseline.jsonl"), [snap(0, GiB, [
            proc(1, "worker", GiB), proc(2, "worker", GiB), proc(3, "alpha", GiB), proc(4, "beta", 2 * GiB),
            proc(5, "ghost", inferred=9 * GiB, swapped=3 * GiB), proc(6, "worker", 8 * GiB, host="windows")])])
        candidate = write(self.path("candidate.jsonl"), [snap(0, 2 * GiB, [
            proc(9, "worker", 5 * GiB), proc(10, "alpha", 2 * GiB), proc(11, "beta", 3 * GiB),
            proc(12, "ghost", GiB), proc(13, "solo", 4 * GiB)])])
        groups = compare_paths(baseline, candidate)["groups"]
        by = {(g["host"], g["name"]): g for g in groups}
        worker = by[(None, "worker")]
        self.assertEqual((worker["baseline_peak_vram_bytes"], worker["candidate_peak_vram_bytes"],
                          worker["change_vram_bytes"]), (2 * GiB, 5 * GiB, 3 * GiB))
        self.assertEqual([g["name"] for g in groups if g["change_vram_bytes"] is not None],
                         ["worker", "alpha", "beta"])
        self.assertIsNone(by[(None, "ghost")]["baseline_peak_vram_bytes"])
        self.assertIsNone(by[(None, "ghost")]["change_vram_bytes"])
        self.assertEqual(by[(None, "solo")]["side"], "candidate")
        self.assertIsNone(by[(None, "solo")]["change_vram_bytes"])
        self.assertEqual(by[("windows", "worker")]["side"], "baseline")
        text_out = io.StringIO()
        with patch("sys.argv", ["gputaskman", "compare", baseline, candidate]), contextlib.redirect_stdout(text_out):
            main()
        self.assertIn("candidate only", text_out.getvalue())
        self.assertIn("do not add up to the device change", text_out.getvalue())

    def test_appended_runs_list_a_selector_and_then_compare(self):
        later = [snap(t, g * GiB, gpu="RTX") for t, g in zip((500, 502, 505, 509), (6, 9, 6, 6))]
        path = write(self.path("sessions.jsonl"), series([6, 7, 6, 6]) + later)
        err = io.StringIO()
        with patch("sys.argv", ["gputaskman", "compare", path, path]), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as stop:
            main()
        self.assertEqual(stop.exception.code, 2)
        message = err.getvalue()
        self.assertIn("--baseline-run", message)
        self.assertIn("--candidate-run", message)
        self.assertIn("RTX (wddm)", message)
        out = io.StringIO()
        with patch("sys.argv", ["gtm", "compare", path, path, "--baseline-run", "1", "--candidate-run", "2",
                                "--json"]), contextlib.redirect_stdout(out):
            main()
        data = json.loads(out.getvalue())
        self.assertEqual((data["baseline"]["run"], data["candidate"]["run"]), (1, 2))
        peak = {m["name"]: m for m in data["metrics"]}["peak_device_vram_bytes"]
        self.assertEqual((peak["baseline"], peak["candidate"], peak["change"]), (7 * GiB, 9 * GiB, 2 * GiB))

    def test_conflicting_adapters_fail_and_a_weak_match_warns(self):
        def adapter(luid=1, pci=(1, 0, 0)):
            block = dict(_ADAPTER)
            block["luid"] = luid
            block["pci_address"] = list(pci) if pci else None
            return block

        left = write(self.path("left.jsonl"), [snap(0, GiB, adapter=adapter(pci=(1, 0, 0)))])
        right = write(self.path("right.jsonl"), [snap(0, 2 * GiB, adapter=adapter(pci=(2, 0, 0)))])
        err = io.StringIO()
        with patch("sys.argv", ["gputaskman", "compare", left, right]), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as stop:
            main()
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("different adapters", err.getvalue())

        other = write(self.path("other.jsonl"), [snap(0, GiB, gpu="Other")])
        err = io.StringIO()
        with patch("sys.argv", ["gputaskman", "compare", left, other]), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as stop:
            main()
        self.assertIn("different GPUs", err.getvalue())

        weak_a = write(self.path("weak-a.jsonl"), [snap(0, GiB, adapter=adapter(luid=1, pci=None))])
        weak_b = write(self.path("weak-b.jsonl"), [snap(0, 2 * GiB, adapter=adapter(luid=2, pci=None))])
        data = compare_paths(weak_a, weak_b)
        self.assertEqual(data["adapter_check"], "name-only")
        self.assertIn("adapter keys differ", data["warnings"][0])

        # A domain on a sample with no PCI address must not be glued onto another sample's PCI.
        stray = adapter(luid=0, pci=None)
        stray["pci_domain"] = 5
        matched = adapter(pci=(1, 0, 0))
        matched["pci_domain"] = 0
        baseline = write(self.path("base-domain.jsonl"), [snap(0, GiB, adapter=adapter()), snap(1, GiB, adapter=stray)])
        candidate = write(self.path("cand-domain.jsonl"), [snap(0, 2 * GiB, adapter=matched)])
        data = compare_paths(baseline, candidate)
        self.assertEqual(data["adapter_check"], "pci")
        self.assertIsNone(data["adapter_note"])

    def test_a_truncated_final_line_is_skipped(self):
        baseline = write(self.path("baseline.jsonl"), series([6, 7, 6, 6]), truncated=True)
        candidate = write(self.path("candidate.jsonl"), series([6, 10, 6, 6]))
        out = io.StringIO()
        with patch("sys.argv", ["gputaskman", "compare", baseline, candidate, "--json"]), \
                contextlib.redirect_stdout(out):
            main()
        data = json.loads(out.getvalue())
        self.assertEqual(data["baseline"]["skipped_lines"], 1)
        self.assertEqual(data["candidate"]["skipped_lines"], 0)
        self.assertIn("do not parse", data["warnings"][0])
        peak = {m["name"]: m for m in data["metrics"]}["peak_device_vram_bytes"]
        self.assertEqual(peak["change"], 3 * GiB)

    def test_invalid_threshold_and_a_missing_file_fail(self):
        baseline = write(self.path("baseline.jsonl"), series([6, 7, 6, 6]))
        candidate = write(self.path("candidate.jsonl"), series([6, 10, 6, 6]))
        err = io.StringIO()
        with patch("sys.argv", ["gputaskman", "compare", baseline, candidate, "--vram-above-gib", "-1"]), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            main()
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("finite number zero or greater", err.getvalue())
        err = io.StringIO()
        with patch("sys.argv", ["gtm", "compare", baseline, self.path("missing.jsonl")]), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            main()
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("missing.jsonl", err.getvalue())

    def test_a_change_that_rounds_to_nothing_has_no_sign(self):
        baseline = write(self.path("baseline.jsonl"), [snap(0, 0, [proc(1, "app", 0)]), snap(1, 0)])
        candidate = write(self.path("candidate.jsonl"), [snap(0, 100, [proc(9, "app", 100)]), snap(0.0004, 0)])
        data = compare_paths(baseline, candidate, threshold_gib=0)
        peak = {m["name"]: m for m in data["metrics"]}["peak_device_vram_bytes"]
        above = {m["name"]: m for m in data["metrics"]}["seconds_above"]
        self.assertEqual(peak["change"], 100)
        self.assertEqual(above["change"], 0.0004)
        text = to_text(data)
        self.assertNotIn("+0 MB", text)
        self.assertNotIn("-0 MB", text)
        self.assertNotIn("+0 s", text)
        self.assertIn("0 MB", text)
        reverse = to_text(compare_paths(candidate, baseline))
        self.assertNotIn("+0 MB", reverse)
        self.assertNotIn("-0 MB", reverse)
        self.assertEqual({m["name"]: m for m in compare_paths(candidate, baseline)["metrics"]}
                         ["peak_device_vram_bytes"]["change"], -100)


def _times(data):
    metrics = {m["name"]: m for m in data["metrics"]}
    return metrics["seconds_above"], metrics["coverage_seconds"]


class CompareNonStringProcessTests(unittest.TestCase):
    def test_compare_handles_nonstring_process_names_and_hosts(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "base.jsonl")
            cand = os.path.join(d, "cand.jsonl")
            s0 = snap(0, procs=[proc(1, 101, GiB, host=False), proc(2, "", GiB, host="windows")])
            s1 = snap(0, procs=[proc(1, {"bad": 1}, 2 * GiB, host=["linux"]), proc(2, "ok", GiB, host="windows")])
            with open(base, "w", encoding="utf-8") as f:
                f.write(json.dumps(s0) + "\n")
            with open(cand, "w", encoding="utf-8") as f:
                f.write(json.dumps(s1) + "\n")
            data = compare_paths(base, cand)
            text = to_text(data)
            self.assertIn("?", text)
            self.assertIn("W:ok", text)

    def test_compare_handles_overflowing_deltas_spans_means_and_bool_run(self):
        with tempfile.TemporaryDirectory() as d:
            base = write(
                os.path.join(d, "base.jsonl"),
                [snap(t, -1e308, [proc(1, "app", -1e308)]) for t in (-1e308, -0.5e308, 0.0, 0.5e308, 1e308)],
            )
            cand = write(
                os.path.join(d, "cand.jsonl"),
                [snap(0, 1e308, [proc(1, "app", 1e308)]), snap(1, 1e308, [proc(1, "app", 1e308)])],
            )
            data = compare_paths(base, cand, threshold_gib=0)
            json.dumps(data, allow_nan=False)
            self.assertIsNone(data["baseline"]["seconds"])
            metrics = {m["name"]: m for m in data["metrics"]}
            self.assertEqual(metrics["average_device_vram_bytes"]["candidate"], 1e308)
            self.assertIsNone(metrics["peak_device_vram_bytes"]["change"])
            self.assertIsNone(data["groups"][0]["change_vram_bytes"])
            self.assertIsNone(metrics["coverage_seconds"]["baseline"])
            self.assertIsNone(metrics["seconds_above"]["baseline"])
            text = to_text(data)
            self.assertIn("over n/a", text)

            for bad_run in (True, False, 1.5, "1"):
                with self.assertRaisesRegex(ValueError, "--baseline-run"):
                    compare_paths(base, cand, baseline_run=bad_run)
            with self.assertRaisesRegex(ValueError, "finite number zero or greater"):
                compare_paths(base, cand, threshold_gib=10**300)


if __name__ == "__main__":
    unittest.main()
