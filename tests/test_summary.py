from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from gputaskman.cli import main
from gputaskman.summary import load, split_runs, summarize, to_text

GiB = 1 << 30
MiB = 1 << 20
_MISSING = object()


def proc(name, vram=None, pct=None, host=None, swapped=_MISSING):
    row = {"pid": 1, "host": host, "name": name, "vram_bytes": vram, "gpu_pct": pct}
    if swapped is not _MISSING:
        row["graphics_swapped_bytes"] = swapped
    return row


def snap(taken, procs=(), used=None, gpu="RTX", backend="wddm", device=None, system=None):
    return {"taken": taken, "gpu": gpu, "backend": backend, "vram_total": 16 * GiB, "vram_used": used,
            "shared_used": None, "device": device, "processes": list(procs),
            **({"system": system} if system is not None else {})}


class SummaryTests(unittest.TestCase):
    def test_nulls_are_skipped_and_values_are_kept_as_recorded(self):
        samples = [snap(0, used=GiB, device={"util_gpu": 50, "temp": None, "power_w": None}),
                   snap(1, used=None, device={"util_gpu": 122.3, "temp": None, "power_w": None}),
                   snap(2, used=3 * GiB, device=None)]
        m = summarize(samples)["runs"][0]["metrics"]
        self.assertEqual(m["vram_used"], {"label": "VRAM used", "unit": "bytes", "avg": 2 * GiB, "peak": 3 * GiB,
                                          "readings": 2, "peak_at": 2})
        self.assertEqual(m["gpu_load"]["peak"], 122.3)  # never capped
        self.assertNotIn("temperature", m)  # no readings: left out, not shown as 0
        self.assertNotIn("shared_used", m)
        self.assertNotIn("system_cpu", m)
        self.assertNotIn("peak_at", m["gpu_load"])

    def test_vram_peak_time_is_the_earliest_sample_and_stays_out_of_the_bytes(self):
        samples = [snap(10, used=GiB, device={"util_gpu": 99}),
                   snap(20, used=None),
                   snap(30, used=GiB),
                   snap(40, used=0)]
        samples[1]["shared_used"] = 9 * GiB
        samples[1]["processes"] = [proc("big", 9 * GiB, 1)]
        metric = summarize(samples)["runs"][0]["metrics"]["vram_used"]
        self.assertEqual(metric["peak"], GiB)
        self.assertEqual(metric["peak_at"], 10)
        self.assertIn("10.000 unix", to_text(summarize(samples)))
        self.assertNotIn("peak_at", summarize(samples)["runs"][0]["metrics"]["gpu_load"])

    def test_a_recorded_vram_zero_still_has_a_peak_time(self):
        metric = summarize([snap(5, used=None), snap(8, used=0)])["runs"][0]["metrics"]["vram_used"]
        self.assertEqual((metric["peak"], metric["peak_at"]), (0, 8))

    def test_no_vram_reading_omits_the_peak_time(self):
        run = summarize([snap(1, used=None), snap(2, used=float("nan"))])["runs"][0]
        self.assertNotIn("vram_used", run["metrics"])
        self.assertNotIn("peaked at", to_text(summarize([snap(1, used=None)])))

    def test_each_run_keeps_its_own_vram_peak_time(self):
        samples = [snap(0, used=GiB), snap(1, used=2 * GiB), snap(500, used=4 * GiB), snap(501, used=GiB)]
        runs = summarize(samples)["runs"]
        self.assertEqual([r["metrics"]["vram_used"]["peak_at"] for r in runs], [1, 500])

    def test_system_section_is_used_when_present(self):
        sys_ok = {"cpu": {"pct": 10.0}, "ram": {"used": 8 * GiB}}
        m = summarize([snap(0, system=sys_ok), snap(1, system={"error": "denied"})])["runs"][0]["metrics"]
        self.assertEqual((m["system_cpu"]["peak"], m["system_cpu"]["readings"]), (10.0, 1))
        self.assertEqual(m["system_ram_used"]["avg"], 8 * GiB)

    def test_processes_sum_same_name_per_sample_and_count_measured_bytes_only(self):
        samples = [snap(0, [proc("llama", GiB, 40), proc("llama", GiB, 30), proc("wsl", None, 5)]),
                   snap(1, [proc("llama", GiB, 90), proc("wsl", None, None), proc("llama", None, None, host="windows")])]
        procs = summarize(samples)["runs"][0]["processes"]
        by = {(p["host"], p["name"]): p for p in procs}
        self.assertEqual(by[(None, "llama")]["peak_vram_bytes"], 2 * GiB)  # two rows in sample 0
        self.assertEqual(by[(None, "llama")]["peak_gpu_pct"], 90)
        self.assertIsNone(by[(None, "wsl")]["peak_vram_bytes"])  # inferred/unknown: n/a, never 0
        self.assertEqual(by[("windows", "llama")]["samples_seen"], 1)  # host rows are kept apart
        self.assertEqual(procs[0]["name"], "llama")
        text = to_text(summarize(samples))
        self.assertIn("W:llama", text)
        self.assertRegex(text, r"wsl\s+n/a\s+5\.0%")
        self.assertNotIn("COMPRESSED", text)  # no swapped readings: the column stays out

    def test_compressed_graphics_peaks_on_its_own_and_a_missing_value_stays_unknown(self):
        samples = [snap(0, [proc("app", GiB, 10, swapped=512 * MiB), proc("app", GiB, 5, swapped=0),
                            proc("blank", GiB, 1, swapped=None), proc("bad", 0, 0, swapped=True),
                            proc("host", GiB, 1, host="windows", swapped=64 * MiB)]),
                   snap(1, [proc("app", 0, 1, swapped=None), proc("zero", 0, 0, swapped=0),
                            proc("bad", 0, 0, swapped=float("nan"))])]
        windows = proc("paged", GiB, 1)
        windows["paged_out_bytes"] = 8 * GiB
        samples[1]["processes"].append(windows)
        procs = summarize(samples)["runs"][0]["processes"]
        by = {(p["host"], p["name"]): p for p in procs}
        self.assertEqual(by[(None, "app")]["peak_vram_bytes"], 2 * GiB)  # swapped is not added in
        self.assertEqual(by[(None, "app")]["peak_graphics_swapped_bytes"], 512 * MiB)  # 512 + a measured 0
        self.assertIsNone(by[(None, "blank")]["peak_graphics_swapped_bytes"])  # null is not a 0
        self.assertEqual(by[(None, "zero")]["peak_graphics_swapped_bytes"], 0)
        self.assertIsNone(by[(None, "bad")]["peak_graphics_swapped_bytes"])  # bool and nan are not byte counts
        self.assertIsNone(by[(None, "paged")]["peak_graphics_swapped_bytes"])  # Windows paged estimate is a different field
        self.assertEqual(by[("windows", "host")]["peak_graphics_swapped_bytes"], 64 * MiB)  # host rows stay apart
        self.assertEqual(procs[0]["name"], "app")  # its VRAM is the larger peak
        text = to_text(summarize(samples))
        self.assertIn("COMPRESSED", text)
        self.assertRegex(text, r"app\s+2\.00 GB\s+512 MB\s+15\.0%")
        self.assertRegex(text, r"zero\s+0 MB\s+0 MB")
        self.assertRegex(text, r"blank\s+1\.00 GB\s+n/a")
        self.assertIn("not added to peak VRAM", text)

    def test_the_larger_memory_peak_ranks_a_process_and_the_peaks_stay_separate(self):
        samples = [snap(0, [proc("vram", 2 * GiB, 1), proc("compressed", 0, 1, swapped=4 * GiB),
                            proc("unknown", None, 90)])]
        procs = summarize(samples)["runs"][0]["processes"]
        self.assertEqual([p["name"] for p in procs], ["compressed", "vram", "unknown"])
        self.assertEqual(procs[0]["peak_vram_bytes"], 0)  # the swapped peak does not replace it
        self.assertEqual(procs[0]["peak_graphics_swapped_bytes"], 4 * GiB)
        text = to_text(summarize(samples), top=1)
        self.assertRegex(text, r"compressed\s+0 MB\s+4\.00 GB")
        self.assertIn("2 more process(es)", text)
        self.assertNotRegex(text, r"(?m)^vram\s")

    def test_tied_process_peaks_have_a_stable_top_cutoff(self):
        rows = [proc("worker", GiB, 5, host="windows"), proc("worker", GiB, 5),
                proc("editor", GiB, 5), proc("browser", GiB, 10), proc("unknown")]
        for order in (rows, rows[::-1]):
            result = summarize([snap(0, order)])
            procs = result["runs"][0]["processes"]
            self.assertEqual([(p["name"], p["host"]) for p in procs],
                             [("browser", None), ("editor", None), ("worker", None),
                              ("worker", "windows"), ("unknown", None)])
            self.assertIsNone(procs[-1]["peak_vram_bytes"])
            text = to_text(result, top=3)
            self.assertRegex(text, r"(?m)^worker\s+1\.00 GB")
            self.assertNotIn("W:worker", text)
            self.assertIn("2 more process(es)", text)

    def test_process_vram_peaks_ignore_inferred_and_shared_resident_bytes(self):
        samples = [
            snap(0, [
                {**proc("inferred"), "vram_inferred_bytes": 2 * GiB},
                {**proc("shared"), "vram_resident_bytes": 3 * GiB},
                {**proc("measured", GiB), "vram_inferred_bytes": 8 * GiB, "vram_resident_bytes": 7 * GiB},
                {**proc("same-name", GiB), "vram_inferred_bytes": 6 * GiB},
                {**proc("same-name"), "vram_resident_bytes": 5 * GiB},
            ]),
            snap(1, [
                {**proc("inferred"), "vram_inferred_bytes": 4 * GiB},
                {**proc("shared"), "vram_resident_bytes": 5 * GiB},
                {**proc("same-name", 2 * GiB), "vram_resident_bytes": 9 * GiB},
            ]),
        ]

        procs = summarize(samples)["runs"][0]["processes"]
        by = {(p["host"], p["name"]): p for p in procs}
        self.assertIsNone(by[(None, "inferred")]["peak_vram_bytes"])
        self.assertIsNone(by[(None, "shared")]["peak_vram_bytes"])
        self.assertEqual(by[(None, "measured")]["peak_vram_bytes"], GiB)
        self.assertEqual(by[(None, "same-name")]["peak_vram_bytes"], 2 * GiB)
        self.assertEqual(procs[0]["name"], "same-name")

    def test_oversized_values_stay_as_recorded_and_do_not_fuse_columns(self):
        text = to_text(summarize([snap(0, [proc("python.exe", 8 * GiB, 18465941443603.8)])]))
        self.assertIn("8.00 GB 18465941443603.8%", text)

    def test_integers_too_large_for_a_float_are_not_readings(self):
        samples = [snap(0, [proc("huge", 10**400, 1), proc("ok", GiB, 1)], used=GiB),
                   snap(1, used=10**400),
                   snap(2, used=3 * GiB)]
        run = summarize(samples)["runs"][0]
        self.assertEqual(run["metrics"]["vram_used"]["peak"], 3 * GiB)
        self.assertEqual(run["metrics"]["vram_used"]["readings"], 2)
        by = {p["name"]: p for p in run["processes"]}
        self.assertIsNone(by["huge"]["peak_vram_bytes"])
        self.assertEqual(by["ok"]["peak_vram_bytes"], GiB)

    def test_runs_split_at_long_gaps_clock_steps_and_gpu_changes(self):
        taken = [0, 1, 2, 3, 500, 501, 502, 400, 401]
        samples = [snap(t) for t in taken] + [snap(402, gpu="Other")]
        runs = split_runs(samples)
        self.assertEqual([[s["taken"] for s in r] for r in runs], [[0, 1, 2, 3], [500, 501, 502], [400, 401], [402]])
        # a slow interval is not a gap: 5 s samples with one 30 s hiccup stay one run
        self.assertEqual(len(split_runs([snap(t) for t in (0, 5, 10, 40, 45)])), 1)

    def test_same_name_adapters_have_separate_vram_summaries(self):
        first = dict(snap(0, used=GiB), adapter={"pci_address": [1, 0, 0], "pci_domain": 0})
        second = dict(snap(1, used=3 * GiB), adapter={"pci_address": [1, 0, 0], "pci_domain": 1})
        third = dict(snap(2, used=5 * GiB), adapter={"pci_address": [2, 0, 0], "pci_domain": 1})

        runs = summarize([first, second, third])["runs"]
        self.assertEqual([r["metrics"]["vram_used"]["avg"] for r in runs], [GiB, 3 * GiB, 5 * GiB])

    def test_runs_keep_pci_matches_and_older_snapshots_together(self):
        first = dict(snap(0), adapter={"pci_address": [1, 0, 0], "luid": 1})
        second = dict(snap(1), adapter={"pci_address": [1, 0, 0], "luid": 2})
        older = snap(2)

        self.assertEqual(split_runs([first, second, older]), [[first, second, older]])

    def test_runs_remember_pci_identity_across_unknown_samples(self):
        first = dict(snap(0), adapter={"pci_address": [1, 0, 0], "pci_domain": 0, "luid": 1})
        older = snap(1)
        same = dict(snap(2), adapter={"pci_address": [1, 0, 0], "luid": 2})
        different = dict(snap(3), adapter={"pci_address": [1, 0, 0], "pci_domain": 1, "luid": 2})

        self.assertEqual(split_runs([first, older, same]), [[first, older, same]])
        self.assertEqual(split_runs([first, older, different]), [[first, older], [different]])
        self.assertEqual(split_runs([first, older, same, different]), [[first, older, same], [different]])

    def test_runs_remember_non_windows_keys_across_unknown_samples(self):
        first = dict(snap(0, backend="metal"), adapter={"luid": 1})
        older = snap(1, backend="metal")
        different = dict(snap(2, backend="metal"), adapter={"luid": 2})

        self.assertEqual(split_runs([first, older, different]), [[first, older], [different]])

    def test_runs_keep_windows_luid_only_samples_across_reboots(self):
        first = dict(snap(0), adapter={"luid": 1})
        older = snap(1)
        rebooted = dict(snap(2), adapter={"luid": 2})

        self.assertEqual(split_runs([first, older, rebooted]), [[first, older, rebooted]])

    def test_mixed_power_and_temperature_sources_are_labelled_mixed(self):
        samples = [snap(0, device={"temp": 60, "temp_kind": "", "power_w": 100, "power_kind": "Board"}),
                   snap(1, device={"temp": 70, "temp_kind": "CPU package", "power_w": 50, "power_kind": "RAPL uncore"})]
        m = summarize(samples)["runs"][0]["metrics"]
        # numbers are untouched: only the label changes
        self.assertEqual((m["power"]["avg"], m["power"]["peak"], m["power"]["readings"]), (75.0, 100, 2))
        self.assertEqual((m["temperature"]["avg"], m["temperature"]["peak"], m["temperature"]["readings"]), (65.0, 70, 2))
        self.assertEqual(m["power"]["source"], "mixed")
        self.assertEqual(m["temperature"]["source"], "mixed")
        text = to_text(summarize(samples))
        self.assertIn("temperature (mixed)", text)
        self.assertIn("power (mixed)", text)

    def test_single_source_label_is_kept(self):
        samples = [snap(0, device={"temp": 60, "temp_kind": "CPU package", "power_w": 100, "power_kind": "Board"}),
                   snap(1, device={"temp": 70, "temp_kind": "CPU package", "power_w": 50, "power_kind": "Board"})]
        m = summarize(samples)["runs"][0]["metrics"]
        self.assertEqual(m["power"]["source"], "Board")
        self.assertEqual(m["temperature"]["source"], "CPU package")

    def test_own_sensor_only_has_no_source_label(self):
        samples = [snap(0, device={"temp": 60, "temp_kind": "", "power_w": 100, "power_kind": ""}),
                   snap(1, device={"temp": 70, "temp_kind": "", "power_w": 50, "power_kind": ""})]
        m = summarize(samples)["runs"][0]["metrics"]
        self.assertNotIn("source", m["power"])
        self.assertNotIn("source", m["temperature"])

    def test_kind_from_a_null_reading_does_not_label_real_readings(self):
        samples = [snap(0, device={"temp": None, "temp_kind": "CPU package", "power_w": None, "power_kind": "Board"}),
                   snap(1, device={"temp": 60, "temp_kind": "", "power_w": 100, "power_kind": ""})]
        m = summarize(samples)["runs"][0]["metrics"]
        self.assertNotIn("source", m["power"])
        self.assertNotIn("source", m["temperature"])
        self.assertEqual((m["power"]["avg"], m["power"]["peak"]), (100.0, 100))
        self.assertEqual((m["temperature"]["avg"], m["temperature"]["peak"]), (60.0, 60))

    def test_missing_source_kind_does_not_overclaim_for_numeric_readings(self):
        for missing_kind in (None, "absent"):
            with self.subTest(missing_kind=missing_kind):
                old_device = {"temp": 60, "power_w": 100}
                if missing_kind is None:
                    old_device.update(temp_kind=None, power_kind=None)
                samples = [
                    snap(0, device=old_device),
                    snap(1, device={"temp": 70, "temp_kind": "CPU package",
                                    "power_w": 50, "power_kind": "RAPL uncore"}),
                ]
                metrics = summarize(samples)["runs"][0]["metrics"]
                self.assertNotIn("source", metrics["temperature"])
                self.assertNotIn("source", metrics["power"])

    def test_load_skips_lines_that_do_not_parse(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(snap(0)) + "\n\n" + json.dumps({"no": "snapshot"}) + "\n"
                        + json.dumps(snap(1)) + "\n" + json.dumps(snap(2))[:40])
            samples, skipped = load(path)
            self.assertEqual(([s["taken"] for s in samples], skipped), ([0, 1], 2))

            out = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", path]), contextlib.redirect_stdout(out):
                main()
            self.assertIn("2 sample(s) in 1 run(s)", out.getvalue())
            self.assertIn("2 line(s) that do not parse", out.getvalue())
            out = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", path, "--json"]), contextlib.redirect_stdout(out):
                main()
            self.assertEqual(json.loads(out.getvalue())["runs"][0]["samples"], 2)

            empty = os.path.join(d, "empty.jsonl")
            open(empty, "w").close()
            err = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", empty]), contextlib.redirect_stderr(err), \
                    self.assertRaises(SystemExit):
                main()
            self.assertIn("no gputaskman record snapshots", err.getvalue())

    def test_load_skips_a_line_whose_taken_is_too_large_for_a_float(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(snap(t)) for t in (0, int("9" * 400), 1)) + "\n")
            samples, skipped = load(path)
            self.assertEqual(([s["taken"] for s in samples], skipped), ([0, 1], 1))

    def test_summary_keeps_complete_utf16_snapshots_before_a_truncated_line(self):
        complete = "\n".join(json.dumps(snap(i)) for i in (0, 1))
        incomplete = json.dumps(snap(2))[:40]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "legacy.jsonl")
            with open(path, "wb") as f:
                f.write(f"{complete}\n{incomplete}".encode("utf-16")[:-1])

            out = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", path, "--json"]), contextlib.redirect_stdout(out):
                main()

            result = json.loads(out.getvalue())
            self.assertEqual((result["samples"], result["skipped_lines"]), (2, 1))

    def test_out_of_range_taken_falls_back_to_unix_timestamp_in_text(self):
        for t in (1e20, -1e12):
            with self.subTest(taken=t):
                text = to_text(summarize([snap(t, used=GiB)]))
                self.assertIn(f"{t:.3f} unix", text)
                self.assertIn("VRAM used peaked at", text)
                self.assertNotIn(f"{t:.3f} unix ({t:.3f} unix)", text)

    def test_malformed_nonstring_process_fields_and_memory_note_fall_back_safely(self):
        samples = [
            snap(0, [proc(["bad-list"], GiB, 10, host={"bad": "dict"}),
                     proc(123, MiB, 5, host=True),
                     proc("", MiB, 1, host="windows"),
                     proc("valid", GiB, 20, host="windows")]),
            snap(1, [proc("valid", GiB, 30, host="")]),
        ]
        samples[0]["memory_note"] = ["not", "a", "string"]
        samples[1]["memory_note"] = 404
        result = summarize(samples)
        text = to_text(result)
        by = {(p["host"], p["name"]): p for p in result["runs"][0]["processes"]}
        self.assertIsNone(result["runs"][0]["memory_note"])
        self.assertIn((None, "?"), by)
        self.assertEqual(by[(None, "?")]["peak_vram_bytes"], GiB + MiB)
        self.assertIn(("windows", "?"), by)
        self.assertEqual(by[("windows", "valid")]["peak_vram_bytes"], GiB)
        self.assertIn((None, "valid"), by)
        self.assertIn("W:valid", text)

        # Valid string memory_note still surfaces alongside valid host/name labels.
        samples[1]["memory_note"] = "shared memory excluded"
        self.assertEqual(summarize(samples)["runs"][0]["memory_note"], "shared memory excluded")

    def test_overflowing_gaps_spans_and_means_stay_finite_or_unknown(self):
        # An overflowing timestamp gap (-1e308 -> 1e308) must split runs instead of becoming inf <= inf.
        split = summarize([snap(-1e308, used=1e308), snap(1e308, used=1e308)])
        self.assertEqual(len(split["runs"]), 2)
        self.assertEqual(split["runs"][0]["seconds"], 0.0)
        self.assertIn("2 run(s)", to_text(split))

        # Finite-step runs whose total span still overflows render as n/a without OverflowError.
        gradual = [snap(t, used=1e308) for t in (-1e308, -0.5e308, 0.0, 0.5e308, 1e308)]
        result = summarize(gradual)
        run = result["runs"][0]
        self.assertIsNone(run["seconds"])
        self.assertEqual(run["metrics"]["vram_used"]["avg"], 1e308)
        json.dumps(result, allow_nan=False)
        self.assertIn("over n/a", to_text(result))

        # Repeated DBL_MAX stays finite instead of rounding past inf, and overflowing process sums drop to None.
        dbl_max = 1.7976931348623157e+308
        maxed = summarize([snap(t, [proc("dup", 1e308), proc("dup", 1e308)], used=dbl_max) for t in (0, 1, 2)])
        self.assertEqual(maxed["runs"][0]["metrics"]["vram_used"]["avg"], dbl_max)
        self.assertIsNone(maxed["runs"][0]["processes"][0]["peak_vram_bytes"])
        json.dumps(maxed, allow_nan=False)

    def test_summarize_can_select_a_single_run_without_changing_default_schema(self):
        samples = [
            snap(0, [proc("first", GiB, 10)], used=GiB, gpu="RTX 4080"),
            snap(1, [proc("first", 2 * GiB, 20)], used=2 * GiB, gpu="RTX 4080"),
            snap(500, [proc("second", 4 * GiB, 50)], used=4 * GiB, gpu="RTX 4090"),
            snap(501, [proc("second", 3 * GiB, 40)], used=3 * GiB, gpu="RTX 4090"),
            snap(502, [proc("second", 3 * GiB, 30)], used=3 * GiB, gpu="RTX 4090"),
        ]
        default = summarize(samples, skipped=1)
        self.assertEqual(set(default), {"samples", "skipped_lines", "runs"})
        self.assertEqual(len(default["runs"]), 2)

        selected = summarize(samples, skipped=1, run=2, path="sessions.jsonl")
        self.assertEqual(selected["samples"], 3)
        self.assertEqual(selected["total_samples"], 5)
        self.assertEqual(selected["run"], 2)
        self.assertEqual(selected["run_count"], 2)
        self.assertEqual(selected["skipped_lines"], 1)
        self.assertEqual(len(selected["runs"]), 1)
        run = selected["runs"][0]
        self.assertEqual(run["run"], 2)
        self.assertEqual(run["gpu"], "RTX 4090")
        self.assertEqual(run["metrics"]["vram_used"]["peak"], 4 * GiB)
        self.assertEqual(run["metrics"]["vram_used"]["peak_at"], 500)
        self.assertEqual([p["name"] for p in run["processes"]], ["second"])
        json.dumps(selected, allow_nan=False)

        text = to_text(selected)
        self.assertIn("gputaskman summary: run 2 of 2 (3 of 5 sample(s))", text)
        self.assertIn("Run 2: RTX 4090 (wddm)", text)
        self.assertNotIn("Run 1:", text)
        self.assertNotIn("A new run starts when", text)

    def test_summarize_rejects_invalid_run_numbers_with_run_menu(self):
        samples = [
            snap(0, used=GiB, gpu="GPU A"),
            snap(1, used=2 * GiB, gpu="GPU A"),
            snap(500, used=3 * GiB, gpu="GPU B"),
        ]
        for bad in (0, -1, 3, True, False, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    summarize(samples, run=bad, path="multi.jsonl")
                message = str(ctx.exception)
                self.assertIn("--run must be from 1 to 2 for multi.jsonl", message)
                self.assertIn("multi.jsonl has 2 runs; pass --run N", message)
                self.assertIn("1: GPU A (wddm), 2 sample(s)", message)
                self.assertIn("2: GPU B (wddm), 1 sample(s)", message)

        with self.assertRaises(ValueError) as empty_ctx:
            summarize([], run=1, path="empty.jsonl")
        self.assertIn("empty.jsonl has no runs to select", str(empty_ctx.exception))

    def test_to_text_top_zero_omits_process_table_and_rejects_invalid_top(self):
        samples = [snap(0, [proc("alpha", 3 * GiB, 20), proc("beta", 2 * GiB, 10), proc("gamma", GiB, 5)], used=6 * GiB)]
        result = summarize(samples)

        zero_text = to_text(result, top=0)
        self.assertNotIn("TOP PROCESSES", zero_text)
        self.assertNotIn("alpha", zero_text)
        self.assertIn("3 process(es) omitted (--top 0); --json lists all.", zero_text)

        all_text = to_text(result, top=10)
        self.assertIn("alpha", all_text)
        self.assertIn("gamma", all_text)
        self.assertNotIn("more process(es)", all_text)

        for bad in (-1, True, False, "2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_text(result, top=bad)

    def test_cli_summary_supports_run_and_top_flags(self):
        samples = [
            snap(0, [proc("p1", 3 * GiB, 10), proc("p2", 2 * GiB, 5), proc("p3", GiB, 1)], used=6 * GiB, gpu="GPU 1"),
            snap(1, [proc("p1", 3 * GiB, 10)], used=6 * GiB, gpu="GPU 1"),
            snap(500, [proc("q1", 4 * GiB, 30), proc("q2", 2 * GiB, 20)], used=6 * GiB, gpu="GPU 2"),
            snap(501, [proc("q1", 4 * GiB, 30), proc("q2", 2 * GiB, 20)], used=6 * GiB, gpu="GPU 2"),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sessions.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(s) + "\n" for s in samples)

            out = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", path, "--run", "2", "--top", "1"]), \
                    contextlib.redirect_stdout(out):
                main()
            text = out.getvalue()
            self.assertIn("run 2 of 2 (2 of 4 sample(s))", text)
            self.assertIn("Run 2: GPU 2 (wddm)", text)
            self.assertIn("q1", text)
            self.assertNotIn("q2", text)
            self.assertIn("1 more process(es); --json lists all.", text)

            out = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", path, "--run", "2", "--top", "0", "--json"]), \
                    contextlib.redirect_stdout(out):
                main()
            payload = json.loads(out.getvalue())
            self.assertEqual((payload["run"], payload["run_count"], payload["samples"], payload["total_samples"]),
                             (2, 2, 2, 4))
            self.assertEqual([p["name"] for p in payload["runs"][0]["processes"]], ["q1", "q2"])

            out = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", path, "--run", "1", "--top", "0"]), \
                    contextlib.redirect_stdout(out):
                main()
            self.assertIn("3 process(es) omitted (--top 0); --json lists all.", out.getvalue())

            err = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", path, "--run", "9"]), \
                    contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exit_ctx:
                main()
            self.assertNotEqual(exit_ctx.exception.code, 0)
            self.assertIn("--run must be from 1 to 2", err.getvalue())
            self.assertIn("1: GPU 1 (wddm)", err.getvalue())
            self.assertIn("2: GPU 2 (wddm)", err.getvalue())

            err = io.StringIO()
            with patch("sys.argv", ["gputaskman", "summary", path, "--top", "-1"]), \
                    contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exit_ctx:
                main()
            self.assertNotEqual(exit_ctx.exception.code, 0)
            self.assertIn("--top must be an integer zero or greater", err.getvalue())


if __name__ == "__main__":
    unittest.main()
