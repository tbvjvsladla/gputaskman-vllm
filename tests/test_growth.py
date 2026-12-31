from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from gputaskman.cli import main
from gputaskman.diff import SAME_PROCESS_SECS
from gputaskman.llm import gb
from gputaskman.summary import load, summarize, to_text

GiB = 1 << 30
MiB = 1 << 20
EPOCH = 1_700_000_000.0
STARTED = EPOCH - 120.0
RISE = (128, 144, 160, 176, 192, 208, 224, 240, 256)
FLAT = (128,) * 9


def mib(n):
    return n * MiB


def proc(pid=7, name="python", vram=None, started=STARTED, host=None, attributed=True, inferred=None):
    row = {"pid": pid, "host": host, "name": name, "started_at": started, "vram_bytes": vram,
           "vram_inferred_bytes": inferred, "gpu_pct": None}
    if attributed is not None:
        row["vram_attributed"] = attributed
    return row


def snap(taken, procs=(), gpu="RTX", backend="wddm", adapter=None):
    return {"taken": taken, "gpu": gpu, "backend": backend, "vram_total": 16 * GiB, "vram_used": None,
            "shared_used": None, "device": None, "processes": list(procs),
            "adapter": adapter if adapter is not None else {"pci_address": [1, 0, 0], "pci_domain": 0}}


def series(values, start=EPOCH, step=60.0, pid=7, name="python", started=STARTED, host=None,
           attributed=True, offsets=None):
    times = offsets if offsets is not None else [start + i * step for i in range(len(values))]
    samples = []
    for taken, value in zip(times, values):
        vram = None if value is None else mib(value)
        samples.append(snap(taken, [proc(pid=pid, name=name, vram=vram, started=started, host=host,
                                         attributed=attributed)]))
    return samples


def growth_of(samples, skipped=0):
    return summarize(samples, skipped, vram_growth=True)


def run_growth(samples, skipped=0, index=0):
    return growth_of(samples, skipped)["runs"][index]["vram_growth"]


def write_jsonl(path, samples, extra_lines=()):
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")
        for line in extra_lines:
            f.write(line + "\n")


def cli(args):
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with patch("sys.argv", ["gputaskman", *args]), contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        try:
            main()
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


class GrowthTests(unittest.TestCase):
    def test_flag_off_keeps_existing_text_and_json(self):
        samples = series(RISE)
        plain = summarize(samples)
        self.assertNotIn("vram_growth", plain["runs"][0])
        self.assertNotIn("vram_growth", json.dumps(plain))
        text = to_text(plain)
        self.assertNotIn("VRAM growth", text)
        self.assertNotIn("sustained growth", text)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            write_jsonl(path, samples)
            code, out, err = cli(["summary", path, "--json"])
            self.assertEqual((code, err), (0, ""))
            loaded = json.loads(out)
            self.assertNotIn("vram_growth", loaded["runs"][0])
            code, text_out, err = cli(["summary", path])
            self.assertEqual((code, err), (0, ""))
            self.assertNotIn("VRAM growth", text_out)

    def test_help_lists_vram_growth(self):
        code, out, err = cli(["summary", "--help"])
        self.assertEqual(code, 0)
        self.assertIn("--vram-growth", out + err)

    def test_continuous_rise_reports_one_finding(self):
        result = growth_of(series(RISE))
        run = result["runs"][0]
        growth = run["vram_growth"]
        self.assertEqual(growth["eligible_segments"], 1)
        self.assertEqual(growth["status"], "growth_detected")
        self.assertEqual(len(growth["findings"]), 1)
        finding = growth["findings"][0]
        self.assertEqual(finding["host"], None)
        self.assertEqual(finding["pid"], 7)
        self.assertEqual(finding["name"], "python")
        self.assertEqual(finding["started_at"], STARTED)
        self.assertEqual(finding["start"], EPOCH)
        self.assertEqual(finding["end"], EPOCH + 480)
        self.assertEqual(finding["samples"], 9)
        self.assertEqual(finding["early_bytes"], mib(144))
        self.assertEqual(finding["middle_bytes"], mib(192))
        self.assertEqual(finding["late_bytes"], mib(240))
        self.assertEqual(finding["early_at"], EPOCH + 60)
        self.assertEqual(finding["late_at"], EPOCH + 420)
        self.assertEqual(finding["growth_bytes"], mib(96))
        self.assertEqual(finding["bytes_per_hour"], mib(960))
        json.dumps(result, allow_nan=False)
        text = to_text(result)
        self.assertIn("VRAM growth", text)
        self.assertIn("python", text)
        self.assertIn("PID 7", text)
        self.assertIn(gb(mib(96)), text)
        self.assertIn("derived", text)
        self.assertIn("metrics", run)
        self.assertIn("processes", run)

    def test_cli_text_and_json_for_a_rising_recording(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            write_jsonl(path, series(RISE))
            code, out, err = cli(["summary", path, "--vram-growth", "--json"])
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            finding = payload["runs"][0]["vram_growth"]["findings"][0]
            self.assertEqual(finding["growth_bytes"], mib(96))
            self.assertEqual(finding["bytes_per_hour"], mib(960))
            code, text, err = cli(["summary", path, "--vram-growth"])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("VRAM growth", text)
            self.assertIn(gb(mib(96)), text)

    def test_spike_step_and_noise_are_eligible_without_findings(self):
        cases = {
            "spike": (128, 128, 128, 128, 900, 128, 128, 128, 128),
            "step": (128, 128, 128, 128, 256, 256, 256, 256, 256),
            "noise": (100, 100, 100, 199, 199, 199, 200, 200, 200),
            "flat": FLAT,
            "fall": (256, 240, 224, 208, 192, 176, 160, 144, 128),
        }
        for name, values in cases.items():
            with self.subTest(name=name):
                growth = run_growth(series(values))
                self.assertEqual(growth["eligible_segments"], 1)
                self.assertEqual(growth["findings"], [])
                self.assertEqual(growth["status"], "no_sustained_growth")
                self.assertIn("no sustained growth detected", to_text(growth_of(series(values))))

    def test_even_middle_interval_uses_the_lower_median(self):
        offsets = [EPOCH + t for t in (0, 50, 100, 160, 180, 200, 220, 320, 370, 420, 480)]
        values = (128, 128, 128, 128, 128, 256, 256, 256, 256, 256, 256)
        samples = series(values, offsets=offsets)
        growth = run_growth(samples)
        self.assertEqual(growth["eligible_segments"], 1)
        self.assertEqual(growth["findings"], [])
        self.assertEqual(growth["status"], "no_sustained_growth")

    def test_zero_baseline_keeps_a_measured_zero(self):
        finding = run_growth(series((0, 0, 0, 1, 1, 1, 2, 2, 2)))["findings"][0]
        self.assertEqual(finding["early_bytes"], 0)
        self.assertEqual(finding["middle_bytes"], mib(1))
        self.assertEqual(finding["late_bytes"], mib(2))
        self.assertEqual(finding["growth_bytes"], mib(2))

    def test_missing_null_or_inferred_reading_breaks_the_rise(self):
        cases = {
            "null": None,
            "absent": "absent",
            "inferred": "inferred",
        }
        for name, kind in cases.items():
            with self.subTest(name=name):
                samples = series(RISE)
                if kind is None:
                    samples[4]["processes"][0]["vram_bytes"] = None
                    samples[4]["processes"][0]["vram_attributed"] = True
                elif kind == "absent":
                    samples[4]["processes"] = []
                else:
                    samples[4]["processes"][0]["vram_bytes"] = None
                    samples[4]["processes"][0]["vram_attributed"] = False
                    samples[4]["processes"][0]["vram_inferred_bytes"] = mib(900)
                growth = run_growth(samples)
                self.assertEqual(growth["findings"], [])
                self.assertEqual(growth["eligible_segments"], 0)
                self.assertEqual(growth["status"], "insufficient_continuous_measurements")
                self.assertIn("insufficient continuous measurements", to_text(growth_of(samples)))

    def test_same_name_workers_are_not_summed(self):
        samples = []
        for i, rise in enumerate(RISE):
            fall = 256 - (rise - 128)
            samples.append(snap(EPOCH + i * 60, [
                proc(pid=11, name="python", vram=mib(rise), started=STARTED),
                proc(pid=12, name="python", vram=mib(fall), started=STARTED - 5),
            ]))
        growth = run_growth(samples)
        self.assertEqual([f["pid"] for f in growth["findings"]], [11])
        self.assertEqual(growth["findings"][0]["growth_bytes"], mib(96))
        self.assertEqual(growth["eligible_segments"], 2)

    def test_pid_reuse_does_not_join_segments(self):
        samples = series(RISE)
        new_started = STARTED + SAME_PROCESS_SECS + 0.5
        for sample in samples[4:]:
            sample["processes"][0]["started_at"] = new_started
        growth = run_growth(samples)
        self.assertEqual(growth["findings"], [])
        self.assertEqual(growth["eligible_segments"], 0)

    def test_start_time_range_cannot_drift_past_the_tolerance(self):
        samples = series(RISE)
        for i, sample in enumerate(samples):
            sample["processes"][0]["started_at"] = STARTED + i
        growth = run_growth(samples)
        self.assertEqual(growth["findings"], [])

    def test_uneven_sampling_uses_representative_interval_times(self):
        offsets = [EPOCH + t for t in (0, 10, 20, 100, 110, 120, 200, 210, 220)]
        samples = series(RISE, offsets=offsets)
        self.assertEqual(len(growth_of(samples)["runs"]), 1)
        finding = run_growth(samples)["findings"][0]
        self.assertEqual(finding["early_at"], EPOCH + 10)
        self.assertEqual(finding["late_at"], EPOCH + 210)
        self.assertEqual(finding["growth_bytes"], mib(96))
        self.assertEqual(finding["bytes_per_hour"], mib(1728))

    def test_separate_runs_do_not_share_a_trend(self):
        first = series(RISE)
        second = series(FLAT, start=EPOCH + 480)
        for sample in second:
            sample["gpu"] = "Other"
            sample["adapter"] = {"pci_address": [2, 0, 0], "pci_domain": 0}
        result = growth_of(first + second)
        self.assertEqual(len(result["runs"]), 2)
        self.assertEqual(len(result["runs"][0]["vram_growth"]["findings"]), 1)
        self.assertEqual(result["runs"][1]["vram_growth"]["findings"], [])
        backwards = series(FLAT, start=EPOCH - 1000)
        result = growth_of(first + backwards)
        self.assertEqual(len(result["runs"]), 2)
        self.assertEqual(len(result["runs"][0]["vram_growth"]["findings"]), 1)
        self.assertEqual(result["runs"][1]["vram_growth"]["findings"], [])

    def test_gap_reports_each_eligible_side(self):
        samples = series(RISE) + [snap(EPOCH + 540, [proc(vram=None)])] + [
            snap(EPOCH + 600 + i * 60, [proc(vram=mib(v))]) for i, v in enumerate(RISE)
        ]
        growth = run_growth(samples)
        self.assertEqual(growth["eligible_segments"], 2)
        self.assertEqual(len(growth["findings"]), 2)
        self.assertEqual([f["start"] for f in growth["findings"]], [EPOCH, EPOCH + 600])

    def test_missing_or_nonfinite_taken_does_not_crash(self):
        from gputaskman.growth import analyze_run

        for bad_taken in (None, float("nan"), float("inf")):
            result = analyze_run([{"taken": bad_taken, "processes": [proc(vram=mib(100))]}])
            self.assertEqual(result["eligible_segments"], 0)
            self.assertEqual(result["findings"], [])
            self.assertEqual(result["status"], "insufficient_continuous_measurements")

        samples = series(RISE) + [{"taken": None, "processes": [proc(vram=mib(200))]}] + [
            snap(EPOCH + 600 + i * 60, [proc(vram=mib(v))]) for i, v in enumerate(RISE)
        ]
        growth = analyze_run(samples)
        self.assertEqual(growth["eligible_segments"], 2)
        self.assertEqual(len(growth["findings"]), 2)

    def test_exact_and_just_below_thresholds(self):
        base = 10 * MiB
        exact = series((0, 0, 0, 0, 0, 0, 0, 0, 0))
        just = series((0, 0, 0, 0, 0, 0, 0, 0, 0))
        short = series(RISE, step=59.9 / 8)
        full = series(RISE, step=60.0 / 8)
        for sample, add in zip(exact, (0, 0, 0, MiB // 2, MiB // 2, MiB // 2, MiB, MiB, MiB)):
            sample["processes"][0]["vram_bytes"] = base + add
        for sample, add in zip(just, (0, 0, 0, MiB // 2, MiB // 2, MiB // 2, MiB - 1, MiB - 1, MiB - 1)):
            sample["processes"][0]["vram_bytes"] = base + add
        finding = run_growth(exact)["findings"][0]
        self.assertEqual(finding["growth_bytes"], MiB)
        self.assertEqual(run_growth(just)["findings"], [])
        self.assertEqual(run_growth(just)["status"], "no_sustained_growth")
        self.assertEqual(run_growth(full)["findings"][0]["growth_bytes"], mib(96))
        self.assertEqual(run_growth(short)["eligible_segments"], 0)
        self.assertEqual(run_growth(short)["status"], "insufficient_continuous_measurements")

    def test_twenty_percent_rule_on_the_second_step(self):
        growth_bytes = 100 * MiB
        step = growth_bytes // 5
        ok = series((0, 0, 0, 0, 0, 0, 0, 0, 0))
        low = series((0, 0, 0, 0, 0, 0, 0, 0, 0))
        for sample, add in zip(ok, (0, 0, 0, step, step, step, growth_bytes, growth_bytes, growth_bytes)):
            sample["processes"][0]["vram_bytes"] = add
        for sample, add in zip(low, (0, 0, 0, growth_bytes - step + 1, growth_bytes - step + 1,
                                     growth_bytes - step + 1, growth_bytes, growth_bytes, growth_bytes)):
            sample["processes"][0]["vram_bytes"] = add
        self.assertEqual(run_growth(ok)["findings"][0]["growth_bytes"], growth_bytes)
        self.assertEqual(run_growth(low)["findings"], [])

    def test_interval_boundary_belongs_to_the_later_interval(self):
        offsets = [EPOCH + t for t in (0, 50, 100, 160, 200, 250, 320, 400, 480)]
        values = (10, 20, 30, 5, 40, 40, 50, 50, 50)
        samples = [snap(taken, [proc(vram=mib(value))]) for taken, value in zip(offsets, values)]
        finding = run_growth(samples)["findings"][0]
        self.assertEqual(finding["early_bytes"], mib(20))
        self.assertEqual(finding["middle_bytes"], mib(40))
        self.assertEqual(finding["late_bytes"], mib(50))

    def test_sparse_interval_is_not_eligible(self):
        offsets = [EPOCH + t for t in (0, 10, 20, 30, 40, 50, 400, 440, 480)]
        growth = run_growth(series(RISE, offsets=offsets))
        self.assertEqual(growth["eligible_segments"], 0)
        self.assertEqual(growth["findings"], [])

    def test_duplicate_timestamps_break_continuity(self):
        samples = series(RISE)
        samples[5]["taken"] = samples[4]["taken"]
        growth = run_growth(samples)
        self.assertEqual(growth["findings"], [])
        self.assertEqual(growth["eligible_segments"], 0)

    def test_duplicate_pid_rows_are_ambiguous(self):
        samples = series(RISE)
        samples[4]["processes"].append(proc(pid=7, vram=mib(192), started=STARTED))
        growth = run_growth(samples)
        self.assertEqual(growth["findings"], [])
        self.assertEqual(growth["eligible_segments"], 0)

    def test_malformed_rows_and_invalid_identity_are_rejected(self):
        samples = series(RISE)
        samples[0]["processes"] = [
            "bad",
            proc(pid=True, vram=mib(128)),
            proc(pid=0, vram=mib(128)),
            proc(pid=7.0, vram=mib(128)),
            {**proc(vram=mib(128)), "host": {"bad": 1}},
            {**proc(vram=mib(128)), "host": True},
        ]
        growth = run_growth(samples)
        self.assertEqual(growth["findings"], [])
        self.assertGreater(growth.get("untracked_rows", {}).get("malformed_identity", 0), 0)
        for started in (None, 0, -1, float("nan"), True, "1"):
            with self.subTest(started=started):
                bad = series(RISE)
                for sample in bad:
                    sample["processes"][0]["started_at"] = started
                growth = run_growth(bad)
                self.assertEqual(growth["findings"], [])
                self.assertEqual(growth["status"], "insufficient_continuous_measurements")
                self.assertGreater(growth.get("untracked_rows", {}).get("missing_started_at", 0), 0)

    def test_text_reports_rows_missing_creation_times(self):
        samples = series(RISE)
        for sample in samples:
            sample["processes"][0]["started_at"] = None
        result = growth_of(samples)
        growth = result["runs"][0]["vram_growth"]
        self.assertEqual(growth["status"], "insufficient_continuous_measurements")
        self.assertEqual(growth["untracked_rows"]["missing_started_at"], 9)
        text = to_text(result)
        self.assertIn("insufficient continuous measurements", text)
        self.assertIn("missing creation time", text)

    def test_malformed_identity_mid_rise_is_counted(self):
        samples = series(RISE)
        samples[4]["processes"][0]["pid"] = True
        growth = run_growth(samples)
        self.assertEqual(growth["findings"], [])
        self.assertEqual(growth["status"], "insufficient_continuous_measurements")
        self.assertEqual(growth["untracked_rows"]["malformed_identity"], 1)

    def test_invalid_vram_readings_break_the_segment(self):
        bads = (-1, 1.5, True, float("nan"), float("inf"), 10**400, "8")
        for bad in bads:
            with self.subTest(vram=bad):
                samples = series(RISE)
                samples[4]["processes"][0]["vram_bytes"] = bad
                growth = run_growth(samples)
                self.assertEqual(growth["findings"], [])

    def test_older_row_without_attribution_flag_still_counts(self):
        samples = series(RISE, attributed=None)
        for sample in samples:
            sample["processes"][0].pop("vram_attributed", None)
        finding = run_growth(samples)["findings"][0]
        self.assertEqual(finding["growth_bytes"], mib(96))

    def test_explicit_unattributed_row_is_not_measured(self):
        samples = series(RISE)
        samples[4]["processes"][0]["vram_attributed"] = False
        samples[4]["processes"][0]["vram_bytes"] = mib(192)
        growth = run_growth(samples)
        self.assertEqual(growth["findings"], [])

    def test_host_namespaces_stay_distinct(self):
        samples = []
        for i, rise in enumerate(RISE):
            samples.append(snap(EPOCH + i * 60, [
                proc(pid=7, name="python", vram=mib(rise), host=None),
                proc(pid=7, name="python", vram=mib(128), host="windows"),
                proc(pid=7, name="python", vram=mib(FLAT[i]), host="nvml"),
            ]))
        findings = run_growth(samples)["findings"]
        self.assertEqual([(f["host"], f["pid"]) for f in findings], [(None, 7)])

    def test_skipped_line_between_frames_breaks_growth(self):
        samples = series(RISE)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for i, sample in enumerate(samples):
                    f.write(json.dumps(sample) + "\n")
                    if i == 3:
                        f.write("{not a snapshot\n")
            code, out, err = cli(["summary", path, "--vram-growth", "--json"])
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            self.assertEqual(payload["skipped_lines"], 1)
            growth = payload["runs"][0]["vram_growth"]
            self.assertEqual(growth["findings"], [])
            self.assertEqual(growth["eligible_segments"], 0)

    def test_selected_run_keeps_skipped_line_breaks_at_file_offsets(self):
        samples = series(FLAT) + series(RISE)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sessions.jsonl")
            lines = [json.dumps(sample) for sample in samples]
            lines.insert(len(FLAT) + 4, "{broken")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            code, out, err = cli(["summary", path, "--run", "2", "--vram-growth", "--json"])
            self.assertEqual((code, err), (0, ""))
            result = json.loads(out)
            self.assertEqual((result["run"], result["skipped_lines"]), (2, 1))
            growth = result["runs"][0]["vram_growth"]
            self.assertEqual(growth["status"], "insufficient_continuous_measurements")
            self.assertEqual(growth["findings"], [])

    def test_top_limits_growth_text_but_not_selected_run_json(self):
        second = series(RISE, pid=11, name="alpha")
        for sample, value in zip(second, RISE):
            sample["processes"].append(proc(pid=12, name="beta", vram=mib(value)))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sessions.jsonl")
            write_jsonl(path, series(FLAT) + second)
            args = ["summary", path, "--run", "2", "--vram-growth", "--top"]
            code, text, err = cli([*args, "1"])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("PID 11", text)
            self.assertNotIn("PID 12", text)
            self.assertIn("1 more finding(s)", text)
            code, text, err = cli([*args, "0"])
            self.assertEqual((code, err), (0, ""))
            self.assertNotIn("PID 11", text)
            self.assertIn("2 finding(s) omitted", text)
            code, out, err = cli([*args, "0", "--json"])
            self.assertEqual((code, err), (0, ""))
            run, = json.loads(out)["runs"]
            self.assertEqual(run["run"], 2)
            self.assertEqual(len(run["processes"]), 2)
            self.assertEqual([f["pid"] for f in run["vram_growth"]["findings"]], [11, 12])

    def test_summarize_after_load_without_breaks_still_splits_on_a_skipped_line(self):
        samples = series(RISE)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for i, sample in enumerate(samples):
                    f.write(json.dumps(sample) + "\n")
                    if i == 3:
                        f.write("{not a snapshot\n")
            loaded, skipped = load(path)
            growth = summarize(loaded, skipped, vram_growth=True)["runs"][0]["vram_growth"]
            self.assertEqual(skipped, 1)
            self.assertEqual(growth["findings"], [])
            self.assertEqual(growth["eligible_segments"], 0)
            self.assertEqual(growth["status"], "insufficient_continuous_measurements")

    def test_truncated_tail_does_not_drop_a_complete_rise(self):
        samples = series(RISE)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for sample in samples:
                    f.write(json.dumps(sample) + "\n")
                f.write(json.dumps(snap(EPOCH + 540, [proc(vram=mib(300))]))[:40])
            code, out, err = cli(["summary", path, "--vram-growth", "--json"])
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            self.assertEqual(payload["skipped_lines"], 1)
            self.assertEqual(payload["runs"][0]["vram_growth"]["findings"][0]["growth_bytes"], mib(96))

    def test_findings_rank_by_growth_then_identity_then_start(self):
        samples = []
        for i, rise in enumerate(RISE):
            samples.append(snap(EPOCH + i * 60, [
                proc(pid=3, name="b", vram=mib(rise), started=STARTED),
                proc(pid=2, name="a", vram=mib(rise), started=STARTED),
                proc(pid=2, name="a", vram=mib(rise + 16), started=STARTED + 10, host="windows"),
            ]))
        findings = run_growth(samples)["findings"]
        self.assertEqual([(f["growth_bytes"], f["host"], f["pid"]) for f in findings],
                         [(mib(96), None, 2), (mib(96), None, 3), (mib(96), "windows", 2)])

    def test_flag_on_keeps_ordinary_process_names_as_recorded(self):
        samples = series(RISE, name="python  worker")
        plain = to_text(summarize(samples))
        flagged = to_text(growth_of(samples))
        plain_row = [line for line in plain.splitlines() if line.startswith("python")][0]
        flagged_row = [line for line in flagged.splitlines()
                       if line.startswith("python") and " PID " not in line][0]
        self.assertIn("python  worker", plain_row)
        self.assertEqual(flagged_row, plain_row)
        growth_row = [line for line in flagged.splitlines() if " PID 7" in line][0]
        self.assertIn("python worker", growth_row)
        self.assertNotIn("python  worker", growth_row)

    def test_text_sanitizes_names_and_survives_missing_labels(self):
        samples = series(RISE, name="py\nth\x00on-" + ("x" * 80))
        text = to_text(growth_of(samples))
        growth_text = text.split("VRAM growth", 1)[1]
        self.assertNotIn("\nthon", growth_text)
        self.assertNotIn("\x00", growth_text)
        self.assertTrue(all(len(line) < 200 for line in growth_text.splitlines() if "PID 7" in line))
        missing = series(RISE, name=None)
        for sample in missing:
            sample["processes"][0]["name"] = None
        text = to_text(growth_of(missing))
        self.assertIn("PID 7", text)

    def test_flag_on_still_exits_zero_when_nothing_grew(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            write_jsonl(path, series(FLAT))
            code, out, err = cli(["summary", path, "--vram-growth"])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("no sustained growth detected", out)

    def test_utf16_skipped_line_between_frames_breaks_growth(self):
        samples = series(RISE)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            lines = []
            for i, sample in enumerate(samples):
                lines.append(json.dumps(sample))
                if i == 3:
                    lines.append("{not a snapshot")
            with open(path, "wb") as f:
                f.write(("\n".join(lines) + "\n").encode("utf-16"))
            loaded, skipped = load(path)
            self.assertEqual(skipped, 1)
            self.assertEqual(getattr(loaded, "breaks", None), [3])
            growth = summarize(loaded, skipped, vram_growth=True)["runs"][0]["vram_growth"]
            self.assertEqual(growth["findings"], [])
            self.assertEqual(growth["eligible_segments"], 0)
            self.assertEqual(growth["status"], "insufficient_continuous_measurements")
            code, out, err = cli(["summary", path, "--vram-growth", "--json"])
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            self.assertEqual(payload["skipped_lines"], 1)
            self.assertEqual(payload["runs"][0]["vram_growth"]["findings"], [])

    def test_text_limits_findings_and_json_lists_all(self):
        samples = []
        for i, rise in enumerate(RISE):
            samples.append(snap(EPOCH + i * 60, [
                proc(pid=pid, name=f"p{pid}", vram=mib(rise), started=STARTED) for pid in range(1, 12)
            ]))
        result = growth_of(samples)
        findings = result["runs"][0]["vram_growth"]["findings"]
        self.assertEqual(len(findings), 11)
        text = to_text(result)
        growth_lines = [line for line in text.splitlines() if " PID " in line]
        self.assertEqual(len(growth_lines), 10)
        self.assertIn("1 more finding(s); --json lists all.", text)
        self.assertNotIn("PID 11", "\n".join(growth_lines))

    def test_unavailable_rate_is_null_and_text_says_na(self):
        result = growth_of(series(RISE))
        finding = result["runs"][0]["vram_growth"]["findings"][0]
        finding["bytes_per_hour"] = None
        payload = json.loads(json.dumps(result, allow_nan=False))
        self.assertIsNone(payload["runs"][0]["vram_growth"]["findings"][0]["bytes_per_hour"])
        text = to_text(result)
        growth_text = text.split("VRAM growth", 1)[1]
        self.assertIn("n/a", growth_text)
        self.assertNotIn("/h derived", growth_text)

    def test_default_json_matches_the_ordinary_summary(self):
        samples = series(RISE)
        expected = {
            "samples": 9,
            "skipped_lines": 0,
            "runs": [{
                "gpu": "RTX",
                "backend": "wddm",
                "start": EPOCH,
                "end": EPOCH + 480,
                "seconds": 480.0,
                "samples": 9,
                "vram_total": 16 * GiB,
                "memory_note": None,
                "metrics": {},
                "processes": [{
                    "host": None,
                    "name": "python",
                    "peak_vram_bytes": mib(256),
                    "peak_graphics_swapped_bytes": None,
                    "samples_seen": 9,
                    "peak_gpu_pct": None,
                }],
            }],
        }
        self.assertEqual(summarize(samples), expected)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            write_jsonl(path, samples)
            code, out, err = cli(["summary", path, "--json"])
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out), expected)

    def test_collapsed_float_timestamps_do_not_look_like_growth(self):
        samples = series(RISE, start=1e20, step=60.0, started=1e20 - 120.0)
        self.assertEqual(len({sample["taken"] for sample in samples}), 1)
        growth = run_growth(samples)
        self.assertEqual(growth["findings"], [])
        self.assertEqual(growth["eligible_segments"], 0)
        self.assertEqual(growth["status"], "insufficient_continuous_measurements")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            write_jsonl(path, samples)
            loaded, skipped = load(path)
            self.assertEqual([sample["taken"] for sample in loaded], [1e20] * 9)
            growth = summarize(loaded, skipped, vram_growth=True)["runs"][0]["vram_growth"]
            self.assertEqual(growth["findings"], [])
            self.assertEqual(growth["status"], "insufficient_continuous_measurements")


if __name__ == "__main__":
    unittest.main()
