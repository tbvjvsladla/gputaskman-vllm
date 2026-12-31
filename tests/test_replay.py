"""Offline replay of a gputaskman record file. No GPU, no sleeps: time is a fake clock."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from textual.widgets import DataTable, Static

from gputaskman.cli import main
from gputaskman.replay import (FIXED_INTERVAL, Playback, RecordingError, _timed, describe, load_recording,
                               peak_memory_index, process_rows)

GiB = 1 << 30


def snap(taken=1.0, gpu="NVIDIA RTX 4090", processes=None, **extra) -> dict:
    data = {
        "taken": taken, "gpu": gpu, "driver": "560.00", "cuda": "12.6", "backend": "wddm",
        "adapter": {"luid": 7, "name": gpu, "vendor_id": 0x10DE, "dedicated_vram": 24 * GiB,
                    "shared_system": 0, "software": False, "pci_address": [1, 0, 0],
                    "device_instance_id": "", "identity_status": ""},
        "vram_total": 24 * GiB, "vram_used": 12 * GiB, "shared_used": GiB, "attributed": 10 * GiB,
        "device": {"util_gpu": 78.0, "util_mem": 40.0, "temp": 64.0, "power_w": 285.0,
                   "power_limit_w": 320.0, "pci_bus": "00000000:01:00.0"},
        "processes": [proc()] if processes is None else processes,
    }
    data.update(extra)
    return data


def proc(pid=10, name="python.exe", vram=8 * GiB, **extra) -> dict:
    data = {"pid": pid, "host": None, "name": name, "kind": "LLM", "vram_attributed": True,
            "vram_inferred_bytes": None, "vram_inferred_by": None, "vram_bytes": vram,
            "shared_bytes": 0, "gpu_pct": 12.0}
    data.update(extra)
    return data


def write(path: str, records, tail: str = "") -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
        if tail:
            handle.write(tail)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class LoadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "session.jsonl")

    def test_a_valid_recording_keeps_the_recorded_values(self):
        write(self.path, [snap(1.0), snap(2.5, processes=[proc(20, "ollama.exe", 2 * GiB)])])
        with load_recording(self.path) as recording:
            self.assertEqual(recording.count, 2)
            self.assertTrue(recording.timed)
            self.assertEqual(recording.taken, [1.0, 2.5])
            self.assertEqual(recording.snapshot(1)["processes"][0]["name"], "ollama.exe")
            self.assertEqual(recording.snapshot(1)["vram_used"], 12 * GiB)
            again = recording.snapshot(1)
            self.assertIsNot(recording.snapshot(1), again)  # parsed when asked, not cached copies
        os.remove(self.path)  # the handle is closed, including on Windows

    def test_ctrl_c_while_the_file_is_indexed_closes_the_handle(self):
        write(self.path, [snap(1.0), snap(2.0)])
        opened = []
        builtin = open

        def tracking(*args, **kwargs):
            handle = builtin(*args, **kwargs)
            opened.append(handle)
            return handle

        with patch("builtins.open", tracking), patch("gputaskman.replay._binary_lines", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                load_recording(self.path)
        self.assertTrue(opened[-1].closed)

    def test_a_real_json_snapshot_round_trips(self):
        from gputaskman.collector import ProcRow, Snapshot
        from gputaskman.dxgi import Adapter
        from gputaskman.pdh import ProcGpu
        from gputaskman.procinfo import ProcDetail
        from gputaskman.report import to_json_dict

        row = ProcRow(10, "llama-server.exe", "LLM", ProcGpu(dedicated=8 * GiB), ProcDetail(10, "llama-server.exe"))
        adapter = Adapter(7, "NVIDIA RTX 4090", 0x10DE, 24 * GiB, 0, False)
        recorded = to_json_dict(Snapshot(taken=1.5, adapter=adapter, adapters=[adapter], nv=None, driver="560",
                                         cuda="12.6", vram_total=24 * GiB, vram_used=8 * GiB, shared_used=0,
                                         procs=[row]))
        write(self.path, [recorded])
        with load_recording(self.path) as recording:
            self.assertEqual(recording.snapshot(0)["processes"][0]["vram_bytes"], 8 * GiB)
            self.assertIsNone(recording.snapshot(0)["device"])

    def test_missing_and_empty_files_are_errors(self):
        with self.assertRaises(RecordingError) as missing:
            load_recording(os.path.join(self.dir.name, "missing.jsonl"))
        self.assertIn("cannot read", str(missing.exception))
        open(self.path, "wb").close()
        with self.assertRaises(RecordingError) as empty:
            load_recording(self.path)
        self.assertIn("empty", str(empty.exception))

    def test_invalid_json_and_a_truncated_tail(self):
        write(self.path, [], tail="{not json")
        with self.assertRaises(RecordingError) as bad:
            load_recording(self.path)
        self.assertIn("no complete", str(bad.exception))
        write(self.path, [snap(1.0), snap(2.0)], tail='{"taken":3')
        with load_recording(self.path) as recording:
            self.assertEqual(recording.count, 2)
            self.assertTrue(any("trailing incomplete" in warning for warning in recording.warnings))
            self.assertEqual(recording.snapshot(1)["taken"], 2.0)

    def test_a_bad_line_between_valid_ones_is_reported_and_not_a_frame(self):
        write(self.path, [snap(1.0)], tail="{bad\n")
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(snap(3.0, gpu="Other GPU", processes=[proc(9, "chrome.exe")])) + "\n")
            # the third object needs its own luid or the gpu count stays 1
        raw = json.dumps(snap(3.0))
        # rewrite cleanly: valid, broken, valid with a different gpu
        other = snap(3.0, gpu="AMD Radeon", processes=[proc(9, "chrome.exe")])
        other["adapter"] = dict(other["adapter"], luid=99, name="AMD Radeon", vendor_id=0x1002)
        write(self.path, [], tail=json.dumps(snap(1.0)) + "\n{bad\n" + json.dumps(other) + "\n")
        with load_recording(self.path) as recording:
            self.assertEqual(recording.count, 2)
            self.assertEqual(recording.gpu_count, 2)
            self.assertTrue(any("skipped line 2" in warning for warning in recording.warnings))
            self.assertEqual(recording.snapshot(1)["processes"][0]["name"], "chrome.exe")
            self.assertNotIn("{bad", json.dumps(recording.snapshot(0)))
        del raw

    def test_utf16_and_a_long_file_do_not_keep_every_object(self):
        text = json.dumps(snap(1.0)) + "\n" + json.dumps(snap(2.0)) + "\n"
        with open(self.path, "wb") as handle:
            handle.write(text.encode("utf-16"))
        with load_recording(self.path) as recording:
            self.assertEqual(recording.count, 2)
            self.assertEqual(recording.taken, [1.0, 2.0])
        records = [snap(float(i), processes=[proc(i, f"p{i}.exe", GiB)]) for i in range(1, 1001)]
        write(self.path, records)
        with load_recording(self.path) as recording:
            self.assertEqual(recording.count, 1000)
            self.assertEqual(recording.snapshot(0)["processes"][0]["name"], "p1.exe")
            self.assertEqual(recording.snapshot(999)["processes"][0]["name"], "p1000.exe")
            self.assertIsNotNone(recording._file)
            self.assertIsNone(recording._texts)  # UTF-8 stays on disk

    def test_utf16_keeps_characters_whose_code_units_contain_a_newline_byte(self):
        # U+0A41 is 41 0A and U+0100 is 00 01 in UTF-16LE: a byte search finds "\n\x00" mid-character.
        first = snap(1.0, processes=[proc(name="\u0a41\u0100.exe")])
        text = json.dumps(first, ensure_ascii=False) + "\r\n" + json.dumps(snap(2.0)) + "\r\n"
        with open(self.path, "wb") as handle:
            handle.write(b"\xff\xfe" + text.encode("utf-16-le") + b"\x00\xd8")  # ends in a cut-off unit
        with load_recording(self.path) as recording:
            self.assertEqual(recording.count, 2)
            self.assertEqual(recording.snapshot(0)["processes"][0]["name"], "\u0a41\u0100.exe")
            self.assertEqual(recording.snapshot(1)["taken"], 2.0)
            self.assertTrue(any("trailing incomplete" in warning for warning in recording.warnings))

    def test_huge_numbers_and_deep_nesting_are_skipped_or_unavailable(self):
        huge = "9" * 400
        lines = [json.dumps(snap(1.0)).replace('"taken": 1.0', f'"taken": {huge}'),
                 '{"processes": [], "x": ' + "[" * 150 + "]" * 150 + "}",  # parses everywhere; over MAX_DEPTH
                 '{"processes": [], "x": ' + "[" * 1100 + "]" * 1100 + "}",  # may hit the recursion limit
                 json.dumps(snap(2.0)).replace(f'"vram_used": {12 * GiB}', f'"vram_used": {huge}'),
                 json.dumps(snap(3.0))]
        write(self.path, [], tail="\n".join(lines) + "\n")
        with load_recording(self.path) as recording:
            self.assertEqual(recording.count, 3)
            self.assertFalse(recording.timed)  # the huge taken is not a time
            for number in (2, 3):
                self.assertIn(f"skipped line {number}: nested too deeply to be a snapshot", recording.warnings)
            body = recording.snapshot(1)
            text = describe(recording, Playback(3, recording.taken, timed=False), body)
            self.assertIn("Memory: N/A / 24.00 GB", text)


class PlaybackTests(unittest.TestCase):
    def play(self, taken=(0.0, 4.0, 5.0), timed=True) -> Playback:
        return Playback(len(taken), list(taken), timed=timed, clock=self.clock)

    def setUp(self) -> None:
        self.clock = Clock()

    def test_steps_and_ends(self):
        play = self.play()
        self.assertEqual(play.index, 0)
        self.assertFalse(play.playing)
        play.step(1)
        play.step(1)
        self.assertEqual(play.index, 2)
        play.step(1)
        self.assertEqual(play.index, 2)
        play.step(-1)
        self.assertEqual(play.index, 1)
        play.first()
        self.assertEqual(play.index, 0)
        play.last()
        self.assertEqual(play.index, 2)
        self.assertFalse(play.playing)

    def test_play_pause_speed_and_stop_at_the_end(self):
        play = self.play()
        play.toggle()
        self.assertTrue(play.playing)
        self.assertEqual(play.delay(), 4.0)
        self.clock.now = 1.0
        play.faster()  # 2x, 3s of the recorded gap left
        self.assertEqual(play.speed, 2.0)
        self.assertEqual(play.delay(), 1.5)
        play.toggle()
        self.assertFalse(play.playing)
        self.assertIsNone(play.delay())
        play.toggle()
        play.faster()
        play.faster()
        play.faster()  # stays at 4x
        self.assertEqual(play.speed, 4.0)
        play.slower()
        play.slower()
        play.slower()
        play.slower()
        self.assertEqual(play.speed, 0.5)
        play.restart()
        self.assertEqual(play.index, 0)
        self.assertTrue(play.playing)
        self.assertTrue(play.advance())
        self.assertTrue(play.advance())
        self.assertEqual(play.index, 2)
        self.assertFalse(play.playing)
        self.assertFalse(play.advance())
        play.toggle()  # already at the end: do not loop
        self.assertFalse(play.playing)
        self.assertEqual(play.index, 2)

    def test_home_keeps_playing_and_a_fixed_interval_is_not_recorded_time(self):
        play = self.play()
        play.toggle()
        play.step(1)
        self.assertTrue(play.playing)
        play.first()
        self.assertEqual(play.index, 0)
        self.assertTrue(play.playing)
        untimed = Playback(3, [None, 5.0, 4.0], timed=False, clock=self.clock)
        untimed.toggle()
        self.assertEqual(untimed.gap(), FIXED_INTERVAL)
        self.assertEqual(untimed.delay(), FIXED_INTERVAL)
        untimed.faster()
        self.assertEqual(untimed.delay(), FIXED_INTERVAL / 2)
        self.assertIn("not recorded time", describe(
            _recording_view(untimed, timed=False), untimed, snap(taken=None, processes=[])))

    def test_one_snapshot_stays_paused(self):
        play = Playback(1, [1.0], timed=False, clock=self.clock)
        play.toggle()
        play.restart()
        self.assertFalse(play.playing)
        self.assertIsNone(play.delay())

    def test_timed_playback_rejects_nonfinite_and_boolean_timestamps(self):
        for bad in (float("nan"), float("inf"), float("-inf"), True, False, 10**400):
            for taken in ([bad, 2.0], [-1.0, bad]):
                with self.subTest(taken=taken):
                    with self.assertRaises(ValueError):
                        Playback(2, taken, timed=True, clock=self.clock)
                    self.assertFalse(_timed(taken))


class PeakTests(unittest.TestCase):
    def test_a_tie_uses_the_earliest_frame_and_ignores_other_memory(self):
        frames = [snap(0, vram_used=4 * GiB, processes=[proc(name="first")]),
                  snap(1, vram_used=GiB, shared_used=20 * GiB, processes=[proc(name="busy", vram=20 * GiB)],
                       device={"util_gpu": 99.0}),
                  snap(2, vram_used=4 * GiB, processes=[proc(name="later")])]
        self.assertEqual(peak_memory_index(frames, 2), 0)

    def test_missing_readings_are_skipped_and_a_recorded_zero_counts(self):
        frames = [snap(0, vram_used=None, shared_used=9 * GiB, processes=[proc(vram=9 * GiB)]),
                  snap(1, vram_used=True), snap(2, vram_used="8"), snap(3, vram_used=float("nan")),
                  snap(4, vram_used=float("inf")), snap(5, vram_used=10**400),
                  snap(6, vram_used=0, processes=[proc(name="zero")])]
        self.assertEqual(peak_memory_index(frames, 0), 6)

    def test_a_later_run_with_a_higher_peak_is_not_used(self):
        # summary's gap: 500 starts a second run.
        frames = [snap(0, vram_used=GiB, processes=[proc(name="low")]),
                  snap(1, vram_used=2 * GiB, processes=[proc(name="peak")]),
                  snap(2, vram_used=GiB), snap(3, vram_used=GiB),
                  snap(500, vram_used=8 * GiB, processes=[proc(name="other")]),
                  snap(501, vram_used=GiB), snap(502, vram_used=GiB)]
        self.assertEqual(peak_memory_index(frames, 0), 1)
        self.assertEqual(peak_memory_index(frames, 4), 4)

    def test_no_reading_has_no_frame(self):
        frames = [snap(0, vram_used=None), snap(1, vram_used=float("nan"))]
        self.assertIsNone(peak_memory_index(frames, 1))

    def test_loaded_frames_keep_what_the_search_needs(self):
        other = dict(snap()["adapter"], vendor_id=0x1002)
        records = [snap(0, vram_used=GiB), snap(1, vram_used=2 * GiB), snap(2, vram_used=9 * GiB, adapter=other)]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "r.jsonl")
            write(path, records)
            with load_recording(path) as recording:
                self.assertEqual(peak_memory_index(recording.frames, 0), 1)
                self.assertEqual(peak_memory_index(recording.frames, 2), 2)


class DisplayTests(unittest.TestCase):
    def test_missing_metrics_stay_unavailable_and_zero_stays_zero(self):
        body = snap(processes=[proc(vram=None, gpu_pct=None, shared_bytes=None)])
        body["processes"][0]["vram_bytes"] = None
        for key in ("vram_used", "vram_total", "shared_used", "attributed", "device"):
            body[key] = None
        text = describe(_view(), Playback(1, [1.0], timed=False), body)
        self.assertIn("Memory: N/A / N/A   attributed n/a   shared n/a", text)
        self.assertIn("Utilisation: N/A", text)
        self.assertIn("Temperature: N/A", text)
        self.assertIn("Power: N/A", text)
        self.assertNotIn("0 MB", text)
        rows, _notes = process_rows(body)
        self.assertEqual(rows[0][3], "n/a")
        self.assertEqual(rows[0][6], "n/a")
        measured_zero = snap(processes=[proc(vram=0, gpu_pct=0)])
        measured_zero["vram_used"] = 0
        zero_text = describe(_view(), Playback(1, [1.0], timed=False), measured_zero)
        self.assertIn("Memory: 0 MB / 24.00 GB", zero_text)
        self.assertEqual(process_rows(measured_zero)[0][0][6], "0")

    def test_shared_is_blank_only_when_the_row_has_no_shared_counter(self):
        self.assertEqual(process_rows(snap(processes=[proc(shared_bytes=None)]))[0][0][4], "n/a")
        self.assertEqual(process_rows(snap(processes=[proc(shared_bytes=0)]))[0][0][4], "0 MB")
        linux = snap(backend="nvml", processes=[proc(shared_bytes=None)])
        self.assertEqual(process_rows(linux)[0][0][4], "")
        windows = snap(backend="wsl", processes=[proc(shared_bytes=None, host="windows")])
        self.assertEqual(process_rows(windows)[0][0][4], "n/a")

    def test_paged_is_footprint_swapped_on_metal_and_blank_elsewhere(self):
        blank = process_rows(snap(processes=[proc()]))[0][0][5]
        self.assertEqual(blank, "")
        measured = snap(backend="metal", processes=[proc(graphics_swapped_bytes=0)])
        self.assertEqual(process_rows(measured)[0][0][5], "0 MB")
        missing = snap(backend="metal", processes=[proc(graphics_swapped_bytes=None)])
        self.assertEqual(process_rows(missing)[0][0][5], "n/a")
        compressed = snap(backend="metal", processes=[proc(graphics_swapped_bytes=2 * GiB, vram=GiB)])
        row = process_rows(compressed)[0][0]
        self.assertEqual(row[3], "1.00 GB")
        self.assertEqual(row[5], "2.00 GB")

    def test_inferred_bytes_are_marked_and_not_added_to_the_device_total(self):
        inferred = proc(name="wsl-python", vram=None, vram_attributed=False, vram_inferred_bytes=3 * GiB,
                        vram_inferred_by="order")
        body = snap(processes=[inferred])
        body["attributed"] = None
        text = describe(_view(), Playback(1, [1.0], timed=False), body)
        self.assertIn("attributed n/a", text)
        self.assertIn("12.00 GB / 24.00 GB", text)
        self.assertNotIn("15.00 GB", text)
        self.assertEqual(process_rows(body)[0][0][3], "3.00 GB?")
        self.assertIn("inferred", process_rows(body)[0][0][7])
        unmarked = proc(name="plain", vram=None, vram_attributed=False, vram_inferred_bytes=GiB, vram_inferred_by=None)
        cells = process_rows(snap(processes=[unmarked]))[0][0]
        self.assertEqual(cells[3], "1.00 GB")
        self.assertNotIn("?", cells[3])
        self.assertIn("inferred", cells[7])
        agreed = proc(name="agreed", vram=None, vram_attributed=False, vram_inferred_bytes=GiB,
                      vram_inferred_by="consistent")
        self.assertTrue(process_rows(snap(processes=[agreed]))[0][0][3].endswith("*"))

    def test_mapped_estimate_is_marked_and_not_added_to_the_device_total(self):
        holder = proc(name="niri", vram=None, vram_attributed=False, vram_mapped_estimate_bytes=3 * GiB,
                      vram_unattributed_reason="no_fdinfo")
        body = snap(backend="drm", processes=[holder])
        body["attributed"] = None
        self.assertEqual(process_rows(body)[0][0][3], "~3.00 GB")
        text = describe(_view(), Playback(1, [1.0], timed=False), body)
        self.assertIn("~ estimate", text)
        self.assertIn("attributed n/a", text)
        self.assertNotIn("15.00 GB", text)
        measured = proc(vram=GiB, vram_mapped_estimate_bytes=3 * GiB)  # a measurement wins over the estimate
        self.assertEqual(process_rows(snap(processes=[measured]))[0][0][3], "1.00 GB")

    def test_windows_fallback_values_remain_labeled_in_replay(self):
        row = proc(vram=None, vram_attributed=False, shared_bytes=None,
                   wddm_dedicated_usage_bytes=512 * (1 << 20), wddm_shared_usage_bytes=0)
        cells = process_rows(snap(processes=[row]))[0][0]
        self.assertEqual(cells[3:5], ("n/a", "n/a"))
        self.assertIn("Dedicated Usage 512 MB", cells[7])
        self.assertIn("Shared Usage 0 MB", cells[7])
        self.assertIn("may overlap; not attributed", cells[7])

    def test_an_attributed_row_with_an_inferred_owner_keeps_its_mark(self):
        host_pid = proc(vram=GiB, vram_attributed=True, vram_inferred_by="consistent")
        cells = process_rows(snap(processes=[host_pid]))[0][0]
        self.assertEqual(cells[3], "1.00 GB*")
        self.assertIn("inferred", cells[7])
        self.assertIn("* matched", describe(_view(), Playback(1, [1.0], timed=False), snap(processes=[host_pid])))

    def test_unresolved_nvml_host_pid_keeps_its_namespace_label(self):
        host_pid = proc(pid=9000, name="(unresolved host PID)", host="nvml", vram=3 * GiB)
        cells = process_rows(snap(backend="nvml", processes=[host_pid]))[0][0]
        self.assertEqual(cells[0], "H:9000")
        self.assertEqual(cells[3], "3.00 GB")

    def test_malformed_inferred_by_renders_unmarked(self):
        for by in (["order"], {"a": 1}, 3, "other"):
            row = proc(vram=None, vram_attributed=False, vram_inferred_bytes=1, vram_inferred_by=by)
            body = snap(processes=[row])
            self.assertEqual(process_rows(body)[0][0][3], "0 MB")
            describe(_view(), Playback(1, [1.0], timed=False), body)

    def test_pci_domain_without_device_telemetry(self):
        for adapter, expected in (
            ({"pci_domain": 9, "pci_address": [6, 0, 0]}, "00000009:06:00.0"),
            ({"pci_address": [0x906, 0, 0]}, "00000009:06:00.0"),  # older Windows recording
            ({"pci_domain": 0, "pci_address": [6, 0, 0]}, "06:00.0"),
            ({"pci_address": [6, 0, 0]}, "06:00.0"),
        ):
            with self.subTest(adapter=adapter):
                body = snap(device=None, adapter=adapter)
                self.assertIn("PCI " + expected, describe(_view(), Playback(1, [1.0], timed=False), body))

    def test_processes_and_gpus_follow_the_snapshot(self):
        first = snap(1.0, processes=[proc(1, "python.exe", 9 * GiB), proc(2, "ollama.exe", 2 * GiB)])
        second = snap(2.0, gpu="AMD Radeon", processes=[proc(3, "chrome.exe", GiB // 2)])
        second["adapter"] = dict(second["adapter"], luid=99, name="AMD Radeon", vendor_id=0x1002)
        second["vram_used"] = None
        second["device"] = {"temp": None, "power_w": None, "util_gpu": None}
        recording = _view(count=2, taken=[1.0, 2.0], gpus=2)
        play = Playback(2, [1.0, 2.0], timed=True)
        self.assertEqual([row[1] for row in process_rows(first)[0]], ["python.exe", "ollama.exe"])
        self.assertIn("NVIDIA RTX 4090", describe(recording, play, first))
        self.assertIn("GPUs in this file: 2", describe(recording, play, first))
        play.step(1)
        later = describe(recording, play, second)
        self.assertEqual([row[1] for row in process_rows(second)[0]], ["chrome.exe"])
        self.assertIn("AMD Radeon", later)
        self.assertIn("Utilisation: N/A", later)
        self.assertIn("PAUSED (end)", later)

    def test_a_recorded_line_shows_the_sample_not_a_sum_of_rows(self):
        body = snap(processes=[proc(vram=9 * GiB), proc(vram=GiB, name="ollama.exe")])
        text = describe(_view(), Playback(1, [1.0], timed=False), body)
        self.assertIn("Snapshot: 1 / 1", text)
        self.assertIn("Status: PAUSED", text)
        self.assertIn("Speed: 1.0x", text)
        self.assertIn("Timing: one snapshot", text)
        self.assertIn("] 100.0%", text)
        self.assertIn("Memory: 12.00 GB / 24.00 GB   attributed 10.00 GB", text)
        self.assertIn("Utilisation: 78.0%", text)
        self.assertIn("Temperature: 64.0°C", text)
        self.assertIn("Power: 285/320 W", text)
        self.assertIn("unix (", text)
        self.assertIn("on this computer)", text)
        self.assertNotIn("NVIDIA  NVIDIA", text)
        names = [row[1] for row in process_rows(body)[0]]
        self.assertEqual(names, ["python.exe", "ollama.exe"])


class BaselineComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "spike.jsonl")

    def frame(self, taken, device, steady, worker, **extra) -> dict:
        return snap(float(taken), vram_used=device * GiB, attributed=(steady + worker) * GiB,
                    processes=[proc(1, "steady", steady * GiB, started_at=1.0),
                               proc(2, "worker", worker * GiB, started_at=1.0)], **extra)

    def open(self, frames=None):
        from gputaskman import replay

        if frames is None:
            frames = [self.frame(2, 11, 9, 1), self.frame(3, 15, 9, 5), self.frame(4, 12, 9, 2)]
        write(self.path, frames)
        recording = load_recording(self.path)
        self.addCleanup(recording.close)
        playback = Playback(recording.count, recording.taken, timed=recording.timed, clock=Clock())
        return recording, playback, replay.BaselineComparison(recording, playback)

    def test_peak_and_following_frames_compare_with_the_pinned_baseline(self):
        from gputaskman import diff

        recording, playback, baseline = self.open()
        self.assertIsNone(baseline.compare())
        baseline.pin()
        peak = peak_memory_index(recording.frames, playback.index)
        self.assertEqual(peak, 1)
        playback.pause_at(peak)
        first, second, third = [recording.snapshot(i) for i in range(3)]
        self.assertEqual([s["vram_used"] for s in (first, second, third)], [11 * GiB, 15 * GiB, 12 * GiB])

        with patch("gputaskman.replay.diff.diff", wraps=diff.diff) as compare:
            result = baseline.compare()
            compare.assert_called_once_with(first, second)
        self.assertEqual(result["device"]["vram_used"],
                         {"before": 11 * GiB, "after": 15 * GiB, "delta": 4 * GiB})
        self.assertEqual(result["device"]["unattributed"], {"before": GiB, "after": GiB, "delta": 0})
        self.assertEqual([(p["name"], p["measured"]["vram_bytes"]) for p in result["processes"]], [
            ("worker", {"before": GiB, "after": 5 * GiB, "delta": 4 * GiB}),
            ("steady", {"before": 9 * GiB, "after": 9 * GiB, "delta": 0}),
        ])

        playback.step(1)
        result = baseline.compare()
        self.assertEqual(baseline.index, 0)
        self.assertEqual(result["device"]["vram_used"]["delta"], GiB)
        self.assertEqual([p["measured"]["vram_bytes"]["delta"] for p in result["processes"]], [GiB, 0])

        playback.step(-1)
        playback.step(-1)
        self.assertEqual([p["measured"]["vram_bytes"]["delta"] for p in baseline.compare()["processes"]], [0, 0])
        self.assertEqual([recording.snapshot(i) for i in range(3)], [first, second, third])

    def test_repinning_a_later_frame_keeps_current_minus_baseline_direction(self):
        _, playback, baseline = self.open()
        playback.last()
        baseline.pin()
        playback.first()
        result = baseline.compare()
        self.assertEqual(result["device"]["vram_used"]["delta"], -GiB)
        self.assertEqual({p["name"]: p["measured"]["vram_bytes"]["delta"] for p in result["processes"]},
                         {"steady": 0, "worker": -GiB})

    def test_largest_absolute_measured_changes_come_first_and_unknown_readings_stay_unknown(self):
        before = snap(1.0, processes=[
            proc(1, "shrinking", 10 * GiB),
            proc(2, "inferred", None, vram_attributed=False, vram_inferred_bytes=GiB),
            proc(3, "small-growth", 0),
            proc(4, "large-growth", GiB),
            proc(5, "gone", 8 * GiB),
        ])
        after = snap(2.0, vram_used=None, processes=[
            proc(1, "shrinking", 2 * GiB),
            proc(2, "inferred", None, vram_attributed=False, vram_inferred_bytes=12 * GiB),
            proc(3, "small-growth", GiB),
            proc(4, "large-growth", 5 * GiB),
            proc(6, "new", 9 * GiB),
        ])
        _, playback, baseline = self.open([before, after])
        baseline.pin()
        playback.step(1)
        result = baseline.compare()
        self.assertIsNone(result["device"]["vram_used"]["delta"])
        processes = result["processes"]
        self.assertEqual([(p["name"], p["match"], p["measured"]["vram_bytes"]["delta"]) for p in processes],
                         [("new", "new", None), ("shrinking", "pid", -8 * GiB), ("gone", "gone", None),
                          ("large-growth", "pid", 4 * GiB), ("small-growth", "pid", GiB), ("inferred", "pid", None)])
        inferred = next(p for p in processes if p["name"] == "inferred")
        self.assertEqual(inferred["inferred"]["vram_inferred_bytes"]["delta"], 11 * GiB)

    def test_large_decrease_ranks_first_and_equal_changes_keep_diff_order(self):
        from gputaskman import diff

        before = snap(1.0, processes=[
            proc(1, "steady", 3 * GiB),
            proc(2, "growth", GiB),
            proc(3, "decrease", 5 * GiB),
            proc(4, "large-decrease", 9 * GiB),
            proc(5, "zero", 0),
        ])
        after = snap(2.0, processes=[
            proc(6, "new", 12 * GiB),
            proc(5, "zero", 0),
            proc(4, "large-decrease", 2 * GiB),
            proc(3, "decrease", GiB),
            proc(2, "growth", 5 * GiB),
            proc(1, "steady", 3 * GiB),
        ])
        _, playback, baseline = self.open([before, after])
        baseline.pin()
        playback.step(1)
        result = baseline.compare()
        expected = [("new", None), ("large-decrease", -7 * GiB), ("decrease", -4 * GiB), ("growth", 4 * GiB),
                    ("zero", 0), ("steady", 0)]
        self.assertEqual([(p["name"], p["measured"]["vram_bytes"]["delta"]) for p in result["processes"]], expected)
        original = {p["name"]: p for p in diff.diff(before, after)["processes"]}
        self.assertEqual({p["name"]: p for p in result["processes"]}, original)
        self.assertEqual(baseline.compare(), result)

    def test_comparison_requires_a_process_list_like_the_diff_loader(self):
        for side in (0, 1):
            for value in (None, {}, "abc", 3, "missing"):
                with self.subTest(side=side, value=value):
                    frames = [self.frame(2, 11, 9, 1), self.frame(3, 15, 9, 5)]
                    if value == "missing":
                        frames[side].pop("processes")
                    else:
                        frames[side]["processes"] = value
                    recording, playback, baseline = self.open()
                    baseline.pin()
                    playback.step(1)
                    with patch.object(recording, "snapshot", side_effect=lambda i: frames[i]):
                        with self.assertRaisesRegex(ValueError, f"snapshot {side + 1} is not a gputaskman --json snapshot"):
                            baseline.compare()
                    self.assertEqual(baseline.index, 0)
                    self.assertEqual(baseline.compare()["processes"][0]["measured"]["vram_bytes"]["delta"], 4 * GiB)

    def test_conflicting_adapter_is_refused_and_weak_match_keeps_its_warning(self):
        conflict = self.frame(3, 15, 9, 5)
        conflict["adapter"] = dict(conflict["adapter"], pci_address=[2, 0, 0])
        conflict["device"] = None
        weak = self.frame(4, 12, 9, 2, adapter=None)
        weak["device"] = None
        _, playback, baseline = self.open([self.frame(2, 11, 9, 1), conflict, weak])
        baseline.pin()
        playback.step(1)
        with self.assertRaisesRegex(ValueError, "different adapters"):
            baseline.compare()
        self.assertEqual(baseline.index, 0)
        playback.step(1)
        result = baseline.compare()
        self.assertEqual(result["adapter_check"], "name-only")
        self.assertTrue(result["adapter_note"])


class UiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "session.jsonl")
        write(self.path, [snap(0.0, processes=[proc(1, "python.exe")]),
                          snap(1000.0, processes=[proc(2, "ollama.exe")]),
                          snap(2000.0, processes=[proc(3, "chrome.exe")])])

    def text(self, app) -> str:
        content = app.query_one("#replay", Static).content
        return content.plain if hasattr(content, "plain") else str(content)

    async def test_keys_move_and_play_stops_on_the_last_snapshot(self):
        from gputaskman.replay import ReplayApp

        app = ReplayApp(load_recording(self.path))
        self.addCleanup(app.recording.close)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            self.assertIn("Snapshot: 1 / 3", self.text(app))
            self.assertIn("PAUSED", self.text(app))
            self.assertIn("1.0x", self.text(app))
            self.assertIn("recorded timestamps", self.text(app))
            await pilot.press("right")
            await pilot.pause()
            self.assertIn("Snapshot: 2 / 3", self.text(app))
            self.assertEqual(app.query_one("#procs", DataTable).get_cell("0", "Process").plain, "ollama.exe")
            await pilot.press("left")
            await pilot.pause()
            self.assertIn("Snapshot: 1 / 3", self.text(app))
            await pilot.press("end")
            await pilot.pause()
            self.assertIn("Snapshot: 3 / 3", self.text(app))
            self.assertIn("PAUSED (end)", self.text(app))
            await pilot.press("home")
            await pilot.press("plus")
            await pilot.pause()
            self.assertEqual(app.playback.speed, 2.0)
            self.assertIn("Snapshot: 1 / 3", self.text(app))
            await pilot.press("minus")
            await pilot.pause()
            self.assertEqual(app.playback.speed, 1.0)
            await pilot.press("space")
            await pilot.pause()
            self.assertTrue(app.playback.playing)
            self.assertAlmostEqual(app.scheduled_delay, 1000.0)
            app._tick()
            await pilot.pause()
            self.assertEqual(app.playback.index, 1)
            app._tick()
            await pilot.pause()
            self.assertEqual(app.playback.index, 2)
            self.assertFalse(app.playback.playing)
            app._tick()
            self.assertEqual(app.playback.index, 2)
            await pilot.press("r")
            await pilot.pause()
            self.assertEqual(app.playback.index, 0)
            self.assertTrue(app.playback.playing)
            await pilot.resize_terminal(70, 20)
            await pilot.pause()
            self.assertIn("Snapshot: 1 / 3", self.text(app))

    async def test_a_wait_already_used_up_still_advances(self):
        import asyncio
        import time

        from gputaskman.replay import ReplayApp

        write(self.path, [snap(0.0), snap(100.0)])
        app = ReplayApp(load_recording(self.path))
        self.addCleanup(app.recording.close)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("space")
            await pilot.pause()
            app.playback._clock = lambda: time.monotonic() + 1000.0  # a render slower than the recorded gap
            app.action_faster()  # re-arms with no wait left
            self.assertEqual(app.scheduled_delay, 0.0)
            for _ in range(20):
                await asyncio.sleep(0.01)
                if app.playback.index == 1:
                    break
            await pilot.pause()
            self.assertEqual(app.playback.index, 1)
            self.assertIn("PAUSED (end)", self.text(app))

    async def test_a_snapshot_that_cannot_be_drawn_does_not_end_the_replay(self):
        from gputaskman.replay import ReplayApp

        app = ReplayApp(load_recording(self.path))
        self.addCleanup(app.recording.close)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            with patch("gputaskman.replay.describe", side_effect=RecursionError("too deep")):
                await pilot.press("right")
                await pilot.pause()
                self.assertIn("Cannot show snapshot 2: too deep", self.text(app))
            await pilot.press("right")
            await pilot.pause()
            self.assertIn("Snapshot: 3 / 3", self.text(app))

    async def test_replay_never_samples_the_gpu(self):
        from gputaskman.replay import ReplayApp

        banned = patch.multiple(
            "gputaskman.collector",
            Collector=unittest.mock.Mock(side_effect=AssertionError("collector")),
            enumerate_adapters=unittest.mock.Mock(side_effect=AssertionError("discover")),
        )
        others = [
            patch("gputaskman.dxgi.enumerate_adapters", side_effect=AssertionError("dxgi")),
            patch("gputaskman.nvml.Nvml", side_effect=AssertionError("nvml")),
            patch("gputaskman.record.source", side_effect=AssertionError("record")),
            patch("gputaskman.host.HostSampler", side_effect=AssertionError("host")),
            patch("gputaskman.pdh.GpuCounters", side_effect=AssertionError("pdh")),
        ]
        with banned, others[0], others[1], others[2], others[3], others[4]:
            recording = load_recording(self.path)
            app = ReplayApp(recording)
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                await pilot.press("space", "right")
                app._tick()
                self.assertIn("Snapshot:", self.text(app))
            recording.close()

    async def test_p_jumps_to_peak_gpu_memory_and_space_resumes_there(self):
        from gputaskman.replay import ReplayApp

        write(self.path, [snap(0.0, vram_used=GiB, processes=[proc(1, "first")]),
                          snap(1.0, vram_used=5 * GiB, processes=[proc(2, "peak")]),
                          snap(2.0, vram_used=2 * GiB, processes=[proc(3, "later")])])
        app = ReplayApp(load_recording(self.path))
        self.addCleanup(app.recording.close)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            await pilot.press("p")
            await pilot.pause()
            self.assertEqual(app.playback.index, 1)
            self.assertFalse(app.playback.playing)
            self.assertIn("Snapshot: 2 / 3", self.text(app))
            self.assertIn("PAUSED", self.text(app))
            self.assertEqual(app.query_one("#procs", DataTable).get_cell("0", "Process").plain, "peak")
            await pilot.press("space")
            await pilot.pause()
            self.assertTrue(app.playback.playing)
            self.assertEqual(app.playback.index, 1)
            self.assertAlmostEqual(app.scheduled_delay, 1.0)

    async def test_p_while_playing_pauses_on_the_peak_frame(self):
        from gputaskman.replay import ReplayApp

        write(self.path, [snap(0.0, vram_used=GiB, processes=[proc(1, "first")]),
                          snap(10.0, vram_used=5 * GiB, processes=[proc(2, "peak")]),
                          snap(20.0, vram_used=2 * GiB, processes=[proc(3, "later")])])
        app = ReplayApp(load_recording(self.path))
        self.addCleanup(app.recording.close)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()
            self.assertTrue(app.playback.playing)
            await pilot.press("p")
            await pilot.pause()
            self.assertEqual(app.playback.index, 1)
            self.assertFalse(app.playback.playing)
            self.assertEqual(app.query_one("#procs", DataTable).get_cell("0", "Process").plain, "peak")
            await pilot.pause()
            self.assertEqual(app.playback.index, 1)

    async def test_p_with_no_gpu_memory_reading_stays_put(self):
        from gputaskman.replay import ReplayApp

        write(self.path, [snap(0.0, vram_used=None, processes=[proc(1, "first")]),
                          snap(1.0, vram_used=float("nan"), processes=[proc(2, "second")])])
        app = ReplayApp(load_recording(self.path))
        self.addCleanup(app.recording.close)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()
            self.assertTrue(app.playback.playing)
            self.assertEqual(app.playback.index, 0)
            await pilot.press("p")
            await pilot.pause()
            self.assertEqual(app.playback.index, 0)
            self.assertTrue(app.playback.playing)
            self.assertIn("No recorded GPU memory in this run.", self.text(app))
            self.assertEqual(app.query_one("#procs", DataTable).get_cell("0", "Process").plain, "first")

    async def test_p_on_a_snapshot_without_a_time_says_so(self):
        from gputaskman.replay import ReplayApp

        write(self.path, [snap(0.0, vram_used=5 * GiB), snap(None, vram_used=10 * GiB),
                          snap(2.0, vram_used=8 * GiB)])
        app = ReplayApp(load_recording(self.path))
        self.addCleanup(app.recording.close)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            await pilot.press("right")
            await pilot.press("p")
            await pilot.pause()
            self.assertEqual(app.playback.index, 1)
            self.assertIn("no recorded time, so it is not part of a run", self.text(app))


class ComparisonUiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "spike.jsonl")

    def frame(self, taken, device, worker, **extra):
        return snap(taken, vram_used=None if device is None else device * GiB,
                    attributed=(9 + worker) * GiB,
                    processes=[proc(1, "steady", 9 * GiB, started_at=1.0),
                               proc(2, "worker", worker * GiB, started_at=1.0)], **extra)

    def app(self, frames=None):
        from gputaskman.replay import ReplayApp

        if frames is None:
            frames = [self.frame(2.0, 11, 1), self.frame(3.0, 15, 5), self.frame(4.0, 12, 2)]
        write(self.path, frames)
        recording = load_recording(self.path)
        self.addCleanup(recording.close)
        return ReplayApp(recording)

    def text(self, app) -> str:
        content = app.query_one("#replay", Static).content
        return content.plain if hasattr(content, "plain") else str(content)

    def rows(self, app) -> list[list[str]]:
        table = app.query_one("#procs", DataTable)
        return [[cell.plain for cell in table.get_row_at(i)] for i in range(table.row_count)]

    async def press(self, pilot, *keys):
        await pilot.press(*keys)
        await pilot.pause()

    async def test_comparison_shortcuts_are_visible_without_scrolling(self):
        shortcut = "b: Pin baseline | d: Compare | c: Clear baseline"

        def assert_visible(app):
            screen = [strip.text for strip in app.screen._compositor.render_strips()]
            self.assertEqual(sum(shortcut in line for line in screen), 1, "\n".join(screen))
            self.assertEqual(app.query_one("#replay", Static).scroll_y, 0)

        for size in ((80, 30), (80, 24), (60, 24), (100, 30)):
            with self.subTest(size=size):
                app = self.app()
                async with app.run_test(size=size) as pilot:
                    await pilot.pause()
                    assert_visible(app)
                    await self.press(pilot, "b")
                    assert_visible(app)
                    await self.press(pilot, "p", "d")
                    self.assertEqual(app.playback.index, 1)
                    self.assertEqual(self.rows(app)[0][0], "worker")
                    self.assertEqual(self.rows(app)[0][-1], "+4.00 GB")
                    assert_visible(app)
                    await self.press(pilot, "right")
                    self.assertEqual(self.rows(app)[0][-1], "+1.00 GB")
                    await self.press(pilot, "left", "d")
                    self.assertIn("Snapshot: 2 / 3", self.text(app))
                    assert_visible(app)
                    await self.press(pilot, "c")
                    self.assertIsNone(app.baseline.index)
                    assert_visible(app)
                    await pilot.resize_terminal(60, 24)
                    await pilot.pause()
                    assert_visible(app)

    async def test_comparison_shows_recorded_collection_reasons_for_both_frames(self):
        keys = ("counter_status", "memory_note", "host_status", "process_status", "wsl_split")
        before = snap(2.0, processes=[], **{key: f"[bold]baseline {key}[/bold]" for key in keys})
        after = snap(3.0, processes=[], **{key: f"[red]current {key}[/red]\x1b" for key in keys})
        before["processes"] = [proc(1, "worker", 5 * GiB)]
        complete = snap(4.0, processes=[proc(1, "worker", 5 * GiB)],
                        counter_status=None, memory_note=None, host_status="",
                        process_status=["invalid"], wsl_split={"invalid": True})
        app = self.app([before, after, complete])
        async with app.run_test(size=(120, 60)) as pilot:
            await pilot.pause()
            await self.press(pilot, "b", "right", "d")
            text = self.text(app)
            for key in keys:
                self.assertIn(f"Baseline 1: [bold]baseline {key}[/bold]", text)
                self.assertIn(f"Current 2: [red]current {key}[/red]", text)
            self.assertNotIn("\x1b", text)
            self.assertEqual(self.rows(app), [["worker", "1", "gone", "5.00 GB", "not listed", "N/A"]])

            await self.press(pilot, "b", "right")
            text = self.text(app)
            for key in keys:
                self.assertIn(f"Baseline 2: [red]current {key}[/red]", text)
                self.assertNotIn(f"baseline {key}", text)
                self.assertNotIn(f"Current 3: [red]current {key}[/red]", text)
            self.assertNotIn("invalid", text)
            self.assertEqual(self.rows(app), [["worker", "1", "new", "not listed", "5.00 GB", "N/A"]])

            await self.press(pilot, "b")
            text = self.text(app)
            self.assertNotIn("Baseline 3:", text)
            self.assertNotIn("Current 3:", text)
            self.assertNotIn("[red]", text)

    async def test_comparison_pauses_on_unreadable_frame_and_recovers_when_stepping(self):
        frames = [
            self.frame(2.0, 11, 1),
            self.frame(102.0, 15, 5),
            self.frame(202.0, 12, 2, gpu="Other GPU"),
            self.frame(302.0, 12, 2),
            self.frame(402.0, 12, 2),
        ]
        for failed in (0, 1):
            with self.subTest(failed=failed):
                app = self.app(frames)
                async with app.run_test(size=(120, 45)) as pilot:
                    await pilot.pause()
                    await self.press(pilot, "b", "space")
                    original = app.recording.snapshot

                    def fail(index):
                        if index == failed:
                            raise OSError("read failed")
                        return original(index)

                    with patch.object(app.recording, "snapshot", side_effect=fail):
                        await self.press(pilot, "d")
                        self.assertTrue(app.playback.playing)
                        app._tick()
                        await pilot.pause()
                        self.assertEqual(app.playback.index, 1)
                        self.assertFalse(app.playback.playing)
                        self.assertIsNone(app._timer)
                        self.assertIn("Status: PAUSED", self.text(app))
                        self.assertIn("Cannot compare snapshots 1 and 2: read failed", self.text(app))
                        self.assertEqual(self.rows(app), [])

                    await self.press(pilot, "right")
                    self.assertIn("Cannot compare snapshots 1 and 3:", self.text(app))
                    self.assertEqual(self.rows(app), [])
                    await self.press(pilot, "right")
                    self.assertEqual(self.rows(app)[0][-1], "+1.00 GB")
                    self.assertEqual(app.baseline.index, 0)

    async def test_comparison_keeps_playing_across_incompatible_frame(self):
        app = self.app([
            self.frame(2.0, 11, 1),
            self.frame(102.0, 15, 5, gpu="Other GPU"),
            self.frame(202.0, 12, 2),
            self.frame(302.0, 12, 2),
        ])
        async with app.run_test(size=(120, 45)) as pilot:
            await pilot.pause()
            await self.press(pilot, "b", "space", "d")
            app._tick()
            await pilot.pause()
            self.assertTrue(app.playback.playing)
            self.assertIn("Cannot compare snapshots 1 and 2:", self.text(app))
            app._tick()
            await pilot.pause()
            self.assertTrue(app.playback.playing)
            self.assertEqual(self.rows(app)[0][-1], "+1.00 GB")

    async def test_pin_peak_compare_step_repin_and_clear(self):
        app = self.app()
        async with app.run_test(size=(120, 45)) as pilot:
            await pilot.pause()
            await self.press(pilot, "d")
            self.assertIn("Press b to pin a baseline first", self.text(app))
            self.assertIn("Snapshot: 1 / 3", self.text(app))

            await self.press(pilot, "b")
            self.assertIn("Baseline: 1", self.text(app))
            self.assertEqual(self.rows(app)[0][1], "steady")
            await self.press(pilot, "p", "d")
            self.assertEqual(app.playback.index, 1)
            self.assertFalse(app.playback.playing)
            text = self.text(app)
            self.assertIn("Baseline: 1", text)
            self.assertIn("Current: 2", text)
            self.assertIn("2.000 unix", text)
            self.assertIn("3.000 unix", text)
            self.assertIn("Device VRAM (measured): 11.00 GB -> 15.00 GB   +4.00 GB", text)
            self.assertIn("Unattributed (measured): 1.00 GB -> 1.00 GB   0 MB", text)
            self.assertEqual(self.rows(app), [
                ["worker", "2", "pid", "1.00 GB", "5.00 GB", "+4.00 GB"],
                ["steady", "1", "pid", "9.00 GB", "9.00 GB", "0 MB"],
            ])

            await self.press(pilot, "d")
            self.assertIn("Snapshot: 2 / 3", self.text(app))
            self.assertIn("Baseline: 1", self.text(app))
            await self.press(pilot, "d")
            self.assertEqual(self.rows(app)[0][-1], "+4.00 GB")
            await self.press(pilot, "right")
            self.assertEqual(self.rows(app)[0][-1], "+1.00 GB")
            await self.press(pilot, "left")
            self.assertEqual(self.rows(app)[0][-1], "+4.00 GB")

            await self.press(pilot, "end", "b", "home")
            self.assertIn("Baseline: 3", self.text(app))
            self.assertEqual(self.rows(app)[0][-1], "-1.00 GB")
            await self.press(pilot, "end")
            self.assertEqual([row[-1] for row in self.rows(app)], ["0 MB", "0 MB"])

            await self.press(pilot, "c", "c")
            self.assertIsNone(app.baseline.index)
            self.assertIn("Snapshot: 3 / 3", self.text(app))
            self.assertNotIn("Baseline:", self.text(app))
            self.assertEqual(self.rows(app)[0][1], "steady")
            self.assertEqual(len(app.query(DataTable)), 1)

    async def test_comparison_controls_preserve_playback_and_restart_keeps_baseline(self):
        app = self.app([self.frame(2.0, 11, 1), self.frame(102.0, 15, 5), self.frame(202.0, 12, 2)])
        async with app.run_test(size=(120, 45)) as pilot:
            await pilot.pause()
            await self.press(pilot, "space")
            timer = app._timer
            for key in ("b", "d", "b", "c", "b", "d"):
                await self.press(pilot, key)
                self.assertEqual(app.playback.index, 0)
                self.assertTrue(app.playback.playing)
                self.assertIs(app._timer, timer)

            app._tick()
            await pilot.pause()
            self.assertEqual(app.playback.index, 1)
            self.assertTrue(app.playback.playing)
            self.assertEqual(self.rows(app)[0][-1], "+4.00 GB")

            from gputaskman import diff

            with patch("gputaskman.replay.diff.diff", wraps=diff.diff) as compare:
                app.refresh_view()
                await pilot.resize_terminal(50, 30)
                await pilot.pause()
                compare.assert_not_called()
            for shortcut in ("b: Pin baseline", "d: Compare", "c: Clear baseline"):
                self.assertIn(shortcut, str(app.query_one("#comparison-shortcuts", Static).content))

            await self.press(pilot, "r")
            self.assertEqual(app.playback.index, 0)
            self.assertTrue(app.playback.playing)
            self.assertEqual(app.baseline.index, 0)
            self.assertEqual([row[-1] for row in self.rows(app)], ["0 MB", "0 MB"])

    async def test_unavailable_new_gone_and_literal_names_remain_visible(self):
        before = snap(None, vram_used=None, processes=[
            proc(1, "[bold]worker[/bold]", 0),
            proc(2, "unknown", GiB),
            proc(3, "gone", 2 * GiB),
            proc(4, "reused", GiB, started_at=100.0),
            proc(5, "duplicate", GiB),
            proc(6, "duplicate", 2 * GiB),
            proc(9, "renamed-pid", GiB),
        ])
        after = snap(3.0, vram_used=0, processes=[
            proc(1, "[bold]worker[/bold]", 0),
            proc(2, "unknown", None, vram_inferred_bytes=8 * GiB),
            proc(4, "reused", 3 * GiB, started_at=200.0),
            proc(7, "duplicate", GiB),
            proc(8, "duplicate", 2 * GiB),
            proc(10, "renamed-pid", GiB),
        ])
        app = self.app([before, after])
        async with app.run_test(size=(120, 45)) as pilot:
            await pilot.pause()
            await self.press(pilot, "b", "right", "d")
            self.assertIn("Baseline: 1   Recorded: n/a", self.text(app))
            self.assertIn("Device VRAM (measured): N/A -> 0 MB   N/A", self.text(app))
            rows = self.rows(app)
            self.assertIn(["[bold]worker[/bold]", "1", "pid", "0 MB", "0 MB", "0 MB"], rows)
            self.assertIn(["unknown", "2", "pid; unavailable", "1.00 GB", "N/A", "N/A"], rows)
            self.assertIn(["gone", "3", "gone", "2.00 GB", "not listed", "N/A"], rows)
            self.assertIn(["reused", "4", "gone", "1.00 GB", "not listed", "N/A"], rows)
            self.assertIn(["reused", "4", "new", "not listed", "3.00 GB", "N/A"], rows)
            self.assertIn(["renamed-pid", "9->10", "name", "1.00 GB", "1.00 GB", "0 MB"], rows)
            self.assertEqual(sorted(row[2] for row in rows if row[0] == "duplicate"),
                             ["gone", "gone", "new", "new"])

    async def test_incompatible_and_unreadable_frames_clear_results_and_recover(self):
        conflict = self.frame(3.0, 15, 5, gpu="[red]Other GPU[/red]")
        weak = self.frame(4.0, 12, 2, adapter=None)
        weak["device"] = None
        app = self.app([self.frame(2.0, 11, 1), conflict, weak])
        async with app.run_test(size=(120, 45)) as pilot:
            await pilot.pause()
            await self.press(pilot, "b", "d", "right")
            self.assertIn("Cannot compare snapshots 1 and 2:", self.text(app))
            self.assertIn("[red]Other GPU[/red]", self.text(app))
            self.assertEqual(self.rows(app), [])

            await self.press(pilot, "right")
            self.assertIn("Warning:", self.text(app))
            self.assertEqual(self.rows(app)[0][-1], "+1.00 GB")

            original = app.recording.snapshot

            def fail_current(index):
                if index == 0:
                    return original(index)
                raise OSError("read failed")

            with patch.object(app.recording, "snapshot", side_effect=fail_current):
                await self.press(pilot, "left")
                self.assertIn("Cannot compare snapshots 1 and 2: read failed", self.text(app))
                self.assertEqual(self.rows(app), [])
                await self.press(pilot, "right")
                self.assertEqual(self.rows(app), [])

            await self.press(pilot, "left")
            self.assertIn("Cannot compare snapshots 1 and 2:", self.text(app))
            await self.press(pilot, "home")
            self.assertEqual([row[-1] for row in self.rows(app)], ["0 MB", "0 MB"])

            with patch("gputaskman.replay.diff.diff", side_effect=RuntimeError("programming error")):
                app.playback.step(1)
                with self.assertRaisesRegex(RuntimeError, "programming error"):
                    app.refresh_view()
            await self.press(pilot, "c")
            self.assertIn("Snapshot: 2 / 3", self.text(app))


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "session.jsonl")
        write(self.path, [snap(1.0), snap(2.0)], tail='{"cut')

    def test_help_lists_replay(self):
        out = io.StringIO()
        with patch("sys.argv", ["gputaskman", "--help"]), contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            main()
        self.assertIn("gputaskman replay FILE", out.getvalue())
        out = io.StringIO()
        with patch("sys.argv", ["gputaskman", "replay", "--help"]), contextlib.redirect_stdout(out), \
                self.assertRaises(SystemExit):
            main()
        self.assertIn("Offline:", out.getvalue())

    def test_a_missing_file_is_refused_without_sampling(self):
        err = io.StringIO()
        with patch("sys.argv", ["gputaskman", "replay", self.path + ".missing"]), \
                patch("gputaskman.collector.enumerate_adapters", side_effect=AssertionError("discover")), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            main()
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("cannot read", err.getvalue())

    def test_warnings_print_after_the_screen_and_ctrl_c_closes_the_file(self):
        err = io.StringIO()
        with patch("sys.argv", ["gputaskman", "replay", self.path]), \
                patch("gputaskman.replay.run_replay", side_effect=KeyboardInterrupt), \
                contextlib.redirect_stderr(err):
            main()
        self.assertIn("trailing incomplete", err.getvalue())
        os.remove(self.path)


class ReplayHardeningTests(unittest.TestCase):
    def test_overflowing_timestamp_gap_is_rejected_for_timed_playback(self):
        taken = [-1e308, 1e308]
        self.assertFalse(_timed(taken))
        with self.assertRaises(ValueError):
            Playback(2, taken, timed=True)

    def test_pid_sanitizes_control_chars_and_rejects_non_scalar_values(self):
        rows, _ = process_rows(snap(processes=[
            proc(pid="\x1b[2J123\r\n", name="ansi"),
            proc(pid="\x1b\r\n", name="ctrl-only"),
            proc(pid=True, name="bool-pid"),
            proc(pid={"bad": 1}, name="dict-pid", host="windows"),
            proc(pid=[1, 2], name="list-pid", host="nvml"),
            proc(pid=42, name="int-pid"),
        ]))
        by_name = {row[1]: row[0] for row in rows}
        self.assertEqual(by_name["ansi"], "[2J123")
        self.assertEqual(by_name["ctrl-only"], "?")
        self.assertEqual(by_name["bool-pid"], "?")
        self.assertEqual(by_name["dict-pid"], "W:?")
        self.assertEqual(by_name["list-pid"], "H:?")
        self.assertEqual(by_name["int-pid"], "42")


def _view(count=1, taken=None, timed=False, gpus=1):
    """A recording-shaped object for describe(); it does not open a file."""
    class View:
        path = "session.jsonl"
        warnings: list[str] = []
        gpu_count = gpus

    view = View()
    view.count = count
    view.timed = timed
    view.taken = list(taken or [1.0])
    return view


def _recording_view(playback: Playback, timed: bool):
    view = _view(count=playback.count, taken=playback.taken, timed=timed)
    if not timed and playback.count >= 2:
        view.warnings = ["Playback uses 1 second per snapshot at 1x because recorded timestamps are missing."]
    return view


if __name__ == "__main__":
    unittest.main()
