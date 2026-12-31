"""Summarize a `gputaskman record` file: average and peak of each recorded reading, per run.

Like `diff`, this only reads a saved file and collects nothing. Readings are taken as recorded: a `null` is
skipped (never counted as 0), a metric with no readings is left out, and values are never capped or adjusted.
Per-process VRAM comes only from the measured `vram_bytes`, so nothing inferred is summed. Recorded
`graphics_swapped_bytes` (macOS footprint swapped) is a separate peak, never added to VRAM, and the list
is ordered by whichever peak is larger.

`record` appends, so one file can hold several recordings. A new run starts when the adapter or backend changes,
when `taken` goes backwards, or when two samples are further apart than RUN_GAP_FACTOR times the file's
median interval (and at least RUN_GAP_MIN seconds). Each run is summarized on its own.
"""

from __future__ import annotations

import json
import math
import statistics
import time

from .diff import adapter_identity, compare_adapter_identities
from .llm import gb

RUN_GAP_FACTOR = 10
RUN_GAP_MIN = 60.0
TOP = 10

# (key, label, kind, reader): kind picks the text format; the reader takes one snapshot and returns a reading.
METRICS = (
    ("vram_used", "VRAM used", "bytes", lambda s: s.get("vram_used")),
    ("shared_used", "shared memory used", "bytes", lambda s: s.get("shared_used")),
    ("gpu_load", "GPU load", "pct", lambda s: _dev(s, "util_gpu")),
    ("temperature", "temperature", "temp", lambda s: _dev(s, "temp")),
    ("power", "power", "watts", lambda s: _dev(s, "power_w")),
    ("system_ram_used", "system RAM used", "bytes", lambda s: _sys(s, "ram", "used")),
    ("system_cpu", "system CPU", "pct", lambda s: _sys(s, "cpu", "pct")),
)
_VRAM_USED = next(reader for key, _label, _kind, reader in METRICS if key == "vram_used")


def _number(v) -> float | None:
    """A finite recorded number, kept as recorded, or None. An integer too large for a float is not a reading."""
    try:
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
    except OverflowError:
        return None


def _dev(s: dict, key: str):
    d = s.get("device")
    return d.get(key) if isinstance(d, dict) else None


def _sys(s: dict, section: str, key: str):
    d = s.get("system")
    d = d.get(section) if isinstance(d, dict) else None
    return d.get(key) if isinstance(d, dict) else None


class _Samples(list):
    breaks: list[int]


def load(path: str, breaks: list[int] | None = None) -> tuple[list[dict], int]:
    """The snapshots in a record file, in file order, and how many lines were skipped because they don't parse."""
    with open(path, "rb") as f:
        raw = f.read()
    # Windows PowerShell 5.1 redirects (`>`) as UTF-16; record itself and other shells write UTF-8.
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    text = raw.decode(encoding, errors="replace")
    samples, skipped, found = [], 0, []
    pending_break = False
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            s = json.loads(line)
        except (ValueError, RecursionError):
            skipped += 1
            if samples:
                pending_break = True
            continue
        if isinstance(s, dict) and isinstance(s.get("processes"), list) and _number(s.get("taken")) is not None:
            if pending_break:
                found.append(len(samples) - 1)
            pending_break = False
            samples.append(s)
        else:
            skipped += 1
            if samples:
                pending_break = True
    loaded = _Samples(samples)
    loaded.breaks = found
    if breaks is not None:
        breaks.extend(found)
    return loaded, skipped


def _adapter_conflicts(known: dict, current: dict, sample: dict) -> bool:
    try:
        compare_adapter_identities(known, current, sample)
    except ValueError:
        return True
    return False


def split_runs(samples: list[dict]) -> list[list[dict]]:
    gaps = [g for a, b in zip(samples, samples[1:])
            if (g := _number(b["taken"] - a["taken"])) is not None and g > 0]
    limit = max(RUN_GAP_MIN, RUN_GAP_FACTOR * statistics.median(gaps)) if gaps else RUN_GAP_MIN
    runs: list[list[dict]] = []
    identities: dict[tuple, dict[int | None, dict]] = {}
    for s in samples:
        prev = runs[-1][-1] if runs else None
        identity = adapter_identity(s)
        gpu, backend = s.get("gpu"), s.get("backend")
        if backend == "wddm":
            identity.pop("key", None)  # A Windows LUID alone cannot establish a conflict.
        if "pci" not in identity:
            identity.pop("pci_domain", None)
        gap = None if prev is None else _number(s["taken"] - prev["taken"])
        if (prev is None or (gpu, backend) != (prev.get("gpu"), prev.get("backend"))
                or gap is None or not 0 <= gap <= limit
                or (identity and any(_adapter_conflicts(known, identity, s)
                                     for keys in identities.values() for known in keys.values()))):
            runs.append([])
            identities.clear()
        runs[-1].append(s)
        if identity:
            signature = tuple((field, value) for field, value in identity.items() if field != "key")
            keys = identities.setdefault(signature, {})
            key = identity.get("key")
            # Two distinct keys already prove any future key-only mismatch for this signature.
            if len(keys) < 2:
                keys[key] = identity
            elif None in keys and key is not None:
                del keys[None]
                keys[key] = identity
    return runs


def _mean(values: list) -> float | None:
    """Arithmetic mean of finite values without returning inf on intermediate sum overflow."""
    scale = len(values)
    try:
        avg = sum(values) / scale
    except OverflowError:
        return None
    if math.isfinite(avg):
        return avg
    try:
        peak = max(abs(v) for v in values)
        if not peak:
            return 0.0
        return _number((math.fsum(v / peak for v in values) / scale) * peak)
    except OverflowError:
        return None


def _stats(values: list) -> dict | None:
    vs = [v for v in (_number(x) for x in values) if v is not None]
    if not vs:
        return None
    return {"avg": _mean(vs), "peak": max(vs), "readings": len(vs)}


def _vram_peak_at(run: list[dict]) -> float | None:
    """Recorded ``taken`` of the earliest sample at the peak ``vram_used``, or None."""
    best = None
    at = None
    for s in run:
        value = _number(_VRAM_USED(s))
        if value is None or (best is not None and value <= best):
            continue
        best = value
        at = _number(s.get("taken"))
    return at


def _kind(run: list[dict], key: str, value_key: str) -> str:
    """Where a temperature or power reading comes from, if all its readings agree.

    Only samples with a numeric reading count (a kind recorded alongside a
    null reading must not label the others). An empty kind is a distinct
    source -- for temperature it means the GPU's own sensor -- so readings
    from the own sensor and from e.g. "CPU package" are "mixed", as are
    "Board" and "RAPL uncore" power readings. A single agreed source is
    returned as-is; a lone empty kind means no label.
    """
    readings = [_dev(s, key) for s in run if _number(_dev(s, value_key)) is not None]
    if any(not isinstance(kind, str) for kind in readings):
        return ""
    kinds = set(readings)
    if len(kinds) > 1:
        return "mixed"
    return next(iter(kinds - {""}), "")


def _larger_peak(p: dict) -> float | None:
    """Whichever measured peak is larger. A missing one is skipped, not taken as 0."""
    peaks = [v for v in (p["peak_vram_bytes"], p["peak_graphics_swapped_bytes"]) if v is not None]
    return max(peaks) if peaks else None


def _add_finite(totals: dict[tuple, float | None], key: tuple, value: float) -> None:
    cur = totals.get(key, 0)
    totals[key] = _number(cur + value) if cur is not None else None


def _processes(run: list[dict]) -> list[dict]:
    """Per (host, name): peaks of measured VRAM and footprint swapped, and peak GPU%, ordered by the larger peak."""
    seen: dict[tuple, int] = {}
    vram: dict[tuple, list] = {}
    swapped: dict[tuple, list] = {}
    busy: dict[tuple, list] = {}
    for s in run:
        v_sample: dict[tuple, float] = {}
        c_sample: dict[tuple, float] = {}
        l_sample: dict[tuple, float] = {}
        keys = set()
        for p in s["processes"]:
            if not isinstance(p, dict):
                continue
            raw_host = p.get("host")
            host = raw_host if isinstance(raw_host, str) and raw_host else None
            raw_name = p.get("name")
            name = raw_name if isinstance(raw_name, str) and raw_name else "?"
            key = (host, name)
            keys.add(key)
            if (v := _number(p.get("vram_bytes"))) is not None:
                _add_finite(v_sample, key, v)
            if (c := _number(p.get("graphics_swapped_bytes"))) is not None:
                _add_finite(c_sample, key, c)
            if (g := _number(p.get("gpu_pct"))) is not None:
                _add_finite(l_sample, key, g)
        for key in keys:
            seen[key] = seen.get(key, 0) + 1
        for key, v in v_sample.items():
            if v is not None:
                vram.setdefault(key, []).append(v)
        for key, c in c_sample.items():
            if c is not None:
                swapped.setdefault(key, []).append(c)
        for key, g in l_sample.items():
            if g is not None:
                busy.setdefault(key, []).append(g)
    out = [{"name": name, "host": host, "samples_seen": n,
            "peak_vram_bytes": max(vram.get((host, name), ()), default=None),
            "peak_graphics_swapped_bytes": max(swapped.get((host, name), ()), default=None),
            "peak_gpu_pct": max(busy.get((host, name), ()), default=None)} for (host, name), n in seen.items()]
    out.sort(key=lambda p: ((rank := _larger_peak(p)) is None, -(rank or 0), -(p["peak_gpu_pct"] or 0),
                            p["name"], p["host"] or ""))
    return out


def _memory_note(run: list[dict]) -> str | None:
    for s in run:
        note = s.get("memory_note")
        if isinstance(note, str) and note:
            return note
    return None


def summarize_run(run: list[dict], vram_growth: bool = False, break_after: set[int] | None = None) -> dict:
    metrics = {}
    for key, label, kind, read in METRICS:
        st = _stats([read(s) for s in run])
        if st:
            metrics[key] = {"label": label, "unit": kind, **st}
    if "vram_used" in metrics and (at := _vram_peak_at(run)) is not None:
        metrics["vram_used"]["peak_at"] = at
    if "temperature" in metrics and (k := _kind(run, "temp_kind", "temp")):
        metrics["temperature"]["source"] = k
    if "power" in metrics and (k := _kind(run, "power_kind", "power_w")):
        metrics["power"]["source"] = k
    total = next((t for t in (_number(s.get("vram_total")) for s in run) if t), None)
    span = _number(run[-1]["taken"] - run[0]["taken"])
    out = {"gpu": run[0].get("gpu"), "backend": run[0].get("backend"),
           "start": run[0]["taken"], "end": run[-1]["taken"],
           "seconds": round(span, 1) if span is not None else None,
           "samples": len(run), "vram_total": total,
           "memory_note": _memory_note(run),
           "metrics": metrics, "processes": _processes(run)}
    if vram_growth:
        from .growth import analyze_run
        out["vram_growth"] = analyze_run(run, break_after)
    return out


def run_menu(runs: list[list[dict]], *, path: str | None = None, flag: str = "--run") -> str:
    """One-based run list for error messages when a caller asks for an invalid run number."""
    target = f"{path} has" if path else "Recording has"
    unit = "run" if len(runs) == 1 else "runs"
    lines = [f"{target} {len(runs)} {unit}; pass {flag} N"]
    for i, run in enumerate(runs, 1):
        seconds = _number(run[-1]["taken"] - run[0]["taken"])
        lines.append(f"  {i}: {run[0].get('gpu') or 'unknown GPU'} ({run[0].get('backend')}), "
                     f"{len(run)} sample(s) over {_span(seconds)}, "
                     f"{_when(run[0]['taken'])} to {_when(run[-1]['taken'])}")
    return "\n".join(lines)


def summarize(samples: list[dict], skipped: int = 0, vram_growth: bool = False,
              continuity_breaks: set[int] | None = None, *, run: int | None = None,
              path: str | None = None) -> dict:
    runs = split_runs(samples)
    if run is not None:
        if not runs:
            raise ValueError(f"{path or 'Recording'} has no runs to select")
        if isinstance(run, bool) or not isinstance(run, int) or not 1 <= run <= len(runs):
            loc = f" for {path}" if path else ""
            raise ValueError(f"--run must be from 1 to {len(runs)}{loc}\n{run_menu(runs, path=path)}")

    if vram_growth and continuity_breaks is None:
        continuity_breaks = set(getattr(samples, "breaks", ()))
    summaries = []
    end = 0
    for number, frames in enumerate(runs, 1):
        start = end
        end += len(frames)
        if run is not None and number != run:
            continue
        # Skipped-line positions count valid samples in the whole file, even for a selected run.
        local = None
        if continuity_breaks:
            local = {i - start for i in range(start, end) if i in continuity_breaks}
        result = summarize_run(frames, vram_growth, local)
        if run is not None:
            return {"samples": len(frames), "total_samples": len(samples), "run": run,
                    "run_count": len(runs), "skipped_lines": skipped, "runs": [{"run": run, **result}]}
        summaries.append(result)
    return {"samples": len(samples), "skipped_lines": skipped, "runs": summaries}


# ---------------------------------------------------------------- text


def _fmt(v, kind: str) -> str:
    if v is None:
        return "n/a"
    if kind == "bytes":
        return gb(v)
    if kind == "pct":
        return f"{v:.1f}%"
    if kind == "temp":
        return f"{v:.0f} C"
    return f"{v:.0f} W"


def _span(seconds: float | None) -> str:
    if _number(seconds) is None:
        return "n/a"
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s" if m else f"{s}s"


def _when(t: float) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
    except (OSError, OverflowError, ValueError):
        return f"{t:.3f} unix"


def _growth_name(name) -> str:
    raw = name if isinstance(name, str) else ""
    cleaned = "".join(ch if ch.isprintable() else " " for ch in raw)
    cleaned = " ".join(cleaned.split()) or "?"
    return cleaned[:40]


def _growth_who(finding: dict) -> str:
    host = finding.get("host")
    prefix = f"{'W' if host == 'windows' else 'H'}:" if host else ""
    return f"{prefix}{_growth_name(finding.get('name'))}  PID {finding.get('pid')}"


def _growth_text(run: dict, top: int) -> list[str]:
    growth = run["vram_growth"]
    lines = ["", "VRAM growth (measured vram_bytes only; rate is derived)"]
    findings = growth["findings"]
    if findings and top == 0:
        lines.append(f"{len(findings)} finding(s) omitted (--top 0); --json lists all.")
    elif findings:
        shown = findings[:top]
        for finding in shown:
            rate = finding.get("bytes_per_hour")
            rate_text = "n/a" if rate is None else f"{gb(rate)}/h derived"
            lines.append(
                f"{_growth_who(finding)}  {_when(finding['start'])} to {_when(finding['end'])}  "
                f"{_fmt(finding['early_bytes'], 'bytes')} {_fmt(finding['middle_bytes'], 'bytes')} "
                f"{_fmt(finding['late_bytes'], 'bytes')}  +{_fmt(finding['growth_bytes'], 'bytes')}  {rate_text}"
            )
        if len(findings) > top:
            lines.append(f"{len(findings) - top} more finding(s); --json lists all.")
    elif growth["status"] == "no_sustained_growth":
        lines.append("no sustained growth detected")
    else:
        lines.append("insufficient continuous measurements")
    missing = (growth.get("untracked_rows") or {}).get("missing_started_at") or 0
    if missing:
        lines.append(f"{missing} row(s) missing creation time.")
    return lines


def to_text(d: dict, top: int = TOP) -> str:
    if isinstance(top, bool) or not isinstance(top, int) or top < 0:
        raise ValueError("--top must be an integer zero or greater")
    if d.get("run") is not None and d.get("run_count") is not None:
        total_samples = d.get("total_samples", d["samples"])
        out = [(f"gputaskman summary: run {d['run']} of {d['run_count']} "
                f"({d['samples']} of {total_samples} sample(s))")]
    else:
        out = [f"gputaskman summary: {d['samples']} sample(s) in {len(d['runs'])} run(s)"]
    if d["skipped_lines"]:
        out.append(f"{d['skipped_lines']} line(s) that do not parse as a snapshot were skipped.")
    if len(d["runs"]) > 1:
        out.append(f"A new run starts when the GPU adapter or backend changes, the clock goes backwards, "
                   f"or samples are more than {RUN_GAP_FACTOR}x the usual "
                   f"interval (at least {RUN_GAP_MIN:g} s) apart.")
    out.append("Values are shown as recorded; unknown readings are skipped, not counted as 0.")
    for i, r in enumerate(d["runs"], 1):
        run_no = r.get("run", i)
        total = f", {gb(r['vram_total'])} total" if r["vram_total"] else ""
        out += ["", f"Run {run_no}: {r['gpu'] or 'unknown GPU'} ({r['backend']}){total}",
                f"{r['samples']} sample(s) over {_span(r['seconds'])}, {_when(r['start'])} to {_when(r['end'])}"]
        if r["metrics"]:
            out += ["", f"{'METRIC':<24}{'AVERAGE':>11}{'PEAK':>11}{'READINGS':>11}"]
            for m in r["metrics"].values():
                label = f"{m['label']} ({m['source']})" if m.get("source") else m["label"]
                # A space before each column keeps an oversized value (shown as recorded) from fusing with its neighbour.
                out.append(f"{label[:23]:<24} {_fmt(m['avg'], m['unit']):>10} {_fmt(m['peak'], m['unit']):>10}"
                           f" {m['readings']:>5}/{r['samples']:<4}")
            vram = r["metrics"].get("vram_used")
            if vram and (at := vram.get("peak_at")) is not None:
                when = _when(at)
                suffix = "" if when.endswith(" unix") else f" ({at:.3f} unix)"
                out.append(f"VRAM used peaked at {when}{suffix}.")
        if r["memory_note"]:
            out.append(r["memory_note"])
        procs = r["processes"][:top]
        if procs:
            compressed = any(p["peak_graphics_swapped_bytes"] is not None for p in r["processes"])
            head = f"{'TOP PROCESSES (same name summed)':<34}{'PEAK VRAM':>11}"
            if compressed:
                head += f"{'COMPRESSED':>11}"
            out += ["", head + f"{'PEAK GPU':>10}{'SEEN':>11}"]
            for p in procs:
                name = (f"{'W' if p['host'] == 'windows' else 'H'}:" if p["host"] else "") + p["name"]
                swapped = (f" {_fmt(p['peak_graphics_swapped_bytes'], 'bytes'):>10}" if compressed else "")
                out.append(f"{name[:33]:<34} {_fmt(p['peak_vram_bytes'], 'bytes'):>10}{swapped}"
                           f" {_fmt(p['peak_gpu_pct'], 'pct'):>9} {p['samples_seen']:>5}/{r['samples']:<4}")
            if len(r["processes"]) > top:
                out.append(f"{len(r['processes']) - top} more process(es); --json lists all.")
            out.append("Peak VRAM counts measured bytes only (vram_bytes); n/a means none were measured.")
            if compressed:
                out.append("Compressed counts recorded graphics_swapped_bytes only (footprint swapped) "
                           "and is not added to peak VRAM.")
        elif top == 0 and r["processes"]:
            out.append(f"{len(r['processes'])} process(es) omitted (--top 0); --json lists all.")
        if "vram_growth" in r:
            out += _growth_text(r, top)
    return "\n".join(out)
