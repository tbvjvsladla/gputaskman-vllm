from __future__ import annotations

import math
from statistics import median_low

from .diff import SAME_PROCESS_SECS, _finite, _host_key, _started

MIN_SEGMENT_SECONDS = 60.0
MIN_READINGS_PER_INTERVAL = 3
MIN_GROWTH_BYTES = 1 << 20
MIN_STEP_NUMERATOR = 1
MIN_STEP_DENOMINATOR = 5
INTERVALS = 3


def _pid(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _measured_bytes(row: dict) -> int | None:
    if row.get("vram_attributed") is False:
        return None
    value = row.get("vram_bytes")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def _label(row: dict) -> str:
    name = row.get("name")
    return name if isinstance(name, str) and name else "?"


def _rate(growth_bytes: int, early_at: float, late_at: float):
    span = _finite(late_at - early_at)
    if span is None or span <= 0:
        return None
    try:
        rate = growth_bytes * 3600 / span
    except OverflowError:
        return None
    rate = _finite(rate)
    if rate is None:
        return None
    return int(rate) if rate == int(rate) else rate


def _interval_groups(readings: list[tuple[float, int]], start: float, duration: float):
    width = duration / INTERVALS
    groups = [[] for _ in range(INTERVALS)]
    for taken, value in readings:
        offset = taken - start
        if offset < width:
            groups[0].append((taken, value))
        elif offset < width * 2:
            groups[1].append((taken, value))
        else:
            groups[2].append((taken, value))
    return groups


def _median_pair(group: list[tuple[float, int]]) -> tuple[float, int]:
    times = [taken for taken, _value in group]
    values = [value for _taken, value in group]
    return median_low(times), median_low(values)


def _step_ok(step: int, total: int) -> bool:
    return step * MIN_STEP_DENOMINATOR >= total * MIN_STEP_NUMERATOR


def _finding(segment: dict):
    readings = segment["readings"]
    if not readings:
        return None, None
    start = readings[0][0]
    end = readings[-1][0]
    duration = _finite(end - start)
    if duration is None or duration < MIN_SEGMENT_SECONDS:
        return None, None
    groups = _interval_groups(readings, start, duration)
    if any(len(group) < MIN_READINGS_PER_INTERVAL for group in groups):
        return None, None
    early_at, early_bytes = _median_pair(groups[0])
    _middle_at, middle_bytes = _median_pair(groups[1])
    late_at, late_bytes = _median_pair(groups[2])
    growth_bytes = late_bytes - early_bytes
    eligible = {
        "host": segment["host"],
        "pid": segment["pid"],
        "name": segment["name"],
        "started_at": segment["started_at"],
        "start": start,
        "end": end,
        "samples": len(readings),
        "early_bytes": early_bytes,
        "middle_bytes": middle_bytes,
        "late_bytes": late_bytes,
        "early_at": early_at,
        "late_at": late_at,
        "growth_bytes": growth_bytes,
        "bytes_per_hour": _rate(growth_bytes, early_at, late_at),
    }
    flagged = (growth_bytes >= MIN_GROWTH_BYTES
               and _step_ok(middle_bytes - early_bytes, growth_bytes)
               and _step_ok(late_bytes - middle_bytes, growth_bytes))
    return eligible, eligible if flagged else None


def _close(open_segments: dict, finished: list) -> None:
    finished.extend(open_segments.values())
    open_segments.clear()


def analyze_run(run: list[dict], break_after: set[int] | None = None) -> dict:
    break_after = break_after or set()
    open_segments: dict[tuple, dict] = {}
    finished: list[dict] = []
    missing_started_at = 0
    missing_measured_bytes = 0
    malformed_identity = 0
    previous_taken = None
    for index, sample in enumerate(run):
        taken = _finite(sample.get("taken"))
        if previous_taken is not None and (taken is None or taken <= previous_taken):
            _close(open_segments, finished)
        previous_taken = taken
        rows = sample.get("processes") if isinstance(sample.get("processes"), list) else []
        counts: dict[tuple, int] = {}
        parsed = []
        for row in rows:
            if not isinstance(row, dict):
                malformed_identity += 1
                continue
            host_ok, host = _host_key(row)
            pid = _pid(row.get("pid"))
            if not host_ok or pid is None:
                malformed_identity += 1
                continue
            key = (host, pid)
            counts[key] = counts.get(key, 0) + 1
            parsed.append((key, row))
        seen = set()
        blocked = set()
        for key, row in parsed:
            host, pid = key
            if counts[key] > 1:
                blocked.add(key)
                continue
            started = _started(row)
            measured = _measured_bytes(row)
            if started is None:
                missing_started_at += 1
                blocked.add(key)
                continue
            if measured is None:
                missing_measured_bytes += 1
                blocked.add(key)
                continue
            if taken is None:
                blocked.add(key)
                continue
            seen.add(key)
            current = open_segments.get(key)
            if current is not None:
                low = min(current["started_min"], started)
                high = max(current["started_max"], started)
                if high - low > SAME_PROCESS_SECS:
                    finished.append(current)
                    current = None
            if current is None:
                current = {"host": host, "pid": pid, "name": _label(row), "started_at": started,
                           "started_min": started, "started_max": started, "readings": []}
                open_segments[key] = current
            else:
                current["name"] = _label(row)
                current["started_min"] = min(current["started_min"], started)
                current["started_max"] = max(current["started_max"], started)
            current["readings"].append((taken, measured))
        for key in list(open_segments):
            if key not in seen or key in blocked:
                finished.append(open_segments.pop(key))
        if index in break_after:
            _close(open_segments, finished)
    _close(open_segments, finished)

    eligible_segments = 0
    findings = []
    for segment in finished:
        eligible, finding = _finding(segment)
        if eligible is None:
            continue
        eligible_segments += 1
        if finding is not None:
            findings.append(finding)
    findings.sort(key=lambda item: (-item["growth_bytes"], item["host"] or "", item["pid"],
                                    item["start"], item["started_at"]))
    if findings:
        status = "growth_detected"
    elif eligible_segments:
        status = "no_sustained_growth"
    else:
        status = "insufficient_continuous_measurements"
    return {"eligible_segments": eligible_segments, "status": status, "findings": findings,
            "untracked_rows": {"missing_started_at": missing_started_at,
                               "missing_measured_bytes": missing_measured_bytes,
                               "malformed_identity": malformed_identity}}
