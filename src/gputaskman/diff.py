"""Compare two `--json` snapshots: which measured memory buckets changed, next to what runtimes reported.

Measured counters are compared on their own. Runtime-reported and estimated breakdowns are listed
beside them, never added to measured totals. A model file appearing in a process is evidence that
the process has the file, not that it is resident in GPU memory.
"""

from __future__ import annotations

import json
import math
import re

from .dxgi import split_pci
from .llm import gb

MiB = 1 << 20
NOISE = 16 * MiB  # smaller per-process moves are allocator and compositor churn, not a model loading
SAME_PROCESS_SECS = 2.0  # one process's start time can move this much between runs (Linux boot-time rounding, clock steps)
MEASURED = ("vram_bytes", "shared_bytes", "committed_bytes", "paged_out_bytes",
            "vram_resident_bytes", "gtt_resident_bytes",  # resident: amdgpu, shared buffers included (never summed)
            "graphics_swapped_bytes")  # macOS footprint swapped graphics bytes; not the Windows paged estimate
DEVICE = (("vram_used", "dedicated used"), ("shared_used", "shared used"),
          ("attributed", "attributed to processes"), ("unattributed", "unattributed"))
SEGMENT_ORDER = ("weights", "kv", "compute", "runtime", "unknown")


def load(path: str) -> dict:
    with open(path, "rb") as f:
        raw = f.read()
    # Windows PowerShell 5.1 redirects (`>`) as UTF-16; PowerShell 7 and other shells write UTF-8.
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    try:
        data = json.loads(text)
    except RecursionError as exc:
        raise ValueError(f"{path} is too deeply nested to parse as JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("processes"), list):
        raise ValueError(f"{path} is not a gputaskman --json snapshot")
    return data


def change(before, after) -> dict:
    before, after = _finite(before), _finite(after)
    delta = _finite(after - before) if before is not None and after is not None else None
    return {"before": before, "after": after, "delta": delta}


def _get(d: dict | None, key: str):
    return d.get(key) if d else None


def _unattributed(s: dict):
    used, attributed = _finite(s.get("vram_used")), _finite(s.get("attributed"))
    return _finite(used - attributed) if used is not None and attributed is not None else None


PLACEHOLDER_NAMES = ("?", "(outside this container)", "(unresolved host PID)")  # never pair these by name


def _text(v) -> str | None:
    return v if isinstance(v, str) and v else None


def _host_key(p: dict) -> tuple[bool, str | None]:
    """(valid, host): malformed non-None hosts never pair with local (None) rows."""
    raw = p.get("host")
    if raw is None or raw == "":
        return True, None
    return (True, raw) if isinstance(raw, str) else (False, None)


def _name_key(p: dict) -> tuple[bool, str | None]:
    raw = p.get("name")
    if raw is None:
        return True, None
    return (True, raw) if isinstance(raw, str) else (False, None)


def _named(p: dict) -> bool:
    host_ok, host = _host_key(p)
    name = _text(p.get("name"))
    return host_ok and name is not None and host not in ("outside", "nvml") and name not in PLACEHOLDER_NAMES


def _finite(v) -> float | None:
    """A finite recorded number, kept as recorded, or None. An integer too large for a float is not a reading."""
    try:
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
    except OverflowError:
        return None


def _started(p: dict) -> float | None:
    v = _finite(p.get("started_at"))
    return v if v is not None and v > 0 else None


def _recycled(b: dict, a: dict) -> bool:
    """One PID with two different start times is two processes: the PID was reused in between.

    Unknown or malformed start times (older snapshots, protected processes) never conflict. Rows are only
    ever paired within one host, so the PID needs no namespace check here."""
    sb, sa = _started(b), _started(a)
    # Equal raw IDs can veto a fallback match, but only integer IDs can establish one.
    pb, pa = b.get("pid"), a.get("pid")
    return (pb is not None and pb == pa and sb is not None and sa is not None
            and abs(sb - sa) > SAME_PROCESS_SECS)


def _ports(p: dict) -> tuple[int, ...] | None:
    raw = p.get("ports")
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    ports = [_num(port) for port in raw]
    if any(port is None for port in ports):
        return None
    return tuple(sorted(ports))


def match(before: list[dict], after: list[dict]) -> list[tuple[dict | None, dict | None, str]]:
    """Pair rows by PID, then by name and ports, then by name, when each pairing is unambiguous.

    A model reload often restarts the server under a new PID. WSL host rows have their own PID space.
    A PID that comes back with a different start time is another process and is never paired, by any rule.
    Every row comes back exactly once: paired, new, or gone.
    """
    before = [p for p in before if isinstance(p, dict)]
    after = [p for p in after if isinstance(p, dict)]
    keys = [(_host_key(p), _num(p.get("pid"))) for p in before]
    valid_keys = [(host, pid) for (ok, host), pid in keys if ok and pid is not None]
    unique = {k for k in valid_keys if valid_keys.count(k) == 1}
    after_keys = [(_host_key(p), _num(p.get("pid"))) for p in after]
    valid_after = [(host, pid) for (ok, host), pid in after_keys if ok and pid is not None]
    unique_after = {k for k in valid_after if valid_after.count(k) == 1}
    left = dict(enumerate(before))
    by_pid = {(host, pid): i for i, ((ok, host), pid) in enumerate(keys) if ok and (host, pid) in unique}
    pairs: list[tuple[dict | None, dict | None, str]] = []
    rest: list[dict] = []
    for a, ((a_host_ok, a_host), a_pid) in zip(after, after_keys):
        key = (a_host, a_pid)
        i = by_pid.get(key) if a_host_ok and a_pid is not None and key in unique_after else None
        if i is not None and i in left and not _recycled(left[i], a):
            b_name_ok, b_name = _name_key(left[i])
            a_name_ok, a_name = _name_key(a)
            if b_name_ok and a_name_ok and b_name == a_name:
                pairs.append((left.pop(i), a, "pid"))
                continue
        rest.append(a)

    def ports(p: dict):
        ps = _ports(p)
        return (_text(p.get("host")), _text(p.get("name")), ps) if ps and _named(p) else None

    def name(p: dict):
        return (_text(p.get("host")), _text(p.get("name"))) if _named(p) else None

    for how, key in (("name+ports", ports), ("name", name)):
        olds: dict = {}
        news: dict = {}
        for i, b in left.items():
            olds.setdefault(key(b), []).append(i)
        for a in rest:
            news.setdefault(key(a), []).append(a)
        for k, found in news.items():
            if k is not None and len(found) == 1 and len(olds.get(k, [])) == 1:
                i = olds[k][0]
                if not _recycled(left[i], found[0]):
                    pairs.append((left.pop(i), found[0], how))
                    rest.remove(found[0])
    pairs += [(None, a, "new") for a in rest]
    pairs += [(b, None, "gone") for b in left.values()]
    return pairs


def _segments(p: dict | None) -> tuple[dict[str, int | None], dict[str, bool]]:
    sums: dict[str, int | None] = {}
    exact: dict[str, bool] = {}
    llm_data = _get(p, "llm")
    raw_segments = llm_data.get("segments") if isinstance(llm_data, dict) else None
    for s in raw_segments if isinstance(raw_segments, list) else ():
        if not isinstance(s, dict):
            continue
        k = _text(s.get("kind")) or "unknown"
        raw = _finite(s.get("bytes"))
        total = sums.get(k, 0)
        # A partial sum would understate this kind's total.
        sums[k] = total + int(raw) if total is not None and raw is not None else None
        exact[k] = exact.get(k, True) and bool(s.get("exact"))
    return sums, exact


def _runtime(b: dict | None, a: dict | None) -> dict | None:
    lb, la = _get(b, "llm"), _get(a, "llm")
    lb = lb if isinstance(lb, dict) else None
    la = la if isinstance(la, dict) else None
    if not lb and not la:
        return None
    sb, eb = _segments(b)
    sa, ea = _segments(a)
    kinds = sorted(set(sb) | set(sa), key=lambda k: SEGMENT_ORDER.index(k) if k in SEGMENT_ORDER else 99)
    return {
        "n_ctx": change(_get(lb, "n_ctx"), _get(la, "n_ctx")),
        "segments": {k: {**change(sb.get(k), sa.get(k)),
                         "source": "runtime-reported" if eb.get(k, True) and ea.get(k, True) else "estimated"}
                     for k in kinds},
    }


def _file_map(p: dict | None) -> dict[str, list[str] | None]:
    raw = _get(p, "model_files")
    if not isinstance(raw, list):
        return {}
    out: dict[str, list[str] | None] = {}
    for m in raw:
        if not isinstance(m, dict):
            continue
        path = _text(m.get("path"))
        if path is None:
            continue
        raw_sources = m.get("sources")
        sources = [s for s in raw_sources if isinstance(s, str) and s] if isinstance(raw_sources, list) else None
        out[path] = sources
    return out


def _files(b: dict | None, a: dict | None) -> dict:
    fb, fa = _file_map(b), _file_map(a)
    return {"added": [{"path": p, "sources": sources} for p, sources in fa.items() if p not in fb],
            "removed": [{"path": p, "sources": sources} for p, sources in fb.items() if p not in fa]}


def recorded_nodes(nodes) -> dict:
    """Keep integer node IDs and their canonical JSON spelling. Bound conversion of untrusted keys."""
    if not isinstance(nodes, dict):
        return {}
    parsed = {}
    for key, value in nodes.items():
        if isinstance(key, str) and re.fullmatch(r"0|[1-9][0-9]{0,9}", key):
            key = int(key)
        if isinstance(key, int) and not isinstance(key, bool) and 0 <= key <= 0x7fffffff:
            parsed[key] = value
    return parsed


def _numa(b: dict | None, a: dict | None, cb: dict | None = None, ca: dict | None = None) -> dict | None:
    nb = b.get("numa") if isinstance(b, dict) and isinstance(b.get("numa"), dict) else None
    na = a.get("numa") if isinstance(a, dict) and isinstance(a.get("numa"), dict) else None
    if nb is None and na is None:
        return None
    cpu_b = recorded_nodes(_get(nb, "cpu_bytes"))
    cpu_a = recorded_nodes(_get(na, "cpu_bytes"))
    topo_b = recorded_nodes(cb.get("cpu_total_bytes")) if isinstance(cb, dict) else {}
    topo_a = recorded_nodes(ca.get("cpu_total_bytes")) if isinstance(ca, dict) else {}
    node_ids = sorted(cpu_b.keys() | cpu_a.keys() | topo_b.keys() | topo_a.keys())
    cpu = {str(nid): change(cpu_b.get(nid), cpu_a.get(nid)) for nid in node_ids}
    hbm_online = ((isinstance(cb, dict) and cb.get("hbm_status") == "online")
                  or (isinstance(ca, dict) and ca.get("hbm_status") == "online")
                  or (nb is not None and _finite(nb.get("hbm_bytes")) is not None)
                  or (na is not None and _finite(na.get("hbm_bytes")) is not None))
    hbm = change(nb.get("hbm_bytes") if nb else None, na.get("hbm_bytes") if na else None) if hbm_online else None
    return {"cpu_bytes": cpu, "hbm_bytes": hbm}


def _proc(b: dict | None, a: dict | None, how: str, cb: dict | None = None, ca: dict | None = None) -> dict:
    p = a or b or {}
    return {
        "name": _text(p.get("name")), "host": _text(p.get("host")), "match": how,
        "pid_before": _num(_get(b, "pid")), "pid_after": _num(_get(a, "pid")),
        "measured": {k: change(_get(b, k), _get(a, k)) for k in MEASURED},
        "inferred": {"vram_inferred_bytes": change(_get(b, "vram_inferred_bytes"), _get(a, "vram_inferred_bytes"))},
        "numa": _numa(b, a, cb, ca),
        "runtime": _runtime(b, a),
        "model_files": _files(b, a),
    }


def _size(p: dict) -> int:
    v = p["measured"]["vram_bytes"]
    if v["delta"] is not None:
        return abs(v["delta"])
    return v["after"] if v["after"] is not None else v["before"] or 0


def _num(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def adapter_identity(s: dict) -> dict:
    """Comparable adapter identity: vendor, PCI address (including a known domain), and adapter key.

    Missing and malformed values are left out. Zero vendor IDs and adapter keys are unknown;
    zero PCI components, including the domain, are valid identity values."""
    a = s.get("adapter")
    a = a if isinstance(a, dict) else {}
    out = {name: a[field] for field, name in (("vendor_id", "vendor"), ("luid", "key")) if _num(a.get(field))}
    pci = a.get("pci_address")
    if isinstance(pci, (list, tuple)) and len(pci) == 3 and all(_num(x) is not None and x >= 0 for x in pci):
        out["pci"] = tuple(pci)
    domain = _num(a.get("pci_domain"))
    if domain is not None and 0 <= domain <= 0xffffffff:
        out["pci_domain"] = domain
    elif s.get("backend") == "wddm" and "pci" in out and 0xff < pci[0] <= 0xffffffff:
        # Older DXGI recordings stored the KMT segment and bus together, even without telemetry.
        out["pci_domain"], out["pci"] = split_pci(out["pci"])
    else:
        # Older snapshots kept the full PCI address only in device telemetry.
        device = s.get("device")
        bus_id = device.get("pci_bus") if isinstance(device, dict) else None
        if isinstance(bus_id, str):
            full = re.fullmatch(r"([0-9a-fA-F]{1,8}):([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})\.([0-7])", bus_id)
            if full:
                domain, bus, slot, function = (int(part, 16) for part in full.groups())
                # Telemetry augments this adapter's identity only when their BDFs agree.
                if slot <= 0x1f and (bus, slot, function) == out.get("pci"):
                    out["pci_domain"] = domain
    return out


def check_adapter(before: dict, after: dict) -> tuple[str, str | None]:
    """How firmly two snapshots with the same GPU name are tied to one adapter: ("pci" | "key" | "name-only", note).

    Raises ValueError when both snapshots say which adapter they came from and the answers differ. A matching
    PCI address wins over the adapter key, which Windows reassigns at boot and when an adapter is re-enabled,
    so there a differing key is only a warning. Both identifiers are host-local: they tell two GPUs in one
    machine apart, not two computers.
    """
    return compare_adapter_identities(adapter_identity(before), adapter_identity(after), after)


def compare_adapter_identities(b: dict, a: dict, after: dict) -> tuple[str, str | None]:
    """Apply the snapshot comparison rules to already parsed adapter identities."""
    def different(what: str) -> ValueError:
        return ValueError(f"snapshots are from different adapters, though both are named {after.get('gpu')!r}: {what}")

    if "vendor" in b and "vendor" in a and b["vendor"] != a["vendor"]:
        raise different(f"vendor {b['vendor']:#06x} vs {a['vendor']:#06x}")
    if "pci" in b and "pci" in a:
        if b["pci"] != a["pci"]:
            raise different("PCI " + " vs ".join("{:02x}:{:02x}.{}".format(*x) for x in (b["pci"], a["pci"])))
        if "pci_domain" in b and "pci_domain" in a and b["pci_domain"] != a["pci_domain"]:
            raise different(f"PCI domains {b['pci_domain']:08x} vs {a['pci_domain']:08x}")
        return "pci", None
    if "key" in b and "key" in a:
        if b["key"] == a["key"]:
            return "key", None
        if after.get("backend") != "wddm":
            raise different(f"adapter key {b['key']:#x} vs {a['key']:#x}")
        return "name-only", ("Their adapter keys differ and no PCI address is available to settle it. Windows changes "
                             "those keys at boot, so this may be one GPU or two of the same model; they are matched "
                             "by GPU name and backend only.")
    return "name-only", ("These snapshots do not both say which adapter they came from (an older gputaskman, or no "
                         "adapter details), so they are matched by GPU name and backend only.")


def diff(before: dict, after: dict) -> dict:
    if before.get("gpu") != after.get("gpu") or before.get("backend") != after.get("backend"):
        raise ValueError(f"snapshots are from different GPUs or backends: "
                         f"{before.get('gpu')} ({before.get('backend')}) vs {after.get('gpu')} ({after.get('backend')})")
    adapter_check, adapter_note = check_adapter(before, after)
    device = {k: change(before.get(k), after.get(k)) for k, _ in DEVICE if k != "unattributed"}
    device["unattributed"] = change(_unattributed(before), _unattributed(after))
    procs = [_proc(b, a, how, before.get("c2c"), after.get("c2c"))
             for b, a, how in match(before["processes"], after["processes"])]
    procs.sort(key=_size, reverse=True)
    taken_b, taken_a = _finite(before.get("taken")), _finite(after.get("taken"))
    delta = taken_a - taken_b if taken_b is not None and taken_a is not None else None
    seconds = round(delta, 1) if _finite(delta) is not None else None
    return {"gpu": after.get("gpu"), "backend": after.get("backend"),
            "adapter_check": adapter_check, "adapter_note": adapter_note, "seconds": seconds,
            "memory_note": _text(after.get("memory_note")) or _text(before.get("memory_note")),
            "device": device, "processes": procs}


# ---------------------------------------------------------------- text


def _gb(v) -> str:
    return "N/A" if v is None else gb(v)


def _signed(v) -> str:
    if v is None:
        return "N/A"
    if abs(v) < MiB // 2:
        return "0 MB"
    return ("+" if v >= 0 else "-") + gb(abs(v))


def _moved(c: dict) -> bool:
    """A value appeared, disappeared, or moved by at least the noise threshold."""
    if c["before"] == c["after"]:
        return False
    return c["delta"] is None or abs(c["delta"]) >= NOISE


def _changed(p: dict) -> bool:
    if p["match"] in ("new", "gone"):
        return True
    if any(_moved(c) for c in p["measured"].values()):
        return True
    if _moved(p["inferred"]["vram_inferred_bytes"]):
        return True
    numa = p.get("numa")
    if numa and (any(_moved(c) for c in numa["cpu_bytes"].values())
                 or (numa["hbm_bytes"] is not None and _moved(numa["hbm_bytes"]))):
        return True
    r = p["runtime"]
    # Remainder segments follow the measured total, so they move with every sample; apply the same threshold.
    if r and (r["n_ctx"]["before"] != r["n_ctx"]["after"] or any(_moved(s) for s in r["segments"].values())):
        return True
    return bool(p["model_files"]["added"] or p["model_files"]["removed"])


def _pid(p: dict) -> str:
    b, a = p["pid_before"], p["pid_after"]
    raw = a if b is None else b if a is None or a == b else f"{b}->{a}"
    pid = "?" if raw is None else str(raw)
    return f"{'W' if p['host'] == 'windows' else 'H'}:{pid}" if p["host"] else pid


def to_text(d: dict) -> str:
    when = f", {d['seconds']} s apart" if d["seconds"] is not None else ""
    out = [f"gputaskman diff: {d['gpu'] or 'unknown GPU'} ({d['backend']}){when}",
           "Measured counters are compared directly. Runtime-reported and estimated values are listed",
           "separately and are not added to measured totals."]
    if d.get("adapter_note"):
        out.append(f"Warning: {d['adapter_note']}")
    out += ["", f"{'DEVICE (measured)':<26}{'BEFORE':>11}{'AFTER':>11}{'CHANGE':>11}"]
    for key, label in DEVICE:
        c = d["device"][key]
        out.append(f"{label:<26}{_gb(c['before']):>11}{_gb(c['after']):>11}{_signed(c['delta']):>11}")
    if d.get("memory_note"):
        out.append(d["memory_note"])

    procs = [p for p in d["processes"] if _changed(p)]
    out += ["", f"{'PROCESSES (dedicated)':<22}{'PID':>14}  {'MATCH':<11}{'BEFORE':>11}{'AFTER':>11}"
                f"{'CHANGE':>11}{'SHARED +/-':>11}"]
    for p in procs:
        v, s = p["measured"]["vram_bytes"], p["measured"]["shared_bytes"]
        before = "not listed" if p["match"] == "new" else _gb(v["before"])
        after = "not listed" if p["match"] == "gone" else _gb(v["after"])
        out.append(f"{(p['name'] or '?')[:21]:<22}{_pid(p):>14}  {p['match']:<11}{before:>11}{after:>11}"
                   f"{_signed(v['delta']):>11}{_signed(s['delta']):>11}")
    if not procs:
        out.append("(no process changed by 16 MB or more)")
    if len(procs) < len(d["processes"]):
        out.append(f"{len(d['processes']) - len(procs)} process(es) changed by less than 16 MB are not shown; "
                   "--json lists all.")

    for p in procs:
        detail = []
        measured = p["measured"]
        paired = p["match"] not in ("new", "gone")
        swapped = measured["graphics_swapped_bytes"]
        # A new or gone process has no reading to compare; keep its large-value detail only.
        if _moved(swapped) and (paired or any(abs(v) >= NOISE for v in (swapped["before"], swapped["after"])
                                              if isinstance(v, (int, float)))):
            detail.append(f"  compressed graphics (footprint swapped)  {_gb(swapped['before'])} -> "
                          f"{_gb(swapped['after'])}  {_signed(swapped['delta'])}")
        if paired:
            for key, label in (("shared_bytes", "shared memory"), ("committed_bytes", "committed memory"),
                               ("paged_out_bytes", "paged-out memory"), ("vram_resident_bytes", "resident VRAM"),
                               ("gtt_resident_bytes", "resident GTT")):
                c = measured[key]
                if _moved(c) and (key != "shared_bytes" or c["delta"] is None):
                    detail.append(f"  {label}  {_gb(c['before'])} -> {_gb(c['after'])}  {_signed(c['delta'])}")
        inf = p["inferred"]["vram_inferred_bytes"]
        if _moved(inf):
            detail.append(f"  inferred VRAM (WSL context match)  {_gb(inf['before'])} -> {_gb(inf['after'])}"
                          f"  {_signed(inf['delta'])}")
        numa = p.get("numa")
        if numa:
            for node, c in numa["cpu_bytes"].items():
                if _moved(c) and (paired or any(abs(v) >= NOISE for v in (c["before"], c["after"])
                                                if isinstance(v, (int, float)))):
                    detail.append(f"  NUMA CPU RAM N{node} (ordinary RAM included, not GPU-access proof)  "
                                  f"{_gb(c['before'])} -> {_gb(c['after'])}  {_signed(c['delta'])}")
            hbm = numa["hbm_bytes"]
            if hbm is not None and _moved(hbm) and (
                    paired or any(abs(v) >= NOISE for v in (hbm["before"], hbm["after"])
                                  if isinstance(v, (int, float)))):
                detail.append(f"  NUMA mapped HBM (may overlap NVML VRAM)  {_gb(hbm['before'])} -> "
                              f"{_gb(hbm['after'])}  {_signed(hbm['delta'])}")
        r = p["runtime"]
        if r:
            n = r["n_ctx"]
            if n["before"] != n["after"]:
                detail.append(f"  context length  {n['before'] if n['before'] is not None else 'N/A'} -> "
                              f"{n['after'] if n['after'] is not None else 'N/A'}")
            for kind, s in r["segments"].items():
                if _moved(s):
                    detail.append(f"  {kind:<8} {_gb(s['before']):>9} -> {_gb(s['after']):>9}"
                                  f"  {_signed(s['delta']):>9}  {s['source']}")
        for verb, key in (("added", "added"), ("removed", "removed")):
            for f in p["model_files"][key]:
                detail.append(f"  model file {verb}: {f['path']} [{', '.join(f['sources'] or [])}]")
        if detail:
            out += ["", f"{p['name'] or '?'} ({_pid(p)})"] + detail
    if any(p["model_files"]["added"] or p["model_files"]["removed"] for p in procs):
        out += ["", "Model files show what a process opened or named, not what is resident in GPU memory."]
    if any(p["match"] in ("new", "gone") for p in procs):
        out.append("'not listed' means the process was absent from that snapshot: not running, or using too "
                   "little GPU to be listed.")
    return "\n".join(out)
