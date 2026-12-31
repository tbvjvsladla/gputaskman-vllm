"""gputaskman - an htop for what's *inside* your GPU."""

from __future__ import annotations

import argparse
import math
import sys
import time

from . import __version__


def _add_vllm_endpoint_arg(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--vllm-endpoint", action="append", metavar="HOST_PID=http://127.0.0.1:PORT",
                    help="read vLLM server metrics for a user-supplied host PID mapping (repeatable)")


def _vllm_endpoint_sampler(ap: argparse.ArgumentParser, values: list[str] | None):
    if values:
        from .vllm_endpoints import EndpointSampler, endpoint_mappings

        try:
            return EndpointSampler(endpoint_mappings(values))
        except ValueError as error:
            ap.error(str(error))
    return None


def diff_main(argv: list[str]) -> None:
    import json

    ap = argparse.ArgumentParser(prog="gputaskman diff",
                                 description="Compare two --json snapshots, for example before and after loading a model.")
    ap.add_argument("before", help="earlier --json snapshot")
    ap.add_argument("after", help="later --json snapshot")
    ap.add_argument("--json", action="store_true", help="print the comparison as JSON")
    args = ap.parse_args(argv)

    from .diff import diff, load, to_text

    try:
        result = diff(load(args.before), load(args.after))
    except (OSError, ValueError) as error:
        ap.error(str(error))
    print(json.dumps(result, indent=2) if args.json else to_text(result))


def compare_main(argv: list[str]) -> None:
    import json

    ap = argparse.ArgumentParser(prog="gputaskman compare",
                                 description="Compare two gputaskman record files: device memory, how long it stayed "
                                             "high, and which process groups changed. Offline: nothing is read from the GPU.")
    ap.add_argument("baseline", help="record file from the earlier workload")
    ap.add_argument("candidate", help="record file from the later workload")
    ap.add_argument("--baseline-run", type=int, help="1-based run to use when the baseline file has several runs")
    ap.add_argument("--candidate-run", type=int, help="1-based run to use when the candidate file has several runs")
    ap.add_argument("--vram-above-gib", type=float,
                    help="also estimate seconds strictly above this many GiB of device VRAM")
    ap.add_argument("--json", action="store_true", help="print the comparison as JSON")
    args = ap.parse_args(argv)
    if args.vram_above_gib is not None and (not math.isfinite(args.vram_above_gib) or args.vram_above_gib < 0):
        ap.error("--vram-above-gib must be a finite number zero or greater")

    from .compare import compare_paths, to_text

    try:
        result = compare_paths(args.baseline, args.candidate, baseline_run=args.baseline_run,
                               candidate_run=args.candidate_run, threshold_gib=args.vram_above_gib)
    except (OSError, UnicodeError, ValueError) as error:
        ap.error(str(error))
    print(json.dumps(result, indent=2) if args.json else to_text(result))


def summary_main(argv: list[str]) -> None:
    import json

    from .summary import TOP, load, summarize, to_text

    ap = argparse.ArgumentParser(prog="gputaskman summary",
                                 description="Summarize a gputaskman record file: average and peak readings per run, "
                                             "and the top processes by the larger of peak VRAM and compressed graphics.")
    ap.add_argument("file", help="JSON Lines file written by gputaskman record")
    ap.add_argument("--run", type=int, help="1-based run to summarize when the file has several runs")
    ap.add_argument("--top", type=int, default=TOP,
                    help=f"limit each text list of processes or growth findings per run (default {TOP}; 0 hides rows)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--vram-growth", action="store_true",
                    help="also report processes whose measured VRAM kept rising")
    args = ap.parse_args(argv)
    if args.top < 0:
        ap.error("--top must be an integer zero or greater")

    try:
        samples, skipped = load(args.file)
    except (OSError, UnicodeError) as error:
        ap.error(str(error))
    if not samples:
        ap.error(f"{args.file} has no gputaskman record snapshots")
    try:
        result = summarize(samples, skipped, vram_growth=args.vram_growth, run=args.run, path=args.file)
    except ValueError as error:
        ap.error(str(error))
    print(json.dumps(result, indent=2) if args.json else to_text(result, top=args.top))


def _check_platform() -> None:
    if sys.platform not in ("win32", "darwin") and not sys.platform.startswith("linux"):
        sys.exit("gputaskman supports Windows (WDDM), Linux/WSL (NVML, or amdgpu/Intel DRM) and macOS (Apple Silicon) only.")


def _check_gpu(ap: argparse.ArgumentParser, index: int | None) -> None:
    if index:
        from .collector import enumerate_adapters, select_adapter

        try:
            select_adapter(enumerate_adapters(), index)
        except ValueError as error:
            ap.error(str(error))


def record_main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="gputaskman record",
                                 description="Append one --json snapshot per interval to a JSON Lines file, "
                                             "for example to keep what a long run did to the GPU.")
    ap.add_argument("-o", "--output", required=True, help="file to append to, one --json snapshot per line")
    ap.add_argument("--gpu", type=int, default=0, help="GPU to record (default 0; gputaskman --list-gpus shows the indexes)")
    ap.add_argument("-i", "--interval", type=float, default=1.0, help="seconds between samples (default 1)")
    ap.add_argument("--duration", type=float,
                    help="stop after this many seconds (default: until Ctrl+C); "
                         "with --vram-above-gib the wait counts toward this limit")
    ap.add_argument("--vram-above-gib", type=float,
                    help="wait and keep one capture when device VRAM used is strictly above this many GiB; "
                         "kept history is capped at 64 MiB and warns once if older samples are dropped; "
                         "the output file is not created or changed until a trigger")
    ap.add_argument("--before", type=float,
                    help="seconds of history to keep before the trigger (default 60 with --vram-above-gib)")
    ap.add_argument("--after", type=float,
                    help="seconds to keep recording after the trigger (default 30 with --vram-above-gib)")
    ap.add_argument("--no-host", action="store_true",
                    help="WSL: don't read Windows host GPU counters through interop (WSL VM total, Windows apps)")
    ap.add_argument("--no-system", action="store_true", help="don't sample system RAM/CPU: no system section in the records")
    ap.add_argument("--config", help="path to gputaskman YAML config file")
    _add_vllm_endpoint_arg(ap)
    args = ap.parse_args(argv)
    if args.config is not None and args.vllm_endpoint:
        ap.error("--config and --vllm-endpoint cannot be combined")
    endpoints = _vllm_endpoint_sampler(ap, args.vllm_endpoint)
    if args.gpu < 0:
        ap.error("--gpu must be a non-negative index")
    if not math.isfinite(args.interval) or args.interval <= 0:
        ap.error("--interval must be a finite number greater than zero")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        ap.error("--duration must be a finite number greater than zero")
    trigger = args.vram_above_gib is not None
    if (args.before is not None or args.after is not None) and not trigger:
        ap.error("--before and --after need --vram-above-gib")
    before = after = threshold = None
    if trigger:
        if not math.isfinite(args.vram_above_gib) or args.vram_above_gib < 0:
            ap.error("--vram-above-gib must be a finite number zero or greater")
        from .capture import Capture, threshold_bytes
        try:
            threshold = threshold_bytes(args.vram_above_gib)
        except ValueError as error:
            ap.error(str(error))
        before = 60.0 if args.before is None else args.before
        after = 30.0 if args.after is None else args.after
        if not math.isfinite(before) or before < 0:
            ap.error("--before must be a finite number zero or greater")
        if not math.isfinite(after) or after < 0:
            ap.error("--after must be a finite number zero or greater")
    _check_platform()
    _check_gpu(ap, args.gpu)

    from .config import ConfigError, load_config

    try:
        config = load_config(args.config) if args.config is not None else None
    except ConfigError as error:
        ap.error(str(error))

    from .record import append_to, check_destination, run, run_capture, source

    options = {}
    if endpoints:
        options["vllm_endpoints"] = endpoints
    if config is not None:
        options["config"] = config
    if not trigger:
        try:
            out = append_to(args.output)
        except OSError as error:
            ap.error(f"cannot write {args.output}: {error}")
        count = 0
        try:
            with out, source(args.gpu, host=not args.no_host, system=not args.no_system,
                             **options) as sample:
                span = f" for {args.duration:g} s" if args.duration is not None else ""
                print(f"Recording GPU {args.gpu} every {args.interval:g} s{span} to {args.output}; "
                      "press Ctrl+C to stop.", file=sys.stderr)
                count = run(sample, out, interval=args.interval, duration=args.duration)
        except KeyboardInterrupt:
            pass  # Ctrl+C while starting up: nothing was recorded yet
        except OSError as error:
            ap.exit(1, f"{ap.prog}: recording to {args.output} failed: {error}\n")
        print(f"Recorded {count} sample(s) to {args.output}", file=sys.stderr)
        return

    try:
        check_destination(args.output)
    except OSError as error:
        ap.error(f"cannot write {args.output}: {error}")

    count = 0
    triggered = shortened = interrupted = False
    try:
        with source(args.gpu, host=not args.no_host, system=not args.no_system,
                    **options) as sample:
            span = f" for {args.duration:g} s" if args.duration is not None else ""
            print(f"Waiting on GPU {args.gpu} every {args.interval:g} s{span} for VRAM above "
                  f"{args.vram_above_gib:g} GiB, keeping {before:g} s before and {after:g} s after, "
                  f"to {args.output}; press Ctrl+C to stop.", file=sys.stderr)
            count, triggered, shortened, interrupted = run_capture(
                sample, args.output, Capture(threshold, before, after),
                interval=args.interval, duration=args.duration)
    except KeyboardInterrupt:
        interrupted = True
    except OSError as error:
        ap.exit(1, f"{ap.prog}: recording to {args.output} failed: {error}\n")
    if not triggered:
        if interrupted:
            print(f"Stopped before any sample rose above {args.vram_above_gib:g} GiB; "
                  f"{args.output} was left unchanged.", file=sys.stderr)
        else:
            print(f"No sample rose above {args.vram_above_gib:g} GiB; {args.output} was left unchanged.",
                  file=sys.stderr)
        return
    if count == 0:
        print(f"Stopped before anything was written to {args.output}.", file=sys.stderr)
        return
    if shortened:
        print(f"Capture stopped before the {after:g} s post-trigger window finished.", file=sys.stderr)
    print(f"Recorded {count} sample(s) to {args.output}", file=sys.stderr)


def replay_main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="gputaskman replay",
                                 description="Play a gputaskman record file in the terminal. Offline: nothing is read from the GPU.")
    ap.add_argument("file", help="JSON Lines file written by gputaskman record")
    args = ap.parse_args(argv)
    from .replay import RecordingError, load_recording, run_replay

    try:
        recording = load_recording(args.file)
    except RecordingError as error:
        ap.error(str(error))
    try:
        run_replay(recording)
    except KeyboardInterrupt:
        pass
    finally:
        recording.close()
    for warning in recording.warnings:
        print(warning, file=sys.stderr)


def main() -> None:
    # Windows gives a pipe or a file the ANSI code page, which can't hold every process name or path.
    # Print those characters as backslash escapes instead of losing the whole report to UnicodeEncodeError.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if len(sys.argv) > 1 and sys.argv[1] == "diff":
        return diff_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "record":
        return record_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        return summary_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        return compare_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "replay":
        return replay_main(sys.argv[2:])
    ap = argparse.ArgumentParser(prog="gputaskman", description="What's inside your GPU: per-process VRAM, engines, and LLM weights/KV-cache breakdown.",
                                 epilog="gputaskman diff BEFORE.json AFTER.json compares two --json snapshots; "
                                        "gputaskman record -o FILE appends one --json snapshot per interval to FILE; "
                                        "gputaskman summary FILE summarizes a record file; "
                                        "gputaskman replay FILE plays a recording back offline; "
                                        "gputaskman compare BASELINE.jsonl CANDIDATE.jsonl compares two recordings offline.")
    ap.add_argument("--once", action="store_true", help="print one snapshot and exit (no TUI)")
    ap.add_argument("--json", action="store_true", help="print one JSON snapshot and exit (implies --once)")
    ap.add_argument("--gpu", type=int, help="show only this GPU (TUI default: all; one-shot default: 0)")
    ap.add_argument("--list-gpus", action="store_true", help="list selectable GPU adapters and exit")
    ap.add_argument("--sensors", action="store_true",
                    help="print, as JSON, what each temperature source returned for the selected GPU and exit "
                         "(read-only; for bug reports)")
    ap.add_argument("--no-host", action="store_true",
                    help="WSL: don't read Windows host GPU counters through interop (WSL VM total, Windows apps)")
    ap.add_argument("--no-system", action="store_true",
                    help="don't sample system RAM/CPU: no TUI panel or RAM/CPU%% columns, no system section in --once/--json")
    ap.add_argument("-i", "--interval", type=float, default=1.0, help="refresh seconds (default 1)")
    ap.add_argument("--config", help="path to gputaskman YAML config file")
    ap.add_argument("--version", action="version", version=f"gputaskman {__version__}")
    _add_vllm_endpoint_arg(ap)
    args = ap.parse_args()
    if args.config is not None and args.vllm_endpoint:
        ap.error("--config and --vllm-endpoint cannot be combined")
    endpoints = _vllm_endpoint_sampler(ap, args.vllm_endpoint)
    if args.gpu is not None and args.gpu < 0:
        ap.error("--gpu must be a non-negative index")
    if not math.isfinite(args.interval) or args.interval <= 0:
        ap.error("--interval must be a finite number greater than zero")

    _check_platform()

    if args.list_gpus:
        from .collector import BACKEND, enumerate_adapters, ordered_adapters
        from .dxgi import VENDOR_AMD
        from .tcc import TccAdapter, tcc_discovery_status

        found = enumerate_adapters()
        adapters = ordered_adapters(found)
        for i, adapter in enumerate(adapters):
            if isinstance(adapter, TccAdapter):
                bus, device, function = adapter.pci_address
                pci = f"{adapter.pci_domain:08x}:" if adapter.pci_domain else ""
                luid = f", LUID 0x{adapter.luid:016x}" if adapter.has_pdh_luid else ""
                print(f"{i}: {adapter.name} ({adapter.vendor}, {adapter.driver_model} compute-only, "
                      f"PCI {pci}{bus:02x}:{device:02x}.{function:x}{luid})")
            else:
                print(f"{i}: {adapter.name} ({adapter.vendor}, LUID 0x{adapter.luid & 0xffffffffffffffff:016x})")
            if adapter.identity_status:
                print(f"   {adapter.identity_status}")
        if virtual := sorted({a.name for a in found if a.root_display}):
            print(f"Hidden (virtual display, no GPU to monitor): {', '.join(virtual)}", file=sys.stderr)
        if hidden := sorted({a.name for a in found if a.software and not a.root_display}):
            print(f"Hidden (software rendering, no GPU to monitor): {', '.join(hidden)}", file=sys.stderr)
        if virtual or hidden:
            if not adapters:
                print("No hardware GPU found; check that its display driver is installed and enabled.", file=sys.stderr)
        status = tcc_discovery_status()
        if status:
            print(f"TCC/MCDM discovery: {status}", file=sys.stderr)
        if BACKEND == "wsl" and (not adapters or any(a.vendor_id == VENDOR_AMD for a in adapters)):
            from .amdsmi import amdsmi_status

            if status := amdsmi_status():
                print(status, file=sys.stderr)
        return

    _check_gpu(ap, args.gpu)

    from .config import ConfigError, load_config

    try:
        config = load_config(args.config) if args.config is not None else None
    except ConfigError as error:
        ap.error(str(error))

    if args.sensors:
        import json

        from .collector import Collector
        from .sensors import report

        try:
            c = Collector(args.gpu or 0, host=False, config=config)
        except ValueError as error:
            ap.error(str(error))
        try:
            print(json.dumps(report(c), indent=2))
        finally:
            c.close()
        return

    if args.once or args.json:
        from .collector import Collector
        from .host import HostSampler
        from .report import dump

        try:
            if config is not None:
                c = Collector(args.gpu or 0, scan_budget=None, host=not args.no_host, config=config)  # one-shot: identify everything now
            else:
                c = Collector(args.gpu or 0, scan_budget=None, host=not args.no_host)  # one-shot: identify everything now
        except ValueError as error:
            ap.error(str(error))
        try:
            if c.host is not None:
                c.host.wait(15.0)  # WSL: the first Windows counter sample takes several seconds
            if hasattr(c.counters, "warm_up"):
                c.counters.warm_up(15.0)  # macOS: per-process GPU memory comes from a background footprint pass
            sampler, system, system_error = None, None, None
            if not args.no_system:
                try:
                    sampler = HostSampler()
                    sampler.sample()  # per-process CPU% is a rate too; this primes it
                except Exception as error:  # system RAM/CPU is extra: its failure must not cost the GPU report
                    sampler, system_error = None, f"{type(error).__name__}: {error}"
            time.sleep(1.0)  # engine utilization is a rate; needs two samples
            snapshot = c.sample()
            if endpoints:
                snapshot.vllm_endpoints = endpoints.sample()
            if sampler:
                try:
                    system = sampler.sample()
                except Exception as error:
                    system_error = f"{type(error).__name__}: {error}"
            print(dump(snapshot, args.json, system, system_error))
        finally:
            c.close()
        return

    from .app import GpuTaskManager

    GpuTaskManager(gpu_index=args.gpu, interval=args.interval, host=not args.no_host, system=not args.no_system,
                   vllm_endpoints=endpoints, config=config).run()
