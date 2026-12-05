#!/usr/bin/env python3
"""Quantified Top-k latency experiments and a narrowly scoped NVTX profiling target."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from experiment_methods import AVAILABLE, ExperimentMethod, RadikLibrary, reference_versions
from experiment_support import CacheConditioner, measure, validate_method
from run_shared_comparison import command, discover_files, save_metadata
from shared_comparison_utils import (load_dataset, preflight_cases, reference_table, sha256,
                                    shared_randoms, sliced_reference, timing_stats, window_starts)
from shared_pipeline import ComparisonLibrary, TimedCall

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", nargs="+", type=Path)
    source.add_argument("--smoke-test", action="store_true")
    p.add_argument("--groups", nargs="+")
    p.add_argument("--methods", nargs="+", choices=AVAILABLE,
                   default=["hierarchical", "radix", "torch_raw", "pytorch", "radik_raw", "radik", "faiss_raw", "faiss"])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--k", nargs="+", type=int, default=[1, 10, 50, 100])
    p.add_argument("--windows", default="4")
    p.add_argument("--timing", choices=["graph", "eager"], default="eager")
    p.add_argument("--cache", nargs="+", choices=["warm", "evict"], default=["warm", "evict"])
    p.add_argument("--calls-per-sample", type=int, default=1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repetitions", type=int, default=101)
    p.add_argument("--seed", type=int, default=451)
    p.add_argument("--run-id", default="1")
    p.add_argument("--experiment", default="main", help="Separate primary and cache study comparisons")
    p.add_argument("--scopes", nargs="+", choices=["selection", "pipeline"],
                   default=["selection", "pipeline"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--library", type=Path, default=ROOT/"build/libshared_comparison_python.so")
    p.add_argument("--radik-library", type=Path, default=ROOT/"build/libradik_reference.so")
    p.add_argument("--profile", action="store_true", help="One NVTX range; no latency measurements")
    p.add_argument("--scope", choices=["selection", "pipeline"], default="selection")
    p.add_argument("--profile-repeat", type=int, default=1)
    args = p.parse_args(argv)
    for key in ("methods", "batch_sizes", "k", "cache"):
        values = getattr(args, key)
        if len(set(values)) != len(values):
            p.error(f"Duplicate --{key} values")
    if any(b < 1 for b in args.batch_sizes) or any(not 1 <= k <= 256 for k in args.k):
        p.error("Require B>=1 and 1<=k<=256")
    if args.windows != "all" and (not args.windows.isdigit() or int(args.windows) < 1):
        p.error("--windows must be all or positive")
    if args.calls_per_sample < 1 or args.repetitions < 1 or args.warmup < 0 or args.seed < 0:
        p.error("Invalid measurement counts or seed")
    if "evict" in args.cache and args.calls_per_sample != 1:
        p.error("Eviction occurs before EACH sample: use one call per sample for a cache comparison")
    if args.timing == "graph" and any(m.startswith("radik") for m in args.methods):
        p.error("Unmodified RadiK is eager-only. Compare every method in eager mode in that run.")
    if args.scopes == ["pipeline"] and any(m.endswith("_raw") for m in args.methods):
        p.error("Raw methods cannot be measured with pipeline-only scope")
    if args.profile:
        if any(len(getattr(args, key)) != 1 for key in ("methods", "batch_sizes", "k", "cache")):
            p.error("Profiling requires exactly one method, B, k and cache policy")
        if args.timing != "eager" or args.profile_repeat < 1:
            p.error("Use eager for per-kernel profiling and profile-repeat>=1")
        if args.methods[0].endswith("_raw") and args.scope == "pipeline":
            p.error("Raw selection has no canonical pipeline")
    return args


def method_scopes(args, method):
    requested = [args.scope] if args.profile else args.scopes
    return tuple(scope for scope in method.scopes if scope in requested)


def inputs(args, files):
    if files:
        for path in files:
            yield load_dataset(path)
    else:
        raw = np.random.default_rng(451).normal(size=(32, 1025)).astype(np.float32)
        yield raw, dict(name="smoke", kind="smoke", distribution="normal",
                        source_sha256=hashlib.sha256(raw.tobytes()).hexdigest())


def make_methods(args, library, radik, logits, randoms, k, stream):
    return {name: ExperimentMethod(name, library, radik, logits, randoms, k, stream, args.timing)
            for name in args.methods}


def preflight(args, library, radik, stream):
    import torch
    checks = 0
    for _, raw, k, temperature, u in preflight_cases():
        # This experiment holds temperature fixed at 1, including correctness checks.
        x = torch.from_numpy(raw.copy()).cuda()
        uniforms = torch.from_numpy(u.copy()).cuda()
        methods = make_methods(args, library, radik, x, uniforms, k, stream)
        for method in methods.values():
            ops = {scope: TimedCall(method, method.operation(scope), stream, args.timing, 1)
                   for scope in method_scopes(args, method)}
            for changed in (raw, raw[:, ::-1].copy()):
                x.copy_(torch.from_numpy(changed))
                expected = sliced_reference(reference_table(changed, [k], [1.])[k, 1.], 0, len(raw), u)
                for scope, op in ops.items():
                    validate_method(method, expected, changed, u, stream, op, scope)
                    checks += 1
            x.copy_(torch.from_numpy(raw))
    return checks


def run(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Run inside an allocated NVIDIA GPU JupyterLab session")
    files = discover_files(args)
    if args.profile and len(files) > 1:
        raise ValueError("Profile exactly one input file/group")
    if args.profile and args.output.exists():
        # Nsight application replay restarts this process at the same output path.
        previous = json.loads((args.output/"metadata.json").read_text())
        if previous.get("arguments") != json.loads(json.dumps(vars(args), default=str)):
            raise ValueError("Existing profile directory belongs to a different command")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    library, radik = ComparisonLibrary(args.library), RadikLibrary(args.radik_library)
    device = torch.device("cuda", torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)
    l2 = radik.lib.experiment_l2_bytes(device.index)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    meta = dict(status="running", created_utc=datetime.now(timezone.utc).isoformat(),
                arguments=json.loads(json.dumps(vars(args), default=str)),
                gpu=properties.name, compute_capability=[properties.major, properties.minor],
                l2_bytes=l2, sm_count=properties.multi_processor_count,
                total_memory=properties.total_memory, torch=str(torch.__version__),
                torch_cuda=torch.version.cuda, python=sys.version, references=reference_versions(),
                native_versions=library.versions(), git_commit=command("git", "rev-parse", "HEAD"),
                git_status=command("git", "status", "--porcelain"),
                nvidia_smi=command("nvidia-smi", "-q") if not args.profile else None,
                nvcc=command("nvcc", "--version") if not args.profile else None,
                pip_freeze=command(sys.executable, "-m", "pip", "freeze") if not args.profile else None,
                ncu_version=command("ncu", "--version"), nsys_version=command("nsys", "--version"),
                inputs=[dict(path=str(p), sha256=sha256(p)) for p in files],
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for folder in
                    ("benchmarks", "src", "include", "third_party/radik", "third_party/faiss", "scripts")
                    for p in (ROOT/folder).rglob("*") if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".h", ".hpp", ".sh")},
                library_sha256=sha256(args.library), radik_library_sha256=sha256(args.radik_library),
                faiss_library_sha256=sha256(ROOT/"build/libfaiss_reference.so"),
                timing_note="CUDA event interval includes dispatch/host-sync gaps in eager mode. Wall includes event and sync overhead.",
                cache_note="Warm = same operation immediately beforehand. Evict = read/write >=4x device L2, >=64MiB beforehand. Neither proves cache residency; counter-free runs measure latency sensitivity only.",
                memory_note="Per-method explicit_selection_bytes = input + selected scores/IDs + workspace. Sampler buffers and eviction buffer reported separately. Excludes graph pools, library internal temporary storage, allocator reservation, and other simultaneously allocated methods. Byte counts are not DRAM traffic.",
                raw_contract="Sorted exact values and unique original IDs, arbitrary boundary tie IDs; int32/int64 native indices retained.",
                canonical_contract="Descending score, ascending original ID; shared FP32 sampler, T=1; all repair/copies included.",
                random_note="Uniforms conditioned away from CDF boundaries for numerical validation, not sampling-distribution evidence.")
    meta_path = args.output/"metadata.json"
    save_metadata(meta_path, meta)
    try:
        with torch.no_grad(), torch.cuda.stream(stream):
            conditioner = CacheConditioner(device, l2)
            meta["eviction_buffer_bytes"] = conditioner.bytes
            if not args.profile:
                print("Checking raw and canonical outputs, ties, partial tiles and captured input changes...", flush=True)
                meta["preflight_checks"] = preflight(args, library, radik, stream)
                print(f"PASS: {meta['preflight_checks']} checks", flush=True)
            with (args.output/"summary.csv").open("w", newline="") as summary, \
                    gzip.open(args.output/"raw_timings.jsonl.gz", "wt") as raw_file:
                writer = None
                count = 0
                for raw, info in inputs(args, files):
                    if args.profile:
                        raw = raw[:args.batch_sizes[0]]
                    refs = reference_table(raw, args.k, [1.])
                    u_all = shared_randoms(refs, len(raw), 451, info["source_sha256"])
                    for B in args.batch_sizes:
                        starts = window_starts(len(raw), B, "1" if args.profile else args.windows)
                        for k in args.k:
                            x = torch.from_numpy(raw[:B].copy()).to(device)
                            u_gpu = torch.from_numpy(u_all[:B].copy()).to(device)
                            methods = make_methods(args, library, radik, x, u_gpu, k, stream)
                            operations = {(name, scope): TimedCall(method, method.operation(scope),
                                stream, args.timing, args.calls_per_sample)
                                for name, method in methods.items() for scope in method_scopes(args, method)}
                            for start in starts:
                                window, u = raw[start:start+B].copy(), u_all[start:start+B].copy()
                                x.copy_(torch.from_numpy(window))
                                u_gpu.copy_(torch.from_numpy(u))
                                expected = sliced_reference(refs[k, 1.], start, B, u)
                                for (name, scope), op in operations.items():
                                    validate_method(methods[name], expected, window, u, stream, op, scope)
                                case = dict(dataset=info["name"], kind=info["kind"],
                                    distribution=info["distribution"], source_sha256=info["source_sha256"],
                                    B=B, V=raw.shape[1], k=k, row_start=start, run_id=args.run_id,
                                    timing=args.timing, calls=args.calls_per_sample, experiment=args.experiment,
                                    input_bytes=window.nbytes, l2_bytes=l2)
                                if args.profile:
                                    name, policy = args.methods[0], args.cache[0]
                                    op = operations[name, args.scope]
                                    for _ in range(args.warmup): op()
                                    conditioner.prepare(policy, op)
                                    stream.synchronize()
                                    torch.cuda.profiler.start()
                                    torch.cuda.nvtx.range_push("report_target")
                                    for _ in range(args.profile_repeat): op()
                                    torch.cuda.nvtx.range_pop()
                                    stream.synchronize()
                                    torch.cuda.profiler.stop()
                                    validate_method(methods[name], expected, window, u, stream)
                                    meta["profile_case"] = dict(**case, method=name, scope=args.scope, cache=policy,
                                        profile_repeat=args.profile_repeat, workspace_bytes=methods[name].workspace_bytes,
                                        **methods[name].memory_footprint())
                                else:
                                    for policy in args.cache:
                                        samples = measure(operations, stream, conditioner, policy, args.warmup,
                                                          args.repetitions, args.calls_per_sample, args.seed+count)
                                        for (name, scope), values in samples.items():
                                            row = dict(**case, cache=policy, method=name, scope=scope,
                                                contract="raw" if methods[name].raw_only else "canonical",
                                                correctness="passed", repetitions=args.repetitions,
                                                workspace_bytes=methods[name].workspace_bytes,
                                                **methods[name].memory_footprint(),
                                                **timing_stats(values["event_us"]),
                                                wall_median_us=float(np.median(values["wall_us"])))
                                            if writer is None:
                                                writer = csv.DictWriter(summary, fieldnames=list(row))
                                                writer.writeheader()
                                            writer.writerow(row)
                                            raw_file.write(json.dumps(dict(case=row, **values))+"\n")
                                            count += 1
                                        # Check final timed outputs before invoking any new selector.
                                        for method in methods.values():
                                            if method.raw_only:
                                                from experiment_methods import validate_raw
                                                validate_raw(window, method.raw.scores.cpu().numpy(),
                                                             method.raw.ids.cpu().numpy(), k, expected["scores"])
                                            else:
                                                from shared_comparison_utils import validate_output, assert_unchanged
                                                # Selection-only timing leaves sampler buffers stale. Validate
                                                # using the LAST timed selection, with sampler work outside timing.
                                                method.pipeline.sample()
                                                stream.synchronize()
                                                validate_output(expected, method.pipeline.snapshot(), u)
                                        from shared_comparison_utils import assert_unchanged
                                        assert_unchanged(x.cpu().numpy(), window, "Timed input")
                                        assert_unchanged(u_gpu.cpu().numpy(), u, "Timed uniforms")
                                    summary.flush()
                            stream.synchronize()
                            del operations, methods
                            print(f"{info['name']} B={B} k={k}: validated", flush=True)
                meta.update(status="complete", rows=count)
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_metadata(meta_path, meta)


if __name__ == "__main__":
    run(parse_args())
