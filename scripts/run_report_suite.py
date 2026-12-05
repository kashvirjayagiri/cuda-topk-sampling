#!/usr/bin/env python3
"""One entry point for the same-V100 report experiments; no cluster-specific assumptions."""
import argparse
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ["full_sort", "hierarchical", "radix", "torch_raw", "pytorch", "faiss_raw", "faiss"]
EAGER = GRAPH + ["radik_raw", "radik"]
FOCUSED_GRAPH = ["hierarchical", "radix", "torch_raw", "faiss_raw"]
FOCUSED_EAGER = FOCUSED_GRAPH + ["radik_raw"]
NCU_METRICS = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
    "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum", "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed"]


def latency_jobs(args, output):
    """Explicit independent studies, not a Cartesian product of every variable."""
    jobs = []
    for run in range(1, args.runs+1):
        for timing in ("graph", "eager"):
            focused = args.protocol == "focused"
            jobs.append(dict(label=f"latency-{timing}-{run}", timing=timing, run=run, experiment="main",
                methods=(FOCUSED_GRAPH if timing == "graph" else FOCUSED_EAGER) if focused else
                        (GRAPH if timing == "graph" else EAGER),
                data=["data/logits/distilgpt2"] if focused else ["data/logits/distilgpt2", str(output/"synthetic")],
                datasets=10 if focused else 26, batches=[1,32] if focused else [1,8,32],
                k=[10,100] if focused else [1,10,50,100], cache=["warm"] if focused else ["warm","evict"],
                scopes=["selection"] if focused else ["selection","pipeline"], windows=args.windows))
        if args.protocol == "focused":
            jobs.append(dict(label=f"cache-graph-{run}", timing="graph", run=run, experiment="cache",
                methods=["hierarchical","radix","torch_raw"],
                data=["data/logits/distilgpt2/01_everyday.pt"], datasets=1,
                batches=[1,32], k=[10,100], cache=["warm","evict"], scopes=["selection"], windows="1"))
    return jobs


def timed_sample_count(jobs, repetitions):
    total = 0
    for job in jobs:
        windows = sum(min(32//b, int(job["windows"])) if job["windows"] != "all" else 32//b
                      for b in job["batches"])
        operations = sum(1 if m.endswith("_raw") else len(job["scopes"]) for m in job["methods"])
        total += job["datasets"]*windows*len(job["k"])*len(job["cache"])*operations*repetitions
    return total


def profile_jobs(protocol):
    if protocol == "full":
        return [(b,k,m,c) for b,k in ((1,10),(32,100))
                for m in ("hierarchical","radix","torch_raw","pytorch","faiss_raw","radik_raw")
                for c in ("warm","evict")]
    # Six warm bottleneck profiles plus a matched cache pair for H3.
    return [(b,k,m,"warm") for b,k in ((1,10),(32,100))
            for m in ("hierarchical","radix","torch_raw")] + [(1,10,"hierarchical","evict")]


def systems_methods(protocol):
    return FOCUSED_EAGER if protocol == "focused" else EAGER


def build_fingerprint(version):
    digest = hashlib.sha256(version.encode())
    for folder in ("src", "include", "third_party"):
        for path in sorted((ROOT/folder).rglob("*")):
            if path.is_file():
                digest.update(str(path.relative_to(ROOT)).encode())
                digest.update(path.read_bytes())
    for name in ("scripts/build_experiment_references.sh", "scripts/build_shared_comparison.sh"):
        digest.update((ROOT/name).read_bytes())
    digest.update(str(shutil.which(os.environ.get("NVCC", "nvcc"))).encode())
    digest.update(b"sm_70")
    return digest.hexdigest()


def library_hashes():
    names = ("libshared_comparison_python.so", "libradik_reference.so", "libfaiss_reference.so", "report_device_info")
    return {name: hashlib.sha256((ROOT/"build"/name).read_bytes()).hexdigest()
            for name in names if (ROOT/"build"/name).is_file()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["smoke", "latency", "profile", "all"], default="latency")
    p.add_argument("--protocol", choices=["focused", "full"], default="focused")
    p.add_argument("--output", type=Path)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--windows", default=None)
    p.add_argument("--repetitions", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="Print exact plan and timed-call count without using a GPU")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--profile-detail", choices=["targeted", "full"], default="targeted")
    p.add_argument("--counters", action="store_true", help="Opt in to Nsight Compute only when hardware counters are permitted")
    p.add_argument("--systems", action=argparse.BooleanOptionalAction, default=True,
                   help="Collect counter-free Systems traces in profile/all stages (default on)")
    p.add_argument("--ncu", default=os.environ.get("NCU", "ncu"))
    p.add_argument("--nsys", default=os.environ.get("NSYS", "nsys"))
    args = p.parse_args()
    args.windows = args.windows or ("1" if args.protocol == "focused" else "4")
    args.repetitions = args.repetitions if args.repetitions is not None else (31 if args.protocol == "focused" else 101)
    if args.runs < 1 or args.repetitions < 1:
        p.error("Runs and repetitions must be positive")
    if args.windows != "all" and (not args.windows.isdigit() or int(args.windows) < 1):
        p.error("--windows must be all or a positive count")
    plan = latency_jobs(args, args.output or Path("RESULTS"))
    if args.dry_run:
        print(json.dumps(dict(protocol=args.protocol, stage=args.stage,
            latency_jobs=plan if args.stage in ("latency","all") else [],
            timed_samples=timed_sample_count(plan,args.repetitions) if args.stage in ("latency","all") else 0,
            hardware_documentation=True,
            ncu_targets=profile_jobs(args.protocol) if args.counters and args.stage in ("profile","all") else [],
            systems_targets=systems_methods(args.protocol) if args.systems and args.stage in ("profile","all") else [],
            note="Counts exclude setup, correctness checks, warmups and cache conditioning."), indent=2))
        return
    os.chdir(ROOT)
    import torch
    if not torch.cuda.is_available():
        p.error("Start JupyterLab inside a CARC GPU allocation first")
    gpu = torch.cuda.get_device_properties(0)
    if (gpu.major, gpu.minor) != (7, 0) or "V100" not in gpu.name:
        p.error(f"This protocol targets V100 (sm_70); allocated GPU is {gpu.name}")
    output = (args.output or ROOT/"results"/datetime.now(timezone.utc).strftime("report-v100-%Y%m%dT%H%M%SZ")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}\nGPU: {gpu.name}\nPython: {sys.executable}", flush=True)
    state = dict(status="running", gpu=gpu.name, protocol=args.protocol, steps=[],
                 repetitions=args.repetitions, windows=args.windows,
                 counters="requested" if args.counters and args.stage in ("profile", "all") else "not_collected",
                 counter_note="CARC counter restrictions: default run does not attempt hardware counters; no cache/traffic/occupancy/stall claims.",
                 systems_requested=args.systems and args.stage in ("profile", "all"))
    if args.stage in ("latency","all"):
        state["planned_timed_samples"] = timed_sample_count(plan,args.repetitions)
        print(f"Protocol {args.protocol}: {state['planned_timed_samples']:,} timed samples", flush=True)

    def save():
        (output/"suite.json").write_text(json.dumps(state, indent=2)+"\n")

    def execute(label, command, required=True):
        print(f"[{label}] {' '.join(map(str, command))}", flush=True)
        log = output/(label+".log")
        started = time.monotonic()
        state["active_step"] = label
        save()
        with log.open("w") as f:
            result = subprocess.run(list(map(str, command)), stdout=f, stderr=subprocess.STDOUT)
        step = dict(step=label, command=list(map(str, command)), returncode=result.returncode, log=str(log),
                    elapsed_seconds=round(time.monotonic()-started, 3))
        print(f"[{label}] finished in {step['elapsed_seconds']:.1f}s", flush=True)
        state["steps"].append(step)
        state["active_step"] = None
        save()
        if result.returncode:
            print(log.read_text()[-6000:], flush=True)
            if required:
                raise RuntimeError(f"{label} failed; see {log}")
        return result.returncode == 0

    python = sys.executable
    runner = [python, "benchmarks/run_report_experiments.py"]
    try:
        version = subprocess.check_output([os.environ.get("NVCC", "nvcc"), "--version"], text=True)
        if not re.search(r"release 12\.", version):
            raise RuntimeError("Use the team's CUDA 12.x toolkit (previous build: 12.6.85). CUDA 13 cannot compile sm_70.")
        os.environ["CUDA_ARCH"] = "sm_70"
        fingerprint = build_fingerprint(version)
        stamp = ROOT/"build/report-build.json"
        saved = json.loads(stamp.read_text()) if stamp.exists() else {}
        hashes = library_hashes()
        if not args.rebuild and len(hashes) == 4 and saved == dict(fingerprint=fingerprint, libraries=hashes):
            print("Build unchanged: reusing verified library files", flush=True)
        else:
            execute("build", ["bash", "scripts/build_experiment_references.sh"])
            stamp.write_text(json.dumps(dict(fingerprint=fingerprint, libraries=library_hashes()),indent=2)+"\n")
        execute("hardware", [python, "benchmarks/collect_report_hardware.py", output/"hardware"])
        hardware = json.loads((output/"hardware/gpu_info.json").read_text())
        state["hardware_status"] = hardware["status"]
        state["hardware_warnings"] = hardware["warnings"]
        # Always run both preflights, including before profiler collection.
        smoke_graph = FOCUSED_GRAPH if args.protocol == "focused" else GRAPH
        smoke_eager = FOCUSED_EAGER if args.protocol == "focused" else EAGER
        for timing, methods in (("graph", smoke_graph), ("eager", smoke_eager)):
            execute(f"smoke-{timing}", runner+["--smoke-test", "--methods", *methods,
                "--timing", timing, "--batch-sizes", "1", "--k", "10", "--scopes", "selection",
                "--cache", "warm", "--windows", "1", "--warmup", "3", "--repetitions", "5",
                "--output", output/f"smoke-{timing}"])
        if args.stage in ("latency", "all"):
            if args.protocol == "full":
                execute("synthetic", [python, "scripts/generate_synthetic_logits.py", "--output", output/"synthetic"])
            for job in latency_jobs(args,output):
                execute(job["label"], runner+["--data", *job["data"], "--methods", *job["methods"],
                    "--timing", job["timing"], "--batch-sizes", *map(str,job["batches"]),
                    "--k", *map(str,job["k"]), "--cache", *job["cache"], "--scopes", *job["scopes"],
                    "--experiment", job["experiment"], "--windows", job["windows"],
                    "--warmup", "10" if args.protocol == "focused" else "20",
                    "--repetitions", str(args.repetitions), "--run-id", str(job["run"]),
                    "--seed", str(451+job["run"]), "--output", output/job["label"]])
            execute("analysis", [python, "benchmarks/analyze_report_experiments.py", output, "--protocol", args.protocol])
        if args.stage in ("profile", "all"):
            profile_errors = []
            if not args.counters:
                print("Hardware counters skipped (CARC default); collecting permitted documentation/timelines.", flush=True)
            elif not shutil.which(args.ncu):
                profile_errors.append("ncu not found; set NCU to a V100-compatible Nsight Compute executable")
            else:
                ncu_version = subprocess.check_output([args.ncu, "--version"], text=True)
                (output/"ncu-version.txt").write_text(ncu_version)
                match = re.search(r"(202\d)\.(\d+)", ncu_version)
                if match and tuple(map(int, match.groups())) > (2025, 2):
                    profile_errors.append("This ncu is newer than 2025.2; use the CUDA 12-era V100-compatible Nsight Compute")
                else:
                    for B, k, method, policy in profile_jobs(args.protocol):
                        label = f"ncu-{method}-B{B}-k{k}-{policy}"
                        prefix = output/label
                        target = runner+["--data", "data/logits/distilgpt2/01_everyday.pt",
                            "--methods", method, "--batch-sizes", str(B), "--k", str(k),
                            "--cache", policy, "--timing", "eager", "--profile", "--output", prefix]
                        collection = ["--set", "full"] if args.profile_detail == "full" else [
                            "--metrics", ",".join(NCU_METRICS), "--section", "LaunchStats"]
                        cmd = [args.ncu, "--target-processes", "all", "--nvtx", "--nvtx-include",
                            "report_target/", "--replay-mode", "application", "--cache-control", "none",
                            "--clock-control", "none", *collection, "-o", str(prefix), *target]
                        if not execute(label, cmd, required=False):
                            profile_errors.append(label+" failed (check counter permissions/tool compatibility in log)")
                            break
                        report = str(prefix)+".ncu-rep"
                        if not Path(report).is_file():
                            profile_errors.append(label+" produced no report; check NVTX filtering")
                            break
                        with (output/(label+".csv")).open("w") as f:
                            subprocess.run([args.ncu, "--import", report, "--page", "raw", "--csv"], stdout=f, check=True)
            # Systems tracing can still work if performance counters are restricted.
            if args.systems and shutil.which(args.nsys):
                for method in systems_methods(args.protocol):
                    label = f"nsys-{method}"
                    cmd = [args.nsys, "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none", "--export=sqlite",
                           "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "-o", output/label,
                           *runner, "--data", "data/logits/distilgpt2/01_everyday.pt", "--methods", method,
                           "--batch-sizes", "32", "--k", "100", "--cache", "warm", "--timing", "eager",
                           "--profile", "--profile-repeat", "20", "--output", output/label]
                    if not execute(label, cmd, required=False):
                        profile_errors.append(label+" failed")
                        continue
                    if not (output/(label+".sqlite")).is_file() or not (output/(label+".nsys-rep")).is_file():
                        profile_errors.append(label+" missing report/SQLite export")
                        continue
                    stats = [args.nsys, "stats", "--report", "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum",
                             "--format", "csv", "--output", str(output/(label+"-stats")), str(output/(label+".sqlite"))]
                    if not execute(label+"-stats", stats, required=False):
                        profile_errors.append(label+" stats export failed; inspect report directly")
            elif args.systems:
                profile_errors.append("nsys not found; tracing not collected")
            state["profile_errors"] = profile_errors
            if list(output.glob("nsys-*.sqlite")):
                if not execute("timeline-analysis", [python, "benchmarks/summarize_report_timelines.py", output], required=False):
                    profile_errors.append("timeline-analysis failed; inspect raw Systems reports")
            if list(output.glob("ncu-*.csv")):
                if not execute("profile-analysis", [python, "benchmarks/summarize_report_profiles.py", output], required=False):
                    profile_errors.append("profile-analysis failed; inspect raw CSVs")
            if profile_errors:
                state["status"] = "profiling_incomplete"
                print("Latency results remain usable. Profiling incomplete: " + "; ".join(profile_errors), flush=True)
            else:
                state["status"] = "complete"
        else:
            state["status"] = "complete"
        if state["status"] == "complete" and hardware["status"] != "complete":
            state["status"] = "documentation_incomplete"
            print("Measurements remain usable. Hardware documentation incomplete: " +
                  "; ".join(hardware["warnings"]), flush=True)
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    print(f"Status: {state['status']}. Results: {output}", flush=True)
    if state["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
