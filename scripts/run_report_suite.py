#!/usr/bin/env python3
"""One entry point for the same-V100 report experiments; no cluster-specific assumptions."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ["full_sort", "hierarchical", "radix", "torch_raw", "pytorch", "faiss_raw", "faiss"]
EAGER = GRAPH + ["radik_raw", "radik"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["smoke", "latency", "profile", "all"], default="all")
    p.add_argument("--output", type=Path)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--windows", default="4")
    p.add_argument("--repetitions", type=int, default=101)
    p.add_argument("--ncu", default=os.environ.get("NCU", "ncu"))
    p.add_argument("--nsys", default=os.environ.get("NSYS", "nsys"))
    args = p.parse_args()
    if args.runs < 1 or args.repetitions < 1:
        p.error("Runs and repetitions must be positive")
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
    state = dict(status="running", gpu=gpu.name, steps=[])

    def save():
        (output/"suite.json").write_text(json.dumps(state, indent=2)+"\n")

    def execute(label, command, required=True):
        print(f"[{label}] {' '.join(map(str, command))}", flush=True)
        log = output/(label+".log")
        with log.open("w") as f:
            result = subprocess.run(list(map(str, command)), stdout=f, stderr=subprocess.STDOUT)
        step = dict(step=label, command=list(map(str, command)), returncode=result.returncode, log=str(log))
        state["steps"].append(step)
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
        execute("build", ["bash", "scripts/build_experiment_references.sh"])
        # Always run both preflights, including before profiler collection.
        for timing, methods in (("graph", GRAPH), ("eager", EAGER)):
            execute(f"smoke-{timing}", runner+["--smoke-test", "--methods", *methods,
                "--timing", timing, "--batch-sizes", "1", "8", "--k", "1", "10", "100",
                "--windows", "1", "--warmup", "3", "--repetitions", "5",
                "--output", output/f"smoke-{timing}"])
        if args.stage in ("latency", "all"):
            execute("synthetic", [python, "scripts/generate_synthetic_logits.py", "--output", output/"synthetic"])
            data = ["data/logits/distilgpt2", str(output/"synthetic")]
            for repeat in range(1, args.runs+1):
                for timing, methods in (("graph", GRAPH), ("eager", EAGER)):
                    label = f"latency-{timing}-{repeat}"
                    execute(label, runner+["--data", *data, "--methods", *methods, "--timing", timing,
                        "--windows", args.windows, "--repetitions", str(args.repetitions),
                        "--run-id", str(repeat), "--seed", str(451+repeat), "--output", output/label])
            execute("analysis", [python, "benchmarks/analyze_report_experiments.py", output])
        if args.stage in ("profile", "all"):
            profile_errors = []
            if not shutil.which(args.ncu):
                profile_errors.append("ncu not found; set NCU to a V100-compatible Nsight Compute executable")
            else:
                ncu_version = subprocess.check_output([args.ncu, "--version"], text=True)
                (output/"ncu-version.txt").write_text(ncu_version)
                match = re.search(r"(202\d)\.(\d+)", ncu_version)
                if match and tuple(map(int, match.groups())) > (2025, 2):
                    profile_errors.append("This ncu is newer than 2025.2; use the CUDA 12-era V100-compatible Nsight Compute")
                else:
                    for B, k in ((1, 10), (32, 100)):
                        for method in ("hierarchical", "radix", "torch_raw", "pytorch", "faiss_raw", "radik_raw"):
                            for policy in ("warm", "evict"):
                                label = f"ncu-{method}-B{B}-k{k}-{policy}"
                                prefix = output/label
                                target = runner+["--data", "data/logits/distilgpt2/01_everyday.pt",
                                    "--methods", method, "--batch-sizes", str(B), "--k", str(k),
                                    "--cache", policy, "--timing", "eager", "--profile", "--output", prefix]
                                # Application replay reruns the cache preparation before each pass.
                                # Kernel replay with cache-control=all would erase that experiment.
                                cmd = [args.ncu, "--target-processes", "all", "--nvtx", "--nvtx-include",
                                    "report_target/", "--replay-mode", "application", "--cache-control", "none",
                                    "--clock-control", "none", "--set", "full", "-o", str(prefix), *target]
                                if not execute(label, cmd, required=False):
                                    profile_errors.append(label+" failed (check counter permissions/tool compatibility in log)")
                                    break
                                report = str(prefix)+".ncu-rep"
                                if not Path(report).is_file():
                                    profile_errors.append(label+" produced no report; check NVTX filtering")
                                    break
                                with (output/(label+".csv")).open("w") as f:
                                    subprocess.run([args.ncu, "--import", report, "--page", "raw", "--csv"], stdout=f, check=True)
                            if profile_errors: break
                        if profile_errors: break
            # Systems tracing can still work if performance counters are restricted.
            if shutil.which(args.nsys):
                for method in ("hierarchical", "radix", "torch_raw", "pytorch", "faiss_raw", "radik_raw"):
                    label = f"nsys-{method}"
                    cmd = [args.nsys, "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
                           "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "-o", output/label,
                           *runner, "--data", "data/logits/distilgpt2/01_everyday.pt", "--methods", method,
                           "--batch-sizes", "32", "--k", "100", "--cache", "warm", "--timing", "eager",
                           "--profile", "--profile-repeat", "20", "--output", output/label]
                    if not execute(label, cmd, required=False): profile_errors.append(label+" failed")
            else:
                profile_errors.append("nsys not found; tracing not collected")
            state["profile_errors"] = profile_errors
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
