#!/usr/bin/env python3
"""Collect runtime device limits and compiled resources without GPU counters."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RESOURCE_FIELDS = dict(REG="registers_per_thread", STACK="stack_bytes_per_thread",
                       SHARED="static_shared_bytes_per_block", LOCAL="local_bytes_per_thread")


def parse_resources(text, library):
    rows, arch, function = [], "", None
    for line in text.splitlines():
        match = re.search(r"arch\s*=\s*(sm_\d+)", line)
        if match:
            arch, function = match[1], None
        # CUDA versions print either "Function name:" or "Function : name".
        match = re.search(r"^\s*Function\s+(?::\s*)?(.+?)\s*:?\s*$", line)
        if match:
            function = match[1].strip()
        values = dict(re.findall(r"\b(REG|STACK|SHARED|LOCAL)\s*:\s*(\d+)", line))
        if function and values:
            rows.append(dict(library=library, architecture=arch, function=function,
                **{column: int(values[key]) if key in values else ""
                   for key, column in RESOURCE_FIELDS.items()}))
            function = None
    return rows


def collect(output):
    output.mkdir(parents=True, exist_ok=True)
    gpu = json.loads(subprocess.check_output([str(ROOT/"build/report_device_info")], text=True))
    warnings, rows = [], []
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    sibling = Path(nvcc).resolve().with_name("cuobjdump") if nvcc else None
    tool = os.environ.get("CUOBJDUMP") or (str(sibling) if sibling and sibling.is_file()
                                          else shutil.which("cuobjdump"))
    for name in ("libshared_comparison_python.so", "libfaiss_reference.so", "libradik_reference.so"):
        if not tool:
            warnings.append(f"{name}: cuobjdump unavailable; compiled resources not collected")
            continue
        try:
            result = subprocess.run([tool, "--dump-resource-usage", str(ROOT/"build"/name)],
                                    capture_output=True, text=True, timeout=120)
            (output/(name+".resources.txt")).write_text(result.stdout+result.stderr)
            parsed = parse_resources(result.stdout, name)
            if result.returncode or not parsed:
                warnings.append(f"{name}: resource extraction failed or no functions parsed; see raw text")
            else:
                rows.extend(parsed)
        except (OSError, subprocess.TimeoutExpired) as exc:
            warnings.append(f"{name}: {exc}")
    with (output/"compiled_kernel_resources.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["library", "architecture", "function", *RESOURCE_FIELDS.values()])
        writer.writeheader()
        writer.writerows(rows)
    info = dict(status="partial" if warnings else "complete", gpu=gpu,
        source="cudaGetDeviceProperties, visible device 0", cuobjdump=tool, warnings=warnings,
        notes=["Device values are capacity/architectural limits, not measured utilization. Reported clocks are not observed experiment clocks.",
               "Compiled resources cover project/Faiss/RadiK binaries, including functions that may not execute. PyTorch resources come from Systems launch records when available.",
               "Static shared memory excludes launch-time dynamic shared memory. Stack/local sizes are allocations, not measured spill traffic.",
               "No achieved occupancy, cache hit rate, DRAM bandwidth/traffic, or warp-stall counters are collected here."],
        unavailable_hardware_counters=["L1/L2 hit rates", "DRAM traffic/bandwidth", "achieved occupancy", "warp stalls"])
    (output/"gpu_info.json").write_text(json.dumps(info, indent=2)+"\n")
    lines = ["# Counter-free GPU information", "", "| Device property | Value |", "|---|---|"]
    lines.extend(f"| {key} | {value} |" for key, value in gpu.items())
    lines += ["", *["- "+note for note in info["notes"]], "",
              f"Compiled resource records: {len(rows)}. See compiled_kernel_resources.csv and raw dumps."]
    lines += ["", *["Warning: "+warning for warning in warnings]]
    (output/"gpu_info.md").write_text("\n".join(lines)+"\n")
    print(f"Hardware documentation: {info['status']}; {len(rows)} compiled function records", flush=True)
    for warning in warnings:
        print(warning, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    collect(p.parse_args().output)
