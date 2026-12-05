#!/usr/bin/env python3
"""Summarize exported Nsight counters; preserve per-kernel CSVs as the source of truth."""
import argparse
import csv
import io
from pathlib import Path

METRICS = {
    "gpu__time_duration.sum": "kernel_us",
    "dram__bytes_read.sum": "dram_read_bytes",
    "dram__bytes_write.sum": "dram_write_bytes",
    "lts__t_sectors_op_read.sum": "l2_read_sectors",
    "lts__t_sectors_op_write.sum": "l2_write_sectors",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_throughput_pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct",
    "lts__t_sector_hit_rate.pct": "l2_hit_pct",
}


def parse_report(text):
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if "Kernel Name" in line and "Metric Name" in line), None)
    if start is None:
        raise ValueError("No raw metric header; profiler may have collected no kernels")
    kernels = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        metric = row.get("Metric Name")
        if metric not in METRICS: continue
        key = (row.get("ID", ""), row.get("Kernel Name", ""))
        entry = kernels.setdefault(key, dict(kernel_id=key[0], kernel_name=key[1]))
        value = row.get("Metric Value", "").replace(",", "")
        try: value = float(value)
        except ValueError: continue
        unit = row.get("Metric Unit", "")
        if metric == "gpu__time_duration.sum":
            multiplier = {"nsecond": .001, "usecond": 1., "msecond": 1000., "second": 1e6}.get(unit)
        elif metric.startswith("dram__bytes"):
            multiplier = {"byte": 1., "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}.get(unit)
        elif metric.startswith("lts__t_sectors_op"):
            multiplier = {"sector": 1., "Ksector": 1e3, "Msector": 1e6, "Gsector": 1e9}.get(unit)
        else:
            multiplier = 1. if unit in ("%", "percent") else None
        if multiplier is not None: entry[METRICS[metric]] = value*multiplier
    if not kernels:
        raise ValueError("No recognized counters; inspect raw export/tool version")
    return list(kernels.values())


def aggregate(kernels):
    result = dict(kernel_count=len(kernels))
    additive = ("kernel_us", "dram_read_bytes", "dram_write_bytes", "l2_read_sectors", "l2_write_sectors")
    for field in additive:
        # Missing does not mean zero. Never publish a partial sum as whole-selector traffic.
        result[field] = sum(k[field] for k in kernels) if all(field in k for k in kernels) else ""
    for field in ("achieved_occupancy_pct", "sm_throughput_pct", "dram_throughput_pct", "l2_hit_pct"):
        present = [k for k in kernels if field in k and "kernel_us" in k]
        denom = sum(k["kernel_us"] for k in present)
        result[field+"_duration_weighted"] = sum(k[field]*k["kernel_us"] for k in present)/denom if denom else ""
        result[field+"_kernels_covered"] = len(present)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    rows = []
    for path in sorted(args.directory.glob("ncu-*.csv")):
        rows.append(dict(report=path.stem, **aggregate(parse_report(path.read_text()))))
    if not rows: raise ValueError("No ncu CSV exports found")
    with (args.directory/"profile_totals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote profile_totals.csv; duration-weighted percentages are descriptive, not pooled hardware rates")


if __name__ == "__main__":
    main()
