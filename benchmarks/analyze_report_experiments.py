#!/usr/bin/env python3
"""Paired comparisons and prespecified numeric targets; never pool cache/timing modes."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path


PAIR = ("experiment", "source_sha256", "B", "V", "k", "row_start", "run_id", "timing", "calls", "cache", "scope")
BASELINES = ("torch_raw", "pytorch", "faiss_raw", "faiss", "radik_raw", "radik", "hierarchical")


def geomean(values):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Geometric means require finite positive observations")
    return math.exp(sum(map(math.log, values))/len(values))


def pair(rows):
    cases = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in PAIR)
        if row["method"] in cases[key]:
            raise ValueError("Duplicate method/configuration/run")
        cases[key][row["method"]] = row
    result = []
    for methods in cases.values():
        for row in methods.values():
            for baseline in BASELINES:
                if baseline not in methods or baseline == row["method"]:
                    continue
                result.append(dict(**row, baseline=baseline,
                                   speedup=float(methods[baseline]["median_us"])/float(row["median_us"])))
    return result


def equal_workload_geomean(rows):
    """Equal weights to workload settings and source files, not to window counts."""
    windows = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("source_sha256", "B", "V", "k"))
        windows[key].append(float(row["speedup"]))
    return geomean([geomean(v) for v in windows.values()]) if windows else None


def hypothesis_results(comparisons, protocol="full"):
    small_grid = {("1", "10")} if protocol == "focused" else {
        (b,k) for b in ("1","8") for k in ("1","10")}
    definitions = [
        ("H1", "hierarchical", "torch_raw", 1.20, small_grid),
        ("H2", "radix", "hierarchical", 1.10, {("32","100")}),
        ("H4", "hierarchical", "faiss_raw", 0.80, small_grid),
    ]
    results = []
    for name, method, baseline, target, grid in definitions:
        selected = [r for r in comparisons if r["kind"] == "real" and r["V"] == "50257"
                    and r.get("experiment","main") == "main"
                    and r["timing"] == "graph" and r["cache"] == "warm"
                    and r["scope"] == "selection" and r["method"] == method
                    and r["baseline"] == baseline and (r["B"],r["k"]) in grid]
        by_run = defaultdict(list)
        for r in selected: by_run[r["run_id"]].append(r)
        scores = {run: equal_workload_geomean(rs) for run, rs in by_run.items()}
        datasets = {r["source_sha256"] for r in selected}
        required = {(dataset,b,k) for dataset in datasets for b,k in grid}
        complete = bool(required) and all(
            {(r["source_sha256"],r["B"],r["k"]) for r in rs} == required for rs in by_run.values())
        results.append(dict(hypothesis=name, protocol=protocol, tested_B_k=sorted(grid),
                            method=method, baseline=baseline, minimum_speedup=target,
                            per_run_geomean=scores,
                            status="insufficient_runs" if len(scores) < 3 else
                                "insufficient_coverage" if not complete else
                                "supported" if all(v >= target for v in scores.values()) else "not_supported"))
    return results


def write_csv(path, rows):
    if not rows: return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol", choices=["focused","full"], default="full")
    args = parser.parse_args()
    rows, devices = [], set()
    paths = list(args.directory.glob("latency-*/metadata.json"))+list(args.directory.glob("cache-*/metadata.json"))
    for path in sorted(paths):
        meta = json.loads(path.read_text())
        if meta["status"] != "complete":
            raise ValueError(f"Incomplete run {path.parent}")
        devices.add((meta["gpu"], tuple(meta["compute_capability"]), meta["torch"], meta["library_sha256"],
                     meta["radik_library_sha256"], meta["faiss_library_sha256"]))
        with (path.parent/"summary.csv").open() as f:
            data = list(csv.DictReader(f))
        for row in data:
            row.setdefault("experiment", "main")
        if len(data) != meta["rows"] or any(r["correctness"] != "passed" for r in data):
            raise ValueError(f"Missing or invalid rows in {path.parent}")
        rows.extend(data)
    if len(devices) != 1 or not rows:
        raise ValueError("Require completed runs on the same GPU model/software/library builds")
    comparisons = pair(rows)
    write_csv(args.directory/"paired_comparisons.csv", comparisons)
    group_fields = ("experiment", "kind", "distribution", "B", "V", "k", "run_id", "timing", "calls", "cache", "scope", "method", "baseline")
    groups = defaultdict(list)
    for row in comparisons: groups[tuple(row[k] for k in group_fields)].append(row)
    aggregate = [dict(zip(group_fields, key), geomean_speedup=equal_workload_geomean(members),
                      windows=len(members)) for key, members in groups.items()]
    write_csv(args.directory/"aggregate_comparisons.csv", aggregate)
    cache_pairs = defaultdict(dict)
    for r in rows:
        cache_pairs[tuple(r[k] for k in PAIR if k != "cache")+(r["method"],)][r["cache"]] = r
    cache_rows = []
    for policies in cache_pairs.values():
        if set(policies) != {"warm", "evict"}: continue
        warm, cold = policies["warm"], policies["evict"]
        cache_rows.append(dict(**warm, evicted_over_warm=float(cold["median_us"])/float(warm["median_us"])))
    write_csv(args.directory/"cache_effect.csv", cache_rows)
    noise = [dict(dataset=r["dataset"], experiment=r["experiment"], method=r["method"],
        B=r["B"], k=r["k"], timing=r["timing"], cache=r["cache"], run_id=r["run_id"],
        relative_p10_p90_width=(float(r["p90_us"])-float(r["p10_us"]))/float(r["median_us"])) for r in rows]
    write_csv(args.directory/"timing_variability.csv", noise)
    results = hypothesis_results(comparisons, args.protocol)
    (args.directory/"hypotheses.json").write_text(json.dumps(results, indent=2)+"\n")
    lines = ["# Hypothesis outcomes", "", "Targets were refined after the original presentation; these are follow-up tests, not preregistered predictions.", ""]
    if args.protocol == "focused":
        lines += ["Focused protocol: H1/H4 cover B=1,k=10 only; H2 covers B=32,k=100. Do not extend these claims to omitted configurations.", ""]
    for result in results:
        lines.append(f"- {result['hypothesis']}: {result['status']}; speedup target >={result['minimum_speedup']:.2f}; run values {result['per_run_geomean']}")
    lines += ["", "H3 (cache traffic mechanism) requires Nsight counters; cache_effect.csv alone cannot establish residency.",
              "", "Each run statistic weights dataset/configuration cells equally after averaging log speedups over windows. Three runs are a reproducibility check, not a population confidence interval.",
              "", "Native selectors have a stronger tie contract than raw library calls. Adapted pipeline comparisons are canonical. Do not equate speedup over a tie adapter with speedup over its bare library."]
    noisy = sum(r["relative_p10_p90_width"] > .25 for r in noise)
    lines += ["", f"Noise triage: {noisy}/{len(noise)} rows have (p90-p10)/median >25%. Inspect these rows and cross-run spread before interpreting small effects. This threshold is a triage flag, not a significance test; rerun only affected cases if needed."]
    (args.directory/"hypothesis_outcomes.md").write_text("\n".join(lines)+"\n")
    print("Wrote paired/aggregate comparisons, cache effects and hypothesis outcomes")


if __name__ == "__main__":
    main()
