"""CPU checks for experiment semantics and analysis; GPU preflight runs in the suite."""
import contextlib
import io
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
from experiment_methods import validate_raw
from run_report_experiments import parse_args
from analyze_report_experiments import pair, equal_workload_geomean, hypothesis_results
from summarize_report_profiles import parse_report, aggregate


def row(method="hierarchical", latency=10, **changes):
    result = dict(source_sha256="a", B="1", V="50257", k="10", row_start="0", run_id="1",
                  timing="graph", calls="1", cache="warm", scope="selection", method=method,
                  median_us=latency, kind="real")
    result.update(changes)
    return result


class ReportTests(unittest.TestCase):
    def test_raw_boundary_ties_allow_different_valid_ids(self):
        raw = np.array([[5, 4, 4, -1]], np.float32)
        validate_raw(raw, [[5, 4]], np.array([[0, 2]]), 2)
        for scores, ids in (([[5, 5]], [[0, 0]]), ([[5, -1]], [[0, 3]]),
                            ([[5, 4]], [[0, 9]]), ([[4, 5]], [[1, 0]]),
                            ([[5, 4]], [[1, 2]])):
            with self.assertRaises(ValueError):
                validate_raw(raw, scores, np.array(ids), 2)

    def test_incompatible_measurement_modes_rejected(self):
        base = ["--smoke-test", "--output", "/tmp/not-created-report-test"]
        for extra in (["--timing", "graph"], ["--calls-per-sample", "10"],
                      ["--methods", "torch_raw", "--profile", "--scope", "pipeline"],
                      ["--batch-sizes", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(base+extra)
        args = parse_args(base+["--timing", "graph", "--methods", "faiss_raw", "hierarchical"])
        self.assertEqual(args.calls_per_sample, 1)

    def test_never_pairs_across_cache_or_timing(self):
        rows = [row(), row("torch_raw", 20), row("torch_raw", 100, cache="evict"),
                row("torch_raw", 500, timing="eager")]
        ratios = [r for r in pair(rows) if r["method"] == "hierarchical" and r["baseline"] == "torch_raw"]
        self.assertEqual(len(ratios), 1)
        self.assertEqual(ratios[0]["speedup"], 2)
        with self.assertRaises(ValueError): pair(rows+[rows[0]])

    def test_windows_do_not_overweight_workloads(self):
        rows = [dict(row(row_start=str(i)), speedup=4.) for i in range(8)]
        rows.append(dict(row(source_sha256="b"), speedup=1.))
        self.assertAlmostEqual(equal_workload_geomean(rows), 2.)

    def test_targets_require_three_runs_and_all_runs_pass(self):
        rows = []
        for run, latency in (("1", 10), ("2", 10), ("3", 19)):
            rows.extend([row(run_id=run, latency=latency), row("torch_raw", 20, run_id=run)])
        self.assertEqual(hypothesis_results(pair(rows[:4]))[0]["status"], "insufficient_runs")
        self.assertEqual(hypothesis_results(pair(rows))[0]["status"], "not_supported")

    def test_missing_profile_metric_is_not_zero(self):
        text = '''==PROF== header
"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"1","select","gpu__time_duration.sum","nsecond","2,000"
"1","select","dram__bytes_read.sum","byte","1024"
"2","merge","gpu__time_duration.sum","usecond","3"
'''
        totals = aggregate(parse_report(text))
        self.assertEqual(totals["kernel_count"], 2)
        self.assertEqual(totals["kernel_us"], 5)
        self.assertEqual(totals["dram_read_bytes"], "")
        with self.assertRaises(ValueError): parse_report("No kernels profiled")


if __name__ == "__main__":
    unittest.main()
