"""CPU checks for experiment semantics and analysis; GPU preflight runs in the suite."""
import contextlib
import io
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
from experiment_methods import validate_raw
from run_report_experiments import parse_args, method_scopes
from analyze_report_experiments import pair, equal_workload_geomean, hypothesis_results
from summarize_report_profiles import parse_report, aggregate
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from run_report_suite import latency_jobs, timed_sample_count, profile_jobs


def row(method="hierarchical", latency=10, **changes):
    result = dict(source_sha256="a", B="1", V="50257", k="10", row_start="0", run_id="1",
                  timing="graph", calls="1", cache="warm", scope="selection", method=method,
                  median_us=latency, kind="real", experiment="main")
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
        args.scopes = ["selection"]
        self.assertEqual(method_scopes(args, SimpleNamespace(scopes=("selection","pipeline"))), ("selection",))

    def test_focused_analysis_writes_scoped_outcomes(self):
        import csv
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for run in ("1","2","3"):
                folder = root/f"latency-graph-{run}"
                folder.mkdir()
                metadata = dict(status="complete", rows=2, gpu="V100", compute_capability=[7,0],
                    torch="test", library_sha256="a", radik_library_sha256="b", faiss_library_sha256="c")
                (folder/"metadata.json").write_text(json.dumps(metadata))
                rows = [row(method=m,latency=t,run_id=run,dataset="test",distribution="model_outputs",
                    correctness="passed",p10_us=t*.95,p90_us=t*1.05) for m,t in (("hierarchical",10),("torch_raw",20))]
                with (folder/"summary.csv").open("w") as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            script=Path(__file__).resolve().parents[1]/"benchmarks/analyze_report_experiments.py"
            subprocess.run([sys.executable,str(script),str(root),"--protocol","focused"],check=True,capture_output=True)
            h=json.loads((root/"hypotheses.json").read_text())[0]
            self.assertEqual(h["status"],"supported")
            self.assertEqual(h["tested_B_k"],[["1","10"]])
            self.assertTrue((root/"timing_variability.csv").is_file())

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
        self.assertEqual(hypothesis_results(pair(rows[:4]), "focused")[0]["status"], "insufficient_runs")
        self.assertEqual(hypothesis_results(pair(rows), "focused")[0]["status"], "not_supported")
        self.assertEqual(hypothesis_results(pair(rows), "full")[0]["status"], "insufficient_coverage")

    def test_cache_study_never_duplicates_primary_pairs(self):
        rows = [row(), row("torch_raw",20), row(experiment="cache"),
                row("torch_raw",30,experiment="cache")]
        results = [r for r in pair(rows) if r["method"] == "hierarchical"]
        self.assertEqual({(r["experiment"],r["speedup"]) for r in results}, {("main",2.),("cache",3.)})

    def test_focused_protocol_covers_new_claims_without_full_grid(self):
        focused = latency_jobs(SimpleNamespace(protocol="focused", runs=3, windows="1"), Path("out"))
        full = latency_jobs(SimpleNamespace(protocol="full", runs=3, windows="4"), Path("out"))
        self.assertEqual(timed_sample_count(focused,31),35712)
        self.assertEqual(timed_sample_count(full,101),15314832)
        self.assertTrue(all(j["scopes"] == ["selection"] and "full_sort" not in j["methods"] for j in focused))
        self.assertTrue(all(j["timing"] == "eager" for j in focused if "radik_raw" in j["methods"]))
        self.assertEqual(len(profile_jobs("focused")),7)
        self.assertEqual(len(profile_jobs("full")),24)
        targets = profile_jobs("focused")
        self.assertIn((1,10,"hierarchical","warm"),targets)
        self.assertIn((1,10,"hierarchical","evict"),targets)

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
