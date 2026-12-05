# V100 follow-up experiments for the final report

## CARC counter restrictions and permitted artifacts

CARC denied hardware performance-counter access. The default `--stage all` now
skips Nsight Compute and collects device documentation plus five short Nsight
Systems traces instead. This does not change the 35,712-sample latency plan.
`--counters` explicitly opts back into Compute only if access becomes available.
No permission changes or privileged commands are attempted.

Every stage, including smoke, writes:

- `hardware/gpu_info.json` and `gpu_info.md`: actual visible-device memory and L2
  capacity, SM/warp counts and thread/block/register/shared-memory limits from
  `cudaGetDeviceProperties`. Reported clock values are not measured run clocks.
- `hardware/compiled_kernel_resources.csv` and raw `.resources.txt` dumps:
  registers/thread, static shared memory/block, stack and local allocations from
  `cuobjdump` for the exact project, Faiss and RadiK binaries. These include
  compiled functions that may not execute. Missing extraction is reported in
  `hardware_warnings` and `hardware_status` in `suite.json`, never replaced by zero.
  An otherwise successful run ends with `documentation_incomplete` (exit 2) if
  this extraction was incomplete; measurements are retained.
- Per-case `summary.csv`: input, selected scores/IDs, index width, explicit
  selector workspace, combined explicit selection footprint, and separate sampler
  buffers. These are per-method allocation sizes, not DRAM traffic or whole-process
  memory use. Graph pools, internal library temporaries and allocator reservation
  are excluded; the eviction buffer is recorded separately in metadata.

The profile/all stage traces hierarchical, radix, bare PyTorch, Faiss and RadiK
on `01_everyday`, B=32,k=100, warm, eager. Each trace captures 20 selections after
setup/warmup. This is one representative diagnostic case, not five extra latency
sweeps and not evidence for B=1 behavior. The outputs are `.nsys-rep`, `.sqlite`,
`nsys-*-stats_*.csv` summaries of kernels/CUDA APIs/copies, `kernel_timeline.csv`,
and `timeline_coverage.json`. The timeline CSV contains launch timestamps,
durations, grids/blocks, and registers/static/dynamic shared memory when the
installed Systems version exports them, including observed PyTorch kernels.
Inspect the report timeline for CPU launch gaps, synchronization and copies;
kernel gaps alone do not diagnose a stall cause. Resource limits are not achieved
occupancy, and allocated local/stack memory is not measured spill traffic.

**Unavailable evidence:** actual L1/L2 hit rates, kernel DRAM traffic/bandwidth,
achieved occupancy and warp stalls. H3's traffic mechanism remains **untested**;
report warm/evicted latency sensitivity separately. Capacity-fit arguments and
static resources can support explanations, not prove a cache or occupancy cause.

`--no-systems` intentionally omits traces. If requested Systems collection fails
or the tool is absent, the suite reports `profiling_incomplete`; valid latency
results remain usable. Counter collection intentionally skipped by default is
not a failure. Use `--stage profile` to retry diagnostics without repeating latency.

Sources: [CUDA device properties](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-runtime-api/structcudaDeviceProp.html),
[CUDA binary resource reports](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-binary-utilities/index.html),
[Systems trace summaries](https://docs.nvidia.com/nsight-systems/AnalysisGuide/).


## Cost audit and focused default

The original default was oversized for the final report. It scheduled
**15,314,832 timed calls**: 26 datasets x 36 B/k/window cases per dataset x
(12 graph method/scope operations + 15 eager operations) x 2 cache policies x
3 process runs x 101 repetitions. Warm priming, correctness, CPU reference work,
7,657,416 eviction sweeps and graph setup were additional. Each eviction touches
64 MiB on V100. `--set full` application replay separately repeats the Python
program for profiler counter passes. Microsecond kernels do not imply a short suite.

The **focused protocol is now the default**, with **35,712 timed calls**, about
429x fewer. This is a workload count, not a promised wall-time speedup. The old
run log reaching `06_story` during `latency-graph-1` means it was still in the
first of six large timing sweeps, not stuck in Nsight.

| Report question | Keep | Omit by default |
|---|---|---|
| Does our selection compete with libraries? | All 10 real groups; B={1,32}, k={10,100}; one predetermined row window per B; 3 runs x 31 samples; 10 warmups. Graph: hierarchical/radix/torch_raw/faiss_raw. Eager: same four + radik_raw. Warm cache only. | Full sort; PyTorch/Faiss/RadiK tie-adapter timings; sampling pipelines; k=1/50; B=8; 16 synthetic datasets. |
| Does cache state matter? | `01_everyday`, the same four B/k cases, hierarchical/radix/torch_raw, both warm/evicted, graph, 3 runs x 31 samples. | Evicting every method for every dataset. |
| What can explain behavior without counters? | Device limits, compiled resources, footprints; five short Systems traces at B=32,k=100 for all focused eager methods. | Compute counters, achieved occupancy/traffic/stall claims, full-grid tracing. |
| Is output correct? | Existing tie/extrema/partial-tile and changed-input tests; validation on every measured input. | Nothing essential. |

The four B/k combinations separate batch and k effects; using only two diagonal
points would confound them. The ten topic groups provide input variation, not
independent timing replicates. At B=1, the default uses the first row in each
group, chosen by a fixed rule; at B=32 it uses all rows. Qualify B=1 claims to
those ten windows. Graph and eager runs answer different questions and stay
separate because RadiK cannot be graph-captured. Three fresh processes check
repeatability; 31 samples estimate each median and spread without the 101-fold
multiplier everywhere.

Reuse the existing completed 5,920-row V100 run for full-sort, k/batch scaling,
tie-adapter and shared-sampler pipeline results. Keep its timing conditions
separate from the new conditioned-cache study. Do not claim new external-library
pipeline speedups, synthetic-distribution robustness, other vocabulary sizes or
omitted B/k settings from the focused experiment.

**Scope refinement:** focused H1/H4 test only B=1,k=10; H2 remains B=32,k=100.
The analysis records the tested grid and refuses to label the broader H1/H4
supported from an incomplete grid. Thresholds remain proposed targets, and
were not selected based on new performance results.

Stop after the focused results are stable and answer these questions. Inspect
`timing_variability.csv` and cross-run medians; rows with `(p90-p10)/median >25%`
are flagged for review, not automatically rejected. If a claimed 10–20% effect
is comparable to the observed variation, rerun only that case. Add a synthetic
stress test only for a distribution-related claim; add full stall metrics only
for an unresolved bottleneck. Extra measurements need a specific report question.

The broad suite remains available with `--protocol full`; it is **not needed
for the current report scope**. Full counter collection requires
`--counters --profile-detail full`; Systems tracing is on by default for profile/all.
Builds are reused only when recorded source/compiler and library hashes match.
Each stage reports elapsed time. `--dry-run` prints the planned jobs/counts
without creating files or allocating a GPU.

If the old suite is running, interrupt the foreground command with Ctrl+C and
keep its directory. Do not combine an incomplete sweep with complete new runs
or present partial observations as a completed protocol.

## Request this hardware

**Request one Tesla V100, preferably V100-PCIE-32GB.** The completed run at
`results/full_experimentation_results/shared-20261117T015842963750Z/metadata.json`
records Tesla V100-PCIE-32GB, compute capability 7.0, PyTorch 2.9.1+cu128,
nvcc 12.6.85 and CUDA runtime 12.8. Slide 9 agrees. The kernels are portable CUDA;
the old build used `-arch=native`, rather than explicitly hard-coding a V100.
The new suite requires V100 and compiles **all three libraries for sm_70**.
Every method in a comparison executes on the same visible GPU, inputs and stream.
If CARC supplies V100-SXM2, all new comparisons remain same-device, but do not
combine their absolute latencies with the old PCIe results.

Keep the working CUDA-enabled PyTorch environment. Load a CUDA **12.x** toolkit,
preferably the previously used 12.6; the driver may be newer. CUDA 13's compiler
cannot target sm_70. Do not install a new PyTorch wheel just for these experiments.

## Which optimized reference, and what does “SOTA” mean here?

There is no verified universal fastest Top-k implementation for V100 across this
grid. A published speedup on H100 is not V100 evidence. This experiment compares
the project against two concrete, version-pinned optimized implementations:

| Reference | Why include it | What is implemented here |
|---|---|---|
| **Faiss BlockSelect**, v1.7.3 | Established small-k selection based on register-resident warp queues and block merging; a baseline used by later Top-k research | Original FP32/int32 kernel and dependencies, 128-thread block per row, upstream queue-size dispatch. Thin C ABI; no algorithm rewrite. Negative-infinity sentinel supports the complete finite-FP32 input domain. |
| **RadiK**, ICS 2024 | Newer published scalable radix selection, an appropriate SOTA-class research comparator rather than another full sort | Unmodified authors' kernels, pinned commit, vectorized loads, descending sorted output; adaptive scaling disabled to preserve arbitrary finite FP32 ordering. Preallocated device workspace. |

**Compatibility qualification:** Faiss's source uses Volta-compatible CUDA
primitives. RadiK's authors tested T4 and document SM75+ environments; our SM70
build is an experimental port target, not an upstream-tested V100 claim. Its
mandatory on-device smoke check must pass before using results. Neither bridge
has been compiled or run on a GPU in the local Mac development environment.

Faiss is an established optimized baseline, **not a claim that a 2022 library
release is 2026 SOTA**. RadiK is the newer research reference; whether it wins on
V100/these shapes is an experimental result. Report the named algorithms and
versions instead of asserting “the SOTA kernel.” If the professor requires a
published *V100-specific* SOTA ranking, this implementation alone cannot establish
that claim.

Also surveyed:

- **Dr. Top-k (SC21):** authors explicitly tested V100, but their supplied final
  radix driver assumes power-of-two V/k and exposes a kth-threshold workflow.
  It does not directly match batched FP32 `[B,50257]` sorted value/ID outputs with
  k=10/50/100. Changing inputs or reporting threshold-only timing would weaken the
  comparison. Retain it in related work, not as a falsely equivalent measurement.
- **AIR Top-K (SC23):** strong algorithm/library reference. The study's artifact
  targets A100 and depends on an older RAFT/RMM stack. Modern CUB DeviceTopK first
  appears in CCCL 3.2, whose current architecture CI excludes Volta; it is not
  automatically a validated V100 drop-in. It is not implemented in this suite.
- **Current FlashInfer:** excluded from this V100 suite; modern package support
  and kernels cannot be assumed to cover Volta. No timing from another GPU is used.

Sources: [Faiss paper](https://arxiv.org/abs/1702.08734),
[pinned Faiss source](https://github.com/facebookresearch/faiss/tree/v1.7.3/faiss/gpu/utils),
[RadiK paper](https://doi.org/10.1145/3650200.3656596),
[RadiK authors' artifact](https://github.com/leefige/radik),
[Dr. Top-k authors' artifact](https://github.com/Anil-Gaihre/DrTopKSC),
[SC23 Top-k study artifact](https://github.com/ZhangJingrong/gpu_topK_benchmark),
[CCCL 3.2 release](https://github.com/NVIDIA/cccl/releases/tag/v3.2.0),
[CCCL architecture policy](https://github.com/NVIDIA/cccl/blob/v3.2.0/README.md#gpu-architectures).
Licenses, commit IDs and exact integration differences are under `third_party/`.

## Quantified hypotheses to put in the report

These are **refinements after presentation feedback**, informed by already-seen
results. They are follow-up tests, not predictions registered before any data.
The thresholds below are proposed success criteria, not measured outcomes.
Use the named primary method for each claim; do not choose the winner afterward.

Common conditions: one V100, finite contiguous FP32 logits, T=1, real V=50,257,
no model inference/transfers/allocation in graph replay, fixed addresses and
preallocated explicit workspaces. Selection and selection+sampling are measured
directly and separately. One call per sample; 10 warmups; 31 samples; three fresh
process runs. Within each run, compute paired speedups on identical cases, average
log-speedups over windows, then average equally across dataset/configuration cells.
A target is supported only if all three run-level geometric means meet it.
This is a reproducibility rule, **not a 95% confidence interval**.

| ID | Falsifiable follow-up claim | Evidence / decision |
|---|---|---|
| **H1: useful speedup against bare PyTorch** | For B=1, k=10, warm graph replay, hierarchical selection achieves at least **1.20x** speedup over sorted bare `torch.topk` | `torch_raw / hierarchical >= 1.20` in each run's equally weighted geometric mean. Failure remains a reportable result, even if the tie-adapter speedup is large. |
| **H2: crossover at larger k/batch** | At B=32, k=100, warm graph replay, radix selection is at least **1.10x** faster than hierarchical selection | `hierarchical / radix >= 1.10` per run. Secondary results show all other B/k values without moving the target. |
| **H3: cache mechanism** | At B=1, k=10, hierarchical warm preparation reduces **whole-selector DRAM reads by at least 50%** relative to eviction; evicted latency is at least **1.10x** warm latency | Match warm/evict Nsight reports and CUDA-event rows. Counters test the traffic mechanism; timings alone cannot establish cache residency. Reprofile additional groups before generalizing beyond `01_everyday`. |
| **H4: competitiveness with optimized selection** | For the H1 grid, hierarchical is within **25% latency** of Faiss BlockSelect | `faiss_raw / hierarchical >= 0.80` per run. Also report all raw RadiK ratios from the separate eager suite; no graph/eager pooling. |

`hypotheses.json` evaluates H1/H2/H4 automatically. H3 needs profiler counters and
is deliberately not inferred from timing. For pipelines, compare the project
against **pytorch/faiss/radik canonical adapters**, with the same sampler, and
report actual measured ratios; do not subtract medians to estimate sampler cost.

## State the cache model explicitly

“Everything is in cache” is too strong. Distinguish three levels:

1. **Tile storage:** hierarchical's local 256-score sorting network holds
   256 FP32 scores + 256 int32 IDs = **2 KiB shared memory per block**, separate
   from L2. Its merge kernel declares space for 512 pairs = **4 KiB** per block.
   Shared-memory sorting still incurs barriers and compare/swap instructions.
2. **L2 capacity:** V100 has **6 MiB L2**. Input alone is 201,028 bytes for B=1,
   1,608,224 for B=8, and **6,432,896 for B=32**, already over L2 at B=32.
   Hierarchical's two global candidate buffers require `16*B*ceil(V/256)*k`
   bytes: at B=32,k=100, another **10,086,400 bytes**. Capacity fit is necessary
   for full residency but is not proof of hits; conflicts and other traffic matter.
3. **Measured cache state:** warm means execute the same operation immediately
   before the timed call. Evict means read/write a distinct buffer of at least
   `max(64 MiB,4*device_L2)` immediately before the call. Both conditioning steps
   are outside timing. Eviction is a controlled attempt, not a hardware flush or
   a simulation of all LLM decoding activity. Verify its effect with counters.

The suite queries actual L2 size through CUDA and records it. Every timed method
receives its own conditioning, so the preceding method does not decide its cache
state. One call per sample prevents averaging one cold call with many warm calls.

For the hierarchical implementation, let `n0=ceil(V/256)` and
`n(i+1)=ceil(n(i)/2)` until 1. Ignoring transaction rounding, logical global-memory
traffic is

```
Q_hier = 4*B*V + 8*B*k * [n0 + sum_i(n(i)+n(i+1))]
launches = 1 + ceil(log2(n0))
```

At V=50,257, n0=197, there are **9 selector launches**, and the bracket is 795.
At B=1,k=10 this predicts **264,628 logical bytes**; k=100 raises it to 837,028.
This is traffic requested by the algorithm, not measured HBM bytes. Cache hits
can serve repeated global accesses. Radix reads the full FP32 input on each of
four histogram passes (**16*B*V logical input bytes**) before marking, scans,
compaction and output sorting; scratch traffic is additional. Full sort pads to
65,536 and has 136 comparison stages plus input/output kernels. It reads all
pairs each stage and writes swapped pairs, so do not assume every stage writes
every element.

A useful explanatory bound is
`T >= max(Q_DRAM / BW_DRAM, Q_L2 / BW_L2, instruction work / throughput)`;
dispatch gaps, synchronization and dependency chains can increase T. Do not
convert reduced logical traffic into a promised proportional speedup. Top-k is
comparison/integer-heavy, so FP32 FLOP rooflines alone are a poor diagnosis.

Source: [NVIDIA Volta whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/volta-architecture-whitepaper.pdf).

## Experimental matrix and fairness

The optional `--protocol full` suite includes all ten saved real-logit groups plus the existing
synthetic generator: V={8192,32768,50000,131072}, normal / near-uniform / peaked /
tie-heavy scores. B={1,8,32}, k={1,10,50,100}. In that full protocol, four row windows maximum per case
limit workload expansion; `--windows all` uses all disjoint windows and
matches the old real-data coverage. Report the window policy. Do not count topic
groups, windows or 101 event samples as independent GPU allocations.

- **Full protocol, graph:** full_sort, hierarchical, radix, torch_raw, pytorch, faiss_raw, faiss.
- **Full protocol, eager:** the same methods plus radik_raw and radik. RadiK's upstream host
  synchronization and transfers remain included, as do eager dispatch gaps for
  all methods. Report wall timing as a secondary API diagnostic (it includes
  event/final-sync overhead); primary metric remains the CUDA-event interval.
- `*_raw`: exact descending values and valid unique original IDs, arbitrary
  kth-boundary tie IDs; native output index types retained (PyTorch int64,
  Faiss/RadiK int32). No shared sampler because a different tie choice/order can
  change fixed-uniform sampling. These are comparable selection APIs, with index
  width disclosed. Native project selectors satisfy a stronger tie contract.
- Unqualified `pytorch`, `faiss`, `radik`: the same tie-repair/canonicalization
  adapter and shared sampler. External copies and repairs are timed. This is
  project-contract performance, not the native library's best pipeline.
- JIT/setup, data loading, reference sorting and correctness checks are untimed.
  Validate ties, signed zero, extrema, partial tiles, k=1 and k=256; validate
  captured operations again after changing input contents at the same address.
- Do not use cross-GPU paper timings or mix new V100 runs with P100 results.

## Optional hardware-counter collection (blocked on CARC)

With explicit `--counters`, the focused suite profiles selection on `01_everyday`: six warm profiles for
hierarchical/radix/bare PyTorch at (B=1,k=10) and (B=32,k=100), plus the evicted
hierarchical (B=1,k=10) cache control. It captures all selector kernels within
`report_target`, collecting DRAM bytes, L2 sectors/hit rate, duration, achieved
occupancy, SM/DRAM throughput and launch resources. This is a diagnostic subset,
not full-grid evidence. The broader table below maps optional follow-up metrics
as well; stall/source/instruction metrics require `--profile-detail full`.

Use a **V100-compatible Nsight Compute, e.g. the CUDA-12-era 2025.2 tool**; the
latest tool no longer supports Volta. Set `NCU`/`NSYS` to the cluster's appropriate
executables if needed. The script rejects ncu versions newer than 2025.2 on V100.
It uses **application replay + cache-control none** so every replay repeats
the workload's warm/evict preparation, and `clock-control none` to avoid imposing
different clocks from the unprofiled timing experiment. No sudo or clock changes.

| Question | Nsight evidence | Interpretation |
|---|---|---|
| Launch/dispatch bound? | Systems CUDA API + kernel timeline, launch count, host gaps; Compute LaunchStats/grid/waves | Many short kernels or tiny grids can dominate even with low DRAM utilization. Sum kernel time and show gaps separately. |
| HBM or L2 traffic? | MemoryWorkloadAnalysis: DRAM read/write bytes, L2 sectors, hit rates and throughput | Sum bytes over **all** selector kernels; L2 sectors are 32 bytes. Input_bytes/time is effective input throughput, not actual HBM bandwidth. |
| Enough parallelism? | Occupancy, active warps, registers/thread, shared memory/block, waves/SM | B=1 Faiss has one block; low achieved occupancy may be caused by too little grid work, not register pressure. High occupancy alone is not success. |
| Synchronization/latency? | SchedulerStats, WarpStateStats: barrier, long scoreboard, short scoreboard, not-selected stalls | Test barrier-heavy hierarchical merges vs memory-dependent radix passes. Stall categories overlap explanations; do not sum percentages as time fractions. |
| Instruction bottleneck? | InstructionStats, ComputeWorkloadAnalysis, source/SASS | Inspect comparisons, shuffles, integer/bit operations, shared atomics, local-memory spills. Tensor-core utilization is not a useful success metric for this code. |
| Branch/distribution effects? | SourceCounters/branch efficiency, instruction counts across synthetic distributions | Confirm on additional targeted profiles; topic names do not establish score distributions. |

Keep the `.ncu-rep` files: some metrics/sections vary by GPU/tool. Raw CSVs preserve
all collected counters. `profile_totals.csv` sums complete byte counters and kernel
durations; missing counters are blank, not zero. Duration-weighted percentages
are descriptive summaries, not pooled hit rates or hardware utilization; examine
the per-kernel tables for bottlenecks. Nsight replay timings are instrumented and
**must not replace** unprofiled latency CSVs. Memcpy/memset and CPU gaps are visible
in Systems; Compute kernel sums alone undercount RadiK's eager API cost.

If an opt-in counter run encounters `ERR_NVGPUCTRPERM`, latency results remain
usable and counter collection is recorded as incomplete. Default runs avoid this
known permission failure and attempt Systems tracing independently.

Sources: [Nsight profiling/cache guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/),
[current GPU support table](https://docs.nvidia.com/nsight-compute/ReleaseNotes/),
[NVIDIA HPC SDK CUDA-12/Volta tooling table](https://docs.nvidia.com/hpc-sdk/archive/26.1/release-notes/index.html).

## Commands after opening JupyterLab

Open **File → New → Terminal** inside your allocated **V100** JupyterLab session.
Activate the team's existing environment and CUDA 12.x modules, then cd to the
updated checkout (these changes must be copied/pushed there first; they are not
automatically present on CARC). Module/account names are site-specific.

```bash
cd /path/to/cuda-topk-sampling
nvidia-smi
nvcc --version
python -c "import torch, numpy; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))"

# First: build sm_70 libraries and check correctness, graph capture and basic timing.
python scripts/run_report_suite.py --stage smoke

# Focused report experiment: real data, selection comparisons, small cache study.
# Reuses a matching build and generates comparison/hypothesis tables.
python scripts/run_report_suite.py --stage latency

# Separate counter-free diagnostics; does not repeat latency experiments.
python scripts/run_report_suite.py --stage profile
```

For one command that runs focused timing, hardware documentation and Systems traces:

```bash
python scripts/run_report_suite.py --stage all
```

Preview the workload without a GPU:

```bash
python scripts/run_report_suite.py --stage all --dry-run
```

Only if additional claims justify the cost:

```bash
python scripts/run_report_suite.py --protocol full --stage latency
# Only after counter access is available:
python scripts/run_report_suite.py --stage profile --counters --profile-detail full
```

The script prints its unique results directory immediately. Detailed progress
goes to one log per subprocess; `tail -f <printed-directory>/latency-graph-1.log`
can show progress from another terminal. Full profiling can be much slower than
latency collection; reserve enough allocation time and run stages separately
if necessary. No dataset/model download is required; both references are vendored.

From a notebook cell instead of a terminal, after `%cd` to the checkout:

```python
import subprocess, sys
subprocess.run([sys.executable, "scripts/run_report_suite.py", "--stage", "smoke"], check=True)
```

A smaller diagnostic run (does **not** satisfy the three-run report protocol):

```bash
python scripts/run_report_suite.py --stage latency --runs 1 --windows 1 --repetitions 21
```

For a custom pipeline profile, use the same profiler wrapper flags from the suite,
but set the target runner to `--methods hierarchical --scope pipeline --profile`
with one B, k, input file and cache policy. Raw methods deliberately reject pipelines.

## What to bring back

Keep each results directory intact: `suite.json`, logs, per-run `metadata.json`,
`summary.csv`, compressed individual samples, `paired_comparisons.csv`,
`aggregate_comparisons.csv`, `cache_effect.csv`, `hypotheses.json`,
`hypothesis_outcomes.md`, `timing_variability.csv`, `hardware/`, `.nsys-rep`, `.sqlite`,
Systems stats CSVs, `kernel_timeline.csv`, and `timeline_coverage.json`.
Opt-in counter runs additionally save `.ncu-rep`, raw counter CSVs and `profile_totals.csv`.
Metadata records source/library/input hashes and the complete environment.
No report claims should be filled in until the V100 run succeeds.

Local validation so far: CPU analysis/validation tests, Python compilation and
shell syntax. CUDA compilation, GPU correctness, timings and Nsight collection
remain to be verified on your allocation.
