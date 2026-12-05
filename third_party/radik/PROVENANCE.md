# RadiK reference

Unmodified `radik/RadixSelect` from https://github.com/leefige/radik,
commit `c934b15d45655bec1cf4fdc4fcb04ba4f31511cf`, retrieved 2026-12-04.
MIT license, Copyright Alibaba Inc.; see LICENSE.

Li et al., *RadiK: Scalable and Optimized GPU-Parallel Radix Top-K Selection*,
ICS 2024, https://doi.org/10.1145/3650200.3656596.

The project bridge instantiates FP32, int32 indices, largest, descending,
WITHSCALE=false, WITHPACKING=true, sorted output. Adaptive scaling is disabled
to preserve exact FP32 score ordering for arbitrary finite inputs. This setting
must be reported, especially on the near-uniform/adversarial distribution.

Upstream evaluated T4 and documents SM75+; running this unchanged source on
SM70/V100 is an experimental compatibility check, not an upstream support claim.
The bridge deliberately preserves upstream host synchronization and transfers;
only eager measurements are supported. Do not label this a current universal
SOTA winner: it is a published optimized reference, alongside Faiss BlockSelect
in the same-V100 experiment. Upstream kernels are not our contribution.
