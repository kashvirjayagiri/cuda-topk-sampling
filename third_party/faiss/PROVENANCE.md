# Faiss BlockSelect

Unmodified transitive headers for `faiss/gpu/utils/BlockSelectKernel.cuh`
from https://github.com/facebookresearch/faiss/tree/v1.7.3,
commit `19f7696deedc93615c3ee0ff4de22284b53e0243`, retrieved 2026-12-04.
MIT license; see LICENSE. These kernels are not our contribution.

Johnson, Douze, Jégou, *Billion-scale similarity search with GPUs*,
https://arxiv.org/abs/1702.08734. BlockSelect extends the warp queue selection
scheme across warps in one block. This is an established high-performance
small-k reference, not a claim that a 2022 release is the fastest kernel in 2026.
It is also a comparator in the SC23 Top-k study and the ICS24 RadiK artifact.

`src/faiss_reference_api.cu` instantiates the upstream FP32/int32 descending
kernel with the upstream 128-thread dispatch and queue sizes for k<=256.
The sentinel is negative infinity instead of the wrapper's lowest finite float,
so a valid input at the lowest finite FP32 value still beats padding. No kernel
body is modified. Selection has no global workspace. Boundary ties remain
arbitrary; canonical adapter timings include repair and output copies.
