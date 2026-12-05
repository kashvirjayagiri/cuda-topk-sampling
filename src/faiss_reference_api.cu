// Thin dispatch around unmodified MIT-licensed Faiss BlockSelect kernels.
#include <cuda_runtime.h>
#include <limits>
#include <faiss/gpu/utils/BlockSelectKernel.cuh>

template<int Q, int TQ>
void launch_faiss(const float* x, float* values, int* ids, int B, int V, int k,
                 cudaStream_t stream) {
    int in_shape[2] = {B, V}, out_shape[2] = {B, k};
    faiss::gpu::Tensor<float, 2, true> input(const_cast<float*>(x), in_shape);
    faiss::gpu::Tensor<float, 2, true> output(values, out_shape);
    faiss::gpu::Tensor<int, 2, true> indices(ids, out_shape);
    faiss::gpu::blockSelect<float, int, true, Q, TQ, 128><<<B, 128, 0, stream>>>(
        input, output, indices, -std::numeric_limits<float>::infinity(), -1, k);
}

extern "C" int faiss_select(const float* x, float* values, int* ids,
                            int B, int V, int k, cudaStream_t stream) {
    if (!x || !values || !ids || B < 1 || V < k || k < 1 || k > 256)
        return cudaErrorInvalidValue;
    if (k == 1) launch_faiss<1, 1>(x, values, ids, B, V, k, stream);
    else if (k <= 32) launch_faiss<32, 2>(x, values, ids, B, V, k, stream);
    else if (k <= 64) launch_faiss<64, 3>(x, values, ids, B, V, k, stream);
    else if (k <= 128) launch_faiss<128, 3>(x, values, ids, B, V, k, stream);
    else launch_faiss<256, 4>(x, values, ids, B, V, k, stream);
    return cudaGetLastError();
}
