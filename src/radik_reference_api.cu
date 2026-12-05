// C ABI for the unmodified, MIT-licensed upstream RadiK implementation.
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "RadixSelect/topk_radixselect.h"

namespace { thread_local std::string last_error; }
extern "C" const char* radik_error() { return last_error.c_str(); }
extern "C" size_t radik_workspace_bytes(int B, int V, int k) {
    if (B < 1 || V < 1 || k < 1 || k > V || k > 256) return 0;
    size_t bytes = 0;
    getRadixSelectLWorkSpaceSize<float>(k, V, B, &bytes);
    return bytes;
}
extern "C" int radik_select(const float* x, float* values, int* ids,
                            void* workspace, int B, int V, int k,
                            cudaStream_t stream) {
    try {
        if (!radik_workspace_bytes(B, V, k) || !x || !values || !ids || !workspace
            || static_cast<long long>(B) * V > std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid RadiK dimensions or pointers");
        cudaStreamCaptureStatus capture;
        auto status = cudaStreamIsCapturing(stream, &capture);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if (capture != cudaStreamCaptureStatusNone)
            throw std::runtime_error("Upstream RadiK requires eager timing; cannot capture host synchronization");
        std::vector<int> lengths(B, V);
        topKRadixSelectL<int, true, false, false, false>(
            x, static_cast<const int*>(nullptr), values, ids, workspace,
            lengths.data(), B, k, stream, true);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return 1;
    }
}

// Query the actual device, including on PyTorch versions without l2_cache_size.
extern "C" int experiment_l2_bytes(int device) {
    int bytes = 0;
    return cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, device) == cudaSuccess ? bytes : 0;
}
