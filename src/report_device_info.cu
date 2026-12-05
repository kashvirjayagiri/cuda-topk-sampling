// Device limits queried through the runtime; no performance counters required.
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>

int main() {
    cudaDeviceProp p{};
    const auto status = cudaGetDeviceProperties(&p, 0); // Respects CUDA_VISIBLE_DEVICES.
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        return 1;
    }
    std::cout << "{\n  \"name\": " << std::quoted(p.name);
#define FIELD(name, value) std::cout << ",\n  \"" name "\": " << (value)
    FIELD("compute_capability_major", p.major);
    FIELD("compute_capability_minor", p.minor);
    FIELD("total_memory_bytes", p.totalGlobalMem);
    FIELD("l2_bytes", p.l2CacheSize);
    FIELD("sm_count", p.multiProcessorCount);
    FIELD("warp_size", p.warpSize);
    FIELD("max_threads_per_block", p.maxThreadsPerBlock);
    FIELD("max_threads_per_sm", p.maxThreadsPerMultiProcessor);
    FIELD("max_blocks_per_sm", p.maxBlocksPerMultiProcessor);
    FIELD("registers_per_block", p.regsPerBlock);
    FIELD("registers_per_sm", p.regsPerMultiprocessor);
    FIELD("shared_memory_per_block_bytes", p.sharedMemPerBlock);
    FIELD("shared_memory_per_block_optin_bytes", p.sharedMemPerBlockOptin);
    FIELD("shared_memory_per_sm_bytes", p.sharedMemPerMultiprocessor);
    FIELD("reported_sm_clock_khz", p.clockRate);
    FIELD("reported_memory_clock_khz", p.memoryClockRate);
    FIELD("memory_bus_width_bits", p.memoryBusWidth);
    FIELD("ecc_enabled", p.ECCEnabled);
    FIELD("async_engine_count", p.asyncEngineCount);
    std::cout << "\n}\n";
}
