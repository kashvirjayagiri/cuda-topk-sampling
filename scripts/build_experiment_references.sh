#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_ARCH="${CUDA_ARCH:-sm_70}"
bash scripts/build_shared_comparison.sh
"${NVCC:-nvcc}" -O3 -lineinfo -std=c++17 -arch="${CUDA_ARCH:-native}" -Xcompiler -fPIC \
  --shared --cudart shared -Ithird_party/radik \
  src/radik_reference_api.cu -o build/libradik_reference.so
echo "Built official RadiK reference bridge"
"${NVCC:-nvcc}" -O3 -lineinfo -std=c++17 -arch="${CUDA_ARCH:-sm_70}" -Xcompiler -fPIC \
  --shared --cudart shared -Ithird_party/faiss \
  src/faiss_reference_api.cu -o build/libfaiss_reference.so
echo "Built Faiss BlockSelect reference bridge"
"${NVCC:-nvcc}" -O2 -std=c++17 -arch="${CUDA_ARCH}" \
  src/report_device_info.cu -o build/report_device_info
echo "Built counter-free device information query"
