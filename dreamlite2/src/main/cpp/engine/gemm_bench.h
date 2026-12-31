#pragma once

#include <string>

namespace dl2 {

// Runs an on-device W16A16 & W8A16 GEMM micro-benchmark (default M=512, N=2880, K=1152 — DreamLite2 FFN shape, 3.40 GFLOPs)
// across CPU (ARM64 NEON), GPU OpenCL, GPU Vulkan Compute, and Qualcomm NPU (QNN HTP HMX).
std::string runBackendGemmBenchmark(const std::string& qnnLibDir = "", int M = 512, int N = 2880, int K = 1152);

}  // namespace dl2
