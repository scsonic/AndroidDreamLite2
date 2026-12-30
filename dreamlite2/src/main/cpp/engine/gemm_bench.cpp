#include "gemm_bench.h"
#include "dl2_math.h"
#include "gemm_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>
#include <vector>

namespace dl2 {

namespace {

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static float maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

}  // namespace

std::string runBackendGemmBenchmark(const std::string& qnnLibDir, int M, int N, int K) {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> X((size_t)M * K);
    std::vector<uint16_t> W((size_t)N * K);
    std::vector<float> B((size_t)N, 0.0f);
    for (float& v : X) v = dist(rng);
    for (uint16_t& w : W) w = fp32ToFp16(dist(rng));
    for (float& b : B) b = dist(rng) * 0.1f;

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const int warmup = 1;
    const int iters = 4;

    std::ostringstream ss;
    char line[256];
    snprintf(line, sizeof(line), "DreamLite2 W16A16 GEMM Benchmark (%dx%dx%d, %d iters)\n", M, N, K, iters);
    ss << line;
    ss << "------------------------------------------------------------\n";

    std::vector<float> Y_ref((size_t)M * N, 0.0f);
    double cpu_ms = 0.0;
    double best_ms = 1e18;
    std::string best_name = "CPU";

    // 1. CPU (ARM64 NEON FP16)
    {
        GemmBackend be;
        be.init(ComputeBackend::CPU, qnnLibDir, 0, false);
        for (int i = 0; i < warmup; ++i) be.linearFp16(X.data(), W.data(), B.data(), Y_ref.data(), M, N, K);
        double t0 = nowMs();
        for (int i = 0; i < iters; ++i) be.linearFp16(X.data(), W.data(), B.data(), Y_ref.data(), M, N, K);
        cpu_ms = (nowMs() - t0) / (double)iters;
        double gflops = (flops / (cpu_ms * 1e-3)) / 1e9;
        best_ms = cpu_ms;
        best_name = be.activeBackendName();
        snprintf(line, sizeof(line), "CPU     : %7.2f ms | %6.1f GFLOPS | 1.00x (ref)\n", cpu_ms, gflops);
        ss << line;
    }

    auto benchOne = [&](const char* label, ComputeBackend req) {
        GemmBackend be;
        be.init(req, qnnLibDir, 0, false);
        if (be.activeBackend() != req) {
            snprintf(line, sizeof(line), "%-8s: Unavailable\n", label);
            ss << line;
            return;
        }
        std::vector<float> Y((size_t)M * N, 0.0f);
        for (int i = 0; i < warmup; ++i) be.linearFp16(X.data(), W.data(), B.data(), Y.data(), M, N, K);
        double t0 = nowMs();
        for (int i = 0; i < iters; ++i) be.linearFp16(X.data(), W.data(), B.data(), Y.data(), M, N, K);
        double ms = (nowMs() - t0) / (double)iters;
        double gflops = (flops / (ms * 1e-3)) / 1e9;
        double speedup = cpu_ms / std::max(ms, 1e-6);
        float err = maxAbsDiff(Y, Y_ref);
        if (ms < best_ms) {
            best_ms = ms;
            best_name = be.activeBackendName();
        }
        snprintf(line, sizeof(line), "%-8s: %7.2f ms | %6.1f GFLOPS | %4.2fx | err=%.4f\n",
                 label, ms, gflops, speedup, err);
        ss << line;
    };

    // 2. OpenCL GPU
    benchOne("OpenCL", ComputeBackend::OPENCL);

    // 3. Vulkan Compute GPU
    benchOne("Vulkan", ComputeBackend::VULKAN);

    // 4. Qualcomm NPU (QNN HTP HMX)
    benchOne("QNN NPU", ComputeBackend::QNN_NPU);

    ss << "------------------------------------------------------------\n";
    snprintf(line, sizeof(line), "Fastest : %s (%.2f ms)\n", best_name.c_str(), best_ms);
    ss << line;
    return ss.str();
}

}  // namespace dl2
