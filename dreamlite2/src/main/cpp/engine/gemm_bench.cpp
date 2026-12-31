#include "gemm_bench.h"
#include "dl2_math.h"
#include "gemm_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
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

static double measureBest80MeanMs(const std::function<void()>& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        double t0 = nowMs();
        fn();
        samples.push_back(nowMs() - t0);
    }
    std::sort(samples.begin(), samples.end());
    int keep = std::max(1, (iters * 80) / 100);  // Drop slowest 20% outliers
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) sum += samples[i];
    return sum / (double)keep;
}

}  // namespace

std::string runBackendGemmBenchmark(const std::string& qnnLibDir, int M, int N, int K) {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> X((size_t)M * K);
    std::vector<uint16_t> W_fp16((size_t)N * K);
    std::vector<float> B((size_t)N, 0.0f);
    for (float& v : X) v = dist(rng);
    for (float& b : B) b = dist(rng) * 0.1f;

    // Also prepare matching per-32 symmetric Q8_0 weights for W8A16 benchmark
    const int nblocks = K / 32;
    std::vector<int8_t> Wq((size_t)N * K);
    std::vector<uint16_t> Ws((size_t)N * nblocks);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < nblocks; ++kb) {
            float tmp[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                tmp[i] = dist(rng);
                W_fp16[(size_t)n * K + kb * 32 + i] = fp32ToFp16(tmp[i]);
                amax = std::max(amax, std::fabs(tmp[i]));
            }
            float sc = amax / 127.0f;
            Ws[(size_t)n * nblocks + kb] = fp32ToFp16(sc);
            float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = (int)std::lround(tmp[i] * inv);
                Wq[(size_t)n * K + kb * 32 + i] = (int8_t)std::clamp(q, -127, 127);
            }
        }
    }

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const int warmup = 3;
    const int iters = 15;

    std::ostringstream ss;
    char line[256];
    snprintf(line, sizeof(line), "META|%dx%dx%d|%d, best 80%%\n", M, N, K, iters);
    ss << line;

    double best_ms = 1e18;
    std::string best_label = "CPU (W16A16)";

    // === 1. W16A16 (FP16) Benchmark ===
    std::vector<float> Y_ref16((size_t)M * N, 0.0f);
    double cpu16_ms = 0.0;
    {
        GemmBackend be;
        be.init(ComputeBackend::CPU, qnnLibDir, 0, false);
        cpu16_ms = measureBest80MeanMs([&]() {
            be.linearFp16(X.data(), W_fp16.data(), B.data(), Y_ref16.data(), M, N, K);
        }, warmup, iters);
        double gflops = (flops / (cpu16_ms * 1e-3)) / 1e9;
        if (cpu16_ms < best_ms) { best_ms = cpu16_ms; best_label = "CPU W16A16"; }
        snprintf(line, sizeof(line), "ROW|W16A16|CPU|%.2f|%.1f|1.00x|ref\n", cpu16_ms, gflops);
        ss << line;
    }

    auto benchFp16 = [&](const char* label, ComputeBackend req) {
        GemmBackend be;
        be.init(req, qnnLibDir, 0, false);
        if (be.activeBackend() != req) {
            snprintf(line, sizeof(line), "ROW|W16A16|%s|N/A|-|-|-\n", label);
            ss << line;
            return;
        }
        std::vector<float> Y((size_t)M * N, 0.0f);
        double ms = measureBest80MeanMs([&]() {
            be.linearFp16(X.data(), W_fp16.data(), B.data(), Y.data(), M, N, K);
        }, warmup, iters);
        double gflops = (flops / (ms * 1e-3)) / 1e9;
        double sp = cpu16_ms / std::max(ms, 1e-6);
        float err = maxAbsDiff(Y, Y_ref16);
        if (ms < best_ms) { best_ms = ms; best_label = std::string(label) + " W16A16"; }
        snprintf(line, sizeof(line), "ROW|W16A16|%s|%.2f|%.1f|%.2fx|%.4f\n", label, ms, gflops, sp, err);
        ss << line;
    };

    benchFp16("OpenCL", ComputeBackend::OPENCL);
    benchFp16("Vulkan", ComputeBackend::VULKAN);
    benchFp16("QNN NPU", ComputeBackend::QNN_NPU);

    // === 2. W8A16 (INT8 Q8_0) Benchmark ===
    std::vector<float> Y_ref8((size_t)M * N, 0.0f);
    double cpu8_ms = 0.0;
    {
        GemmBackend be;
        be.init(ComputeBackend::CPU, qnnLibDir, 0, false);
        cpu8_ms = measureBest80MeanMs([&]() {
            be.linearQ8(X.data(), Wq.data(), Ws.data(), Y_ref8.data(), M, N, K);
        }, warmup, iters);
        double gflops = (flops / (cpu8_ms * 1e-3)) / 1e9;
        if (cpu8_ms < best_ms) { best_ms = cpu8_ms; best_label = "CPU W8A16"; }
        snprintf(line, sizeof(line), "ROW|W8A16|CPU|%.2f|%.1f|1.00x|ref\n", cpu8_ms, gflops);
        ss << line;
    }

    auto benchQ8 = [&](const char* label, ComputeBackend req) {
        GemmBackend be;
        be.init(req, qnnLibDir, 0, false);
        if (be.activeBackend() != req) {
            snprintf(line, sizeof(line), "ROW|W8A16|%s|N/A|-|-|-\n", label);
            ss << line;
            return;
        }
        std::vector<float> Y((size_t)M * N, 0.0f);
        double ms = measureBest80MeanMs([&]() {
            be.linearQ8(X.data(), Wq.data(), Ws.data(), Y.data(), M, N, K);
        }, warmup, iters);
        double gflops = (flops / (ms * 1e-3)) / 1e9;
        double sp = cpu8_ms / std::max(ms, 1e-6);
        float err = maxAbsDiff(Y, Y_ref8);
        if (ms < best_ms) { best_ms = ms; best_label = std::string(label) + " W8A16"; }
        snprintf(line, sizeof(line), "ROW|W8A16|%s|%.2f|%.1f|%.2fx|%.4f\n", label, ms, gflops, sp, err);
        ss << line;
    };

    benchQ8("OpenCL", ComputeBackend::OPENCL);
    benchQ8("Vulkan", ComputeBackend::VULKAN);
    benchQ8("QNN NPU", ComputeBackend::QNN_NPU);

    snprintf(line, sizeof(line), "FASTEST|%s|%.2f ms\n", best_label.c_str(), best_ms);
    ss << line;
    return ss.str();
}

static double measureBest80MeanMs(const std::function<void()>& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        double t0 = nowMs();
        fn();
        samples.push_back(nowMs() - t0);
    }
    std::sort(samples.begin(), samples.end());
    int keep = std::max(1, (iters * 80) / 100);  // Drop slowest 20% outliers
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) sum += samples[i];
    return sum / (double)keep;
}

}  // namespace dl2
