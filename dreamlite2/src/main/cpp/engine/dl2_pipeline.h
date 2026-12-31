#pragma once

#include "dl2_dit_engine.h"
#include "gemm_backend.h"
#include "qwen2_tokenizer.h"
#include "qwen35_te.h"
#include "taef2_vae.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace dl2 {

struct RefImageRgb {
    std::vector<uint8_t> rgb; // [H * W * 3]
    int width = 0;
    int height = 0;
};

struct GenerateParams {
    std::string prompt;
    int width = 1024;
    int height = 1024;
    int steps = 4;
    uint64_t seed = 42;
    bool use_liteca = false; // Enable LiteCa (ICLR 2027) rank-1 AdaLN feature caching
    std::vector<RefImageRgb> ref_images; // 0 = T2I, 1 = Edit, 2..4 = Multi-Image Compose
};

struct PipelineStats {
    double te_ms = 0.0;
    double vae_enc_ms = 0.0;
    double dit_ms = 0.0;
    double vae_dec_ms = 0.0;
    double total_ms = 0.0;
    std::string backend_name;
};

using ProgressCallback = std::function<void(const std::string& stage, int current, int total)>;

class DreamLite2Pipeline {
public:
    DreamLite2Pipeline() = default;
    ~DreamLite2Pipeline() { unload(); }
    DreamLite2Pipeline(const DreamLite2Pipeline&) = delete;
    DreamLite2Pipeline& operator=(const DreamLite2Pipeline&) = delete;

    // Load all 4 files from modelDir:
    //   qwen3.5-0.8b-q8.asft
    //   dreamlite2-mobile-fp16.asft
    //   taef2-fp16.asft
    //   tokenizer.json
    bool load(const std::string& modelDir,
              ComputeBackend backend = ComputeBackend::AUTO,
              const std::string& qnnLibDir = "",
              int numThreads = 0,
              bool verbose = true,
              int ditPrecision = 0); // 0 = W16A16 (fp16), 1 = W8A16 (q8)

    void unload();
    bool isLoaded() const { return loaded_; }
    void requestCancel() { cancel_flag_.store(true); }

    std::string activeBackendName() const { return backend_.activeBackendName(); }
    ComputeBackend activeBackend() const { return backend_.activeBackend(); }

    bool generate(const GenerateParams& params,
                  std::vector<uint8_t>& out_rgb,
                  int& out_w,
                  int& out_h,
                  PipelineStats* stats = nullptr,
                  ProgressCallback progress_cb = nullptr);

private:
    static std::vector<float> buildFlowMatchSigmas(int num_steps, int height, int width);
    static void resizeRgbBilinear(const uint8_t* src, int sw, int sh,
                                  uint8_t* dst, int dw, int dh);

    GemmBackend backend_;
    Qwen2Tokenizer tokenizer_;
    Qwen35TextEncoder te_;
    Dl2DitEngine dit_;
    Taef2Vae vae_;
    bool loaded_ = false;
    std::atomic<bool> cancel_flag_{false};
};

}  // namespace dl2
