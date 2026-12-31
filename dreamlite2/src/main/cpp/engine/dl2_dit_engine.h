#pragma once

#include "dl2_dit_format.h"
#include "gemm_backend.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace dl2 {

struct RefLatentInput {
    const float* data = nullptr; // [32, lat_h, lat_w] fp32
    int lat_h = 0;
    int lat_w = 0;
};

struct StepTimings {
    double down_ms = 0.0;
    double layers_io_ms = 0.0;
    double layers_compute_ms = 0.0;
    double up_ms = 0.0;
    double total_ms = 0.0;
};

// LiteCa (ICLR 2027) rank-1 AdaLN gate-weighted feature cache context.
// Memory overhead: only 2 x [target_tokens, D] (~9.4 MB at 1024x1024).
struct LiteCaContext {
    bool enabled = false;
    bool is_skip_step = false;
    bool record_anchor = false;
    float delta_coord = 0.0f;
    std::vector<float> w_msa;           // [D] rank-1 temporal SVD weight for gate_msa
    std::vector<float> w_mlp;           // [D] rank-1 temporal SVD weight for gate_mlp
    std::vector<float> anchor_residual; // [target_tokens * D]
    std::vector<float> anchor_bank1;    // [target_tokens * D]
};

// Layer-by-layer streaming W16A16 DreamLite2 Hybrid DiT Engine (20 blocks: 2 Full + 16 Linear + 2 Full).
// Streams each ~34.6 MB layer blob from ASFT via pread() + posix_fadvise(DONTNEED), keeping peak RAM low.
class Dl2DitEngine {
public:
    Dl2DitEngine() = default;
    ~Dl2DitEngine() { unload(); }
    Dl2DitEngine(const Dl2DitEngine&) = delete;
    Dl2DitEngine& operator=(const Dl2DitEngine&) = delete;

    bool load(const std::string& asft_path, GemmBackend* backend, bool verbose = true);
    void unload();
    bool isLoaded() const { return fd_ >= 0 && backend_ != nullptr; }
    const Dl2FileHeader& header() const { return hdr_; }

    // Precompute LiteCa centered temporal SVD rank-1 gate basis across denoising timesteps (<0.5 ms).
    bool computeLiteCaBasis(const std::vector<float>& timesteps,
                            std::vector<float>& w_msa,
                            std::vector<float>& w_mlp,
                            std::vector<float>& coords);

    // Run one denoising step.
    // z_chw: [32, lat_h, lat_w] fp32 (lat_h, lat_w must be divisible by 4)
    // text_embeds: [l_text, 1024] fp32
    // text_mask: [l_text] int32 (1 = valid, 0 = pad), may be nullptr (all valid)
    // refs: 0..4 reference latents for Edit / Compose
    // t_val: timestep in [0..1000] (scheduler.timesteps)
    bool runStep(const float* z_chw, int lat_h, int lat_w,
                 const float* text_embeds, const int32_t* text_mask, int l_text,
                 const std::vector<RefLatentInput>& refs,
                 float t_val,
                 std::vector<float>& out_velocity_chw,
                 StepTimings* timings = nullptr,
                 std::function<void(int, int)> layer_cb = nullptr,
                 LiteCaContext* liteca = nullptr);

private:
    struct GlobalTensor {
        uint32_t dtype;
        uint32_t ndim;
        uint32_t shape[4];
        uint64_t offset;
        uint64_t nbytes;
    };

    bool loadGlobalF32(const std::string& name, std::vector<float>& out) const;
    bool loadGlobalFp16(const std::string& name, std::vector<uint16_t>& out) const;

    void computeSinusoidalTimestep(float t_val, int dim, std::vector<float>& out) const;
    void runConv1x1(const std::vector<float>& x, int Cin, int Cout, int H, int W,
                    const std::string& prefix, std::vector<float>& out);
    void runConv2x2Stride2(const std::vector<float>& x, int Cin, int Cout, int H, int W,
                           const std::string& prefix, std::vector<float>& out);
    void runGroupNorm(const std::vector<float>& x, int C, int H, int W, int groups, float eps,
                      const std::string& prefix, std::vector<float>& out) const;
    void runConvNeXtBlock(const std::vector<float>& x, int C, int H, int W,
                          const std::vector<float>& film_t,
                          const std::string& prefix, std::vector<float>& out);
    void runDownWing(const float* latent_chw, int lat_h, int lat_w,
                     const std::vector<float>& film_t,
                     std::vector<float>& out_mid,
                     std::vector<std::vector<float>>* skips_L0,
                     std::vector<std::vector<float>>* skips_L1);
    void build3dMRope(int mid_h, int mid_w, const std::vector<std::pair<int, int>>& ref_grids,
                      std::vector<float>& cos_tbl, std::vector<float>& sin_tbl) const;

    int fd_ = -1;
    GemmBackend* backend_ = nullptr;
    Dl2FileHeader hdr_{};
    std::unordered_map<std::string, GlobalTensor> globals_;
    std::vector<uint8_t> layer_buf_[2]; // 2-slot double-buffered async layer streaming ring
};

}  // namespace dl2
