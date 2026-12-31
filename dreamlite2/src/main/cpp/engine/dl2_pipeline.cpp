#include "dl2_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

namespace dl2 {

namespace {

static constexpr float kTaef2ScaleFactor = 1.137f;

static const char* kQwenT2iPrefix =
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n";

static const char* kQwenEditPrefix =
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, "
    "texture, objects, background), then explain how the user's text "
    "instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\n";

static const char* kQwenSuffix = "<|im_end|>\n<|im_start|>assistant\n";

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

bool DreamLite2Pipeline::load(const std::string& modelDir,
                              ComputeBackend backend,
                              const std::string& qnnLibDir,
                              int numThreads,
                              bool verbose,
                              int ditPrecision) {
    unload();
    if (!backend_.init(backend, qnnLibDir, numThreads, verbose)) {
        fprintf(stderr, "[DreamLite2Pipeline] Failed to init GemmBackend\n");
        return false;
    }

    std::string dir = modelDir;
    if (!dir.empty() && dir.back() != '/') dir.push_back('/');

    if (!tokenizer_.load(dir + "tokenizer.json")) {
        fprintf(stderr, "[DreamLite2Pipeline] Missing tokenizer.json in %s\n", dir.c_str());
        unload();
        return false;
    }
    if (!te_.load(dir + "qwen3.5-0.8b-q8.asft", &backend_, verbose)) {
        fprintf(stderr, "[DreamLite2Pipeline] Failed to load qwen3.5-0.8b-q8.asft\n");
        unload();
        return false;
    }
    std::string ditFile = (ditPrecision == 1) ? "dreamlite2-mobile-q8.asft" : "dreamlite2-mobile-fp16.asft";
    if (!dit_.load(dir + ditFile, &backend_, verbose)) {
        fprintf(stderr, "[DreamLite2Pipeline] Failed to load %s\n", ditFile.c_str());
        unload();
        return false;
    }
    if (!vae_.load(dir + "taef2-fp16.asft", verbose)) {
        fprintf(stderr, "[DreamLite2Pipeline] Failed to load taef2-fp16.asft\n");
        unload();
        return false;
    }
    vae_.setBackend(&backend_);

    loaded_ = true;
    return true;
}

void DreamLite2Pipeline::unload() {
    vae_.unload();
    dit_.unload();
    te_.unload();
    backend_.destroy();
    loaded_ = false;
}

std::vector<float> DreamLite2Pipeline::buildFlowMatchSigmas(int num_steps, int height, int width) {
    // Matches DreamLite2 FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type="exponential")
    int image_seq_len = (height / 16) * (width / 16);
    float slope = (1.15f - 0.5f) / (4096.0f - 256.0f);
    float intercept = 0.5f - slope * 256.0f;
    float mu = (float)image_seq_len * slope + intercept;
    float exp_mu = std::exp(mu);

    std::vector<float> sigmas(num_steps + 1, 0.0f);
    for (int i = 0; i < num_steps; ++i) {
        float s = (num_steps == 1)
                      ? 1.0f
                      : (1.0f - (float)i * (1.0f - 1.0f / (float)num_steps) / (float)(num_steps - 1));
        if (s >= 1.0f) {
            sigmas[i] = 1.0f;
        } else {
            sigmas[i] = exp_mu / (exp_mu + (1.0f / s - 1.0f));
        }
    }
    sigmas[num_steps] = 0.0f;
    return sigmas;
}

void DreamLite2Pipeline::resizeRgbBilinear(const uint8_t* src, int sw, int sh,
                                           uint8_t* dst, int dw, int dh) {
    for (int y = 0; y < dh; ++y) {
        float fy = ((float)y + 0.5f) * (float)sh / (float)dh - 0.5f;
        int y0 = std::clamp((int)std::floor(fy), 0, sh - 1);
        int y1 = std::clamp(y0 + 1, 0, sh - 1);
        float wy = std::clamp(fy - (float)y0, 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            float fx = ((float)x + 0.5f) * (float)sw / (float)dw - 0.5f;
            int x0 = std::clamp((int)std::floor(fx), 0, sw - 1);
            int x1 = std::clamp(x0 + 1, 0, sw - 1);
            float wx = std::clamp(fx - (float)x0, 0.0f, 1.0f);
            for (int c = 0; c < 3; ++c) {
                float v00 = src[((size_t)y0 * sw + x0) * 3 + c];
                float v01 = src[((size_t)y0 * sw + x1) * 3 + c];
                float v10 = src[((size_t)y1 * sw + x0) * 3 + c];
                float v11 = src[((size_t)y1 * sw + x1) * 3 + c];
                float v0 = v00 * (1.0f - wx) + v01 * wx;
                float v1 = v10 * (1.0f - wx) + v11 * wx;
                float v = v0 * (1.0f - wy) + v1 * wy;
                dst[((size_t)y * dw + x) * 3 + c] = (uint8_t)std::clamp((int)std::lround(v), 0, 255);
            }
        }
    }
}

bool DreamLite2Pipeline::generate(const GenerateParams& params,
                                  std::vector<uint8_t>& out_rgb,
                                  int& out_w,
                                  int& out_h,
                                  PipelineStats* stats,
                                  ProgressCallback progress_cb) {
    if (!loaded_) return false;
    cancel_flag_.store(false);
    double t_total0 = nowMs();

    // Ensure dimensions are multiples of 32 (VAE 8x * DiT DownWing 4x = 32x)
    int W = std::max(256, (params.width / 32) * 32);
    int H = std::max(256, (params.height / 32) * 32);
    int lat_w = W / 8;
    int lat_h = H / 8;
    int steps = std::clamp(params.steps, 1, 50);
    bool is_edit = !params.ref_images.empty();

    // 1. Tokenize + Text Encode (Qwen3.5-0.8B Q8 Streaming)
    if (progress_cb) progress_cb("text_encode", 0, 24);
    double t0 = nowMs();
    std::string rendered = std::string(is_edit ? kQwenEditPrefix : kQwenT2iPrefix) + params.prompt + kQwenSuffix;
    std::vector<int32_t> ids = tokenizer_.encode(rendered);
    if (ids.size() > 300) ids.resize(300);
    int drop_idx = is_edit ? 64 : 34;

    std::vector<float> text_embeds;
    int l_text = 0;
    bool te_ok = te_.encode(ids, drop_idx, text_embeds, l_text, [&](int cur, int tot) {
        if (progress_cb) progress_cb("text_encode", cur, tot);
    });
    if (!te_ok || cancel_flag_.load()) return false;
    double te_ms = nowMs() - t0;

    // 2. Encode up to 4 Reference Images via TAEF2
    double t1 = nowMs();
    std::vector<std::vector<float>> ref_storage;
    std::vector<RefLatentInput> ref_inputs;
    int num_refs = std::min((int)params.ref_images.size(), 4);
    for (int r = 0; r < num_refs; ++r) {
        if (cancel_flag_.load()) return false;
        if (progress_cb) progress_cb("vae_encode", r + 1, num_refs);
        const auto& img = params.ref_images[r];
        if (img.rgb.empty() || img.width <= 0 || img.height <= 0) continue;

        std::vector<uint8_t> resized;
        const uint8_t* rgb_ptr = img.rgb.data();
        if (img.width != W || img.height != H) {
            resized.resize((size_t)W * H * 3);
            resizeRgbBilinear(img.rgb.data(), img.width, img.height, resized.data(), W, H);
            rgb_ptr = resized.data();
        }
        std::vector<float> z_ref;
        if (!vae_.encode(rgb_ptr, H, W, z_ref)) return false;
        for (float& v : z_ref) v *= kTaef2ScaleFactor;
        ref_storage.push_back(std::move(z_ref));
    }
    for (auto& buf : ref_storage) {
        RefLatentInput inp;
        inp.data = buf.data();
        inp.lat_h = lat_h;
        inp.lat_w = lat_w;
        ref_inputs.push_back(inp);
    }
    double vae_enc_ms = nowMs() - t1;

    // 3. Initial Gaussian noise latent [32, lat_h, lat_w]
    std::vector<float> latents((size_t)32 * lat_h * lat_w);
    std::mt19937_64 rng(params.seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : latents) v = dist(rng);

    // 4. FlowMatch Euler Denoising Loop (4 steps default, CFG-free, optional LiteCa caching)
    double t2 = nowMs();
    std::vector<float> sigmas = buildFlowMatchSigmas(steps, H, W);
    std::vector<float> vel;
    const int total_dit_layers = steps * (int)dit_.header().num_layers;

    LiteCaContext liteca;
    std::vector<float> liteca_coords;
    std::vector<bool> skip_step(steps, false);
    if (params.use_liteca && steps >= 4) {
        std::vector<float> ts(steps);
        for (int s = 0; s < steps; ++s) ts[s] = sigmas[s] * 1000.0f;
        if (dit_.computeLiteCaBasis(ts, liteca.w_msa, liteca.w_mlp, liteca_coords)) {
            liteca.enabled = true;
            // Warmup steps 0, 1 are always full anchors; final step (steps-1) is always full.
            // Middle steps 2..(steps-2): skip every other step (for 4-step: skip step 2 -> 25% DiT speedup).
            for (int s = 2; s <= steps - 2; s += 2) {
                skip_step[s] = true;
            }
        }
    }

    int last_anchor_step = -1;
    for (int s = 0; s < steps; ++s) {
        if (cancel_flag_.load()) return false;
        float t_val = sigmas[s] * 1000.0f;
        float dt = sigmas[s + 1] - sigmas[s];

        if (liteca.enabled) {
            liteca.is_skip_step = skip_step[s];
            liteca.record_anchor = (!skip_step[s] && (s + 1 < steps) && skip_step[s + 1]);
            liteca.delta_coord = (skip_step[s] && last_anchor_step >= 0)
                    ? (liteca_coords[s] - liteca_coords[last_anchor_step])
                    : 0.0f;
            if (!skip_step[s]) last_anchor_step = s;
        }

        bool ok = dit_.runStep(
            latents.data(), lat_h, lat_w,
            text_embeds.data(), nullptr, l_text,
            ref_inputs, t_val, vel, nullptr,
            [&](int li, int nlayers) {
                if (progress_cb) progress_cb(
                        (liteca.enabled && liteca.is_skip_step) ? "dit (LiteCa)" : "dit",
                        s * nlayers + li, total_dit_layers);
            },
            liteca.enabled ? &liteca : nullptr);
        if (!ok || cancel_flag_.load()) return false;

        for (size_t i = 0; i < latents.size(); ++i) {
            latents[i] += dt * vel[i];
        }
    }
    double dit_ms = nowMs() - t2;

    // 5. TAEF2 VAE Decode (latents / 1.137 -> RGB u8)
    if (progress_cb) progress_cb("vae_decode", 0, 1);
    double t3 = nowMs();
    for (float& v : latents) v /= kTaef2ScaleFactor;
    if (!vae_.decode(latents.data(), lat_h, lat_w, out_rgb)) return false;
    double vae_dec_ms = nowMs() - t3;
    if (progress_cb) progress_cb("vae_decode", 1, 1);

    out_w = W;
    out_h = H;
    if (stats) {
        stats->te_ms = te_ms;
        stats->vae_enc_ms = vae_enc_ms;
        stats->dit_ms = dit_ms;
        stats->vae_dec_ms = vae_dec_ms;
        stats->total_ms = nowMs() - t_total0;
        stats->backend_name = backend_.activeBackendName();
    }
    return true;
}

}  // namespace dl2
