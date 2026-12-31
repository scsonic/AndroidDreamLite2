#include "dl2_dit_engine.h"
#include "dl2_math.h"
#include "dl2_thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <unistd.h>

namespace dl2 {

namespace {

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool preadAll(int fd, void* dst, size_t bytes, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, p + done, bytes - done, offset + (off_t)done);
        if (n <= 0) return false;
        done += (size_t)n;
    }
    return true;
}

static void evictPageCache(int fd, off_t offset, off_t len) {
#if defined(__linux__) || defined(__ANDROID__)
    posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)offset; (void)len;
#endif
}

static void layerNormNoAffine(const float* x, float* y, int N, int D, float eps) {
    for (int i = 0; i < N; ++i) {
        const float* xi = x + (size_t)i * D;
        float* yi = y + (size_t)i * D;
        float mean = 0.0f;
        for (int d = 0; d < D; ++d) mean += xi[d];
        mean /= (float)D;
        float var = 0.0f;
        for (int d = 0; d < D; ++d) {
            float diff = xi[d] - mean;
            var += diff * diff;
        }
        float inv = 1.0f / std::sqrt(var / (float)D + eps);
        for (int d = 0; d < D; ++d) yi[d] = (xi[d] - mean) * inv;
    }
}

static void rmsNorm1D(float* x, const float* weight, int N, int D, float eps) {
    for (int i = 0; i < N; ++i) {
        float* xi = x + (size_t)i * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) ss += xi[d] * xi[d];
        float inv = 1.0f / std::sqrt(ss / (float)D + eps);
        for (int d = 0; d < D; ++d) xi[d] *= inv * weight[d];
    }
}

static void applyRopeInPlace(float* q, float* k, const float* cos_tbl, const float* sin_tbl,
                             int tokens, int heads, int hd) {
    const int half = hd / 2;
    for (int t = 0; t < tokens; ++t) {
        const float* c = cos_tbl + (size_t)t * hd;
        const float* s = sin_tbl + (size_t)t * hd;
        for (int h = 0; h < heads; ++h) {
            float* qh = q + ((size_t)t * heads + h) * hd;
            float* kh = k + ((size_t)t * heads + h) * hd;
            for (int d = 0; d < half; ++d) {
                float q0 = qh[d], q1 = qh[d + half];
                qh[d]        = q0 * c[d] - q1 * s[d];
                qh[d + half] = q1 * c[d + half] + q0 * s[d + half];
                float k0 = kh[d], k1 = kh[d + half];
                kh[d]        = k0 * c[d] - k1 * s[d];
                kh[d + half] = k1 * c[d + half] + k0 * s[d + half];
            }
        }
    }
}

}  // namespace

bool Dl2DitEngine::load(const std::string& asft_path, GemmBackend* backend, bool verbose) {
    unload();
    backend_ = backend;
    fd_ = open(asft_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        fprintf(stderr, "[Dl2DitEngine] Failed to open %s\n", asft_path.c_str());
        return false;
    }
    if (!preadAll(fd_, &hdr_, sizeof(hdr_), 0) || std::memcmp(hdr_.magic, "ASFTDL2D", 8) != 0) {
        fprintf(stderr, "[Dl2DitEngine] Invalid ASFTDL2D header in %s\n", asft_path.c_str());
        unload();
        return false;
    }

    std::vector<Dl2GlobalEntry> entries(hdr_.num_globals);
    if (!preadAll(fd_, entries.data(), entries.size() * sizeof(Dl2GlobalEntry), (off_t)hdr_.global_toc_offset)) {
        unload();
        return false;
    }
    globals_.clear();
    for (const auto& e : entries) {
        GlobalTensor gt{e.dtype, e.ndim, {e.shape[0], e.shape[1], e.shape[2], e.shape[3]}, e.offset, e.nbytes};
        globals_[std::string(e.name)] = gt;
    }
    layer_buf_[0].resize((size_t)hdr_.layer_stride);
    layer_buf_[1].resize((size_t)hdr_.layer_stride);

    if (verbose) {
        printf("[Dl2DitEngine] Loaded %s (%s, %u layers, dim=%u, stride=%.2f MiB, 2-slot async ring, %u globals, backend=%s)\n",
               asft_path.c_str(), hdr_.version == 2 ? "W8A16" : "W16A16",
               hdr_.num_layers, hdr_.dim, hdr_.layer_stride / 1048576.0,
               hdr_.num_globals, backend_ ? backend_->activeBackendName().c_str() : "none");
    }
    return true;
}

void Dl2DitEngine::unload() {
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    globals_.clear();
    for (int s = 0; s < 2; ++s) {
        layer_buf_[s].clear();
        layer_buf_[s].shrink_to_fit();
    }
    backend_ = nullptr;
}

bool Dl2DitEngine::loadGlobalF32(const std::string& name, std::vector<float>& out) const {
    auto it = globals_.find(name);
    if (it == globals_.end()) return false;
    const auto& gt = it->second;
    if (gt.dtype == 0) {
        out.resize(gt.nbytes / 4);
        return preadAll(fd_, out.data(), (size_t)gt.nbytes, (off_t)gt.offset);
    } else if (gt.dtype == 1) {
        std::vector<uint16_t> tmp(gt.nbytes / 2);
        if (!preadAll(fd_, tmp.data(), (size_t)gt.nbytes, (off_t)gt.offset)) return false;
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = fp16ToFp32(tmp[i]);
        return true;
    }
    return false;
}

bool Dl2DitEngine::loadGlobalFp16(const std::string& name, std::vector<uint16_t>& out) const {
    auto it = globals_.find(name);
    if (it == globals_.end()) return false;
    const auto& gt = it->second;
    if (gt.dtype == 1) {
        out.resize(gt.nbytes / 2);
        return preadAll(fd_, out.data(), (size_t)gt.nbytes, (off_t)gt.offset);
    } else if (gt.dtype == 0) {
        std::vector<float> tmp(gt.nbytes / 4);
        if (!preadAll(fd_, tmp.data(), (size_t)gt.nbytes, (off_t)gt.offset)) return false;
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = fp32ToFp16(tmp[i]);
        return true;
    }
    return false;
}

void Dl2DitEngine::computeSinusoidalTimestep(float t_val, int dim, std::vector<float>& out) const {
    // Diffusers Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
    const int half = dim / 2;
    out.resize(dim);
    const float log_max = std::log(10000.0f);
    for (int i = 0; i < half; ++i) {
        float exponent = -log_max * (float)i / (float)half;
        float freq = std::exp(exponent);
        float arg = t_val * freq;
        out[i]        = std::cos(arg);
        out[i + half] = std::sin(arg);
    }
}

void Dl2DitEngine::runConv1x1(const std::vector<float>& x, int Cin, int Cout, int H, int W,
                              const std::string& prefix, std::vector<float>& out) {
    std::vector<uint16_t> w_h;
    std::vector<float> b;
    loadGlobalFp16(prefix + ".weight", w_h);
    bool has_b = loadGlobalF32(prefix + ".bias", b);
    const int HW = H * W;
    // Transpose [Cin, HW] -> [HW, Cin]
    std::vector<float> x_hwc((size_t)HW * Cin);
    for (int c = 0; c < Cin; ++c)
        for (int p = 0; p < HW; ++p)
            x_hwc[(size_t)p * Cin + c] = x[(size_t)c * HW + p];

    std::vector<float> y_hwc((size_t)HW * Cout);
    backend_->linearFp16(x_hwc.data(), w_h.data(), has_b ? b.data() : nullptr, y_hwc.data(), HW, Cout, Cin);

    out.resize((size_t)Cout * HW);
    for (int c = 0; c < Cout; ++c)
        for (int p = 0; p < HW; ++p)
            out[(size_t)c * HW + p] = y_hwc[(size_t)p * Cout + c];
}

void Dl2DitEngine::runConv2x2Stride2(const std::vector<float>& x, int Cin, int Cout, int H, int W,
                                      const std::string& prefix, std::vector<float>& out) {
    std::vector<uint16_t> w_h;
    std::vector<float> b;
    loadGlobalFp16(prefix + ".weight", w_h);
    bool has_b = loadGlobalF32(prefix + ".bias", b);
    const int H2 = H / 2, W2 = W / 2, HW2 = H2 * W2;
    const int K = Cin * 4;
    // im2col: [HW2, Cin*4] matching Conv2d weight layout [Cout, Cin, 2, 2]
    std::vector<float> col((size_t)HW2 * K);
    for (int y = 0; y < H2; ++y) {
        for (int xx = 0; xx < W2; ++xx) {
            float* dst = col.data() + (size_t)(y * W2 + xx) * K;
            for (int c = 0; c < Cin; ++c) {
                const float* ch = x.data() + (size_t)c * H * W;
                dst[c * 4 + 0] = ch[(2 * y + 0) * W + (2 * xx + 0)];
                dst[c * 4 + 1] = ch[(2 * y + 0) * W + (2 * xx + 1)];
                dst[c * 4 + 2] = ch[(2 * y + 1) * W + (2 * xx + 0)];
                dst[c * 4 + 3] = ch[(2 * y + 1) * W + (2 * xx + 1)];
            }
        }
    }
    std::vector<float> y_hwc((size_t)HW2 * Cout);
    backend_->linearFp16(col.data(), w_h.data(), has_b ? b.data() : nullptr, y_hwc.data(), HW2, Cout, K);
    out.resize((size_t)Cout * HW2);
    for (int c = 0; c < Cout; ++c)
        for (int p = 0; p < HW2; ++p)
            out[(size_t)c * HW2 + p] = y_hwc[(size_t)p * Cout + c];
}

void Dl2DitEngine::runGroupNorm(const std::vector<float>& x, int C, int H, int W, int groups, float eps,
                                const std::string& prefix, std::vector<float>& out) const {
    std::vector<float> w, b;
    loadGlobalF32(prefix + ".weight", w);
    loadGlobalF32(prefix + ".bias", b);
    const int HW = H * W;
    const int cpg = C / groups;
    out.resize((size_t)C * HW);
    for (int g = 0; g < groups; ++g) {
        double mean = 0.0;
        const size_t cnt = (size_t)cpg * HW;
        for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
            const float* xp = x.data() + (size_t)c * HW;
            for (int p = 0; p < HW; ++p) mean += xp[p];
        }
        mean /= (double)cnt;
        double var = 0.0;
        for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
            const float* xp = x.data() + (size_t)c * HW;
            for (int p = 0; p < HW; ++p) {
                double d = xp[p] - mean;
                var += d * d;
            }
        }
        float inv = 1.0f / std::sqrt((float)(var / (double)cnt) + eps);
        for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
            const float* xp = x.data() + (size_t)c * HW;
            float* yp = out.data() + (size_t)c * HW;
            float gw = w[c], gb = b[c];
            for (int p = 0; p < HW; ++p) {
                yp[p] = (xp[p] - (float)mean) * inv * gw + gb;
            }
        }
    }
}

void Dl2DitEngine::runConvNeXtBlock(const std::vector<float>& x, int C, int H, int W,
                                    const std::vector<float>& film_t,
                                    const std::string& prefix, std::vector<float>& out) {
    const int HW = H * W;
    const int K = (int)hdr_.down_kernel; // 7
    const int pad = K / 2;               // 3
    const int hidden = C * (int)hdr_.down_ffn_ratio;

    // 1. 7x7 depthwise conv
    std::vector<float> dw_w, dw_b;
    loadGlobalF32(prefix + ".dwconv.weight", dw_w);
    loadGlobalF32(prefix + ".dwconv.bias", dw_b);
    std::vector<float> h_hwc((size_t)HW * C);
    for (int c = 0; c < C; ++c) {
        const float* xc = x.data() + (size_t)c * HW;
        const float* wc = dw_w.data() + (size_t)c * K * K;
        float bias = dw_b[c];
        for (int y = 0; y < H; ++y) {
            for (int xx = 0; xx < W; ++xx) {
                float acc = bias;
                for (int ky = 0; ky < K; ++ky) {
                    int iy = y + ky - pad;
                    if (iy < 0 || iy >= H) continue;
                    const float* xrow = xc + (size_t)iy * W;
                    const float* wrow = wc + ky * K;
                    for (int kx = 0; kx < K; ++kx) {
                        int ix = xx + kx - pad;
                        if (ix < 0 || ix >= W) continue;
                        acc += xrow[ix] * wrow[kx];
                    }
                }
                h_hwc[(size_t)(y * W + xx) * C + c] = acc;
            }
        }
    }

    // 2. LayerNorm(C, eps=1e-6) in NHWC
    std::vector<float> ln_w, ln_b;
    loadGlobalF32(prefix + ".norm.weight", ln_w);
    loadGlobalF32(prefix + ".norm.bias", ln_b);
    for (int p = 0; p < HW; ++p) {
        float* vp = h_hwc.data() + (size_t)p * C;
        float mean = 0.0f;
        for (int c = 0; c < C; ++c) mean += vp[c];
        mean /= (float)C;
        float var = 0.0f;
        for (int c = 0; c < C; ++c) { float d = vp[c] - mean; var += d * d; }
        float inv = 1.0f / std::sqrt(var / (float)C + hdr_.norm_eps);
        for (int c = 0; c < C; ++c) vp[c] = (vp[c] - mean) * inv * ln_w[c] + ln_b[c];
    }

    // 3. pw1 (C -> hidden) -> GELU -> pw2 (hidden -> C)
    std::vector<uint16_t> pw1_w, pw2_w;
    std::vector<float> pw1_b, pw2_b;
    loadGlobalFp16(prefix + ".pw1.weight", pw1_w);
    loadGlobalF32(prefix + ".pw1.bias", pw1_b);
    loadGlobalFp16(prefix + ".pw2.weight", pw2_w);
    loadGlobalF32(prefix + ".pw2.bias", pw2_b);

    std::vector<float> mid((size_t)HW * hidden);
    backend_->linearFp16(h_hwc.data(), pw1_w.data(), pw1_b.data(), mid.data(), HW, hidden, C);
    for (float& v : mid) v = geluExact(v);
    std::vector<float> y_hwc((size_t)HW * C);
    backend_->linearFp16(mid.data(), pw2_w.data(), pw2_b.data(), y_hwc.data(), HW, C, hidden);

    // 4. FiLM: SiLU(film_t) -> Linear(dim -> 2*C) -> scale, shift
    std::vector<float> t_silu(film_t.size());
    for (size_t i = 0; i < film_t.size(); ++i) t_silu[i] = silu(film_t[i]);
    std::vector<uint16_t> film_w;
    std::vector<float> film_b;
    loadGlobalFp16(prefix + ".film.1.weight", film_w);
    loadGlobalF32(prefix + ".film.1.bias", film_b);
    std::vector<float> ss(2 * C);
    backend_->linearFp16(t_silu.data(), film_w.data(), film_b.data(), ss.data(), 1, 2 * C, (int)hdr_.dim);

    // 5. Permute back to CHW + FiLM + residual
    out.resize((size_t)C * HW);
    for (int c = 0; c < C; ++c) {
        float sc = 1.0f + ss[c];
        float sh = ss[C + c];
        const float* xc = x.data() + (size_t)c * HW;
        float* yc = out.data() + (size_t)c * HW;
        for (int p = 0; p < HW; ++p) {
            yc[p] = xc[p] + y_hwc[(size_t)p * C + c] * sc + sh;
        }
    }
}

void Dl2DitEngine::runDownWing(const float* latent_chw, int lat_h, int lat_w,
                               const std::vector<float>& film_t,
                               std::vector<float>& out_mid,
                               std::vector<std::vector<float>>* skips_L0,
                               std::vector<std::vector<float>>* skips_L1) {
    const int C0 = (int)hdr_.down_width; // 384
    const int D  = (int)hdr_.dim;        // 1152
    std::vector<float> cur(latent_chw, latent_chw + (size_t)hdr_.in_ch * lat_h * lat_w);
    std::vector<float> nxt;

    // Stem: 1x1 conv (32 -> 384)
    runConv1x1(cur, (int)hdr_.in_ch, C0, lat_h, lat_w, "dl2_patch_embed", nxt);
    cur.swap(nxt);

    // Level-0 Down
    if (skips_L0) skips_L0->clear();
    for (uint32_t b = 0; b < hdr_.down_blocks; ++b) {
        runConvNeXtBlock(cur, C0, lat_h, lat_w, film_t, "dl2_down_blocks_L0." + std::to_string(b), nxt);
        cur.swap(nxt);
        if (skips_L0) skips_L0->push_back(cur);
    }

    // Downsample 0: GroupNorm(32) + Conv2x2 s2 (384 -> 384)
    runGroupNorm(cur, C0, lat_h, lat_w, 32, 1e-5f, "dl2_downsample0.0", nxt);
    runConv2x2Stride2(nxt, C0, C0, lat_h, lat_w, "dl2_downsample0.1", cur);
    int h1 = lat_h / 2, w1 = lat_w / 2;

    // Level-1 Down
    if (skips_L1) skips_L1->clear();
    for (uint32_t b = 0; b < hdr_.down_blocks; ++b) {
        runConvNeXtBlock(cur, C0, h1, w1, film_t, "dl2_down_blocks_L1." + std::to_string(b), nxt);
        cur.swap(nxt);
        if (skips_L1) skips_L1->push_back(cur);
    }

    // Downsample 1: GroupNorm(32) + Conv2x2 s2 (384 -> 1152)
    runGroupNorm(cur, C0, h1, w1, 32, 1e-5f, "dl2_downsample1.0", nxt);
    runConv2x2Stride2(nxt, C0, D, h1, w1, "dl2_downsample1.1", out_mid);
}

void Dl2DitEngine::build3dMRope(int mid_h, int mid_w, const std::vector<std::pair<int, int>>& ref_grids,
                                std::vector<float>& cos_tbl, std::vector<float>& sin_tbl) const {
    const int hd = (int)hdr_.head_dim; // 32
    const int half = hd / 2;           // 16
    const int dt = (int)hdr_.rope_axes[0]; // 4
    const int dh = (int)hdr_.rope_axes[1]; // 6
    const int dw = (int)hdr_.rope_axes[2]; // 6
    const float theta = hdr_.rope_theta;

    auto invFreq = [&](int dim) {
        std::vector<float> inv(dim);
        for (int i = 0; i < dim; ++i) inv[i] = 1.0f / std::pow(theta, (float)i / (float)dim);
        return inv;
    };
    auto inv_t = invFreq(dt);
    auto inv_h = invFreq(dh);
    auto inv_w = invFreq(dw);

    auto appendGrid = [&](int gh, int gw, int t_idx) {
        size_t old_sz = cos_tbl.size();
        cos_tbl.resize(old_sz + (size_t)gh * gw * hd);
        sin_tbl.resize(old_sz + (size_t)gh * gw * hd);
        float* cp = cos_tbl.data() + old_sz;
        float* sp = sin_tbl.data() + old_sz;
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                int p = y * gw + x;
                float* c = cp + (size_t)p * hd;
                float* s = sp + (size_t)p * hd;
                int off = 0;
                for (int i = 0; i < dt; ++i, ++off) {
                    float a = (float)t_idx * inv_t[i];
                    c[off] = c[off + half] = std::cos(a);
                    s[off] = s[off + half] = std::sin(a);
                }
                for (int i = 0; i < dh; ++i, ++off) {
                    float a = (float)y * inv_h[i];
                    c[off] = c[off + half] = std::cos(a);
                    s[off] = s[off + half] = std::sin(a);
                }
                for (int i = 0; i < dw; ++i, ++off) {
                    float a = (float)x * inv_w[i];
                    c[off] = c[off + half] = std::cos(a);
                    s[off] = s[off + half] = std::sin(a);
                }
            }
        }
    };

    cos_tbl.clear();
    sin_tbl.clear();
    appendGrid(mid_h, mid_w, 0);
    for (size_t s = 0; s < ref_grids.size(); ++s) {
        appendGrid(ref_grids[s].first, ref_grids[s].second, (int)hdr_.ref_t_scale * ((int)s + 1));
    }
}

bool Dl2DitEngine::computeLiteCaBasis(const std::vector<float>& timesteps,
                                      std::vector<float>& w_msa,
                                      std::vector<float>& w_mlp,
                                      std::vector<float>& coords) {
    if (!isLoaded() || timesteps.size() < 2) return false;
    const int S = (int)timesteps.size();
    const int D = (int)hdr_.dim;

    auto runLinearGlobal = [&](const std::vector<float>& in, int M, int N, int K,
                               const std::string& prefix, std::vector<float>& out) {
        std::vector<uint16_t> w;
        std::vector<float> b;
        loadGlobalFp16(prefix + ".weight", w);
        bool hb = loadGlobalF32(prefix + ".bias", b);
        out.resize((size_t)M * N);
        backend_->linearFp16(in.data(), w.data(), hb ? b.data() : nullptr, out.data(), M, N, K);
    };

    // Collect shared time-varying AdaLN gate trajectories [S, D]
    std::vector<float> g_msa((size_t)S * D, 0.0f);
    std::vector<float> g_mlp((size_t)S * D, 0.0f);
    std::vector<float> mean_msa(D, 0.0f), mean_mlp(D, 0.0f);

    for (int s = 0; s < S; ++s) {
        std::vector<float> t_sin, t_emb1, t_emb2, timestep_proj;
        computeSinusoidalTimestep(timesteps[s], 256, t_sin);
        runLinearGlobal(t_sin, 1, D, 256, "time_embed.emb.timestep_embedder.linear_1", t_emb1);
        for (float& v : t_emb1) v = silu(v);
        runLinearGlobal(t_emb1, 1, D, D, "time_embed.emb.timestep_embedder.linear_2", t_emb2);
        std::vector<float> t_emb2_silu(D);
        for (int d = 0; d < D; ++d) t_emb2_silu[d] = silu(t_emb2[d]);
        runLinearGlobal(t_emb2_silu, 1, 6 * D, D, "time_embed.linear", timestep_proj);

        for (int d = 0; d < D; ++d) {
            float gm = timestep_proj[2 * D + d];
            float gf = timestep_proj[5 * D + d];
            g_msa[(size_t)s * D + d] = gm;
            g_mlp[(size_t)s * D + d] = gf;
            mean_msa[d] += gm;
            mean_mlp[d] += gf;
        }
    }
    for (int d = 0; d < D; ++d) {
        mean_msa[d] /= (float)S;
        mean_mlp[d] /= (float)S;
    }
    for (int s = 0; s < S; ++s) {
        for (int d = 0; d < D; ++d) {
            g_msa[(size_t)s * D + d] -= mean_msa[d];
            g_mlp[(size_t)s * D + d] -= mean_mlp[d];
        }
    }

    // Build S x S temporal Gram matrix (LiteCa centered temporal SVD)
    std::vector<double> gram((size_t)S * S, 0.0);
    for (int i = 0; i < S; ++i) {
        for (int j = i; j < S; ++j) {
            double dot = 0.0;
            const float* mi = g_msa.data() + (size_t)i * D;
            const float* mj = g_msa.data() + (size_t)j * D;
            const float* fi = g_mlp.data() + (size_t)i * D;
            const float* fj = g_mlp.data() + (size_t)j * D;
            for (int d = 0; d < D; ++d) {
                dot += (double)mi[d] * mj[d] + (double)fi[d] * fj[d];
            }
            gram[(size_t)i * S + j] = dot;
            gram[(size_t)j * S + i] = dot;
        }
    }

    // Top eigenvector via power iteration
    std::vector<double> u(S, 0.0), v(S, 0.0);
    for (int s = 0; s < S; ++s) u[s] = (double)s - 0.5 * (double)(S - 1);
    double unorm = 0.0;
    for (double x : u) unorm += x * x;
    unorm = std::sqrt(std::max(unorm, 1e-12));
    for (double& x : u) x /= unorm;

    double lambda = 0.0;
    for (int it = 0; it < 40; ++it) {
        std::fill(v.begin(), v.end(), 0.0);
        for (int i = 0; i < S; ++i) {
            double acc = 0.0;
            for (int j = 0; j < S; ++j) acc += gram[(size_t)i * S + j] * u[j];
            v[i] = acc;
        }
        double nrm = 0.0;
        for (double x : v) nrm += x * x;
        lambda = std::sqrt(nrm);
        if (lambda <= 1e-12) break;
        for (int i = 0; i < S; ++i) u[i] = v[i] / lambda;
    }

    w_msa.assign(D, 0.0f);
    w_mlp.assign(D, 0.0f);
    coords.assign(S, 0.0f);
    if (lambda <= 1e-12) return true; // Gracefully degrades to K=0 residual cache

    double sigma = std::sqrt(lambda);
    for (int s = 0; s < S; ++s) coords[s] = (float)(sigma * u[s]);
    for (int d = 0; d < D; ++d) {
        double wm = 0.0, wf = 0.0;
        for (int s = 0; s < S; ++s) {
            wm += u[s] * (double)g_msa[(size_t)s * D + d];
            wf += u[s] * (double)g_mlp[(size_t)s * D + d];
        }
        w_msa[d] = (float)(wm / sigma);
        w_mlp[d] = (float)(wf / sigma);
    }
    return true;
}

bool Dl2DitEngine::runStep(const float* z_chw, int lat_h, int lat_w,
                           const float* text_embeds, const int32_t* text_mask, int l_text,
                           const std::vector<RefLatentInput>& refs,
                           float t_val,
                           std::vector<float>& out_velocity_chw,
                           StepTimings* timings,
                           std::function<void(int, int)> layer_cb,
                           LiteCaContext* liteca) {
    if (!isLoaded()) return false;
    if (lat_h % 4 != 0 || lat_w % 4 != 0) return false;

    double t_all0 = nowMs();
    const int D = (int)hdr_.dim;            // 1152
    const int H1 = (int)hdr_.heads;         // 36
    const int HD1 = (int)hdr_.head_dim;     // 32
    const int H2 = (int)hdr_.cross_heads;   // 16
    const int HD2 = (int)hdr_.cross_head_dim; // 72
    const int MLP = (int)hdr_.mlp_dim;      // 2880
    const int C0 = (int)hdr_.down_width;    // 384

    // 1. Timestep embeddings (AdaLN-single + FiLM)
    double t0 = nowMs();
    std::vector<float> t_sin;
    computeSinusoidalTimestep(t_val * hdr_.timestep_scale, 256, t_sin);

    auto runLinearGlobal = [&](const std::vector<float>& in, int M, int N, int K,
                               const std::string& prefix, std::vector<float>& out) {
        std::vector<uint16_t> w; std::vector<float> b;
        loadGlobalFp16(prefix + ".weight", w);
        bool hb = loadGlobalF32(prefix + ".bias", b);
        out.resize((size_t)M * N);
        backend_->linearFp16(in.data(), w.data(), hb ? b.data() : nullptr, out.data(), M, N, K);
    };

    std::vector<float> t_emb1, t_emb2, timestep_proj;
    runLinearGlobal(t_sin, 1, D, 256, "time_embed.emb.timestep_embedder.linear_1", t_emb1);
    for (float& v : t_emb1) v = silu(v);
    runLinearGlobal(t_emb1, 1, D, D, "time_embed.emb.timestep_embedder.linear_2", t_emb2);
    std::vector<float> t_emb2_silu(D);
    for (int i = 0; i < D; ++i) t_emb2_silu[i] = silu(t_emb2[i]);
    runLinearGlobal(t_emb2_silu, 1, 6 * D, D, "time_embed.linear", timestep_proj);

    std::vector<float> film_h, film_t;
    runLinearGlobal(t_sin, 1, D, 256, "dl2_time_mlp.1", film_h);
    for (float& v : film_h) v = silu(v);
    runLinearGlobal(film_h, 1, D, D, "dl2_time_mlp.3", film_t);

    // 3. Down Wing (target latent)
    std::vector<float> mid_chw;
    std::vector<std::vector<float>> skips_L0, skips_L1;
    runDownWing(z_chw, lat_h, lat_w, film_t, mid_chw, &skips_L0, &skips_L1);

    const int mid_h = lat_h / 4, mid_w = lat_w / 4;
    const int target_tokens = mid_h * mid_w;

    // Flatten target [D, mid_h, mid_w] -> [target_tokens, D]
    std::vector<float> hidden((size_t)target_tokens * D);
    for (int c = 0; c < D; ++c)
        for (int p = 0; p < target_tokens; ++p)
            hidden[(size_t)p * D + c] = mid_chw[(size_t)c * target_tokens + p];

    double down_ms = nowMs() - t0;
    double io_ms = 0.0, comp_ms = 0.0;

    // LiteCa Skip Step: bypass ALL 20 DiT streaming layers + caption_proj + ref DownWings!
    const bool do_liteca_skip = (liteca && liteca->enabled && liteca->is_skip_step
                                 && liteca->anchor_residual.size() == hidden.size());
    if (do_liteca_skip) {
        double tc0 = nowMs();
        const float dc = liteca->delta_coord;
        const bool has_bank = (liteca->anchor_bank1.size() == hidden.size());
        for (size_t i = 0; i < hidden.size(); ++i) {
            hidden[i] += liteca->anchor_residual[i] + (has_bank ? dc * liteca->anchor_bank1[i] : 0.0f);
        }
        comp_ms = nowMs() - tc0;
        if (layer_cb) layer_cb((int)hdr_.num_layers, (int)hdr_.num_layers);
    } else {
        // 2. Caption projection: pre-LN(1e-6) -> linear_1 -> GELU(tanh) -> linear_2 -> caption_norm(RMSNorm 1e-5)
        std::vector<float> enc_ln((size_t)l_text * hdr_.caption_dim);
        layerNormNoAffine(text_embeds, enc_ln.data(), l_text, (int)hdr_.caption_dim, 1e-6f);
        std::vector<float> enc_h1, enc_h2;
        runLinearGlobal(enc_ln, l_text, D, (int)hdr_.caption_dim, "caption_projection.linear_1", enc_h1);
        for (float& v : enc_h1) v = geluTanh(v);
        runLinearGlobal(enc_h1, l_text, D, D, "caption_projection.linear_2", enc_h2);
        std::vector<float> cap_norm_w;
        loadGlobalF32("caption_norm.weight", cap_norm_w);
        rmsNorm1D(enc_h2.data(), cap_norm_w.data(), l_text, D, 1e-5f);

        std::vector<std::pair<int, int>> ref_grids;
        for (const auto& rf : refs) {
            if (!rf.data || rf.lat_h <= 0 || rf.lat_w <= 0) continue;
            std::vector<float> r_mid;
            runDownWing(rf.data, rf.lat_h, rf.lat_w, film_t, r_mid, nullptr, nullptr);
            int rh = rf.lat_h / 4, rw = rf.lat_w / 4;
            int rtok = rh * rw;
            size_t old_sz = hidden.size();
            hidden.resize(old_sz + (size_t)rtok * D);
            float* dst = hidden.data() + old_sz;
            for (int c = 0; c < D; ++c)
                for (int p = 0; p < rtok; ++p)
                    dst[(size_t)p * D + c] = r_mid[(size_t)c * rtok + p];
            ref_grids.emplace_back(rh, rw);
        }

        const int total_tokens = (int)(hidden.size() / D);
        std::vector<float> rope_cos, rope_sin;
        build3dMRope(mid_h, mid_w, ref_grids, rope_cos, rope_sin);

        down_ms = nowMs() - t0;

        // LiteCa Anchor recording: save target hidden_in & zero-init rank-1 bank1
        const bool record_liteca = (liteca && liteca->enabled && liteca->record_anchor
                                    && liteca->w_msa.size() == (size_t)D
                                    && liteca->w_mlp.size() == (size_t)D);
        std::vector<float> hidden_in_target;
        if (record_liteca) {
            hidden_in_target.assign(hidden.begin(), hidden.begin() + (size_t)target_tokens * D);
            liteca->anchor_bank1.assign((size_t)target_tokens * D, 0.0f);
        }

        // 4. 20 Hybrid DiT Blocks (2-Slot Double-Buffered Async Layer Streaming!)
        std::vector<float> norm_h((size_t)total_tokens * D);
        std::vector<float> Q((size_t)total_tokens * D), K((size_t)total_tokens * D), V((size_t)total_tokens * D);
        std::vector<float> attn_out((size_t)total_tokens * D), proj_out((size_t)total_tokens * D);
        std::vector<float> cQ((size_t)total_tokens * D), cK((size_t)l_text * D), cV((size_t)l_text * D);
        std::vector<float> ff1((size_t)total_tokens * MLP), ff2((size_t)total_tokens * D);

        auto loadLayerSlot = [&](uint32_t layer_idx, int slot) -> bool {
            off_t loff = (off_t)(hdr_.layers_offset + (uint64_t)layer_idx * hdr_.layer_stride);
            if (!preadAll(fd_, layer_buf_[slot].data(), (size_t)hdr_.layer_stride, loff)) return false;
            evictPageCache(fd_, loff, (off_t)hdr_.layer_stride);
            return true;
        };

        if (hdr_.num_layers > 0) {
            double tio0 = nowMs();
            if (!loadLayerSlot(0, 0)) return false;
            io_ms += nowMs() - tio0;
        }
        std::future<bool> next_fut;

        for (uint32_t li = 0; li < hdr_.num_layers; ++li) {
        const int cur_slot = (int)(li & 1u);
        if (li > 0) {
            double tio0 = nowMs();
            bool ok = next_fut.get();
            io_ms += nowMs() - tio0;
            if (!ok) return false;
        }
        if (li + 1 < hdr_.num_layers) {
            next_fut = std::async(std::launch::async, loadLayerSlot, li + 1, (int)((li + 1) & 1u));
        }

        double tc0 = nowMs();
        const uint8_t* cur_buf = layer_buf_[cur_slot].data();
        auto f32Ptr = [&](int idx) -> const float* {
            return reinterpret_cast<const float*>(cur_buf + hdr_.layer_offsets[idx]);
        };
        auto fp16Ptr = [&](int idx) -> const uint16_t* {
            return reinterpret_cast<const uint16_t*>(cur_buf + hdr_.layer_offsets[idx]);
        };
        auto runLayerLinear = [&](int w_idx, int b_idx, const float* X, float* Y, int M, int N, int K) {
            const float* bias = (b_idx >= 0) ? f32Ptr(b_idx) : nullptr;
            if (hdr_.version == 2) {
                const uint8_t* base = cur_buf + hdr_.layer_offsets[w_idx];
                const int8_t* q = reinterpret_cast<const int8_t*>(base);
                size_t q_aligned = (((size_t)N * K) + 63u) & ~63u;
                const uint16_t* s = reinterpret_cast<const uint16_t*>(base + q_aligned);
                backend_->linearQ8(X, q, s, Y, M, N, K);
                if (bias) {
                    for (int m = 0; m < M; ++m) {
                        float* yp = Y + (size_t)m * N;
                        for (int n = 0; n < N; ++n) yp[n] += bias[n];
                    }
                }
            } else {
                backend_->linearFp16(X, fp16Ptr(w_idx), bias, Y, M, N, K);
            }
        };

        // 4.1 AdaLN modulation
        const float* sst = f32Ptr(L_SCALE_SHIFT);
        std::vector<float> mod(6 * D);
        for (int i = 0; i < 6 * D; ++i) mod[i] = sst[i] + timestep_proj[i];
        const float* shift_msa = mod.data() + 0 * D;
        const float* scale_msa = mod.data() + 1 * D;
        const float* gate_msa  = mod.data() + 2 * D;
        const float* shift_mlp = mod.data() + 3 * D;
        const float* scale_mlp = mod.data() + 4 * D;
        const float* gate_mlp  = mod.data() + 5 * D;

        // 4.2 Self-Attention (Full or RoPE Linear)
        layerNormNoAffine(hidden.data(), norm_h.data(), total_tokens, D, hdr_.norm_eps);
        for (int t = 0; t < total_tokens; ++t) {
            float* nh = norm_h.data() + (size_t)t * D;
            for (int d = 0; d < D; ++d) nh[d] = nh[d] * (1.0f + scale_msa[d]) + shift_msa[d];
        }

        runLayerLinear(L_ATTN1_Q_W, -1, norm_h.data(), Q.data(), total_tokens, D, D);
        runLayerLinear(L_ATTN1_K_W, -1, norm_h.data(), K.data(), total_tokens, D, D);
        runLayerLinear(L_ATTN1_V_W, -1, norm_h.data(), V.data(), total_tokens, D, D);

        // Per-head QK RMSNorm (eps=1e-6)
        rmsNorm1D(Q.data(), f32Ptr(L_ATTN1_NORM_Q), total_tokens * H1, HD1, 1e-6f);
        rmsNorm1D(K.data(), f32Ptr(L_ATTN1_NORM_K), total_tokens * H1, HD1, 1e-6f);

        const bool is_full = ((hdr_.full_attn_mask >> li) & 1u) != 0u;
        if (is_full) {
            applyRopeInPlace(Q.data(), K.data(), rope_cos.data(), rope_sin.data(), total_tokens, H1, HD1);
            const float inv_sqrt_d = 1.0f / std::sqrt((float)HD1);
            // Multi-threaded across all 36 heads via persistent Dl2ThreadPool (faster than OpenCL on Adreno/Mali for HD=32)
            Dl2ThreadPool::global().parallelFor(H1, [&](int h_start, int h_end) {
                std::vector<float> scores(total_tokens);
                for (int h = h_start; h < h_end; ++h) {
                    for (int i = 0; i < total_tokens; ++i) {
                        const float* qi = Q.data() + ((size_t)i * H1 + h) * HD1;
                        float mx = -1e30f;
                        for (int j = 0; j < total_tokens; ++j) {
                            const float* kj = K.data() + ((size_t)j * H1 + h) * HD1;
                            float dot = 0.0f;
                            for (int d = 0; d < HD1; ++d) dot += qi[d] * kj[d];
                            dot *= inv_sqrt_d;
                            scores[j] = dot;
                            if (dot > mx) mx = dot;
                        }
                        float sum = 0.0f;
                        for (int j = 0; j < total_tokens; ++j) {
                            scores[j] = std::exp(scores[j] - mx);
                            sum += scores[j];
                        }
                        float inv_sum = 1.0f / sum;
                        float* oi = attn_out.data() + ((size_t)i * H1 + h) * HD1;
                        std::memset(oi, 0, HD1 * sizeof(float));
                        for (int j = 0; j < total_tokens; ++j) {
                            float w = scores[j] * inv_sum;
                            const float* vj = V.data() + ((size_t)j * H1 + h) * HD1;
                            for (int d = 0; d < HD1; ++d) oi[d] += w * vj[d];
                        }
                    }
                }
            });
        } else {
            // DreamLite2RoPELinearAttnProcessor (multi-threaded across 36 heads via persistent ThreadPool):
            // phi(x) = ELU(x) + 1; RoPE on numerator copies ONLY, raw phi on denominator.
            for (float& v : Q) v = eluPlus1(v);
            for (float& v : K) v = eluPlus1(v);
            std::vector<float> Qr = Q, Kr = K;
            applyRopeInPlace(Qr.data(), Kr.data(), rope_cos.data(), rope_sin.data(), total_tokens, H1, HD1);

            Dl2ThreadPool::global().parallelFor(H1, [&](int h_start, int h_end) {
                std::vector<float> kv((size_t)HD1 * HD1);
                std::vector<float> ksum(HD1);
                for (int h = h_start; h < h_end; ++h) {
                    std::fill(kv.begin(), kv.end(), 0.0f);
                    std::fill(ksum.begin(), ksum.end(), 0.0f);
                    for (int j = 0; j < total_tokens; ++j) {
                        const float* vj  = V.data()  + ((size_t)j * H1 + h) * HD1;
                        const float* krj = Kr.data() + ((size_t)j * H1 + h) * HD1;
                        const float* kj  = K.data()  + ((size_t)j * H1 + h) * HD1;
                        for (int d = 0; d < HD1; ++d) ksum[d] += kj[d];
                        for (int dv = 0; dv < HD1; ++dv) {
                            float vv = vj[dv];
                            float* kv_row = kv.data() + dv * HD1;
                            for (int dk = 0; dk < HD1; ++dk) kv_row[dk] += vv * krj[dk];
                        }
                    }
                    for (int i = 0; i < total_tokens; ++i) {
                        const float* qri = Qr.data() + ((size_t)i * H1 + h) * HD1;
                        const float* qi  = Q.data()  + ((size_t)i * H1 + h) * HD1;
                        float den = 0.0f;
                        for (int d = 0; d < HD1; ++d) den += qi[d] * ksum[d];
                        if (den < 1e-6f) den = 1e-6f;
                        float inv_den = 1.0f / den;
                        float* oi = attn_out.data() + ((size_t)i * H1 + h) * HD1;
                        for (int dv = 0; dv < HD1; ++dv) {
                            const float* kv_row = kv.data() + dv * HD1;
                            float num = 0.0f;
                            for (int dk = 0; dk < HD1; ++dk) num += kv_row[dk] * qri[dk];
                            oi[dv] = num * inv_den;
                        }
                    }
                }
            });
        }

        runLayerLinear(L_ATTN1_OUT_W, L_ATTN1_OUT_B, attn_out.data(), proj_out.data(), total_tokens, D, D);
        for (int t = 0; t < total_tokens; ++t) {
            float* hh = hidden.data() + (size_t)t * D;
            const float* po = proj_out.data() + (size_t)t * D;
            for (int d = 0; d < D; ++d) hh[d] += gate_msa[d] * po[d];
        }
        if (record_liteca) {
            const float* wm = liteca->w_msa.data();
            for (int t = 0; t < target_tokens; ++t) {
                float* b1 = liteca->anchor_bank1.data() + (size_t)t * D;
                const float* po = proj_out.data() + (size_t)t * D;
                for (int d = 0; d < D; ++d) b1[d] += wm[d] * po[d];
            }
        }

        // 4.3 Cross-Attention (attn2: 16 heads x 72 dim)
        runLayerLinear(L_ATTN2_Q_W, L_ATTN2_Q_B, hidden.data(), cQ.data(), total_tokens, D, D);
        runLayerLinear(L_ATTN2_K_W, L_ATTN2_K_B, enc_h2.data(), cK.data(), l_text, D, D);
        runLayerLinear(L_ATTN2_V_W, L_ATTN2_V_B, enc_h2.data(), cV.data(), l_text, D, D);

        rmsNorm1D(cQ.data(), f32Ptr(L_ATTN2_NORM_Q), total_tokens * H2, HD2, 1e-6f);
        rmsNorm1D(cK.data(), f32Ptr(L_ATTN2_NORM_K), l_text * H2, HD2, 1e-6f);

        {
            const float inv_sqrt_d = 1.0f / std::sqrt((float)HD2);
            Dl2ThreadPool::global().parallelFor(H2, [&](int h_start, int h_end) {
                std::vector<float> scores(l_text);
                for (int h = h_start; h < h_end; ++h) {
                    for (int i = 0; i < total_tokens; ++i) {
                        const float* qi = cQ.data() + ((size_t)i * H2 + h) * HD2;
                        float mx = -1e30f;
                        for (int j = 0; j < l_text; ++j) {
                            if (text_mask && text_mask[j] == 0) {
                                scores[j] = -1e30f;
                                continue;
                            }
                            const float* kj = cK.data() + ((size_t)j * H2 + h) * HD2;
                            float dot = 0.0f;
                            for (int d = 0; d < HD2; ++d) dot += qi[d] * kj[d];
                            dot *= inv_sqrt_d;
                            scores[j] = dot;
                            if (dot > mx) mx = dot;
                        }
                        float sum = 0.0f;
                        for (int j = 0; j < l_text; ++j) {
                            scores[j] = (scores[j] <= -1e20f) ? 0.0f : std::exp(scores[j] - mx);
                            sum += scores[j];
                        }
                        float inv_sum = sum > 0.0f ? (1.0f / sum) : 0.0f;
                        float* oi = attn_out.data() + ((size_t)i * H2 + h) * HD2;
                        std::memset(oi, 0, HD2 * sizeof(float));
                        for (int j = 0; j < l_text; ++j) {
                            float w = scores[j] * inv_sum;
                            if (w == 0.0f) continue;
                            const float* vj = cV.data() + ((size_t)j * H2 + h) * HD2;
                            for (int d = 0; d < HD2; ++d) oi[d] += w * vj[d];
                        }
                    }
                }
            });
        }
        runLayerLinear(L_ATTN2_OUT_W, L_ATTN2_OUT_B, attn_out.data(), proj_out.data(), total_tokens, D, D);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];

        // 4.4 PlainFFN (fc1 -> GELU -> fc2)
        layerNormNoAffine(hidden.data(), norm_h.data(), total_tokens, D, hdr_.norm_eps);
        for (int t = 0; t < total_tokens; ++t) {
            float* nh = norm_h.data() + (size_t)t * D;
            for (int d = 0; d < D; ++d) nh[d] = nh[d] * (1.0f + scale_mlp[d]) + shift_mlp[d];
        }
        runLayerLinear(L_FF_FC1_W, L_FF_FC1_B, norm_h.data(), ff1.data(), total_tokens, MLP, D);
        for (float& v : ff1) v = geluExact(v);
        runLayerLinear(L_FF_FC2_W, L_FF_FC2_B, ff1.data(), ff2.data(), total_tokens, D, MLP);
        for (int t = 0; t < total_tokens; ++t) {
            float* hh = hidden.data() + (size_t)t * D;
            const float* fo = ff2.data() + (size_t)t * D;
            for (int d = 0; d < D; ++d) hh[d] += gate_mlp[d] * fo[d];
        }
        if (record_liteca) {
            const float* wf = liteca->w_mlp.data();
            for (int t = 0; t < target_tokens; ++t) {
                float* b1 = liteca->anchor_bank1.data() + (size_t)t * D;
                const float* fo = ff2.data() + (size_t)t * D;
                for (int d = 0; d < D; ++d) b1[d] += wf[d] * fo[d];
            }
        }

        comp_ms += nowMs() - tc0;
        if (layer_cb) layer_cb((int)li + 1, (int)hdr_.num_layers);
    }
    if (record_liteca) {
        liteca->anchor_residual.resize((size_t)target_tokens * D);
        for (size_t i = 0; i < liteca->anchor_residual.size(); ++i) {
            liteca->anchor_residual[i] = hidden[i] - hidden_in_target[i];
        }
    }
    } // end else (non-skip)

    // 5. Up Wing (decode target prefix only!)
    double tup0 = nowMs();
    std::vector<float> cur((size_t)D * target_tokens);
    for (int c = 0; c < D; ++c)
        for (int p = 0; p < target_tokens; ++p)
            cur[(size_t)c * target_tokens + p] = hidden[(size_t)p * D + c];

    auto pixelShuffle2x = [](const std::vector<float>& in, int Cout, int H, int W, std::vector<float>& out) {
        int H2 = H * 2, W2 = W * 2;
        out.resize((size_t)Cout * H2 * W2);
        for (int c = 0; c < Cout; ++c) {
            for (int sy = 0; sy < 2; ++sy) {
                for (int sx = 0; sx < 2; ++sx) {
                    int ic = (c * 2 + sy) * 2 + sx;
                    const float* sp = in.data() + (size_t)ic * H * W;
                    float* dp = out.data() + (size_t)c * H2 * W2;
                    for (int y = 0; y < H; ++y)
                        for (int x = 0; x < W; ++x)
                            dp[(2 * y + sy) * W2 + (2 * x + sx)] = sp[y * W + x];
                }
            }
        }
    };

    std::vector<float> tmp, nxt;
    // Upsample1: 1152 -> 1536 -> PixelShuffle(2) -> [384, H/2, W/2]
    runConv1x1(cur, D, C0 * 4, mid_h, mid_w, "dl2_upsample1.0", tmp);
    pixelShuffle2x(tmp, C0, mid_h, mid_w, cur);
    int h1 = mid_h * 2, w1 = mid_w * 2;

    // Level-1 Up + reversed skips_L1
    for (uint32_t b = 0; b < hdr_.up_blocks; ++b) {
        const auto& sk = skips_L1[hdr_.up_blocks - 1 - b];
        std::vector<float> cat(cur.size() + sk.size());
        std::memcpy(cat.data(), cur.data(), cur.size() * sizeof(float));
        std::memcpy(cat.data() + cur.size(), sk.data(), sk.size() * sizeof(float));
        runConv1x1(cat, C0 * 2, C0, h1, w1, "dl2_skip_fuse_L1." + std::to_string(b), nxt);
        runConvNeXtBlock(nxt, C0, h1, w1, film_t, "dl2_up_blocks_L1." + std::to_string(b), cur);
    }

    // Upsample0: 384 -> 1536 -> PixelShuffle(2) -> [384, H, W]
    runConv1x1(cur, C0, C0 * 4, h1, w1, "dl2_upsample0.0", tmp);
    pixelShuffle2x(tmp, C0, h1, w1, cur);

    // Level-0 Up + reversed skips_L0
    for (uint32_t b = 0; b < hdr_.up_blocks; ++b) {
        const auto& sk = skips_L0[hdr_.up_blocks - 1 - b];
        std::vector<float> cat(cur.size() + sk.size());
        std::memcpy(cat.data(), cur.data(), cur.size() * sizeof(float));
        std::memcpy(cat.data() + cur.size(), sk.data(), sk.size() * sizeof(float));
        runConv1x1(cat, C0 * 2, C0, lat_h, lat_w, "dl2_skip_fuse_L0." + std::to_string(b), nxt);
        runConvNeXtBlock(nxt, C0, lat_h, lat_w, film_t, "dl2_up_blocks_L0." + std::to_string(b), cur);
    }

    // Unpatch: 1x1 conv (384 -> 32)
    runConv1x1(cur, C0, (int)hdr_.out_ch, lat_h, lat_w, "dl2_unpatch", out_velocity_chw);

    double up_ms = nowMs() - tup0;
    if (timings) {
        timings->down_ms = down_ms;
        timings->layers_io_ms = io_ms;
        timings->layers_compute_ms = comp_ms;
        timings->up_ms = up_ms;
        timings->total_ms = nowMs() - t_all0;
    }
    return true;
}

}  // namespace dl2
