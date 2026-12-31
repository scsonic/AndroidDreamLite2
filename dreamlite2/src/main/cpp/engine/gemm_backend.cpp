#include "gemm_backend.h"
#include "dl2_math.h"
#include "dl2_thread_pool.h"
#include "vk_shaders_spv.h"

#include <QNN/QnnInterface.h>
#include <QNN/QnnMem.h>
#include <QNN/QnnOpDef.h>
#include <QNN/QnnTypes.h>
#include <QNN/HTP/QnnHtpDevice.h>
#include <QNN/HTP/QnnHtpPerfInfrastructure.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sstream>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

namespace dl2 {

namespace {

constexpr int kHmxTileM = 512;
constexpr int kHmxTileN = 1024;
constexpr int kRpcMemHeapSystem = 25;
constexpr uint32_t kRpcMemDefaultFlags = 1;

std::string getSysProp(const char* key) {
#if defined(__ANDROID__)
    char val[PROP_VALUE_MAX] = {};
    int len = __system_property_get(key, val);
    return len > 0 ? std::string(val, (size_t)len) : std::string();
#else
    (void)key;
    return std::string();
#endif
}

bool pathExists(const char* p) {
    struct stat st{};
    return stat(p, &st) == 0;
}

std::string toLower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

void* openQnnHtpLib(const std::string& extraDir, std::string& loadedPath) {
    std::vector<std::string> candidates;
    if (!extraDir.empty()) candidates.push_back(extraDir + "/libQnnHtp.so");
    candidates.push_back("libQnnHtp.so");
    candidates.push_back("/data/local/tmp/qnn/libQnnHtp.so");
    candidates.push_back("/vendor/lib64/libQnnHtp.so");
    candidates.push_back("/system/vendor/lib64/libQnnHtp.so");

    std::string adsp;
    if (!extraDir.empty()) adsp += extraDir + ";";
    adsp += "/data/local/tmp/qnn;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/vendor/lib/rfsa/adsp";
    setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);

    for (const auto& p : candidates) {
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h) {
            loadedPath = p;
            return h;
        }
    }
    return nullptr;
}

static const char* kOpenClKernelsSrc = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Zero-barrier 4x4 Register-Tiled W16A16 GEMM (Adreno & Mali optimal, 16x4 WG)
__kernel void gemm_fp16_kernel(
    __global const half4* restrict X4,
    __global const half4* restrict W4,
    __global const float* restrict B,
    __global float* restrict Y,
    const int M, const int N, const int K, const int has_bias)
{
    const int n0 = get_global_id(0) << 2;
    const int m0 = get_global_id(1) << 2;
    if (m0 >= M || n0 >= N) return;

    const int K4 = K >> 2;
    const int r0 = m0;
    const int r1 = min(m0 + 1, M - 1);
    const int r2 = min(m0 + 2, M - 1);
    const int r3 = min(m0 + 3, M - 1);

    const int c0 = n0;
    const int c1 = min(n0 + 1, N - 1);
    const int c2 = min(n0 + 2, N - 1);
    const int c3 = min(n0 + 3, N - 1);

    const size_t xr0 = (size_t)r0 * K4, xr1 = (size_t)r1 * K4, xr2 = (size_t)r2 * K4, xr3 = (size_t)r3 * K4;
    const size_t wc0 = (size_t)c0 * K4, wc1 = (size_t)c1 * K4, wc2 = (size_t)c2 * K4, wc3 = (size_t)c3 * K4;

    float4 acc0 = (float4)(0.0f);
    float4 acc1 = (float4)(0.0f);
    float4 acc2 = (float4)(0.0f);
    float4 acc3 = (float4)(0.0f);

    for (int k4 = 0; k4 < K4; ++k4) {
        float4 x0 = convert_float4(X4[xr0 + k4]);
        float4 x1 = convert_float4(X4[xr1 + k4]);
        float4 x2 = convert_float4(X4[xr2 + k4]);
        float4 x3 = convert_float4(X4[xr3 + k4]);

        float4 w0 = convert_float4(W4[wc0 + k4]);
        float4 w1 = convert_float4(W4[wc1 + k4]);
        float4 w2 = convert_float4(W4[wc2 + k4]);
        float4 w3 = convert_float4(W4[wc3 + k4]);

        acc0 += (float4)(dot(x0, w0), dot(x0, w1), dot(x0, w2), dot(x0, w3));
        acc1 += (float4)(dot(x1, w0), dot(x1, w1), dot(x1, w2), dot(x1, w3));
        acc2 += (float4)(dot(x2, w0), dot(x2, w1), dot(x2, w2), dot(x2, w3));
        acc3 += (float4)(dot(x3, w0), dot(x3, w1), dot(x3, w2), dot(x3, w3));
    }

    if (has_bias) {
        float4 bv = (float4)(B[c0], B[c1], B[c2], B[c3]);
        acc0 += bv; acc1 += bv; acc2 += bv; acc3 += bv;
    }

    if (m0 + 0 < M) {
        size_t yb = (size_t)(m0 + 0) * N + n0;
        if (n0 + 0 < N) Y[yb + 0] = acc0.x;
        if (n0 + 1 < N) Y[yb + 1] = acc0.y;
        if (n0 + 2 < N) Y[yb + 2] = acc0.z;
        if (n0 + 3 < N) Y[yb + 3] = acc0.w;
    }
    if (m0 + 1 < M) {
        size_t yb = (size_t)(m0 + 1) * N + n0;
        if (n0 + 0 < N) Y[yb + 0] = acc1.x;
        if (n0 + 1 < N) Y[yb + 1] = acc1.y;
        if (n0 + 2 < N) Y[yb + 2] = acc1.z;
        if (n0 + 3 < N) Y[yb + 3] = acc1.w;
    }
    if (m0 + 2 < M) {
        size_t yb = (size_t)(m0 + 2) * N + n0;
        if (n0 + 0 < N) Y[yb + 0] = acc2.x;
        if (n0 + 1 < N) Y[yb + 1] = acc2.y;
        if (n0 + 2 < N) Y[yb + 2] = acc2.z;
        if (n0 + 3 < N) Y[yb + 3] = acc2.w;
    }
    if (m0 + 3 < M) {
        size_t yb = (size_t)(m0 + 3) * N + n0;
        if (n0 + 0 < N) Y[yb + 0] = acc3.x;
        if (n0 + 1 < N) Y[yb + 1] = acc3.y;
        if (n0 + 2 < N) Y[yb + 2] = acc3.z;
        if (n0 + 3 < N) Y[yb + 3] = acc3.w;
    }
}

// Zero-barrier 4x4 Register-Tiled W8A16 GEMM (Adreno & Mali optimal, 16x4 WG, 32-bit uint addressing + packed uint4/uint loads)
__kernel void gemm_q8_kernel(
    __global const float4* restrict X4,
    __global const uint* restrict WqU,
    __global const half* restrict Ws,
    __global float* restrict Y,
    const int M, const int N, const int K)
{
    const uint n0 = (uint)get_global_id(0) << 2u;
    const uint m0 = (uint)get_global_id(1) << 2u;
    if ((int)m0 >= M || (int)n0 >= N) return;

    const uint K4 = (uint)K >> 2u;
    const uint nblocks = (uint)K >> 5u;
    const uint r0 = m0;
    const uint r1 = min(m0 + 1u, (uint)(M - 1));
    const uint r2 = min(m0 + 2u, (uint)(M - 1));
    const uint r3 = min(m0 + 3u, (uint)(M - 1));

    const uint c0 = n0;
    const uint c1 = min(n0 + 1u, (uint)(N - 1));
    const uint c2 = min(n0 + 2u, (uint)(N - 1));
    const uint c3 = min(n0 + 3u, (uint)(N - 1));

    const uint xr0 = r0 * K4, xr1 = r1 * K4, xr2 = r2 * K4, xr3 = r3 * K4;
    const uint qc0 = c0 * K4, qc1 = c1 * K4, qc2 = c2 * K4, qc3 = c3 * K4;
    const uint sc0 = c0 * nblocks, sc1 = c1 * nblocks, sc2 = c2 * nblocks, sc3 = c3 * nblocks;

    float4 acc0 = (float4)(0.0f);
    float4 acc1 = (float4)(0.0f);
    float4 acc2 = (float4)(0.0f);
    float4 acc3 = (float4)(0.0f);

    for (uint kb = 0u; kb < nblocks; ++kb) {
        const float s0 = (float)Ws[sc0 + kb];
        const float s1 = (float)Ws[sc1 + kb];
        const float s2 = (float)Ws[sc2 + kb];
        const float s3 = (float)Ws[sc3 + kb];
        uint k4Base = kb << 3u;
        for (uint g = 0u; g < 8u; ++g) {
            uint k4 = k4Base + g;
            float4 x0 = X4[xr0 + k4];
            float4 x1 = X4[xr1 + k4];
            float4 x2 = X4[xr2 + k4];
            float4 x3 = X4[xr3 + k4];

            float4 w0 = convert_float4(as_char4(WqU[qc0 + k4])) * s0;
            float4 w1 = convert_float4(as_char4(WqU[qc1 + k4])) * s1;
            float4 w2 = convert_float4(as_char4(WqU[qc2 + k4])) * s2;
            float4 w3 = convert_float4(as_char4(WqU[qc3 + k4])) * s3;

            acc0 += (float4)(dot(x0, w0), dot(x0, w1), dot(x0, w2), dot(x0, w3));
            acc1 += (float4)(dot(x1, w0), dot(x1, w1), dot(x1, w2), dot(x1, w3));
            acc2 += (float4)(dot(x2, w0), dot(x2, w1), dot(x2, w2), dot(x2, w3));
            acc3 += (float4)(dot(x3, w0), dot(x3, w1), dot(x3, w2), dot(x3, w3));
        }
    }

    if ((int)(m0 + 0u) < M) {
        uint yb = (m0 + 0u) * (uint)N + n0;
        if ((int)(n0 + 0u) < N) Y[yb + 0u] = acc0.x;
        if ((int)(n0 + 1u) < N) Y[yb + 1u] = acc0.y;
        if ((int)(n0 + 2u) < N) Y[yb + 2u] = acc0.z;
        if ((int)(n0 + 3u) < N) Y[yb + 3u] = acc0.w;
    }
    if ((int)(m0 + 1u) < M) {
        uint yb = (m0 + 1u) * (uint)N + n0;
        if ((int)(n0 + 0u) < N) Y[yb + 0u] = acc1.x;
        if ((int)(n0 + 1u) < N) Y[yb + 1u] = acc1.y;
        if ((int)(n0 + 2u) < N) Y[yb + 2u] = acc1.z;
        if ((int)(n0 + 3u) < N) Y[yb + 3u] = acc1.w;
    }
    if ((int)(m0 + 2u) < M) {
        uint yb = (m0 + 2u) * (uint)N + n0;
        if ((int)(n0 + 0u) < N) Y[yb + 0u] = acc2.x;
        if ((int)(n0 + 1u) < N) Y[yb + 1u] = acc2.y;
        if ((int)(n0 + 2u) < N) Y[yb + 2u] = acc2.z;
        if ((int)(n0 + 3u) < N) Y[yb + 3u] = acc2.w;
    }
    if ((int)(m0 + 3u) < M) {
        uint yb = (m0 + 3u) * (uint)N + n0;
        if ((int)(n0 + 0u) < N) Y[yb + 0u] = acc3.x;
        if ((int)(n0 + 1u) < N) Y[yb + 1u] = acc3.y;
        if ((int)(n0 + 2u) < N) Y[yb + 2u] = acc3.z;
        if ((int)(n0 + 3u) < N) Y[yb + 3u] = acc3.w;
    }
}

// GPU NCHW Conv2d (3x3 / 1x1, stride 1 or 2) with 4x horizontal register tiling + strip chunking
// Safe against Adreno KGSL watchdog & 4x fewer weight loads per output pixel.
__kernel void conv2d_nchw_kernel(
    __global const float* restrict X,
    __global const float* restrict W,
    __global const float* restrict B,
    __global float* restrict Y,
    const int Cin, const int H, const int W_in,
    const int Cout, const int Hout, const int Wout,
    const int K, const int stride, const int pad, const int has_bias, const int y_off)
{
    const int ox0 = get_global_id(0) << 2;
    const int oy  = get_global_id(1) + y_off;
    const int co  = get_global_id(2);
    if (ox0 >= Wout || oy >= Hout || co >= Cout) return;

    float4 acc = (float4)(has_bias ? B[co] : 0.0f);
    const int iy0 = oy * stride - pad;
    const int hw_in = H * W_in;
    const int kk = K * K;
    __global const float* w_co = W + (size_t)co * Cin * kk;

    if (K == 1 && stride == 1 && pad == 0) {
        const int row_base = oy * W_in;
        const int x0 = ox0;
        const int x1 = min(ox0 + 1, W_in - 1);
        const int x2 = min(ox0 + 2, W_in - 1);
        const int x3 = min(ox0 + 3, W_in - 1);
        for (int ci = 0; ci < Cin; ++ci) {
            __global const float* xr = X + (size_t)ci * hw_in + row_base;
            float wv = w_co[ci];
            acc = fma((float4)(xr[x0], xr[x1], xr[x2], xr[x3]), (float4)(wv), acc);
        }
    } else if (K == 3 && stride == 1 && pad == 1) {
        for (int ci = 0; ci < Cin; ++ci) {
            __global const float* x_ci = X + (size_t)ci * hw_in;
            __global const float* w_ci = w_co + (size_t)ci * 9;
            for (int ky = 0; ky < 3; ++ky) {
                int iy = iy0 + ky;
                if (iy >= 0 && iy < H) {
                    __global const float* xr = x_ci + (size_t)iy * W_in;
                    float w0 = w_ci[ky * 3 + 0];
                    float w1 = w_ci[ky * 3 + 1];
                    float w2 = w_ci[ky * 3 + 2];
                    int ix = ox0 - 1;
                    float p0 = (ix >= 0 && ix < W_in) ? xr[ix] : 0.0f;
                    float p1 = (ix + 1 >= 0 && ix + 1 < W_in) ? xr[ix + 1] : 0.0f;
                    float p2 = (ix + 2 >= 0 && ix + 2 < W_in) ? xr[ix + 2] : 0.0f;
                    float p3 = (ix + 3 >= 0 && ix + 3 < W_in) ? xr[ix + 3] : 0.0f;
                    float p4 = (ix + 4 >= 0 && ix + 4 < W_in) ? xr[ix + 4] : 0.0f;
                    float p5 = (ix + 5 >= 0 && ix + 5 < W_in) ? xr[ix + 5] : 0.0f;
                    acc = fma((float4)(p0, p1, p2, p3), (float4)(w0), acc);
                    acc = fma((float4)(p1, p2, p3, p4), (float4)(w1), acc);
                    acc = fma((float4)(p2, p3, p4, p5), (float4)(w2), acc);
                }
            }
        }
    } else {
        for (int ci = 0; ci < Cin; ++ci) {
            __global const float* x_ci = X + (size_t)ci * hw_in;
            __global const float* w_ci = w_co + (size_t)ci * kk;
            for (int ky = 0; ky < K; ++ky) {
                int iy = iy0 + ky;
                if (iy >= 0 && iy < H) {
                    __global const float* xr = x_ci + (size_t)iy * W_in;
                    for (int kx = 0; kx < K; ++kx) {
                        float wv = w_ci[ky * K + kx];
                        int ix0 = ox0 * stride - pad + kx;
                        int ix1 = (ox0 + 1) * stride - pad + kx;
                        int ix2 = (ox0 + 2) * stride - pad + kx;
                        int ix3 = (ox0 + 3) * stride - pad + kx;
                        float4 xv = (float4)(
                            (ix0 >= 0 && ix0 < W_in) ? xr[ix0] : 0.0f,
                            (ix1 >= 0 && ix1 < W_in) ? xr[ix1] : 0.0f,
                            (ix2 >= 0 && ix2 < W_in) ? xr[ix2] : 0.0f,
                            (ix3 >= 0 && ix3 < W_in) ? xr[ix3] : 0.0f);
                        acc = fma(xv, (float4)(wv), acc);
                    }
                }
            }
        }
    }
    size_t ybase = ((size_t)co * Hout + oy) * Wout + ox0;
    Y[ybase] = acc.x;
    if (ox0 + 1 < Wout) Y[ybase + 1] = acc.y;
    if (ox0 + 2 < Wout) Y[ybase + 2] = acc.z;
    if (ox0 + 3 < Wout) Y[ybase + 3] = acc.w;
}

// Zero-spill register-only Online-Softmax FlashAttention-2 for D=32 (8x float4, zero private mem spill!)
__kernel void flash_attn_kernel(
    __global const float4* restrict Q4,
    __global const float4* restrict K4,
    __global const float4* restrict V4,
    __global float4* restrict Out4,
    const int L_q, const int L_kv, const int H, const int D, const float scale)
{
    const int q = get_global_id(0);
    const int h = get_global_id(1);
    if (q >= L_q || h >= H) return;

    const int hd4 = H * 8;
    const size_t q_off = (size_t)q * hd4 + (size_t)h * 8;
    float4 q0 = Q4[q_off + 0], q1 = Q4[q_off + 1], q2 = Q4[q_off + 2], q3 = Q4[q_off + 3];
    float4 q4 = Q4[q_off + 4], q5 = Q4[q_off + 5], q6 = Q4[q_off + 6], q7 = Q4[q_off + 7];

    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);
    float4 o4 = (float4)(0.0f), o5 = (float4)(0.0f), o6 = (float4)(0.0f), o7 = (float4)(0.0f);

    float m_i = -1e30f;
    float l_i = 0.0f;
    size_t kv_off = (size_t)h * 8;

    for (int j = 0; j < L_kv; ++j, kv_off += (size_t)hd4) {
        float d_val = dot(q0, K4[kv_off + 0]) + dot(q1, K4[kv_off + 1])
                    + dot(q2, K4[kv_off + 2]) + dot(q3, K4[kv_off + 3])
                    + dot(q4, K4[kv_off + 4]) + dot(q5, K4[kv_off + 5])
                    + dot(q6, K4[kv_off + 6]) + dot(q7, K4[kv_off + 7]);
        d_val *= scale;

        float m_new = fmax(m_i, d_val);
        float alpha = exp(m_i - m_new);
        float p = exp(d_val - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        float4 va = (float4)(alpha);
        float4 vp = (float4)(p);
        o0 = fma(vp, V4[kv_off + 0], o0 * va);
        o1 = fma(vp, V4[kv_off + 1], o1 * va);
        o2 = fma(vp, V4[kv_off + 2], o2 * va);
        o3 = fma(vp, V4[kv_off + 3], o3 * va);
        o4 = fma(vp, V4[kv_off + 4], o4 * va);
        o5 = fma(vp, V4[kv_off + 5], o5 * va);
        o6 = fma(vp, V4[kv_off + 6], o6 * va);
        o7 = fma(vp, V4[kv_off + 7], o7 * va);
    }

    float4 inv_l = (float4)((l_i > 1e-12f) ? (1.0f / l_i) : 0.0f);
    Out4[q_off + 0] = o0 * inv_l; Out4[q_off + 1] = o1 * inv_l;
    Out4[q_off + 2] = o2 * inv_l; Out4[q_off + 3] = o3 * inv_l;
    Out4[q_off + 4] = o4 * inv_l; Out4[q_off + 5] = o5 * inv_l;
    Out4[q_off + 6] = o6 * inv_l; Out4[q_off + 7] = o7 * inv_l;
}
)CL";

}  // namespace

DeviceEnvInfo detectDeviceEnvironment(const std::string& qnnLibDir) {
    DeviceEnvInfo info;
    info.soc_manufacturer = getSysProp("ro.soc.manufacturer");
    info.soc_model = getSysProp("ro.soc.model");
    info.platform = getSysProp("ro.board.platform");
    std::string hw = getSysProp("ro.hardware");

    std::string all = toLower(info.soc_manufacturer + " " + info.soc_model + " " + info.platform + " " + hw);
    info.is_qualcomm = (all.find("qti") != std::string::npos ||
                        all.find("qualcomm") != std::string::npos ||
                        all.find("qcom") != std::string::npos ||
                        all.find("snapdragon") != std::string::npos ||
                        all.find("kalama") != std::string::npos ||
                        all.find("pineapple") != std::string::npos ||
                        all.find("sun") != std::string::npos ||
                        all.find("qcs") != std::string::npos ||
                        all.find("sm8") != std::string::npos ||
                        all.find("sm7") != std::string::npos);

    info.has_cdsp_dev = pathExists("/dev/fastrpc-cdsp") ||
                        pathExists("/dev/adsprpc-smd") ||
                        pathExists("/dev/adsprpc-smd-secure");

    if (info.is_qualcomm || info.has_cdsp_dev) {
        std::string loaded;
        void* h = openQnnHtpLib(qnnLibDir, loaded);
        if (h) {
            using GetProvFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
            auto fn = reinterpret_cast<GetProvFn>(dlsym(h, "QnnInterface_getProviders"));
            if (fn) {
                const QnnInterface_t** provs = nullptr;
                uint32_t nprov = 0;
                if (fn(&provs, &nprov) == QNN_SUCCESS && nprov > 0) {
                    info.has_qnn_htp = true;
                    info.qnn_status = "Ready (" + loaded + ")";
                } else {
                    info.qnn_status = "libQnnHtp loaded but no HTP provider";
                }
            }
            dlclose(h);
        } else {
            info.qnn_status = "Qualcomm SoC detected (push QAIRT libQnnHtp.so + Skel to enable NPU)";
        }
    } else {
        info.qnn_status = "Non-Qualcomm SoC (NPU disabled)";
    }

    {
        ClEnv cl;
        if (cl.init(false)) {
            info.has_opencl = true;
            info.opencl_device = cl.device_name;
            cl.destroy();
        }
    }
    {
        VkEnv vk;
        if (vk.init(false)) {
            info.has_vulkan = true;
            info.has_vulkan_sdot = vk.has_int_dot_product;
            info.vulkan_device = vk.device_name;
            vk.destroy();
        }
    }

    if (info.has_qnn_htp) info.recommended = ComputeBackend::QNN_NPU;
    else if (info.has_opencl) info.recommended = ComputeBackend::OPENCL;
    else if (info.has_vulkan) info.recommended = ComputeBackend::VULKAN;
    else info.recommended = ComputeBackend::CPU;

    std::ostringstream ss;
    ss << "SoC: " << (info.soc_model.empty() ? "Host/Unknown" : info.soc_model)
       << " | OpenCL: " << (info.has_opencl ? info.opencl_device : "N/A")
       << " | Vulkan: " << (info.has_vulkan ? info.vulkan_device : "N/A")
       << " | QNN NPU: " << info.qnn_status;
    info.summary = ss.str();
    return info;
}

bool GemmBackend::init(ComputeBackend requested, const std::string& qnnLibDir, int numThreads, bool verbose) {
    destroy();
    int hw_threads = (int)std::thread::hardware_concurrency();
    if (hw_threads <= 0) hw_threads = 4;
    num_threads_ = (numThreads > 0) ? numThreads : std::min(hw_threads, 8);

    if (requested == ComputeBackend::AUTO) {
        bool has_npu = initQnnHtp(qnnLibDir, verbose);
        bool has_cl  = initOpenCL(verbose);
        if (has_npu && has_cl) {
            active_ = ComputeBackend::QNN_NPU;
            hybrid_enabled_ = true;
            hybrid_primary_ratio_ = 0.60f; // 60% OpenCL Adreno + 40% QNN HTP NPU concurrently!
            active_name_ = "Hybrid (QNN NPU + OpenCL GPU + CPU)";
            return true;
        }
        if (has_npu) {
            active_ = ComputeBackend::QNN_NPU;
            hybrid_enabled_ = true;
            hybrid_primary_ratio_ = 0.80f;
            active_name_ = "Qualcomm QNN HTP (NPU)";
            return true;
        }
        if (has_cl) {
            active_ = ComputeBackend::OPENCL;
            hybrid_enabled_ = true;
            hybrid_primary_ratio_ = 0.65f; // 65% OpenCL GPU + 35% CPU concurrently!
            active_name_ = "Hybrid (OpenCL " + cl_.device_name + " + CPU)";
            return true;
        }
        if (initVulkan(verbose)) {
            active_ = ComputeBackend::VULKAN;
            active_name_ = "Vulkan (" + vk_.device_name + ")";
            return true;
        }
        active_ = ComputeBackend::CPU;
        active_name_ = "CPU (" + std::to_string(num_threads_) + " threads)";
        return true;
    }

    if (requested == ComputeBackend::QNN_NPU) {
        if (initQnnHtp(qnnLibDir, verbose)) {
            // Also init OpenCL helper for GPU TAEF2 VAE & FlashAttention-2!
            initOpenCL(false);
            active_ = ComputeBackend::QNN_NPU;
            active_name_ = "Qualcomm QNN HTP (NPU)";
            return true;
        }
        if (verbose) fprintf(stderr, "[GemmBackend] QNN NPU unavailable, falling back to OpenCL/Vulkan/CPU\n");
        if (initOpenCL(verbose)) { active_ = ComputeBackend::OPENCL; active_name_ = "OpenCL (" + cl_.device_name + ")"; return true; }
        if (initVulkan(verbose)) { active_ = ComputeBackend::VULKAN; active_name_ = "Vulkan (" + vk_.device_name + ")"; return true; }
    } else if (requested == ComputeBackend::OPENCL) {
        if (initOpenCL(verbose)) {
            active_ = ComputeBackend::OPENCL;
            active_name_ = "OpenCL (" + cl_.device_name + ")";
            return true;
        }
    } else if (requested == ComputeBackend::VULKAN) {
        if (initVulkan(verbose)) {
            initOpenCL(false); // Helper for GPU TAEF2 VAE & FlashAttention-2 if available
            active_ = ComputeBackend::VULKAN;
            active_name_ = "Vulkan (" + vk_.device_name + ")";
            return true;
        }
    }

    active_ = ComputeBackend::CPU;
    active_name_ = "CPU (" + std::to_string(num_threads_) + " threads)";
    return true;
}

void GemmBackend::destroy() {
    for (int i = 0; i < 4; ++i) {
        if (cl_buf_[i]) { cl_.api.clReleaseMemObject(cl_buf_[i]); cl_buf_[i] = nullptr; }
        cl_buf_sz_[i] = 0;
    }
    if (cl_k_fp16_)       { cl_.api.clReleaseKernel(cl_k_fp16_);       cl_k_fp16_ = nullptr; }
    if (cl_k_q8_)         { cl_.api.clReleaseKernel(cl_k_q8_);         cl_k_q8_ = nullptr; }
    if (cl_k_conv2d_)     { cl_.api.clReleaseKernel(cl_k_conv2d_);     cl_k_conv2d_ = nullptr; }
    if (cl_k_flash_attn_) { cl_.api.clReleaseKernel(cl_k_flash_attn_); cl_k_flash_attn_ = nullptr; }
    if (cl_prog_)         { cl_.api.clReleaseProgram(cl_prog_);        cl_prog_ = nullptr; }
    cl_.destroy();
    cl_ready_ = false;
    hybrid_enabled_ = false;

    for (int i = 0; i < 4; ++i) vk_.destroyBuffer(vk_buf_[i]);
    vk_.destroyPipe(vk_p_fp16_);
    vk_.destroyPipe(vk_p_q8_);
    vk_.destroy();

    if (qnn_api_) {
        const auto* api = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_api_);
        for (auto& s : qnn_graphs_) {
            auto freeBuf = [&](QnnMemBuf& b) {
                if (b.mem_handle && api->memDeRegister) {
                    Qnn_MemHandle_t mh = b.mem_handle;
                    api->memDeRegister(&mh, 1);
                }
                if (b.fd >= 0 && b.ptr && rpcmem_free_) rpcmem_free_(b.ptr);
                b.ptr = nullptr; b.fd = -1; b.mem_handle = nullptr;
                b.fallback_vec.clear();
            };
            freeBuf(s.bx); freeBuf(s.bw); freeBuf(s.by);
        }
        if (qnn_has_power_cfg_ && qnn_perf_destroy_fn_) {
            auto destroyPwr = reinterpret_cast<QnnHtpPerfInfrastructure_DestroyPowerConfigIdFn_t>(qnn_perf_destroy_fn_);
            destroyPwr(qnn_power_cfg_id_);
        }
        if (qnn_ctx_ && api->contextFree) api->contextFree(qnn_ctx_, nullptr);
        if (qnn_device_ && api->deviceFree) api->deviceFree(qnn_device_);
        if (qnn_backend_ && api->backendFree) api->backendFree(qnn_backend_);
    }
    qnn_graphs_.clear();
    qnn_ctx_ = qnn_device_ = qnn_backend_ = nullptr;
    qnn_perf_destroy_fn_ = nullptr;
    qnn_power_cfg_id_ = 0;
    qnn_has_power_cfg_ = false;
    qnn_zero_copy_ = false;
    qnn_api_ = nullptr;
    if (qnn_lib_) { dlclose(qnn_lib_); qnn_lib_ = nullptr; }
    if (rpc_lib_) { dlclose(rpc_lib_); rpc_lib_ = nullptr; }
    rpcmem_alloc_ = nullptr; rpcmem_free_ = nullptr; rpcmem_to_fd_ = nullptr;
    qnn_ready_ = false;
    active_ = ComputeBackend::CPU;
}

bool GemmBackend::initOpenCL(bool verbose) {
    if (!cl_.init(verbose)) return false;
    const char* src = kOpenClKernelsSrc;
    size_t len = std::strlen(src);
    cl_int err = CL_SUCCESS;
    cl_prog_ = cl_.api.clCreateProgramWithSource(cl_.context, 1, &src, &len, &err);
    if (err != CL_SUCCESS || !cl_prog_) { cl_.destroy(); return false; }
    err = cl_.api.clBuildProgram(cl_prog_, 1, &cl_.device, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        cl_.api.clGetProgramBuildInfo(cl_prog_, cl_.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        cl_.api.clGetProgramBuildInfo(cl_prog_, cl_.device, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        fprintf(stderr, "[GemmBackend] OpenCL build failed:\n%s\n", log.c_str());
        cl_.api.clReleaseProgram(cl_prog_); cl_prog_ = nullptr;
        cl_.destroy();
        return false;
    }
    cl_k_fp16_       = cl_.api.clCreateKernel(cl_prog_, "gemm_fp16_kernel", &err);
    cl_k_q8_         = cl_.api.clCreateKernel(cl_prog_, "gemm_q8_kernel", &err);
    cl_k_conv2d_     = cl_.api.clCreateKernel(cl_prog_, "conv2d_nchw_kernel", &err);
    cl_k_flash_attn_ = cl_.api.clCreateKernel(cl_prog_, "flash_attn_kernel", &err);
    if (!cl_k_fp16_ || !cl_k_q8_) {
        if (cl_k_fp16_)       { cl_.api.clReleaseKernel(cl_k_fp16_);       cl_k_fp16_ = nullptr; }
        if (cl_k_q8_)         { cl_.api.clReleaseKernel(cl_k_q8_);         cl_k_q8_ = nullptr; }
        if (cl_k_conv2d_)     { cl_.api.clReleaseKernel(cl_k_conv2d_);     cl_k_conv2d_ = nullptr; }
        if (cl_k_flash_attn_) { cl_.api.clReleaseKernel(cl_k_flash_attn_); cl_k_flash_attn_ = nullptr; }
        cl_.api.clReleaseProgram(cl_prog_); cl_prog_ = nullptr;
        cl_.destroy();
        return false;
    }
    cl_ready_ = true;
    return true;
}

bool GemmBackend::initVulkan(bool verbose) {
    if (!vk_.init(verbose)) return false;
    if (!vk_.createPipe(kSpvGemmFp16, sizeof(kSpvGemmFp16), 4, 16, vk_p_fp16_) ||
        !vk_.createPipe(kSpvGemmQ8, sizeof(kSpvGemmQ8), 4, 16, vk_p_q8_)) {
        vk_.destroy();
        return false;
    }
    return true;
}

bool GemmBackend::initQnnHtp(const std::string& qnnLibDir, bool verbose) {
    std::string loaded;
    qnn_lib_ = openQnnHtpLib(qnnLibDir, loaded);
    if (!qnn_lib_) return false;

    using GetProvFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto getProv = reinterpret_cast<GetProvFn>(dlsym(qnn_lib_, "QnnInterface_getProviders"));
    if (!getProv) { dlclose(qnn_lib_); qnn_lib_ = nullptr; return false; }

    const QnnInterface_t** provs = nullptr;
    uint32_t nprov = 0;
    if (getProv(&provs, &nprov) != QNN_SUCCESS || nprov == 0) {
        dlclose(qnn_lib_); qnn_lib_ = nullptr; return false;
    }
    const QNN_INTERFACE_VER_TYPE* api = &provs[0]->QNN_INTERFACE_VER_NAME;
    qnn_api_ = api;

    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    Qnn_ContextHandle_t ctx = nullptr;
    if (api->backendCreate(nullptr, nullptr, &backend) != QNN_SUCCESS) { destroy(); return false; }
    qnn_backend_ = backend;
    if (api->deviceCreate) api->deviceCreate(nullptr, nullptr, &device);
    qnn_device_ = device;
    if (api->contextCreate(backend, device, nullptr, &ctx) != QNN_SUCCESS) { destroy(); return false; }
    qnn_ctx_ = ctx;

    // 1. Enable HTP BURST Power Config (max clock, disable sleep, 100us RPC latency, 9999us polling, 300ms HMX keepalive)
    bool burst_ok = false;
    if (api->deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t devInfra = nullptr;
        if (api->deviceGetInfrastructure(&devInfra) == QNN_SUCCESS && devInfra) {
            auto* htpInfra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(devInfra);
            if (htpInfra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                auto& perf = htpInfra->perfInfra;
                uint32_t pwrId = 0;
                if (perf.createPowerConfigId && perf.setPowerConfig &&
                    perf.createPowerConfigId(0, 0, &pwrId) == QNN_SUCCESS) {
                    qnn_power_cfg_id_ = pwrId;
                    qnn_has_power_cfg_ = true;
                    qnn_perf_destroy_fn_ = reinterpret_cast<void*>(perf.destroyPowerConfigId);

                    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
                    dcvs.dcvsV3Config.contextId = pwrId;
                    dcvs.dcvsV3Config.setDcvsEnable = 1;
                    dcvs.dcvsV3Config.dcvsEnable = 0; // Lock BURST (disable down-clocking)
                    dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
                    dcvs.dcvsV3Config.setSleepLatency = 1;
                    dcvs.dcvsV3Config.sleepLatency = 40;
                    dcvs.dcvsV3Config.setSleepDisable = 1;
                    dcvs.dcvsV3Config.sleepDisable = 1;
                    dcvs.dcvsV3Config.setBusParams = 1;
                    dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.setCoreParams = 1;
                    dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

                    QnnHtpPerfInfrastructure_PowerConfig_t rpcLat = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    rpcLat.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
                    rpcLat.rpcControlLatencyConfig = 100;

                    QnnHtpPerfInfrastructure_PowerConfig_t rpcPoll = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    rpcPoll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
                    rpcPoll.rpcPollingTimeConfig = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME;

                    QnnHtpPerfInfrastructure_PowerConfig_t hmxTmo = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    hmxTmo.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US;
                    hmxTmo.hmxTimeoutIntervalUsConfig = 300000;

                    const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, &rpcLat, &rpcPoll, &hmxTmo, nullptr};
                    if (perf.setPowerConfig(pwrId, cfgs) == QNN_SUCCESS) {
                        burst_ok = true;
                    } else {
                        // Retry with DCVS + RPC latency only (older CDSP firmware compatibility)
                        const QnnHtpPerfInfrastructure_PowerConfig_t* fallback_cfgs[] = {&dcvs, &rpcLat, nullptr};
                        burst_ok = (perf.setPowerConfig(pwrId, fallback_cfgs) == QNN_SUCCESS);
                    }
                }
            }
        }
    }

    // 2. Load libcdsprpc.so for true CDSP zero-copy ION shared memory (MEMHANDLE)
    const char* rpc_paths[] = {"libcdsprpc.so", "/vendor/lib64/libcdsprpc.so", "/system/vendor/lib64/libcdsprpc.so"};
    for (const char* rp : rpc_paths) {
        rpc_lib_ = dlopen(rp, RTLD_NOW | RTLD_LOCAL);
        if (rpc_lib_) break;
    }
    if (rpc_lib_) {
        rpcmem_alloc_ = reinterpret_cast<void* (*)(int, uint32_t, int)>(dlsym(rpc_lib_, "rpcmem_alloc"));
        rpcmem_free_  = reinterpret_cast<void (*)(void*)>(dlsym(rpc_lib_, "rpcmem_free"));
        rpcmem_to_fd_ = reinterpret_cast<int (*)(void*)>(dlsym(rpc_lib_, "rpcmem_to_fd"));
    }

    auto allocQnnBuf = [&](QnnMemBuf& b, uint32_t* dims) {
        size_t elems = (size_t)dims[0] * dims[1] * dims[2] * dims[3];
        b.bytes = elems * sizeof(uint16_t);
        if (rpcmem_alloc_ && rpcmem_free_ && rpcmem_to_fd_ && api->memRegister) {
            void* p = rpcmem_alloc_(kRpcMemHeapSystem, kRpcMemDefaultFlags, (int)b.bytes);
            if (p) {
                int fd = rpcmem_to_fd_(p);
                if (fd >= 0) {
                    Qnn_MemDescriptor_t desc = QNN_MEM_DESCRIPTOR_INIT;
                    desc.memShape.numDim = 4;
                    desc.memShape.dimSize = dims;
                    desc.dataType = QNN_DATATYPE_FLOAT_16;
                    desc.memType = QNN_MEM_TYPE_ION;
                    desc.ionInfo.fd = fd;
                    Qnn_MemHandle_t mh = nullptr;
                    if (api->memRegister(ctx, &desc, 1, &mh) == QNN_SUCCESS && mh) {
                        b.ptr = static_cast<uint16_t*>(p);
                        b.fd = fd;
                        b.mem_handle = mh;
                        std::memset(b.ptr, 0, b.bytes);
                        qnn_zero_copy_ = true;
                        return;
                    }
                }
                rpcmem_free_(p);
            }
        }
        // Fallback: persistent pre-allocated host buffer (zero per-call malloc)
        b.fallback_vec.assign(elems, 0);
        b.ptr = b.fallback_vec.data();
        b.fd = -1;
        b.mem_handle = nullptr;
    };

    // 3. Build Exact-Shape HMX Graphs (0% zero-padding waste on DreamLite2 DiT!)
    auto buildHmx = [&](const char* name, int M, int N, int K) -> bool {
        Qnn_GraphHandle_t g = nullptr;
        if (api->graphCreate(ctx, name, nullptr, &g) != QNN_SUCCESS) return false;
        uint32_t dX[4] = {1, 1, (uint32_t)M, (uint32_t)K};
        uint32_t dW[4] = {1, 1, (uint32_t)N, (uint32_t)K};
        uint32_t dY[4] = {1, 1, (uint32_t)M, (uint32_t)N};

        auto makeT = [](const char* tn, Qnn_TensorType_t tt, uint32_t* dims) {
            Qnn_Tensor_t t = QNN_TENSOR_INIT;
            t.version = QNN_TENSOR_VERSION_1;
            t.v1.name = tn;
            t.v1.type = tt;
            t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            t.v1.dataType = QNN_DATATYPE_FLOAT_16;
            t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
            t.v1.rank = 4;
            t.v1.dimensions = dims;
            return t;
        };
        Qnn_Tensor_t tX = makeT("X", QNN_TENSOR_TYPE_APP_WRITE, dX);
        Qnn_Tensor_t tW = makeT("W", QNN_TENSOR_TYPE_APP_WRITE, dW);
        Qnn_Tensor_t tY = makeT("Y", QNN_TENSOR_TYPE_APP_READ, dY);
        if (api->tensorCreateGraphTensor(g, &tX) != QNN_SUCCESS ||
            api->tensorCreateGraphTensor(g, &tW) != QNN_SUCCESS ||
            api->tensorCreateGraphTensor(g, &tY) != QNN_SUCCESS) return false;

        Qnn_Param_t pTrans1 = QNN_PARAM_INIT;
        pTrans1.paramType = QNN_PARAMTYPE_SCALAR;
        pTrans1.name = QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1;
        pTrans1.scalarParam.dataType = QNN_DATATYPE_BOOL_8;
        pTrans1.scalarParam.bool8Value = 1;

        Qnn_Tensor_t ins[2] = {tX, tW}, outs[1] = {tY};
        Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
        op.version = QNN_OPCONFIG_VERSION_1;
        op.v1.name = "hmx_mm";
        op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
        op.v1.typeName = QNN_OP_MAT_MUL;
        op.v1.numOfParams = 1; op.v1.params = &pTrans1;
        op.v1.numOfInputs = 2; op.v1.inputTensors = ins;
        op.v1.numOfOutputs = 1; op.v1.outputTensors = outs;

        if (api->graphAddNode(g, op) != QNN_SUCCESS ||
            api->graphFinalize(g, nullptr, nullptr) != QNN_SUCCESS) return false;

        QnnGraphSlot slot;
        slot.M = M; slot.N = N; slot.K = K;
        slot.graph = g;
        slot.id_x = tX.v1.id; slot.id_w = tW.v1.id; slot.id_y = tY.v1.id;
        allocQnnBuf(slot.bx, dX);
        allocQnnBuf(slot.bw, dW);
        allocQnnBuf(slot.by, dY);
        qnn_graphs_.push_back(std::move(slot));
        return true;
    };

    // Exact shapes for all DreamLite2 DiT layers (W16A16 & W8A16):
    //   512 x 1152 x 1152 (Q/K/V/O attn1 & attn2)
    //   512 x 2880 x 1152 (FFN fc1)
    //   512 x 1152 x 2880 (FFN fc2)
    if (!buildHmx("dl2_hmx_1152x1152", kHmxTileM, 1152, 1152) ||
        !buildHmx("dl2_hmx_2880x1152", kHmxTileM, 2880, 1152) ||
        !buildHmx("dl2_hmx_1152x2880", kHmxTileM, 1152, 2880)) {
        destroy();
        return false;
    }
    qnn_ready_ = true;
    if (verbose) {
        printf("[GemmBackend] QNN HTP NPU ready (%s): BURST=%d, ZeroCopyION=%d, exact HMX graphs={(512,1152,1152),(512,2880,1152),(512,1152,2880)}\n",
               loaded.c_str(), burst_ok ? 1 : 0, qnn_zero_copy_ ? 1 : 0);
    }
    return true;
}

void GemmBackend::linearFp16Cpu(const float* X, const uint16_t* W_fp16, const float* bias,
                                float* Y, int M, int N, int K, int maxThreads) const {
    auto worker = [&](int n_start, int n_end) {
        for (int m = 0; m < M; ++m) {
            const float* xp = X + (size_t)m * K;
            float* yp = Y + (size_t)m * N;
            for (int n = n_start; n < n_end; ++n) {
                const uint16_t* wp = W_fp16 + (size_t)n * K;
                float acc = bias ? bias[n] : 0.0f;
                int k = 0;
#if defined(DL2_HAS_NEON_FP16)
                float32x4_t vsum0 = vdupq_n_f32(0.0f);
                float32x4_t vsum1 = vdupq_n_f32(0.0f);
                for (; k + 7 < K; k += 8) {
                    float16x8_t wh = vld1q_f16(reinterpret_cast<const __fp16*>(wp + k));
                    float32x4_t w0 = vcvt_f32_f16(vget_low_f16(wh));
                    float32x4_t w1 = vcvt_f32_f16(vget_high_f16(wh));
                    float32x4_t x0 = vld1q_f32(xp + k);
                    float32x4_t x1 = vld1q_f32(xp + k + 4);
                    vsum0 = vfmaq_f32(vsum0, x0, w0);
                    vsum1 = vfmaq_f32(vsum1, x1, w1);
                }
                acc += vaddvq_f32(vaddq_f32(vsum0, vsum1));
#endif
                for (; k < K; ++k) {
                    acc += xp[k] * fp16ToFp32(wp[k]);
                }
                yp[n] = acc;
            }
        }
    };

    int cap = (maxThreads > 0) ? maxThreads : num_threads_;
    int nt = std::min(cap, std::max(1, N / 32));
    if (nt <= 1 || (int64_t)M * N * K < 131072) {
        worker(0, N);
        return;
    }
    Dl2ThreadPool::global().parallelFor(N, worker, nt);
}

void GemmBackend::linearQ8Cpu(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                              float* Y, int M, int N, int K, int maxThreads) const {
    const int nblocks = K / 32;
    auto worker = [&](int n_start, int n_end) {
        for (int m = 0; m < M; ++m) {
            const float* xp = X + (size_t)m * K;
            float* yp = Y + (size_t)m * N;
            for (int n = n_start; n < n_end; ++n) {
                const int8_t* qp = Wq + (size_t)n * K;
                const uint16_t* sp = Ws_fp16 + (size_t)n * nblocks;
                float acc = 0.0f;
                for (int kb = 0; kb < nblocks; ++kb) {
                    float sc = fp16ToFp32(sp[kb]);
                    const float* xb = xp + kb * 32;
                    const int8_t* qb = qp + kb * 32;
                    float bsum = 0.0f;
#if defined(__aarch64__)
                    float32x4_t s0 = vdupq_n_f32(0.0f);
                    float32x4_t s1 = vdupq_n_f32(0.0f);
                    for (int i = 0; i < 32; i += 8) {
                        int8x8_t q8 = vld1_s8(qb + i);
                        int16x8_t q16 = vmovl_s8(q8);
                        float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                        float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                        s0 = vfmaq_f32(s0, vld1q_f32(xb + i), qf0);
                        s1 = vfmaq_f32(s1, vld1q_f32(xb + i + 4), qf1);
                    }
                    bsum = vaddvq_f32(vaddq_f32(s0, s1));
#else
                    for (int i = 0; i < 32; ++i) bsum += xb[i] * (float)qb[i];
#endif
                    acc += bsum * sc;
                }
                yp[n] = acc;
            }
        }
    };

    int cap = (maxThreads > 0) ? maxThreads : num_threads_;
    int nt = std::min(cap, std::max(1, N / 32));
    if (nt <= 1 || (int64_t)M * N * K < 131072) {
        worker(0, N);
        return;
    }
    Dl2ThreadPool::global().parallelFor(N, worker, nt);
}

bool GemmBackend::ensureClBuf(int idx, size_t bytes, cl_mem_flags flags) {
    if (bytes < 16) bytes = 16;
    if (cl_buf_[idx] && cl_buf_sz_[idx] >= bytes) return true;
    if (cl_buf_[idx]) { cl_.api.clReleaseMemObject(cl_buf_[idx]); cl_buf_[idx] = nullptr; cl_buf_sz_[idx] = 0; }
    cl_int err = CL_SUCCESS;
    // Android UMA Zero-Copy on Mali/non-Adreno (hardware-coherent L2);
    // keep GPU L2-cached allocations on Qualcomm Adreno (avoids uncached write-combined slowdown).
    const bool is_adreno = (cl_.device_name.find("Adreno") != std::string::npos);
    const cl_mem_flags alloc_flags = is_adreno ? flags : (flags | CL_MEM_ALLOC_HOST_PTR);
    cl_buf_[idx] = cl_.api.clCreateBuffer(cl_.context, alloc_flags, bytes, nullptr, &err);
    if (err != CL_SUCCESS || !cl_buf_[idx]) { cl_buf_[idx] = nullptr; return false; }
    cl_buf_sz_[idx] = bytes;
    return true;
}

bool GemmBackend::ensureVkBuf(int idx, size_t bytes) {
    if (bytes < 16) bytes = 16;
    if (vk_buf_[idx].buffer != VK_NULL_HANDLE && vk_buf_[idx].size >= bytes) return true;
    vk_.destroyBuffer(vk_buf_[idx]);
    auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    auto props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    return vk_.createBuffer(bytes, usage, props, vk_buf_[idx]);
}

bool GemmBackend::linearFp16OpenCL(const float* X, const uint16_t* W_fp16, const float* bias,
                                   float* Y, int M, int N, int K) {
    if (!cl_k_fp16_) return false;
    const size_t x_cnt = (size_t)M * K;
    const size_t szX = x_cnt * 2;
    const size_t szW = (size_t)N * K * 2;
    const size_t szB = bias ? (size_t)N * 4 : 4;
    const size_t szY = (size_t)M * N * 4;
    if (!ensureClBuf(0, szX, CL_MEM_READ_ONLY) ||
        !ensureClBuf(1, szW, CL_MEM_READ_ONLY) ||
        !ensureClBuf(2, szB, CL_MEM_READ_ONLY) ||
        !ensureClBuf(3, szY, CL_MEM_WRITE_ONLY)) {
        return false;
    }

    cl_int err = CL_SUCCESS;
    // Zero-copy write X_fp16 directly into persistent pinned UMA GPU buffer
    uint16_t* x_mapped = static_cast<uint16_t*>(
        cl_.api.clEnqueueMapBuffer(cl_.queue, cl_buf_[0], CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION,
                                   0, szX, 0, nullptr, nullptr, &err));
    if (err != CL_SUCCESS || !x_mapped) return false;
    size_t xi = 0;
#if defined(DL2_HAS_NEON_FP16)
    for (; xi + 7 < x_cnt; xi += 8) {
        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(X + xi));
        float16x4_t h1 = vcvt_f16_f32(vld1q_f32(X + xi + 4));
        vst1q_f16(reinterpret_cast<__fp16*>(x_mapped + xi), vcombine_f16(h0, h1));
    }
#endif
    for (; xi < x_cnt; ++xi) x_mapped[xi] = fp32ToFp16(X[xi]);
    err = cl_.api.clEnqueueUnmapMemObject(cl_.queue, cl_buf_[0], x_mapped, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) return false;

    float dummy = 0.0f;
    err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[1], CL_FALSE, 0, szW, W_fp16, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[2], CL_FALSE, 0, szB, bias ? bias : &dummy, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) return false;

    int has_b = bias ? 1 : 0;
    cl_.api.clSetKernelArg(cl_k_fp16_, 0, sizeof(cl_mem), &cl_buf_[0]);
    cl_.api.clSetKernelArg(cl_k_fp16_, 1, sizeof(cl_mem), &cl_buf_[1]);
    cl_.api.clSetKernelArg(cl_k_fp16_, 2, sizeof(cl_mem), &cl_buf_[2]);
    cl_.api.clSetKernelArg(cl_k_fp16_, 3, sizeof(cl_mem), &cl_buf_[3]);
    cl_.api.clSetKernelArg(cl_k_fp16_, 4, sizeof(int), &M);
    cl_.api.clSetKernelArg(cl_k_fp16_, 5, sizeof(int), &N);
    cl_.api.clSetKernelArg(cl_k_fp16_, 6, sizeof(int), &K);
    cl_.api.clSetKernelArg(cl_k_fp16_, 7, sizeof(int), &has_b);

    size_t gsz[2] = {(size_t)((((N + 3) / 4 + 15) / 16) * 16), (size_t)((((M + 3) / 4 + 3) / 4) * 4)};
    size_t lsz[2] = {16, 4};
    err = cl_.api.clEnqueueNDRangeKernel(cl_.queue, cl_k_fp16_, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        err = cl_.api.clEnqueueReadBuffer(cl_.queue, cl_buf_[3], CL_TRUE, 0, szY, Y, 0, nullptr, nullptr);
    }
    return err == CL_SUCCESS;
}

bool GemmBackend::linearQ8OpenCL(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                                 float* Y, int M, int N, int K) {
    if (!cl_k_q8_) return false;
    const size_t szX = (size_t)M * K * 4;
    const size_t szQ = (size_t)N * K;
    const size_t szS = (size_t)N * (K / 32) * 2;
    const size_t szY = (size_t)M * N * 4;
    if (!ensureClBuf(0, szX, CL_MEM_READ_ONLY) ||
        !ensureClBuf(1, szQ, CL_MEM_READ_ONLY) ||
        !ensureClBuf(2, szS, CL_MEM_READ_ONLY) ||
        !ensureClBuf(3, szY, CL_MEM_WRITE_ONLY)) {
        return false;
    }

    cl_int err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[0], CL_FALSE, 0, szX, X, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[1], CL_FALSE, 0, szQ, Wq, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[2], CL_FALSE, 0, szS, Ws_fp16, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) return false;

    cl_.api.clSetKernelArg(cl_k_q8_, 0, sizeof(cl_mem), &cl_buf_[0]);
    cl_.api.clSetKernelArg(cl_k_q8_, 1, sizeof(cl_mem), &cl_buf_[1]);
    cl_.api.clSetKernelArg(cl_k_q8_, 2, sizeof(cl_mem), &cl_buf_[2]);
    cl_.api.clSetKernelArg(cl_k_q8_, 3, sizeof(cl_mem), &cl_buf_[3]);
    cl_.api.clSetKernelArg(cl_k_q8_, 4, sizeof(int), &M);
    cl_.api.clSetKernelArg(cl_k_q8_, 5, sizeof(int), &N);
    cl_.api.clSetKernelArg(cl_k_q8_, 6, sizeof(int), &K);

    size_t gsz[2] = {(size_t)((((N + 3) / 4 + 15) / 16) * 16), (size_t)((((M + 3) / 4 + 3) / 4) * 4)};
    size_t lsz[2] = {16, 4};
    err = cl_.api.clEnqueueNDRangeKernel(cl_.queue, cl_k_q8_, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        err = cl_.api.clEnqueueReadBuffer(cl_.queue, cl_buf_[3], CL_TRUE, 0, szY, Y, 0, nullptr, nullptr);
    }
    return err == CL_SUCCESS;
}

bool GemmBackend::linearFp16Vulkan(const float* X, const uint16_t* W_fp16, const float* bias,
                                   float* Y, int M, int N, int K) {
    if (vk_p_fp16_.pipeline == VK_NULL_HANDLE) return false;
    const size_t x_cnt = (size_t)M * K;
    float dummy = 0.0f;

    const size_t szX = x_cnt * 2;
    const size_t szW = (size_t)N * K * 2;
    const size_t szB = bias ? (size_t)N * 4 : 4;
    const size_t szY = (size_t)M * N * 4;
    if (!ensureVkBuf(0, szX) || !ensureVkBuf(1, szW) || !ensureVkBuf(2, szB) || !ensureVkBuf(3, szY)) {
        return false;
    }
    // Direct ARM64 NEON fp32 -> fp16 into HOST_COHERENT Vulkan buffer (zero scratch copy!)
    uint16_t* x_dst = static_cast<uint16_t*>(vk_buf_[0].mapped);
    size_t xi = 0;
#if defined(DL2_HAS_NEON_FP16)
    for (; xi + 7 < x_cnt; xi += 8) {
        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(X + xi));
        float16x4_t h1 = vcvt_f16_f32(vld1q_f32(X + xi + 4));
        vst1q_f16(reinterpret_cast<__fp16*>(x_dst + xi), vcombine_f16(h0, h1));
    }
#endif
    for (; xi < x_cnt; ++xi) x_dst[xi] = fp32ToFp16(X[xi]);
    std::memcpy(vk_buf_[1].mapped, W_fp16, szW);
    std::memcpy(vk_buf_[2].mapped, bias ? bias : &dummy, szB);

    vk_.api.vkResetDescriptorPool(vk_.device, vk_.desc_pool, 0);
    VkBuffer bufs[4] = {vk_buf_[0].buffer, vk_buf_[1].buffer, vk_buf_[2].buffer, vk_buf_[3].buffer};
    VkDeviceSize szs[4] = {szX, szW, szB, szY};
    VkDescriptorSet ds = vk_.bindBuffers(vk_p_fp16_, bufs, szs);

    uint32_t pc[4] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, bias ? 1u : 0u};
    bool ok = vk_.beginCmd();
    if (ok) {
        vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_p_fp16_.pipeline);
        vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_p_fp16_.layout, 0, 1, &ds, 0, nullptr);
        vk_.api.vkCmdPushConstants(vk_.cmd, vk_p_fp16_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vk_.api.vkCmdDispatch(vk_.cmd, (uint32_t)(((N + 3) / 4 + 15) / 16), (uint32_t)(((M + 3) / 4 + 3) / 4), 1);
        ok = vk_.submitAndWait();
    }
    if (ok) std::memcpy(Y, vk_buf_[3].mapped, szY);
    return ok;
}

bool GemmBackend::linearQ8Vulkan(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                                 float* Y, int M, int N, int K) {
    if (vk_p_q8_.pipeline == VK_NULL_HANDLE) return false;
    const size_t szX = (size_t)M * K * 4;
    const size_t szQ = (size_t)N * K;
    const size_t szS = (size_t)N * (K / 32) * 2;
    const size_t szY = (size_t)M * N * 4;
    if (!ensureVkBuf(0, szX) || !ensureVkBuf(1, szQ) || !ensureVkBuf(2, szS) || !ensureVkBuf(3, szY)) {
        return false;
    }
    std::memcpy(vk_buf_[0].mapped, X, szX);
    std::memcpy(vk_buf_[1].mapped, Wq, szQ);
    std::memcpy(vk_buf_[2].mapped, Ws_fp16, szS);

    vk_.api.vkResetDescriptorPool(vk_.device, vk_.desc_pool, 0);
    VkBuffer bufs[4] = {vk_buf_[0].buffer, vk_buf_[1].buffer, vk_buf_[2].buffer, vk_buf_[3].buffer};
    VkDeviceSize szs[4] = {szX, szQ, szS, szY};
    VkDescriptorSet ds = vk_.bindBuffers(vk_p_q8_, bufs, szs);

    uint32_t pc[4] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0u};
    bool ok = vk_.beginCmd();
    if (ok) {
        vk_.api.vkCmdBindPipeline(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_p_q8_.pipeline);
        vk_.api.vkCmdBindDescriptorSets(vk_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_p_q8_.layout, 0, 1, &ds, 0, nullptr);
        vk_.api.vkCmdPushConstants(vk_.cmd, vk_p_q8_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vk_.api.vkCmdDispatch(vk_.cmd, (uint32_t)(((N + 3) / 4 + 15) / 16), (uint32_t)(((M + 3) / 4 + 3) / 4), 1);
        ok = vk_.submitAndWait();
    }
    if (ok) std::memcpy(Y, vk_buf_[3].mapped, szY);
    return ok;
}

bool GemmBackend::linearFp16Qnn(const float* X, const uint16_t* W_fp16, const float* bias,
                                float* Y, int M, int N, int K) {
    if (!qnn_ready_) return false;
    QnnGraphSlot* slot = nullptr;
    for (auto& s : qnn_graphs_) {
        if (s.N == N && s.K == K) { slot = &s; break; }
    }
    if (!slot) return false;

    const auto* api = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_api_);
    uint32_t dX[4] = {1, 1, (uint32_t)slot->M, (uint32_t)K};
    uint32_t dW[4] = {1, 1, (uint32_t)N, (uint32_t)K};
    uint32_t dY[4] = {1, 1, (uint32_t)slot->M, (uint32_t)N};

    // Copy W_fp16 ONCE into persistent zero-copy ION buffer (exact shape: 0% padding waste!)
    std::memcpy(slot->bw.ptr, W_fp16, (size_t)N * K * sizeof(uint16_t));

    auto bindBuf = [](Qnn_Tensor_t& t, uint32_t id, const char* name, Qnn_TensorType_t tt,
                      uint32_t* dims, QnnMemBuf& buf) {
        t = QNN_TENSOR_INIT;
        t.version = QNN_TENSOR_VERSION_1;
        t.v1.id = id; t.v1.name = name; t.v1.type = tt;
        t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v1.dataType = QNN_DATATYPE_FLOAT_16;
        t.v1.rank = 4; t.v1.dimensions = dims;
        if (buf.mem_handle) {
            t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v1.memHandle = buf.mem_handle;
        } else {
            t.v1.memType = QNN_TENSORMEMTYPE_RAW;
            t.v1.clientBuf = {buf.ptr, (uint32_t)buf.bytes};
        }
    };

    Qnn_Tensor_t ins[2], out;
    bindBuf(ins[0], slot->id_x, "X", QNN_TENSOR_TYPE_APP_WRITE, dX, slot->bx);
    bindBuf(ins[1], slot->id_w, "W", QNN_TENSOR_TYPE_APP_WRITE, dW, slot->bw);
    bindBuf(out,    slot->id_y, "Y", QNN_TENSOR_TYPE_APP_READ,  dY, slot->by);

    for (int m0 = 0; m0 < M; m0 += slot->M) {
        const int cur_m = std::min(slot->M, M - m0);
        // Parallel NEON fp32 -> fp16 directly into zero-copy ION X buffer
        Dl2ThreadPool::global().parallelFor(cur_m, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* src = X + (size_t)(m0 + r) * K;
                uint16_t* dst = slot->bx.ptr + (size_t)r * K;
                int k = 0;
#if defined(DL2_HAS_NEON_FP16)
                for (; k + 7 < K; k += 8) {
                    float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + k));
                    float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + k + 4));
                    vst1q_f16(reinterpret_cast<__fp16*>(dst + k), vcombine_f16(h0, h1));
                }
#endif
                for (; k < K; ++k) dst[k] = fp32ToFp16(src[k]);
            }
        });
        if (cur_m < slot->M) {
            std::memset(slot->bx.ptr + (size_t)cur_m * K, 0, (size_t)(slot->M - cur_m) * K * 2);
        }

        if (api->graphExecute(slot->graph, ins, 2, &out, 1, nullptr, nullptr) != QNN_SUCCESS) {
            return false;
        }

        // Parallel NEON fp16 -> fp32 (+ bias) directly from zero-copy ION Y buffer
        Dl2ThreadPool::global().parallelFor(cur_m, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                float* yp = Y + (size_t)(m0 + r) * N;
                const uint16_t* yt = slot->by.ptr + (size_t)r * N;
                int c = 0;
#if defined(DL2_HAS_NEON_FP16)
                if (bias) {
                    for (; c + 7 < N; c += 8) {
                        float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(yt + c));
                        vst1q_f32(yp + c,     vaddq_f32(vcvt_f32_f16(vget_low_f16(vh)),  vld1q_f32(bias + c)));
                        vst1q_f32(yp + c + 4, vaddq_f32(vcvt_f32_f16(vget_high_f16(vh)), vld1q_f32(bias + c + 4)));
                    }
                } else {
                    for (; c + 7 < N; c += 8) {
                        float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(yt + c));
                        vst1q_f32(yp + c,     vcvt_f32_f16(vget_low_f16(vh)));
                        vst1q_f32(yp + c + 4, vcvt_f32_f16(vget_high_f16(vh)));
                    }
                }
#endif
                if (bias) {
                    for (; c < N; ++c) yp[c] = fp16ToFp32(yt[c]) + bias[c];
                } else {
                    for (; c < N; ++c) yp[c] = fp16ToFp32(yt[c]);
                }
            }
        });
    }
    return true;
}

bool GemmBackend::linearQ8Qnn(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                              float* Y, int M, int N, int K) {
    if (!qnn_ready_) return false;
    QnnGraphSlot* slot = nullptr;
    for (auto& s : qnn_graphs_) {
        if (s.N == N && s.K == K) { slot = &s; break; }
    }
    if (!slot) return false;

    const auto* api = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_api_);
    uint32_t dX[4] = {1, 1, (uint32_t)slot->M, (uint32_t)K};
    uint32_t dW[4] = {1, 1, (uint32_t)N, (uint32_t)K};
    uint32_t dY[4] = {1, 1, (uint32_t)slot->M, (uint32_t)N};

    // Parallel ARM64 NEON W8A16 dequantize (int8 * fp16 scale -> fp16) directly into zero-copy ION W buffer!
    const int nblocks = K / 32;
    Dl2ThreadPool::global().parallelFor(N, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const int8_t* qp = Wq + (size_t)n * K;
            const uint16_t* sp = Ws_fp16 + (size_t)n * nblocks;
            uint16_t* dst = slot->bw.ptr + (size_t)n * K;
            for (int kb = 0; kb < nblocks; ++kb) {
                const float sc = fp16ToFp32(sp[kb]);
                const int8_t* qb = qp + kb * 32;
                uint16_t* db = dst + kb * 32;
#if defined(DL2_HAS_NEON_FP16)
                float32x4_t vsc = vdupq_n_f32(sc);
                for (int i = 0; i < 32; i += 8) {
                    int16x8_t q16 = vmovl_s8(vld1_s8(qb + i));
                    float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vsc);
                    float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vsc);
                    vst1q_f16(reinterpret_cast<__fp16*>(db + i), vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
                }
#else
                for (int i = 0; i < 32; ++i) db[i] = fp32ToFp16((float)qb[i] * sc);
#endif
            }
        }
    });

    auto bindBuf = [](Qnn_Tensor_t& t, uint32_t id, const char* name, Qnn_TensorType_t tt,
                      uint32_t* dims, QnnMemBuf& buf) {
        t = QNN_TENSOR_INIT;
        t.version = QNN_TENSOR_VERSION_1;
        t.v1.id = id; t.v1.name = name; t.v1.type = tt;
        t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v1.dataType = QNN_DATATYPE_FLOAT_16;
        t.v1.rank = 4; t.v1.dimensions = dims;
        if (buf.mem_handle) {
            t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v1.memHandle = buf.mem_handle;
        } else {
            t.v1.memType = QNN_TENSORMEMTYPE_RAW;
            t.v1.clientBuf = {buf.ptr, (uint32_t)buf.bytes};
        }
    };

    Qnn_Tensor_t ins[2], out;
    bindBuf(ins[0], slot->id_x, "X", QNN_TENSOR_TYPE_APP_WRITE, dX, slot->bx);
    bindBuf(ins[1], slot->id_w, "W", QNN_TENSOR_TYPE_APP_WRITE, dW, slot->bw);
    bindBuf(out,    slot->id_y, "Y", QNN_TENSOR_TYPE_APP_READ,  dY, slot->by);

    for (int m0 = 0; m0 < M; m0 += slot->M) {
        const int cur_m = std::min(slot->M, M - m0);
        Dl2ThreadPool::global().parallelFor(cur_m, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* src = X + (size_t)(m0 + r) * K;
                uint16_t* dst = slot->bx.ptr + (size_t)r * K;
                int k = 0;
#if defined(DL2_HAS_NEON_FP16)
                for (; k + 7 < K; k += 8) {
                    float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + k));
                    float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + k + 4));
                    vst1q_f16(reinterpret_cast<__fp16*>(dst + k), vcombine_f16(h0, h1));
                }
#endif
                for (; k < K; ++k) dst[k] = fp32ToFp16(src[k]);
            }
        });
        if (cur_m < slot->M) {
            std::memset(slot->bx.ptr + (size_t)cur_m * K, 0, (size_t)(slot->M - cur_m) * K * 2);
        }

        if (api->graphExecute(slot->graph, ins, 2, &out, 1, nullptr, nullptr) != QNN_SUCCESS) {
            return false;
        }

        Dl2ThreadPool::global().parallelFor(cur_m, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                float* yp = Y + (size_t)(m0 + r) * N;
                const uint16_t* yt = slot->by.ptr + (size_t)r * N;
                int c = 0;
#if defined(DL2_HAS_NEON_FP16)
                for (; c + 7 < N; c += 8) {
                    float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(yt + c));
                    vst1q_f32(yp + c,     vcvt_f32_f16(vget_low_f16(vh)));
                    vst1q_f32(yp + c + 4, vcvt_f32_f16(vget_high_f16(vh)));
                }
#endif
                for (; c < N; ++c) yp[c] = fp16ToFp32(yt[c]);
            }
        });
    }
    return true;
}

bool GemmBackend::conv2dGpu(const float* X, int Cin, int H, int W_in,
                            const float* W, const float* bias,
                            int Cout, int K, int stride, int pad,
                            float* Y, int Hout, int Wout) {
    if (!cl_ready_ || !cl_k_fp16_) return false;
    if ((int64_t)Cout * Hout * Wout < 16384) return false;

    const int KK = K * K;
    const int K_raw = Cin * KK;
    const int K_pad = (K_raw + 3) & ~3; // multiple of 4 for half4 GEMM

    // Convert Conv2d weights [Cout, K_raw] -> fp16 [Cout, K_pad] once per layer
    std::vector<uint16_t> w_fp16((size_t)Cout * K_pad, 0);
    for (int co = 0; co < Cout; ++co) {
        const float* src = W + (size_t)co * K_raw;
        uint16_t* dst = w_fp16.data() + (size_t)co * K_pad;
        int k = 0;
#if defined(DL2_HAS_NEON_FP16)
        for (; k + 7 < K_raw; k += 8) {
            float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + k));
            float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + k + 4));
            vst1q_f16(reinterpret_cast<__fp16*>(dst + k), vcombine_f16(h0, h1));
        }
#endif
        for (; k < K_raw; ++k) dst[k] = fp32ToFp16(src[k]);
    }

    // Cap im2col strip buffer at <= 24 MiB (safe on 4GB RAM phones & prevents GPU watchdog)
    const size_t bytes_per_row = (size_t)Wout * K_pad * 2;
    int strip_h = std::max(1, std::min(Hout, (int)((24u * 1024u * 1024u) / std::max<size_t>(1, bytes_per_row))));
    const size_t max_M = (size_t)strip_h * Wout;
    const size_t szX_max = max_M * K_pad * 2;
    const size_t szW = (size_t)Cout * K_pad * 2;
    const size_t szB = bias ? (size_t)Cout * 4 : 4;
    const size_t szY_max = max_M * Cout * 4;

    if (!ensureClBuf(0, szX_max, CL_MEM_READ_ONLY) ||
        !ensureClBuf(3, szY_max, CL_MEM_WRITE_ONLY)) {
        return false;
    }

    float dummy = 0.0f;
    cl_int err = CL_SUCCESS;
    cl_mem memW = cl_.api.clCreateBuffer(cl_.context, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, szW, w_fp16.data(), &err);
    cl_mem memB = (err == CL_SUCCESS) ? cl_.api.clCreateBuffer(cl_.context, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, szB, bias ? const_cast<float*>(bias) : &dummy, &err) : nullptr;
    if (err != CL_SUCCESS || !memW || !memB) {
        if (memB) cl_.api.clReleaseMemObject(memB);
        if (memW) cl_.api.clReleaseMemObject(memW);
        return false;
    }

    int has_b = bias ? 1 : 0;
    cl_.api.clSetKernelArg(cl_k_fp16_, 0, sizeof(cl_mem), &cl_buf_[0]);
    cl_.api.clSetKernelArg(cl_k_fp16_, 1, sizeof(cl_mem), &memW);
    cl_.api.clSetKernelArg(cl_k_fp16_, 2, sizeof(cl_mem), &memB);
    cl_.api.clSetKernelArg(cl_k_fp16_, 3, sizeof(cl_mem), &cl_buf_[3]);
    cl_.api.clSetKernelArg(cl_k_fp16_, 5, sizeof(int), &Cout);
    cl_.api.clSetKernelArg(cl_k_fp16_, 6, sizeof(int), &K_pad);
    cl_.api.clSetKernelArg(cl_k_fp16_, 7, sizeof(int), &has_b);

    const size_t hw_in = (size_t)H * W_in;
    const size_t hw_out = (size_t)Hout * Wout;
    bool ok = true;

    for (int y0 = 0; y0 < Hout; y0 += strip_h) {
        const int cur_h = std::min(strip_h, Hout - y0);
        const int M = cur_h * Wout;
        const size_t szX = (size_t)M * K_pad * 2;
        const size_t szY = (size_t)M * Cout * 4;

        // Zero-copy map pinned UMA GPU buffer for direct parallel im2col -> fp16!
        uint16_t* x_mapped = static_cast<uint16_t*>(
            cl_.api.clEnqueueMapBuffer(cl_.queue, cl_buf_[0], CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION,
                                       0, szX, 0, nullptr, nullptr, &err));
        if (err != CL_SUCCESS || !x_mapped) { ok = false; break; }

        Dl2ThreadPool::global().parallelFor(cur_h, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const int oy = y0 + r;
                const int iy0 = oy * stride - pad;
                if (K == 3 && stride == 1 && pad == 1 && oy > 0 && oy + 1 < H) {
                    // Fast branchless interior path for 99.6% of 3x3 stride-1 pixels
                    for (int ox = 0; ox < Wout; ++ox) {
                        uint16_t* dst = x_mapped + (size_t)(r * Wout + ox) * K_pad;
                        if (ox > 0 && ox + 1 < W_in) {
                            int col = 0;
                            for (int ci = 0; ci < Cin; ++ci) {
                                const float* x_ci = X + (size_t)ci * hw_in;
                                const float* r_up  = x_ci + (size_t)(oy - 1) * W_in + (ox - 1);
                                const float* r_mid = x_ci + (size_t)oy * W_in + (ox - 1);
                                const float* r_dn  = x_ci + (size_t)(oy + 1) * W_in + (ox - 1);
                                dst[col + 0] = fp32ToFp16(r_up[0]);  dst[col + 1] = fp32ToFp16(r_up[1]);  dst[col + 2] = fp32ToFp16(r_up[2]);
                                dst[col + 3] = fp32ToFp16(r_mid[0]); dst[col + 4] = fp32ToFp16(r_mid[1]); dst[col + 5] = fp32ToFp16(r_mid[2]);
                                dst[col + 6] = fp32ToFp16(r_dn[0]);  dst[col + 7] = fp32ToFp16(r_dn[1]);  dst[col + 8] = fp32ToFp16(r_dn[2]);
                                col += 9;
                            }
                        } else {
                            int col = 0;
                            for (int ci = 0; ci < Cin; ++ci) {
                                const float* x_ci = X + (size_t)ci * hw_in;
                                for (int ky = 0; ky < 3; ++ky) {
                                    const float* xr = x_ci + (size_t)(oy + ky - 1) * W_in;
                                    for (int kx = 0; kx < 3; ++kx) {
                                        int ix = ox + kx - 1;
                                        dst[col++] = (ix >= 0 && ix < W_in) ? fp32ToFp16(xr[ix]) : 0u;
                                    }
                                }
                            }
                        }
                        for (int k = K_raw; k < K_pad; ++k) dst[k] = 0u;
                    }
                } else {
                    for (int ox = 0; ox < Wout; ++ox) {
                        uint16_t* dst = x_mapped + (size_t)(r * Wout + ox) * K_pad;
                        if (K == 1 && stride == 1 && pad == 0) {
                            const size_t pos = (size_t)oy * W_in + ox;
                            for (int ci = 0; ci < Cin; ++ci) {
                                dst[ci] = fp32ToFp16(X[(size_t)ci * hw_in + pos]);
                            }
                        } else {
                            const int ix0 = ox * stride - pad;
                            int col = 0;
                            for (int ci = 0; ci < Cin; ++ci) {
                                const float* x_ci = X + (size_t)ci * hw_in;
                                for (int ky = 0; ky < K; ++ky) {
                                    int iy = iy0 + ky;
                                    if (iy >= 0 && iy < H) {
                                        const float* xr = x_ci + (size_t)iy * W_in;
                                        for (int kx = 0; kx < K; ++kx) {
                                            int ix = ix0 + kx;
                                            dst[col++] = (ix >= 0 && ix < W_in) ? fp32ToFp16(xr[ix]) : 0u;
                                        }
                                    } else {
                                        for (int kx = 0; kx < K; ++kx) dst[col++] = 0u;
                                    }
                                }
                            }
                        }
                        for (int k = K_raw; k < K_pad; ++k) dst[k] = 0u;
                    }
                }
            }
        });

        err = cl_.api.clEnqueueUnmapMemObject(cl_.queue, cl_buf_[0], x_mapped, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) { ok = false; break; }

        cl_.api.clSetKernelArg(cl_k_fp16_, 4, sizeof(int), &M);
        size_t gsz[2] = {(size_t)((((Cout + 3) / 4 + 15) / 16) * 16), (size_t)((((M + 3) / 4 + 3) / 4) * 4)};
        size_t lsz[2] = {16, 4};
        err = cl_.api.clEnqueueNDRangeKernel(cl_.queue, cl_k_fp16_, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) { ok = false; break; }

        // Zero-copy map pinned UMA GPU output buffer for direct parallel NHWC -> NCHW scatter!
        const float* y_mapped = static_cast<const float*>(
            cl_.api.clEnqueueMapBuffer(cl_.queue, cl_buf_[3], CL_TRUE, CL_MAP_READ,
                                       0, szY, 0, nullptr, nullptr, &err));
        if (err != CL_SUCCESS || !y_mapped) { ok = false; break; }

        Dl2ThreadPool::global().parallelFor(Cout, [&](int c0, int c1) {
            for (int co = c0; co < c1; ++co) {
                float* y_co = Y + (size_t)co * hw_out + (size_t)y0 * Wout;
                for (int m = 0; m < M; ++m) {
                    y_co[m] = y_mapped[(size_t)m * Cout + co];
                }
            }
        });
        cl_.api.clEnqueueUnmapMemObject(cl_.queue, cl_buf_[3], const_cast<float*>(y_mapped), 0, nullptr, nullptr);
    }

    cl_.api.clReleaseMemObject(memB);
    cl_.api.clReleaseMemObject(memW);
    return ok;
}

bool GemmBackend::flashAttentionGpu(const float* Q, const float* K, const float* V, float* Out,
                                    int L_q, int L_kv, int H, int D, float scale) {
    if (!cl_ready_ || !cl_k_flash_attn_ || D != 32 || L_q < 32) return false;
    const size_t szQ = (size_t)L_q * H * D * sizeof(float);
    const size_t szKV = (size_t)L_kv * H * D * sizeof(float);
    if (!ensureClBuf(0, szQ, CL_MEM_READ_ONLY) ||
        !ensureClBuf(1, szKV, CL_MEM_READ_ONLY) ||
        !ensureClBuf(2, szKV, CL_MEM_READ_ONLY) ||
        !ensureClBuf(3, szQ, CL_MEM_WRITE_ONLY)) {
        return false;
    }

    cl_int err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[0], CL_FALSE, 0, szQ, Q, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[1], CL_FALSE, 0, szKV, K, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[2], CL_FALSE, 0, szKV, V, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) return false;

    cl_.api.clSetKernelArg(cl_k_flash_attn_, 0, sizeof(cl_mem), &cl_buf_[0]);
    cl_.api.clSetKernelArg(cl_k_flash_attn_, 1, sizeof(cl_mem), &cl_buf_[1]);
    cl_.api.clSetKernelArg(cl_k_flash_attn_, 2, sizeof(cl_mem), &cl_buf_[2]);
    cl_.api.clSetKernelArg(cl_k_flash_attn_, 3, sizeof(cl_mem), &cl_buf_[3]);
    cl_.api.clSetKernelArg(cl_k_flash_attn_, 4, sizeof(int), &L_q);
    cl_.api.clSetKernelArg(cl_k_flash_attn_, 5, sizeof(int), &L_kv);
    cl_.api.clSetKernelArg(cl_k_flash_attn_, 6, sizeof(int), &H);
    cl_.api.clSetKernelArg(cl_k_flash_attn_, 7, sizeof(int), &D);
    cl_.api.clSetKernelArg(cl_k_flash_attn_, 8, sizeof(float), &scale);

    size_t lsz[2] = {16, 4};
    size_t gsz[2] = {(size_t)(((L_q + 15) / 16) * 16), (size_t)(((H + 3) / 4) * 4)};
    err = cl_.api.clEnqueueNDRangeKernel(cl_.queue, cl_k_flash_attn_, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        err = cl_.api.clEnqueueReadBuffer(cl_.queue, cl_buf_[3], CL_TRUE, 0, szQ, Out, 0, nullptr, nullptr);
    }
    return err == CL_SUCCESS;
}

void GemmBackend::linearFp16(const float* X, const uint16_t* W_fp16, const float* bias,
                             float* Y, int M, int N, int K) {
    // Dynamic Heterogeneous Multi-Engine GEMM (AUTO mode):
    //   Qualcomm SoC: Concurrent QNN HTP NPU (rows [0..m1)) + OpenCL GPU (rows [m1..M))
    //   Non-Qualcomm: Concurrent OpenCL GPU (rows [0..m1)) + NEON CPU (rows [m1..M))
    if (hybrid_enabled_ && M >= 256 && cl_ready_ && cl_k_fp16_) {
        bool qnn_supports_shape = false;
        if (qnn_ready_) {
            for (const auto& s : qnn_graphs_) {
                if (s.N == N && s.K == K) { qnn_supports_shape = true; break; }
            }
        }
        if (qnn_supports_shape && M >= 1024) {
            // Align NPU slice to kHmxTileM (512) so zero padding is wasted
            int m1 = std::max(kHmxTileM, std::min(M - 256, ((int)(M * hybrid_primary_ratio_) / kHmxTileM) * kHmxTileM));
            int m2 = M - m1;
            if (m1 > 0 && m2 > 0) {
                const size_t x2_cnt = (size_t)m2 * K;
                const size_t szX = x2_cnt * 2;
                const size_t szW = (size_t)N * K * 2;
                const size_t szB = bias ? (size_t)N * 4 : 4;
                const size_t szY = (size_t)m2 * N * 4;
                if (ensureClBuf(0, szX, CL_MEM_READ_ONLY) &&
                    ensureClBuf(1, szW, CL_MEM_READ_ONLY) &&
                    ensureClBuf(2, szB, CL_MEM_READ_ONLY) &&
                    ensureClBuf(3, szY, CL_MEM_WRITE_ONLY)) {
                    cl_int err = CL_SUCCESS;
                    uint16_t* xm = static_cast<uint16_t*>(
                        cl_.api.clEnqueueMapBuffer(cl_.queue, cl_buf_[0], CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION,
                                                   0, szX, 0, nullptr, nullptr, &err));
                    if (err == CL_SUCCESS && xm) {
                        const float* X2 = X + (size_t)m1 * K;
                        size_t xi = 0;
#if defined(DL2_HAS_NEON_FP16)
                        for (; xi + 7 < x2_cnt; xi += 8) {
                            float16x4_t h0 = vcvt_f16_f32(vld1q_f32(X2 + xi));
                            float16x4_t h1 = vcvt_f16_f32(vld1q_f32(X2 + xi + 4));
                            vst1q_f16(reinterpret_cast<__fp16*>(xm + xi), vcombine_f16(h0, h1));
                        }
#endif
                        for (; xi < x2_cnt; ++xi) xm[xi] = fp32ToFp16(X2[xi]);
                        err = cl_.api.clEnqueueUnmapMemObject(cl_.queue, cl_buf_[0], xm, 0, nullptr, nullptr);
                    }
                    float dummy = 0.0f;
                    if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[1], CL_FALSE, 0, szW, W_fp16, 0, nullptr, nullptr);
                    if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[2], CL_FALSE, 0, szB, bias ? bias : &dummy, 0, nullptr, nullptr);
                    if (err == CL_SUCCESS) {
                        int has_b = bias ? 1 : 0;
                        cl_.api.clSetKernelArg(cl_k_fp16_, 0, sizeof(cl_mem), &cl_buf_[0]);
                        cl_.api.clSetKernelArg(cl_k_fp16_, 1, sizeof(cl_mem), &cl_buf_[1]);
                        cl_.api.clSetKernelArg(cl_k_fp16_, 2, sizeof(cl_mem), &cl_buf_[2]);
                        cl_.api.clSetKernelArg(cl_k_fp16_, 3, sizeof(cl_mem), &cl_buf_[3]);
                        cl_.api.clSetKernelArg(cl_k_fp16_, 4, sizeof(int), &m2);
                        cl_.api.clSetKernelArg(cl_k_fp16_, 5, sizeof(int), &N);
                        cl_.api.clSetKernelArg(cl_k_fp16_, 6, sizeof(int), &K);
                        cl_.api.clSetKernelArg(cl_k_fp16_, 7, sizeof(int), &has_b);
                        size_t gsz[2] = {(size_t)((((N + 3) / 4 + 15) / 16) * 16), (size_t)((((m2 + 3) / 4 + 3) / 4) * 4)};
                        size_t lsz[2] = {16, 4};
                        err = cl_.api.clEnqueueNDRangeKernel(cl_.queue, cl_k_fp16_, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
                        if (err == CL_SUCCESS) {
                            cl_.api.clFlush(cl_.queue);
                            bool qnn_ok = linearFp16Qnn(X, W_fp16, bias, Y, m1, N, K);
                            cl_int rerr = cl_.api.clEnqueueReadBuffer(cl_.queue, cl_buf_[3], CL_TRUE, 0, szY, Y + (size_t)m1 * N, 0, nullptr, nullptr);
                            if (qnn_ok && rerr == CL_SUCCESS) return;
                        }
                    }
                }
            }
        } else if (!qnn_ready_ && M >= 512) {
            // Non-Qualcomm (e.g. Mali / Pixel Tensor): concurrent OpenCL GPU (Persistent Pinned UMA) + NEON CPU
            int m1 = std::max(64, std::min(M - 64, ((int)(M * hybrid_primary_ratio_) / 32) * 32));
            int m2 = M - m1;
            const size_t x1_cnt = (size_t)m1 * K;
            const size_t szX = x1_cnt * 2;
            const size_t szW = (size_t)N * K * 2;
            const size_t szB = bias ? (size_t)N * 4 : 4;
            const size_t szY = (size_t)m1 * N * 4;
            if (ensureClBuf(0, szX, CL_MEM_READ_ONLY) &&
                ensureClBuf(1, szW, CL_MEM_READ_ONLY) &&
                ensureClBuf(2, szB, CL_MEM_READ_ONLY) &&
                ensureClBuf(3, szY, CL_MEM_WRITE_ONLY)) {
                cl_int err = CL_SUCCESS;
                uint16_t* xm = static_cast<uint16_t*>(
                    cl_.api.clEnqueueMapBuffer(cl_.queue, cl_buf_[0], CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION,
                                               0, szX, 0, nullptr, nullptr, &err));
                if (err == CL_SUCCESS && xm) {
                    size_t xi = 0;
#if defined(DL2_HAS_NEON_FP16)
                    for (; xi + 7 < x1_cnt; xi += 8) {
                        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(X + xi));
                        float16x4_t h1 = vcvt_f16_f32(vld1q_f32(X + xi + 4));
                        vst1q_f16(reinterpret_cast<__fp16*>(xm + xi), vcombine_f16(h0, h1));
                    }
#endif
                    for (; xi < x1_cnt; ++xi) xm[xi] = fp32ToFp16(X[xi]);
                    err = cl_.api.clEnqueueUnmapMemObject(cl_.queue, cl_buf_[0], xm, 0, nullptr, nullptr);
                }
                float dummy = 0.0f;
                if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[1], CL_FALSE, 0, szW, W_fp16, 0, nullptr, nullptr);
                if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[2], CL_FALSE, 0, szB, bias ? bias : &dummy, 0, nullptr, nullptr);
                if (err == CL_SUCCESS) {
                    int has_b = bias ? 1 : 0;
                    cl_.api.clSetKernelArg(cl_k_fp16_, 0, sizeof(cl_mem), &cl_buf_[0]);
                    cl_.api.clSetKernelArg(cl_k_fp16_, 1, sizeof(cl_mem), &cl_buf_[1]);
                    cl_.api.clSetKernelArg(cl_k_fp16_, 2, sizeof(cl_mem), &cl_buf_[2]);
                    cl_.api.clSetKernelArg(cl_k_fp16_, 3, sizeof(cl_mem), &cl_buf_[3]);
                    cl_.api.clSetKernelArg(cl_k_fp16_, 4, sizeof(int), &m1);
                    cl_.api.clSetKernelArg(cl_k_fp16_, 5, sizeof(int), &N);
                    cl_.api.clSetKernelArg(cl_k_fp16_, 6, sizeof(int), &K);
                    cl_.api.clSetKernelArg(cl_k_fp16_, 7, sizeof(int), &has_b);
                    size_t gsz[2] = {(size_t)((((N + 3) / 4 + 15) / 16) * 16), (size_t)((((m1 + 3) / 4 + 3) / 4) * 4)};
                    size_t lsz[2] = {16, 4};
                    err = cl_.api.clEnqueueNDRangeKernel(cl_.queue, cl_k_fp16_, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
                    if (err == CL_SUCCESS) {
                        cl_.api.clFlush(cl_.queue);
                        auto t0 = std::chrono::steady_clock::now();
                        linearFp16Cpu(X + (size_t)m1 * K, W_fp16, bias, Y + (size_t)m1 * N, m2, N, K, num_threads_);
                        auto t1 = std::chrono::steady_clock::now();
                        cl_int rerr = cl_.api.clEnqueueReadBuffer(cl_.queue, cl_buf_[3], CL_TRUE, 0, szY, Y, 0, nullptr, nullptr);
                        auto t2 = std::chrono::steady_clock::now();
                        if (rerr == CL_SUCCESS) {
                            double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                            double wait_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
                            double gpu_ms = cpu_ms + wait_ms;
                            if (cpu_ms > 0.2 && gpu_ms > 0.2) {
                                float gpu_rate = (float)m1 / (float)gpu_ms;
                                float cpu_rate = (float)m2 / (float)cpu_ms;
                                float ideal = gpu_rate / (gpu_rate + cpu_rate);
                                hybrid_primary_ratio_ = 0.8f * hybrid_primary_ratio_ + 0.2f * std::max(0.25f, std::min(0.90f, ideal));
                            }
                            return;
                        }
                    }
                }
            }
        }
    }

    if (M >= 32) {
        if (active_ == ComputeBackend::QNN_NPU && linearFp16Qnn(X, W_fp16, bias, Y, M, N, K)) return;
        if (active_ == ComputeBackend::OPENCL && linearFp16OpenCL(X, W_fp16, bias, Y, M, N, K)) return;
        if (active_ == ComputeBackend::VULKAN && linearFp16Vulkan(X, W_fp16, bias, Y, M, N, K)) return;
    }
    linearFp16Cpu(X, W_fp16, bias, Y, M, N, K);
}

void GemmBackend::linearQ8(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                           float* Y, int M, int N, int K) {
    if (M >= 32) {
        if ((active_ == ComputeBackend::QNN_NPU || (hybrid_enabled_ && qnn_ready_)) &&
            linearQ8Qnn(X, Wq, Ws_fp16, Y, M, N, K)) return;
        if (active_ == ComputeBackend::OPENCL && linearQ8OpenCL(X, Wq, Ws_fp16, Y, M, N, K)) return;
        if (active_ == ComputeBackend::VULKAN && linearQ8Vulkan(X, Wq, Ws_fp16, Y, M, N, K)) return;
    }
    linearQ8Cpu(X, Wq, Ws_fp16, Y, M, N, K);
}

}  // namespace dl2
