#include "gemm_backend.h"
#include "dl2_math.h"
#include "vk_shaders_spv.h"

#include <QNN/QnnInterface.h>
#include <QNN/QnnOpDef.h>
#include <QNN/QnnTypes.h>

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

constexpr int kHmxTileM = 256;
constexpr int kHmxTileN = 512;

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

// Zero-barrier 4x4 Register-Tiled W8A16 GEMM (Adreno & Mali optimal, 16x4 WG)
__kernel void gemm_q8_kernel(
    __global const float4* restrict X4,
    __global const char4* restrict Wq4,
    __global const half* restrict Ws,
    __global float* restrict Y,
    const int M, const int N, const int K)
{
    const int n0 = get_global_id(0) << 2;
    const int m0 = get_global_id(1) << 2;
    if (m0 >= M || n0 >= N) return;

    const int K4 = K >> 2;
    const int nblocks = K >> 5;
    const int r0 = m0;
    const int r1 = min(m0 + 1, M - 1);
    const int r2 = min(m0 + 2, M - 1);
    const int r3 = min(m0 + 3, M - 1);

    const int c0 = n0;
    const int c1 = min(n0 + 1, N - 1);
    const int c2 = min(n0 + 2, N - 1);
    const int c3 = min(n0 + 3, N - 1);

    const size_t xr0 = (size_t)r0 * K4, xr1 = (size_t)r1 * K4, xr2 = (size_t)r2 * K4, xr3 = (size_t)r3 * K4;
    const size_t qc0 = (size_t)c0 * K4, qc1 = (size_t)c1 * K4, qc2 = (size_t)c2 * K4, qc3 = (size_t)c3 * K4;
    const size_t sc0 = (size_t)c0 * nblocks, sc1 = (size_t)c1 * nblocks, sc2 = (size_t)c2 * nblocks, sc3 = (size_t)c3 * nblocks;

    float4 acc0 = (float4)(0.0f);
    float4 acc1 = (float4)(0.0f);
    float4 acc2 = (float4)(0.0f);
    float4 acc3 = (float4)(0.0f);

    for (int kb = 0; kb < nblocks; ++kb) {
        float4 sc = (float4)((float)Ws[sc0 + kb], (float)Ws[sc1 + kb], (float)Ws[sc2 + kb], (float)Ws[sc3 + kb]);
        float4 b0 = (float4)(0.0f), b1 = (float4)(0.0f), b2 = (float4)(0.0f), b3 = (float4)(0.0f);
        int k4Base = kb << 3;
        for (int g = 0; g < 8; ++g) {
            int k4 = k4Base + g;
            float4 x0 = X4[xr0 + k4];
            float4 x1 = X4[xr1 + k4];
            float4 x2 = X4[xr2 + k4];
            float4 x3 = X4[xr3 + k4];

            float4 w0 = convert_float4(Wq4[qc0 + k4]);
            float4 w1 = convert_float4(Wq4[qc1 + k4]);
            float4 w2 = convert_float4(Wq4[qc2 + k4]);
            float4 w3 = convert_float4(Wq4[qc3 + k4]);

            b0 += (float4)(dot(x0, w0), dot(x0, w1), dot(x0, w2), dot(x0, w3));
            b1 += (float4)(dot(x1, w0), dot(x1, w1), dot(x1, w2), dot(x1, w3));
            b2 += (float4)(dot(x2, w0), dot(x2, w1), dot(x2, w2), dot(x2, w3));
            b3 += (float4)(dot(x3, w0), dot(x3, w1), dot(x3, w2), dot(x3, w3));
        }
        acc0 = fma(b0, sc, acc0);
        acc1 = fma(b1, sc, acc1);
        acc2 = fma(b2, sc, acc2);
        acc3 = fma(b3, sc, acc3);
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
        if (initQnnHtp(qnnLibDir, verbose)) {
            active_ = ComputeBackend::QNN_NPU;
            active_name_ = "Qualcomm QNN HTP (NPU)";
            return true;
        }
        if (initOpenCL(verbose)) {
            active_ = ComputeBackend::OPENCL;
            active_name_ = "OpenCL (" + cl_.device_name + ")";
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
    if (cl_k_fp16_) { cl_.api.clReleaseKernel(cl_k_fp16_); cl_k_fp16_ = nullptr; }
    if (cl_k_q8_)   { cl_.api.clReleaseKernel(cl_k_q8_);   cl_k_q8_ = nullptr; }
    if (cl_prog_)   { cl_.api.clReleaseProgram(cl_prog_);  cl_prog_ = nullptr; }
    cl_.destroy();

    for (int i = 0; i < 4; ++i) vk_.destroyBuffer(vk_buf_[i]);
    vk_.destroyPipe(vk_p_fp16_);
    vk_.destroyPipe(vk_p_q8_);
    vk_.destroy();

    if (qnn_api_) {
        const auto* api = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_api_);
        if (qnn_ctx_ && api->contextFree) api->contextFree(qnn_ctx_, nullptr);
        if (qnn_device_ && api->deviceFree) api->deviceFree(qnn_device_);
        if (qnn_backend_ && api->backendFree) api->backendFree(qnn_backend_);
    }
    qnn_graphs_.clear();
    qnn_ctx_ = qnn_device_ = qnn_backend_ = nullptr;
    qnn_api_ = nullptr;
    if (qnn_lib_) { dlclose(qnn_lib_); qnn_lib_ = nullptr; }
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
    cl_k_fp16_ = cl_.api.clCreateKernel(cl_prog_, "gemm_fp16_kernel", &err);
    cl_k_q8_   = cl_.api.clCreateKernel(cl_prog_, "gemm_q8_kernel", &err);
    if (!cl_k_fp16_ || !cl_k_q8_) {
        destroy();
        return false;
    }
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

    auto buildHmx = [&](const char* name, int K) -> bool {
        Qnn_GraphHandle_t g = nullptr;
        if (api->graphCreate(ctx, name, nullptr, &g) != QNN_SUCCESS) return false;
        uint32_t dX[4] = {1, 1, (uint32_t)kHmxTileM, (uint32_t)K};
        uint32_t dW[4] = {1, 1, (uint32_t)kHmxTileN, (uint32_t)K};
        uint32_t dY[4] = {1, 1, (uint32_t)kHmxTileM, (uint32_t)kHmxTileN};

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
        slot.K = K; slot.graph = g;
        slot.id_x = tX.v1.id; slot.id_w = tW.v1.id; slot.id_y = tY.v1.id;
        qnn_graphs_.push_back(slot);
        return true;
    };

    // Reusable HMX graphs for DreamLite2 DiT (K=1152, K=2880)
    if (!buildHmx("dl2_hmx_1152", 1152) || !buildHmx("dl2_hmx_2880", 2880)) {
        destroy();
        return false;
    }
    qnn_ready_ = true;
    if (verbose) printf("[GemmBackend] QNN HTP NPU ready (%s), compiled HMX graphs K={1152,2880}\n", loaded.c_str());
    return true;
}

void GemmBackend::linearFp16Cpu(const float* X, const uint16_t* W_fp16, const float* bias,
                                float* Y, int M, int N, int K) const {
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

    int nt = std::min(num_threads_, std::max(1, N / 32));
    if (nt <= 1 || (int64_t)M * N * K < 131072) {
        worker(0, N);
        return;
    }
    std::vector<std::thread> pool;
    int chunk = (N + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        int s = t * chunk, e = std::min(N, s + chunk);
        if (s < e) pool.emplace_back(worker, s, e);
    }
    worker(0, std::min(N, chunk));
    for (auto& th : pool) th.join();
}

void GemmBackend::linearQ8Cpu(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                              float* Y, int M, int N, int K) const {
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

    int nt = std::min(num_threads_, std::max(1, N / 32));
    if (nt <= 1 || (int64_t)M * N * K < 131072) {
        worker(0, N);
        return;
    }
    std::vector<std::thread> pool;
    int chunk = (N + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        int s = t * chunk, e = std::min(N, s + chunk);
        if (s < e) pool.emplace_back(worker, s, e);
    }
    worker(0, std::min(N, chunk));
    for (auto& th : pool) th.join();
}

bool GemmBackend::ensureClBuf(int idx, size_t bytes, cl_mem_flags flags) {
    if (bytes < 16) bytes = 16;
    if (cl_buf_[idx] && cl_buf_sz_[idx] >= bytes) return true;
    if (cl_buf_[idx]) { cl_.api.clReleaseMemObject(cl_buf_[idx]); cl_buf_[idx] = nullptr; cl_buf_sz_[idx] = 0; }
    cl_int err = CL_SUCCESS;
    cl_buf_[idx] = cl_.api.clCreateBuffer(cl_.context, flags, bytes, nullptr, &err);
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
    x_fp16_scratch_.resize(x_cnt);
    for (size_t i = 0; i < x_cnt; ++i) x_fp16_scratch_[i] = fp32ToFp16(X[i]);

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

    float dummy = 0.0f;
    cl_int err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[0], CL_FALSE, 0, szX, x_fp16_scratch_.data(), 0, nullptr, nullptr);
    if (err == CL_SUCCESS) err = cl_.api.clEnqueueWriteBuffer(cl_.queue, cl_buf_[1], CL_FALSE, 0, szW, W_fp16, 0, nullptr, nullptr);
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
    x_fp16_scratch_.resize(x_cnt);
    for (size_t i = 0; i < x_cnt; ++i) x_fp16_scratch_[i] = fp32ToFp16(X[i]);
    float dummy = 0.0f;

    const size_t szX = x_cnt * 2;
    const size_t szW = (size_t)N * K * 2;
    const size_t szB = bias ? (size_t)N * 4 : 4;
    const size_t szY = (size_t)M * N * 4;
    if (!ensureVkBuf(0, szX) || !ensureVkBuf(1, szW) || !ensureVkBuf(2, szB) || !ensureVkBuf(3, szY)) {
        return false;
    }
    std::memcpy(vk_buf_[0].mapped, x_fp16_scratch_.data(), szX);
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
    const QnnGraphSlot* slot = nullptr;
    for (const auto& s : qnn_graphs_) {
        if (s.K == K) { slot = &s; break; }
    }
    if (!slot) return false;

    const auto* api = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_api_);
    std::vector<uint16_t> x_tile((size_t)kHmxTileM * K, 0);
    std::vector<uint16_t> w_tile((size_t)kHmxTileN * K, 0);
    std::vector<uint16_t> y_tile((size_t)kHmxTileM * kHmxTileN, 0);

    uint32_t dX[4] = {1, 1, (uint32_t)kHmxTileM, (uint32_t)K};
    uint32_t dW[4] = {1, 1, (uint32_t)kHmxTileN, (uint32_t)K};
    uint32_t dY[4] = {1, 1, (uint32_t)kHmxTileM, (uint32_t)kHmxTileN};

    for (int n0 = 0; n0 < N; n0 += kHmxTileN) {
        const int cur_n = std::min(kHmxTileN, N - n0);
        std::memcpy(w_tile.data(), W_fp16 + (size_t)n0 * K, (size_t)cur_n * K * 2);
        if (cur_n < kHmxTileN) {
            std::memset(w_tile.data() + (size_t)cur_n * K, 0, (size_t)(kHmxTileN - cur_n) * K * 2);
        }
        for (int m0 = 0; m0 < M; m0 += kHmxTileM) {
            const int cur_m = std::min(kHmxTileM, M - m0);
            for (int r = 0; r < cur_m; ++r) {
                const float* src = X + (size_t)(m0 + r) * K;
                uint16_t* dst = x_tile.data() + (size_t)r * K;
                for (int k = 0; k < K; ++k) dst[k] = fp32ToFp16(src[k]);
            }
            if (cur_m < kHmxTileM) {
                std::memset(x_tile.data() + (size_t)cur_m * K, 0, (size_t)(kHmxTileM - cur_m) * K * 2);
            }

            Qnn_Tensor_t ins[2] = {QNN_TENSOR_INIT, QNN_TENSOR_INIT};
            ins[0].version = QNN_TENSOR_VERSION_1; ins[0].v1.id = slot->id_x; ins[0].v1.name = "X";
            ins[0].v1.type = QNN_TENSOR_TYPE_APP_WRITE; ins[0].v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            ins[0].v1.dataType = QNN_DATATYPE_FLOAT_16; ins[0].v1.rank = 4; ins[0].v1.dimensions = dX;
            ins[0].v1.memType = QNN_TENSORMEMTYPE_RAW;
            ins[0].v1.clientBuf = {x_tile.data(), (uint32_t)(x_tile.size() * 2)};

            ins[1].version = QNN_TENSOR_VERSION_1; ins[1].v1.id = slot->id_w; ins[1].v1.name = "W";
            ins[1].v1.type = QNN_TENSOR_TYPE_APP_WRITE; ins[1].v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            ins[1].v1.dataType = QNN_DATATYPE_FLOAT_16; ins[1].v1.rank = 4; ins[1].v1.dimensions = dW;
            ins[1].v1.memType = QNN_TENSORMEMTYPE_RAW;
            ins[1].v1.clientBuf = {w_tile.data(), (uint32_t)(w_tile.size() * 2)};

            Qnn_Tensor_t out = QNN_TENSOR_INIT;
            out.version = QNN_TENSOR_VERSION_1; out.v1.id = slot->id_y; out.v1.name = "Y";
            out.v1.type = QNN_TENSOR_TYPE_APP_READ; out.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            out.v1.dataType = QNN_DATATYPE_FLOAT_16; out.v1.rank = 4; out.v1.dimensions = dY;
            out.v1.memType = QNN_TENSORMEMTYPE_RAW;
            out.v1.clientBuf = {y_tile.data(), (uint32_t)(y_tile.size() * 2)};

            if (api->graphExecute(slot->graph, ins, 2, &out, 1, nullptr, nullptr) != QNN_SUCCESS) {
                return false;
            }

            for (int r = 0; r < cur_m; ++r) {
                float* yp = Y + (size_t)(m0 + r) * N + n0;
                const uint16_t* yt = y_tile.data() + (size_t)r * kHmxTileN;
                if (bias) {
                    for (int c = 0; c < cur_n; ++c) yp[c] = fp16ToFp32(yt[c]) + bias[n0 + c];
                } else {
                    for (int c = 0; c < cur_n; ++c) yp[c] = fp16ToFp32(yt[c]);
                }
            }
        }
    }
    return true;
}

void GemmBackend::linearFp16(const float* X, const uint16_t* W_fp16, const float* bias,
                             float* Y, int M, int N, int K) {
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
        if (active_ == ComputeBackend::OPENCL && linearQ8OpenCL(X, Wq, Ws_fp16, Y, M, N, K)) return;
        if (active_ == ComputeBackend::VULKAN && linearQ8Vulkan(X, Wq, Ws_fp16, Y, M, N, K)) return;
    }
    linearQ8Cpu(X, Wq, Ws_fp16, Y, M, N, K);
}

}  // namespace dl2
