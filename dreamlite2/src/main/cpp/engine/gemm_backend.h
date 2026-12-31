#pragma once

#include "cl_loader.h"
#include "vk_loader.h"

#include <cstdint>
#include <string>
#include <vector>

namespace dl2 {

enum class ComputeBackend : int {
    AUTO    = 0,
    CPU     = 1,
    OPENCL  = 2,
    VULKAN  = 3,
    QNN_NPU = 4,
};

struct DeviceEnvInfo {
    bool is_qualcomm = false;
    bool has_cdsp_dev = false;
    bool has_qnn_htp = false;
    bool has_opencl = false;
    bool has_vulkan = false;
    bool has_vulkan_sdot = false;
    std::string soc_manufacturer;
    std::string soc_model;
    std::string platform;
    std::string opencl_device;
    std::string vulkan_device;
    std::string qnn_status;
    ComputeBackend recommended = ComputeBackend::CPU;
    std::string summary;
};

DeviceEnvInfo detectDeviceEnvironment(const std::string& qnnLibDir = "");

// Unified 4-backend GEMM accelerator (CPU NEON / OpenCL GPU / Vulkan Compute / Qualcomm QNN HTP NPU).
// Powers both W16A16 (DreamLite2 DiT) and W8A16 (Qwen3.5-0.8B Text Encoder) with identical numerics.
class GemmBackend {
public:
    GemmBackend() = default;
    ~GemmBackend() { destroy(); }
    GemmBackend(const GemmBackend&) = delete;
    GemmBackend& operator=(const GemmBackend&) = delete;

    bool init(ComputeBackend requested, const std::string& qnnLibDir = "", int numThreads = 0, bool verbose = true);
    void destroy();

    ComputeBackend activeBackend() const { return active_; }
    std::string activeBackendName() const { return active_name_; }
    int numThreads() const { return num_threads_; }

    // W16A16 Linear: Y[M, N] (fp32) = X[M, K] (fp32) * W[N, K]^T (fp16) + bias[N] (optional fp32)
    void linearFp16(const float* X, const uint16_t* W_fp16, const float* bias,
                    float* Y, int M, int N, int K);

    // W8A16 Linear: Y[M, N] (fp32) = X[M, K] (fp32) * dequant(Wq[N, K] int8, Ws[N, K/32] fp16)^T
    void linearQ8(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                  float* Y, int M, int N, int K);

    // CPU reference implementations (always available as fallback)
    void linearFp16Cpu(const float* X, const uint16_t* W_fp16, const float* bias,
                       float* Y, int M, int N, int K, int maxThreads = 0) const;
    void linearQ8Cpu(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                     float* Y, int M, int N, int K, int maxThreads = 0) const;

    // GPU-accelerated NCHW Conv2d for TAEF2 Tiny VAE (returns false if OpenCL unavailable)
    bool conv2dGpu(const float* x, int Cin, int H, int W,
                   const float* weight, const float* bias,
                   int Cout, int K, int stride, int pad,
                   float* out, int Hout, int Wout);

    // GPU-accelerated online-softmax FlashAttention-2 for Full-Attention DiT layers
    bool flashAttentionGpu(const float* Q, const float* K, const float* V, float* Out,
                           int L_q, int L_kv, int H, int D, float scale);

    bool hasOpenCL() const { return cl_ready_; }
    bool hasQnnNpu() const { return qnn_ready_; }

private:
    bool initOpenCL(bool verbose);
    bool initVulkan(bool verbose);
    bool initQnnHtp(const std::string& qnnLibDir, bool verbose);

    bool linearFp16OpenCL(const float* X, const uint16_t* W_fp16, const float* bias,
                          float* Y, int M, int N, int K);
    bool linearQ8OpenCL(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                        float* Y, int M, int N, int K);
    bool linearFp16Vulkan(const float* X, const uint16_t* W_fp16, const float* bias,
                          float* Y, int M, int N, int K);
    bool linearQ8Vulkan(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                        float* Y, int M, int N, int K);
    bool linearFp16Qnn(const float* X, const uint16_t* W_fp16, const float* bias,
                       float* Y, int M, int N, int K);
    bool linearQ8Qnn(const float* X, const int8_t* Wq, const uint16_t* Ws_fp16,
                     float* Y, int M, int N, int K);

    ComputeBackend active_ = ComputeBackend::CPU;
    std::string active_name_ = "CPU (ARM64 NEON)";
    int num_threads_ = 4;

    // OpenCL state
    ClEnv cl_;
    cl_program cl_prog_ = nullptr;
    cl_kernel cl_k_fp16_ = nullptr;
    cl_kernel cl_k_q8_ = nullptr;
    cl_kernel cl_k_conv2d_ = nullptr;
    cl_kernel cl_k_flash_attn_ = nullptr;
    cl_mem cl_buf_[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t cl_buf_sz_[4] = {0, 0, 0, 0};
    std::vector<uint16_t> x_fp16_scratch_;
    bool cl_ready_ = false;
    bool hybrid_enabled_ = false;
    float hybrid_primary_ratio_ = 0.70f;

    // Vulkan state
    VkEnv vk_;
    VkPipe vk_p_fp16_;
    VkPipe vk_p_q8_;
    VkBufferObj vk_buf_[4];

    bool ensureClBuf(int idx, size_t bytes, cl_mem_flags flags);
    bool ensureVkBuf(int idx, size_t bytes);

    // QNN HTP NPU state (exact-shape HMX FP16 MatMul graphs + rpcmem zero-copy MEMHANDLE + BURST power)
    struct QnnMemBuf {
        uint16_t* ptr = nullptr;
        size_t bytes = 0;
        int fd = -1;
        void* mem_handle = nullptr; // Qnn_MemHandle_t when registered via rpcmem
        std::vector<uint16_t> fallback_vec;
    };
    struct QnnGraphSlot {
        int M = 0, N = 0, K = 0;
        void* graph = nullptr;
        uint32_t id_x = 0, id_w = 0, id_y = 0;
        QnnMemBuf bx, bw, by;
    };
    void* qnn_lib_ = nullptr;
    void* rpc_lib_ = nullptr;
    void* (*rpcmem_alloc_)(int, uint32_t, int) = nullptr;
    void  (*rpcmem_free_)(void*) = nullptr;
    int   (*rpcmem_to_fd_)(void*) = nullptr;
    const void* qnn_api_ = nullptr;
    void* qnn_backend_ = nullptr;
    void* qnn_device_ = nullptr;
    void* qnn_ctx_ = nullptr;
    void* qnn_perf_destroy_fn_ = nullptr;
    uint32_t qnn_power_cfg_id_ = 0;
    bool qnn_has_power_cfg_ = false;
    bool qnn_zero_copy_ = false;
    std::vector<QnnGraphSlot> qnn_graphs_;
    bool qnn_ready_ = false;
};

}  // namespace dl2
