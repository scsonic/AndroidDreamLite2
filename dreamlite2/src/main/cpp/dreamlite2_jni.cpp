#include <jni.h>
#include <android/log.h>

#include "engine/dl2_pipeline.h"
#include "engine/gemm_bench.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "DreamLite2JNI", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "DreamLite2JNI", __VA_ARGS__)

namespace {
std::mutex g_mu;
std::unique_ptr<dl2::DreamLite2Pipeline> g_pipe;

std::string jstrToStd(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}
}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_scsonic_dreamlite2_engine_DreamLite2Native_nativeDetectDevice(
        JNIEnv* env, jclass, jstring jQnnDir) {
    std::string qnnDir = jstrToStd(env, jQnnDir);
    auto info = dl2::detectDeviceEnvironment(qnnDir);
    // Return newline-delimited fields so '|' inside summary never collides
    std::string soc = info.soc_model.empty() ? "Android ARM64" : info.soc_model;
    std::string res = std::to_string((int)info.recommended) + "\n" +
                      (info.has_qnn_htp ? "1" : "0") + "\n" +
                      (info.has_opencl ? "1" : "0") + "\n" +
                      (info.has_vulkan ? "1" : "0") + "\n" +
                      soc + "\n" +
                      info.qnn_status + "\n" +
                      info.opencl_device + "\n" +
                      info.vulkan_device;
    return env->NewStringUTF(res.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_dreamlite2_engine_DreamLite2Native_nativeRunGemmBenchmark(
        JNIEnv* env, jclass, jstring jQnnDir, jint M, jint N, jint K) {
    std::string qnnDir = jstrToStd(env, jQnnDir);
    std::string report = dl2::runBackendGemmBenchmark(qnnDir, (int)M, (int)N, (int)K);
    return env->NewStringUTF(report.c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_scsonic_dreamlite2_engine_DreamLite2Native_nativeLoad(
        JNIEnv* env, jclass, jstring jModelDir, jint backendId, jstring jQnnDir, jint numThreads, jint ditPrecision) {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string modelDir = jstrToStd(env, jModelDir);
    std::string qnnDir = jstrToStd(env, jQnnDir);
    g_pipe = std::make_unique<dl2::DreamLite2Pipeline>();
    bool ok = g_pipe->load(modelDir, static_cast<dl2::ComputeBackend>(backendId), qnnDir, (int)numThreads, true, (int)ditPrecision);
    if (!ok) {
        LOGE("Failed to load DreamLite2Pipeline from %s", modelDir.c_str());
        g_pipe.reset();
        return JNI_FALSE;
    }
    LOGI("Loaded DreamLite2Pipeline on %s", g_pipe->activeBackendName().c_str());
    return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_com_scsonic_dreamlite2_engine_DreamLite2Native_nativeUnload(JNIEnv*, jclass) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_pipe.reset();
}

JNIEXPORT void JNICALL
Java_com_scsonic_dreamlite2_engine_DreamLite2Native_nativeCancel(JNIEnv*, jclass) {
    if (g_pipe) g_pipe->requestCancel();
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_dreamlite2_engine_DreamLite2Native_nativeActiveBackend(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_pipe) return env->NewStringUTF("Unloaded");
    return env->NewStringUTF(g_pipe->activeBackendName().c_str());
}

JNIEXPORT jbyteArray JNICALL
Java_com_scsonic_dreamlite2_engine_DreamLite2Native_nativeGenerate(
        JNIEnv* env, jclass,
        jstring jPrompt,
        jint width, jint height, jint steps, jlong seed, jboolean useLiteCa,
        jobjectArray jRefBytesArr, jintArray jRefWidths, jintArray jRefHeights,
        jobject jCallback, jdoubleArray jOutTimingsMs) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_pipe || !g_pipe->isLoaded()) return nullptr;

    dl2::GenerateParams params;
    params.prompt = jstrToStd(env, jPrompt);
    params.width = (int)width;
    params.height = (int)height;
    params.steps = (int)steps;
    params.seed = (uint64_t)seed;
    params.use_liteca = (useLiteCa == JNI_TRUE);

    if (jRefBytesArr && jRefWidths && jRefHeights) {
        jsize nref = env->GetArrayLength(jRefBytesArr);
        jint* rws = env->GetIntArrayElements(jRefWidths, nullptr);
        jint* rhs = env->GetIntArrayElements(jRefHeights, nullptr);
        for (jsize i = 0; i < nref && i < 4; ++i) {
            auto jba = (jbyteArray)env->GetObjectArrayElement(jRefBytesArr, i);
            if (!jba) continue;
            jsize blen = env->GetArrayLength(jba);
            dl2::RefImageRgb r;
            r.width = (int)rws[i];
            r.height = (int)rhs[i];
            r.rgb.resize((size_t)blen);
            env->GetByteArrayRegion(jba, 0, blen, reinterpret_cast<jbyte*>(r.rgb.data()));
            env->DeleteLocalRef(jba);
            params.ref_images.push_back(std::move(r));
        }
        env->ReleaseIntArrayElements(jRefWidths, rws, JNI_ABORT);
        env->ReleaseIntArrayElements(jRefHeights, rhs, JNI_ABORT);
    }

    jmethodID cbMethod = nullptr;
    if (jCallback) {
        jclass cbCls = env->GetObjectClass(jCallback);
        cbMethod = env->GetMethodID(cbCls, "onProgress", "(Ljava/lang/String;II)V");
    }

    std::vector<uint8_t> out_rgb;
    int out_w = 0, out_h = 0;
    dl2::PipelineStats stats{};
    bool ok = g_pipe->generate(params, out_rgb, out_w, out_h, &stats,
        [&](const std::string& stage, int cur, int tot) {
            if (jCallback && cbMethod) {
                jstring js = env->NewStringUTF(stage.c_str());
                env->CallVoidMethod(jCallback, cbMethod, js, (jint)cur, (jint)tot);
                env->DeleteLocalRef(js);
            }
        });

    if (!ok || out_rgb.empty()) return nullptr;

    if (jOutTimingsMs && env->GetArrayLength(jOutTimingsMs) >= 5) {
        jdouble ts[5] = {stats.te_ms, stats.vae_enc_ms, stats.dit_ms, stats.vae_dec_ms, stats.total_ms};
        env->SetDoubleArrayRegion(jOutTimingsMs, 0, 5, ts);
    }

    jbyteArray ret = env->NewByteArray((jsize)out_rgb.size());
    env->SetByteArrayRegion(ret, 0, (jsize)out_rgb.size(), reinterpret_cast<const jbyte*>(out_rgb.data()));
    return ret;
}

}  // extern "C"
