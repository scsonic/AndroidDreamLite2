package com.scsonic.dreamlite2.engine;

public final class DreamLite2Native {
    static {
        System.loadLibrary("dreamlite2_jni");
    }

    public static final int BACKEND_AUTO    = 0;
    public static final int BACKEND_CPU     = 1;
    public static final int BACKEND_OPENCL  = 2;
    public static final int BACKEND_VULKAN  = 3;
    public static final int BACKEND_QNN_NPU = 4;

    public interface ProgressCallback {
        void onProgress(String stage, int current, int total);
    }

    public static final int PRECISION_W16A16 = 0;
    public static final int PRECISION_W8A16  = 1;

    public static native String nativeDetectDevice(String qnnLibDir);

    public static native String nativeRunGemmBenchmark(String qnnLibDir, int M, int N, int K);

    public static native boolean nativeLoad(String modelDir, int backendId, String qnnLibDir, int numThreads, int ditPrecision);

    public static native void nativeUnload();

    public static native void nativeCancel();

    public static native String nativeActiveBackend();

    public static native byte[] nativeGenerate(
            String prompt,
            int width,
            int height,
            int steps,
            long seed,
            boolean useLiteCa,
            byte[][] refRgbList,
            int[] refWidths,
            int[] refHeights,
            ProgressCallback callback,
            double[] outTimingsMs);

    private DreamLite2Native() {}
}
