package com.scsonic.dreamlite2.engine;

import android.graphics.Bitmap;

import java.io.File;
import java.util.List;

public class DreamLite2Engine {

    public static final String[] BASE_MODEL_FILES = {
            "tokenizer.json",
            "taef2-fp16.asft",
            "qwen3.5-0.8b-q8.asft"
    };
    public static final long[] BASE_MIN_BYTES = {
            1_000_000L,      // tokenizer.json (~12 MB)
            4_000_000L,      // taef2-fp16.asft (~5.1 MB)
            500_000_000L     // qwen3.5-0.8b-q8.asft (~764 MB)
    };
    public static final String DIT_FP16_FILE = "dreamlite2-mobile-fp16.asft";
    public static final long DIT_FP16_MIN_BYTES = 500_000_000L;
    public static final String DIT_Q8_FILE = "dreamlite2-mobile-q8.asft";
    public static final long DIT_Q8_MIN_BYTES = 300_000_000L;

    public static final String[] MODEL_FILES = {
            "tokenizer.json",
            "taef2-fp16.asft",
            "qwen3.5-0.8b-q8.asft",
            "dreamlite2-mobile-fp16.asft",
            "dreamlite2-mobile-q8.asft"
    };

    public static final long[] EXPECTED_MIN_BYTES = {
            1_000_000L,
            4_000_000L,
            500_000_000L,
            500_000_000L,
            300_000_000L
    };

    public static class DeviceInfo {
        public int recommendedBackend;
        public boolean hasQnn;
        public boolean hasOpenCL;
        public boolean hasVulkan;
        public String summary;
        public String qnnStatus;
        public String openclDevice;
        public String vulkanDevice;
    }

    public static class GenerationResult {
        public Bitmap bitmap;
        public double teMs;
        public double vaeEncMs;
        public double ditMs;
        public double vaeDecMs;
        public double totalMs;
        public String backendName;
    }

    private boolean loaded = false;
    private int loadedBackend = -1;
    private int loadedPrecision = -1;
    private String loadedDir = "";

    public static DeviceInfo detectDevice(String qnnLibDir) {
        String raw = DreamLite2Native.nativeDetectDevice(qnnLibDir == null ? "" : qnnLibDir);
        DeviceInfo info = new DeviceInfo();
        String[] parts = raw.split("\n", -1);
        if (parts.length >= 8) {
            info.recommendedBackend = Integer.parseInt(parts[0]);
            info.hasQnn = "1".equals(parts[1]);
            info.hasOpenCL = "1".equals(parts[2]);
            info.hasVulkan = "1".equals(parts[3]);
            info.summary = parts[4]; // SoC model
            info.qnnStatus = parts[5];
            info.openclDevice = parts[6];
            info.vulkanDevice = parts[7];
        } else {
            info.summary = raw;
        }
        return info;
    }

    public static String runGemmBenchmark(String qnnLibDir) {
        return DreamLite2Native.nativeRunGemmBenchmark(qnnLibDir == null ? "" : qnnLibDir, 256, 1152, 1152);
    }

    public static boolean areModelsReady(File modelDir, int ditPrecision) {
        if (modelDir == null || !modelDir.isDirectory()) return false;
        for (int i = 0; i < BASE_MODEL_FILES.length; i++) {
            File f = new File(modelDir, BASE_MODEL_FILES[i]);
            if (!f.exists() || f.length() < BASE_MIN_BYTES[i]) return false;
        }
        String ditFile = (ditPrecision == DreamLite2Native.PRECISION_W8A16) ? DIT_Q8_FILE : DIT_FP16_FILE;
        long minB = (ditPrecision == DreamLite2Native.PRECISION_W8A16) ? DIT_Q8_MIN_BYTES : DIT_FP16_MIN_BYTES;
        File df = new File(modelDir, ditFile);
        return df.exists() && df.length() >= minB;
    }

    public static boolean areModelsReady(File modelDir) {
        return areModelsReady(modelDir, DreamLite2Native.PRECISION_W16A16)
                || areModelsReady(modelDir, DreamLite2Native.PRECISION_W8A16);
    }

    public synchronized boolean load(File modelDir, int backendId, String qnnLibDir, int numThreads, int ditPrecision) {
        String path = modelDir.getAbsolutePath();
        if (loaded && loadedBackend == backendId && loadedPrecision == ditPrecision && path.equals(loadedDir)) {
            return true;
        }
        unload();
        boolean ok = DreamLite2Native.nativeLoad(path, backendId, qnnLibDir == null ? "" : qnnLibDir, numThreads, ditPrecision);
        if (ok) {
            loaded = true;
            loadedBackend = backendId;
            loadedPrecision = ditPrecision;
            loadedDir = path;
        }
        return ok;
    }

    public synchronized boolean load(File modelDir, int backendId, String qnnLibDir, int numThreads) {
        return load(modelDir, backendId, qnnLibDir, numThreads, DreamLite2Native.PRECISION_W16A16);
    }

    public synchronized void unload() {
        if (loaded) {
            DreamLite2Native.nativeUnload();
            loaded = false;
            loadedBackend = -1;
            loadedPrecision = -1;
            loadedDir = "";
        }
    }

    public void cancel() {
        DreamLite2Native.nativeCancel();
    }

    public boolean isLoaded() {
        return loaded;
    }

    public String getActiveBackendName() {
        return DreamLite2Native.nativeActiveBackend();
    }

    public GenerationResult generate(
            String prompt,
            int width,
            int height,
            int steps,
            long seed,
            boolean useLiteCa,
            List<Bitmap> refBitmaps,
            DreamLite2Native.ProgressCallback callback) {
        if (!loaded) return null;

        byte[][] refBytes = null;
        int[] refW = null;
        int[] refH = null;
        if (refBitmaps != null && !refBitmaps.isEmpty()) {
            int n = Math.min(refBitmaps.size(), 4);
            refBytes = new byte[n][];
            refW = new int[n];
            refH = new int[n];
            for (int i = 0; i < n; i++) {
                Bitmap bmp = refBitmaps.get(i);
                int w = bmp.getWidth();
                int h = bmp.getHeight();
                refW[i] = w;
                refH[i] = h;
                refBytes[i] = bitmapToRgb(bmp);
            }
        }

        double[] timings = new double[5];
        byte[] rgb = DreamLite2Native.nativeGenerate(
                prompt, width, height, steps, seed, useLiteCa,
                refBytes, refW, refH, callback, timings);
        if (rgb == null || rgb.length < width * height * 3) return null;

        GenerationResult res = new GenerationResult();
        res.bitmap = rgbToBitmap(rgb, width, height);
        res.teMs = timings[0];
        res.vaeEncMs = timings[1];
        res.ditMs = timings[2];
        res.vaeDecMs = timings[3];
        res.totalMs = timings[4];
        res.backendName = getActiveBackendName();
        return res;
    }

    public static byte[] bitmapToRgb(Bitmap bmp) {
        int w = bmp.getWidth();
        int h = bmp.getHeight();
        int[] pixels = new int[w * h];
        bmp.getPixels(pixels, 0, w, 0, 0, w, h);
        byte[] rgb = new byte[w * h * 3];
        for (int i = 0; i < pixels.length; i++) {
            int p = pixels[i];
            rgb[i * 3]     = (byte) ((p >> 16) & 0xFF);
            rgb[i * 3 + 1] = (byte) ((p >> 8) & 0xFF);
            rgb[i * 3 + 2] = (byte) (p & 0xFF);
        }
        return rgb;
    }

    public static Bitmap rgbToBitmap(byte[] rgb, int w, int h) {
        int[] pixels = new int[w * h];
        for (int i = 0; i < pixels.length; i++) {
            int r = rgb[i * 3] & 0xFF;
            int g = rgb[i * 3 + 1] & 0xFF;
            int b = rgb[i * 3 + 2] & 0xFF;
            pixels[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
        }
        Bitmap bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        bmp.setPixels(pixels, 0, w, 0, 0, w, h);
        return bmp;
    }
}
