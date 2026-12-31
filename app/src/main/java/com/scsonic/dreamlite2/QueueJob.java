package com.scsonic.dreamlite2;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;

public class QueueJob {
    public static final String STATUS_PENDING   = "PENDING";
    public static final String STATUS_RUNNING   = "RUNNING";
    public static final String STATUS_DONE      = "DONE";
    public static final String STATUS_CANCELLED = "CANCELLED";
    public static final String STATUS_FAILED    = "FAILED";

    public String id;
    public long createdAtMs;
    public boolean isI2i;
    public String prompt;
    public int width;
    public int height;
    public int steps;
    public long seed;
    public int backendId;
    public int ditPrecision = 0; // 0 = W16A16, 1 = W8A16
    public boolean useLiteCa = false;
    public String backendName = "";
    public String status = STATUS_PENDING;
    public String progressText = "";
    public double teMs = 0;
    public double vaeMs = 0;
    public double ditMs = 0;
    public double totalMs = 0;
    public String outputPath = "";
    public List<String> refPaths = new ArrayList<>();

    public JSONObject toJson() {
        JSONObject o = new JSONObject();
        try {
            o.put("id", id);
            o.put("createdAtMs", createdAtMs);
            o.put("isI2i", isI2i);
            o.put("prompt", prompt);
            o.put("width", width);
            o.put("height", height);
            o.put("steps", steps);
            o.put("seed", seed);
            o.put("backendId", backendId);
            o.put("ditPrecision", ditPrecision);
            o.put("useLiteCa", useLiteCa);
            o.put("backendName", backendName);
            o.put("status", STATUS_RUNNING.equals(status) ? STATUS_PENDING : status);
            o.put("teMs", teMs);
            o.put("vaeMs", vaeMs);
            o.put("ditMs", ditMs);
            o.put("totalMs", totalMs);
            o.put("outputPath", outputPath);
            JSONArray arr = new JSONArray();
            for (String p : refPaths) arr.put(p);
            o.put("refPaths", arr);
        } catch (Exception ignored) {}
        return o;
    }

    public static QueueJob fromJson(JSONObject o) {
        QueueJob j = new QueueJob();
        j.id = o.optString("id", String.valueOf(System.currentTimeMillis()));
        j.createdAtMs = o.optLong("createdAtMs", 0L);
        j.isI2i = o.optBoolean("isI2i", false);
        j.prompt = o.optString("prompt", "");
        j.width = o.optInt("width", 1024);
        j.height = o.optInt("height", 1024);
        j.steps = o.optInt("steps", 4);
        j.seed = o.optLong("seed", 42L);
        j.backendId = o.optInt("backendId", 0);
        j.ditPrecision = o.optInt("ditPrecision", 0);
        j.useLiteCa = o.optBoolean("useLiteCa", false);
        j.backendName = o.optString("backendName", "");
        j.status = o.optString("status", STATUS_DONE);
        if (STATUS_RUNNING.equals(j.status)) j.status = STATUS_PENDING;
        j.teMs = o.optDouble("teMs", 0);
        j.vaeMs = o.optDouble("vaeMs", 0);
        j.ditMs = o.optDouble("ditMs", 0);
        j.totalMs = o.optDouble("totalMs", 0);
        j.outputPath = o.optString("outputPath", "");
        JSONArray arr = o.optJSONArray("refPaths");
        if (arr != null) {
            for (int i = 0; i < arr.length(); i++) {
                String p = arr.optString(i, "");
                if (!p.isEmpty()) j.refPaths.add(p);
            }
        }
        return j;
    }
}
