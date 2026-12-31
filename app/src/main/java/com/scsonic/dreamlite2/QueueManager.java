package com.scsonic.dreamlite2;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

import com.scsonic.dreamlite2.engine.DreamLite2Engine;

import org.json.JSONArray;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.UUID;

/**
 * Persistent background generation queue with auto-run, pause/resume, and job history.
 */
public class QueueManager {

    public interface Listener {
        void onQueueUpdated();
        void onJobCompleted(QueueJob job, Bitmap outputBitmap);
    }

    private final Context appContext;
    private final DreamLite2Engine engine;
    private final File modelDir;
    private final String qnnLibDir;
    private final File queueFile;
    private final File refsDir;
    private final File outputsDir;
    private final Listener listener;

    private final List<QueueJob> jobs = new ArrayList<>();
    private final Object lock = new Object();
    private boolean paused = false; // Default: auto-run enabled
    private boolean benchmarkRunning = false;
    private boolean shutdown = false;
    private QueueJob runningJob = null;
    private Thread workerThread;

    public QueueManager(Context ctx, DreamLite2Engine engine, File modelDir, String qnnLibDir, Listener listener) {
        this.appContext = ctx.getApplicationContext();
        this.engine = engine;
        this.modelDir = modelDir;
        this.qnnLibDir = qnnLibDir;
        this.listener = listener;
        File base = ctx.getExternalFilesDir("queue");
        if (base == null) base = new File(ctx.getFilesDir(), "queue");
        if (!base.exists()) base.mkdirs();
        this.queueFile = new File(base, "queue_history.json");
        this.refsDir = new File(base, "refs");
        this.outputsDir = new File(base, "outputs");
        if (!refsDir.exists()) refsDir.mkdirs();
        if (!outputsDir.exists()) outputsDir.mkdirs();

        loadHistory();
        startWorker();
    }

    public boolean isPaused() {
        synchronized (lock) { return paused; }
    }

    public boolean isRunning() {
        synchronized (lock) { return runningJob != null; }
    }

    public boolean isBenchmarkRunning() {
        synchronized (lock) { return benchmarkRunning; }
    }

    /** Atomically reserve execution slot for GEMM Benchmark if no Queue job is running. */
    public boolean tryAcquireForBenchmark() {
        synchronized (lock) {
            if (runningJob != null || benchmarkRunning) {
                return false;
            }
            benchmarkRunning = true;
            return true;
        }
    }

    public void releaseBenchmark() {
        synchronized (lock) {
            benchmarkRunning = false;
            lock.notifyAll();
        }
        notifyUpdated();
    }

    public void setPaused(boolean p) {
        synchronized (lock) {
            paused = p;
            if (!paused) lock.notifyAll();
        }
        notifyUpdated();
    }

    public void cancelRunning() {
        engine.cancel();
    }

    public List<QueueJob> getJobsSnapshot() {
        synchronized (lock) {
            return new ArrayList<>(jobs);
        }
    }

    public int getPendingCount() {
        synchronized (lock) {
            int c = 0;
            for (QueueJob j : jobs) {
                if (QueueJob.STATUS_PENDING.equals(j.status) || QueueJob.STATUS_RUNNING.equals(j.status)) c++;
            }
            return c;
        }
    }

    public QueueJob enqueue(boolean isI2i, String prompt, int width, int height, int steps,
                            long seed, int backendId, int ditPrecision, boolean useLiteCa, List<Bitmap> refBitmaps) {
        QueueJob job = new QueueJob();
        job.id = UUID.randomUUID().toString().substring(0, 8);
        job.createdAtMs = System.currentTimeMillis();
        job.isI2i = isI2i;
        job.prompt = prompt;
        job.width = width;
        job.height = height;
        job.steps = steps;
        job.seed = seed;
        job.backendId = backendId;
        job.ditPrecision = ditPrecision;
        job.useLiteCa = useLiteCa;
        job.status = QueueJob.STATUS_PENDING;

        if (isI2i && refBitmaps != null) {
            for (int i = 0; i < Math.min(refBitmaps.size(), 4); i++) {
                Bitmap b = refBitmaps.get(i);
                if (b == null) continue;
                File rf = new File(refsDir, job.id + "_ref" + i + ".png");
                try (FileOutputStream fos = new FileOutputStream(rf)) {
                    b.compress(Bitmap.CompressFormat.PNG, 95, fos);
                    job.refPaths.add(rf.getAbsolutePath());
                } catch (Exception ignored) {}
            }
        }

        synchronized (lock) {
            jobs.add(0, job); // Newest at top
            saveHistoryLocked();
            lock.notifyAll();
        }
        notifyUpdated();
        return job;
    }

    public void deleteJob(String jobId) {
        synchronized (lock) {
            for (int i = 0; i < jobs.size(); i++) {
                QueueJob j = jobs.get(i);
                if (j.id.equals(jobId)) {
                    if (QueueJob.STATUS_RUNNING.equals(j.status)) {
                        engine.cancel();
                    }
                    jobs.remove(i);
                    saveHistoryLocked();
                    break;
                }
            }
        }
        notifyUpdated();
    }

    public void clearFinished() {
        synchronized (lock) {
            jobs.removeIf(j -> QueueJob.STATUS_DONE.equals(j.status)
                    || QueueJob.STATUS_FAILED.equals(j.status)
                    || QueueJob.STATUS_CANCELLED.equals(j.status));
            saveHistoryLocked();
        }
        notifyUpdated();
    }

    public void shutdown() {
        synchronized (lock) {
            shutdown = true;
            lock.notifyAll();
        }
        engine.cancel();
    }

    private void startWorker() {
        workerThread = new Thread(() -> {
            while (true) {
                QueueJob next = null;
                synchronized (lock) {
                    while (!shutdown) {
                        if (!paused && !benchmarkRunning) {
                            // Pick oldest PENDING job (FIFO execution order)
                            for (int i = jobs.size() - 1; i >= 0; i--) {
                                if (QueueJob.STATUS_PENDING.equals(jobs.get(i).status)) {
                                    next = jobs.get(i);
                                    break;
                                }
                            }
                        }
                        if (next != null) {
                            next.status = QueueJob.STATUS_RUNNING;
                            next.progressText = "Loading ASFT…";
                            runningJob = next;
                            break;
                        }
                        try { lock.wait(500); } catch (InterruptedException ignored) {}
                    }
                    if (shutdown) return;
                }

                notifyUpdated();
                runSingleJob(next);

                synchronized (lock) {
                    runningJob = null;
                    saveHistoryLocked();
                }
                notifyUpdated();
            }
        }, "DreamLite2-QueueWorker");
        workerThread.start();
    }

    private void runSingleJob(QueueJob job) {
        if (!DreamLite2Engine.areModelsReady(modelDir, job.ditPrecision)) {
            job.status = QueueJob.STATUS_FAILED;
            job.progressText = "ASFT model missing (" + (job.ditPrecision == 1 ? "W8A16" : "W16A16") + ")";
            return;
        }
        if (!engine.load(modelDir, job.backendId, qnnLibDir, 0, job.ditPrecision)) {
            job.status = QueueJob.STATUS_FAILED;
            job.progressText = "Model load failed";
            return;
        }
        job.backendName = engine.getActiveBackendName();

        List<Bitmap> refs = new ArrayList<>();
        if (job.isI2i) {
            for (String rp : job.refPaths) {
                Bitmap b = BitmapFactory.decodeFile(rp);
                if (b != null) refs.add(b);
            }
        }

        DreamLite2Engine.GenerationResult res = engine.generate(
                job.prompt, job.width, job.height, job.steps, job.seed, job.useLiteCa, refs,
                (stage, cur, tot) -> {
                    int pct = tot > 0 ? (cur * 100 / tot) : 0;
                    job.progressText = String.format(Locale.US, "[%s] %s %d/%d (%d%%)",
                            job.backendName, stage, cur, tot, pct);
                    notifyUpdated();
                });

        if (res != null && res.bitmap != null) {
            File outFile = new File(outputsDir, job.id + ".png");
            try (FileOutputStream fos = new FileOutputStream(outFile)) {
                res.bitmap.compress(Bitmap.CompressFormat.PNG, 100, fos);
                job.outputPath = outFile.getAbsolutePath();
            } catch (Exception ignored) {}
            job.teMs = res.teMs;
            job.vaeMs = res.vaeEncMs + res.vaeDecMs;
            job.ditMs = res.ditMs;
            job.totalMs = res.totalMs;
            job.backendName = res.backendName;
            job.status = QueueJob.STATUS_DONE;
            job.progressText = "";
            if (listener != null) listener.onJobCompleted(job, res.bitmap);
        } else {
            job.status = QueueJob.STATUS_CANCELLED;
            job.progressText = "";
        }
    }

    private void loadHistory() {
        if (!queueFile.exists()) return;
        try (FileInputStream fis = new FileInputStream(queueFile)) {
            byte[] data = new byte[(int) queueFile.length()];
            int n = fis.read(data);
            if (n > 0) {
                JSONArray arr = new JSONArray(new String(data, 0, n, StandardCharsets.UTF_8));
                synchronized (lock) {
                    jobs.clear();
                    for (int i = 0; i < arr.length(); i++) {
                        jobs.add(QueueJob.fromJson(arr.getJSONObject(i)));
                    }
                }
            }
        } catch (Exception ignored) {}
    }

    private void saveHistoryLocked() {
        try {
            JSONArray arr = new JSONArray();
            for (QueueJob j : jobs) arr.put(j.toJson());
            try (FileOutputStream fos = new FileOutputStream(queueFile)) {
                fos.write(arr.toString(2).getBytes(StandardCharsets.UTF_8));
            }
        } catch (Exception ignored) {}
    }

    private void notifyUpdated() {
        if (listener != null) listener.onQueueUpdated();
    }
}
