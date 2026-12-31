package com.scsonic.dreamlite2;

import android.app.AlertDialog;
import android.app.Dialog;
import android.content.ContentValues;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.text.InputType;
import android.view.Gravity;
import android.view.LayoutInflater;
import android.view.Menu;
import android.view.View;
import android.view.ViewGroup;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.PopupMenu;
import android.widget.ProgressBar;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.TableLayout;
import android.widget.TableRow;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.app.AppCompatDelegate;
import androidx.core.os.LocaleListCompat;

import com.google.android.material.bottomnavigation.BottomNavigationView;
import com.scsonic.dreamlite2.engine.DreamLite2Engine;
import com.scsonic.dreamlite2.engine.ModelDownloader;

import java.io.File;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final int[][] RESOLUTIONS = {
            {512, 512},
            {768, 768},
            {1024, 1024},
            {1088, 928},
            {928, 1088},
            {1280, 768},
            {768, 1280},
            {1408, 704},
            {704, 1408},
    };

    private static final String[] RESOLUTION_LABELS = {
            "512 × 512 (Fast)",
            "768 × 768",
            "1024 × 1024 (1:1)",
            "1088 × 928 (Landscape)",
            "928 × 1088 (Portrait)",
            "1280 × 768 (16:10)",
            "768 × 1280 (10:16)",
            "1408 × 704 (2:1)",
            "704 × 1408 (1:2)",
    };

    private static final String[] BACKEND_LABELS = {
            "Auto (Recommended)",
            "CPU (ARM64 NEON)",
            "GPU — OpenCL",
            "GPU — Vulkan",
            "Qualcomm NPU (QNN HTP)",
    };

    private static final String[] PRECISION_LABELS = {
            "W16A16 (FP16, 740 MB — Best Quality)",
            "W8A16 (INT8, 431 MB — Smaller / Fast I/O)",
    };

    private static final String[][] LICENSE_ITEMS = {
            {"DreamLite2 Official Model (ByteDance · CC-BY-NC-4.0)", "https://huggingface.co/ByteDance/DreamLite2"},
            {"AndroidDreamLite2 GitHub (Apache-2.0)", "https://github.com/scsonic/AndroidDreamLite2"},
            {"Report Issue / Feedback (GitHub Issues)", "https://github.com/scsonic/AndroidDreamLite2/issues"},
            {"ASFT Container & Weights (evankuo/ASFT · Apache-2.0)", "https://huggingface.co/evankuo/ASFT/tree/main"},
            {"Qwen3.5-0.8B Text Encoder (Alibaba Qwen Team · Apache-2.0)", "https://huggingface.co/Qwen/Qwen3.5-0.8B"},
            {"TAEF2 / TAESD Tiny VAE (Ollin Boer Bohan · MIT)", "https://github.com/madebyollin/taesd"},
            {"LiteCa Feature Caching (NYCU · ICLR 2027 · Apache-2.0)", "https://github.com/samynhn/LiteCa"},
    };

    private static final int[] COLOR_VALUES = {
            Color.RED, Color.BLUE, Color.GREEN, Color.YELLOW,
            Color.rgb(168, 85, 247), Color.rgb(249, 115, 22), Color.WHITE, Color.BLACK
    };
    private static final String[] COLOR_KEYS_EN = {
            "red", "blue", "green", "yellow", "purple", "orange", "white", "black"
    };
    private static final int[] COLOR_NAME_RES = {
            R.string.color_red, R.string.color_blue, R.string.color_green, R.string.color_yellow,
            R.string.color_purple, R.string.color_orange, R.string.color_white, R.string.color_black
    };

    private static final String PREFS_NAME = "dreamlite2_prefs";
    private static final String KEY_CUSTOM_RES = "custom_resolutions";
    private static final int MIN_RES_SIDE = 256;
    private static final int MAX_RES_SIDE = 2048;
    private static final long MAX_RES_PIXELS = 1536L * 1024L; // 1.57 MP

    private final List<int[]> resolutionList = new ArrayList<>();
    private final List<String> resolutionLabels = new ArrayList<>();
    private ArrayAdapter<String> resAdapter;
    private int lastSelectedResPos = 2; // Default 1024x1024
    private boolean suppressResListener = false;

    private final DreamLite2Engine engine = new DreamLite2Engine();
    private final ExecutorService probeExecutor = Executors.newSingleThreadExecutor();
    private final ExecutorService dlExecutor = Executors.newSingleThreadExecutor();
    private final Random random = new Random();
    private final SimpleDateFormat timeFmt = new SimpleDateFormat("MM-dd HH:mm:ss", Locale.US);
    private ModelDownloader downloader;
    private QueueManager queueManager;

    private BottomNavigationView bottomNav;
    private View panelGenerate, panelQueue, panelModels, panelAbout, panelRefImages;
    private Button btnModeT2i, btnModeI2i, btnGenerate, btnCancel, btnSaveImage, btnSendToEdit;
    private Button btnDownloadModels, btnCancelDownload, btnOpenCanvasEditor;
    private Button btnTogglePauseQueue, btnClearFinishedQueue, btnRunBenchmark;
    private EditText etPrompt, etSteps, etSeed, etDownloadUrl;
    private CheckBox cbUseLiteCa;
    private Spinner spResolution, spBackend, spPrecision;
    private ProgressBar progressGen, progressDownload;
    private TextView tvStatus, tvTopBackendBadge, tvModelDir, tvModelFilesStatus, tvDownloadStatus, tvHardwareInfo;
    private TextView tvQueueState, tvQueueEmpty, tvBenchmarkResult;
    private TableLayout tblBenchmark;
    private ImageView ivOutput;
    private LinearLayout refSlotsRow, queueListContainer, licensesListContainer;

    private boolean isI2iMode = false;
    private final Bitmap[] refBitmaps = new Bitmap[4];
    private final ImageView[] refThumbViews = new ImageView[4];
    private int pendingPickSlot = 0;
    private Bitmap lastOutputBitmap = null;

    private ActivityResultLauncher<String> pickImageLauncher;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        pickImageLauncher = registerForActivityResult(
                new ActivityResultContracts.GetContent(),
                this::onImagePicked);

        bindViews();
        setupSpinners();
        setupRefSlots();
        setupLicensesList();
        initQueueManager();
        setupListeners();
        refreshModelStatus();
        refreshQueueUi();
        probeHardwareAsync();
    }

    private void bindViews() {
        bottomNav = findViewById(R.id.bottomNav);
        panelGenerate = findViewById(R.id.panelGenerate);
        panelQueue = findViewById(R.id.panelQueue);
        panelModels = findViewById(R.id.panelModels);
        panelAbout = findViewById(R.id.panelAbout);
        panelRefImages = findViewById(R.id.panelRefImages);

        btnModeT2i = findViewById(R.id.btnModeT2i);
        btnModeI2i = findViewById(R.id.btnModeI2i);
        btnGenerate = findViewById(R.id.btnGenerate);
        btnCancel = findViewById(R.id.btnCancel);
        btnSaveImage = findViewById(R.id.btnSaveImage);
        btnSendToEdit = findViewById(R.id.btnSendToEdit);
        btnOpenCanvasEditor = findViewById(R.id.btnOpenCanvasEditor);
        btnDownloadModels = findViewById(R.id.btnDownloadModels);
        btnCancelDownload = findViewById(R.id.btnCancelDownload);
        btnTogglePauseQueue = findViewById(R.id.btnTogglePauseQueue);
        btnClearFinishedQueue = findViewById(R.id.btnClearFinishedQueue);
        btnRunBenchmark = findViewById(R.id.btnRunBenchmark);

        etPrompt = findViewById(R.id.etPrompt);
        etSteps = findViewById(R.id.etSteps);
        etSeed = findViewById(R.id.etSeed); // Empty by default = Random!
        cbUseLiteCa = findViewById(R.id.cbUseLiteCa);
        etDownloadUrl = findViewById(R.id.etDownloadUrl);
        etDownloadUrl.setText(ModelDownloader.DEFAULT_BASE_URL);

        spResolution = findViewById(R.id.spResolution);
        spBackend = findViewById(R.id.spBackend);
        spPrecision = findViewById(R.id.spPrecision);

        progressGen = findViewById(R.id.progressGen);
        progressDownload = findViewById(R.id.progressDownload);
        tvStatus = findViewById(R.id.tvStatus);
        tvTopBackendBadge = findViewById(R.id.tvTopBackendBadge);
        tvModelDir = findViewById(R.id.tvModelDir);
        tvModelFilesStatus = findViewById(R.id.tvModelFilesStatus);
        tvDownloadStatus = findViewById(R.id.tvDownloadStatus);
        tvHardwareInfo = findViewById(R.id.tvHardwareInfo);
        tvQueueState = findViewById(R.id.tvQueueState);
        tvQueueEmpty = findViewById(R.id.tvQueueEmpty);
        tvBenchmarkResult = findViewById(R.id.tvBenchmarkResult);
        tblBenchmark = findViewById(R.id.tblBenchmark);
        ivOutput = findViewById(R.id.ivOutput);
        refSlotsRow = findViewById(R.id.refSlotsRow);
        queueListContainer = findViewById(R.id.queueListContainer);
        licensesListContainer = findViewById(R.id.licensesListContainer);

        tvModelDir.setText(getModelDir().getAbsolutePath());
    }

    private void initQueueManager() {
        queueManager = new QueueManager(this, engine, getModelDir(), getQnnLibDir(), new QueueManager.Listener() {
            @Override
            public void onQueueUpdated() {
                runOnUiThread(MainActivity.this::refreshQueueUi);
            }

            @Override
            public void onJobCompleted(QueueJob job, Bitmap outputBitmap) {
                runOnUiThread(() -> {
                    lastOutputBitmap = outputBitmap;
                    ivOutput.setImageBitmap(outputBitmap);
                    btnSaveImage.setEnabled(true);
                    btnSendToEdit.setEnabled(true);
                    tvTopBackendBadge.setText(job.backendName);
                    tvStatus.setText(String.format(Locale.US,
                            "Done (%.2fs) | Seed %d | TE %.2fs | DiT %.2fs | VAE %.2fs | %s",
                            job.totalMs / 1000.0, job.seed, job.teMs / 1000.0, job.ditMs / 1000.0,
                            job.vaeMs / 1000.0, job.backendName));
                    refreshQueueUi();
                });
            }
        });
    }

    private void setupSpinners() {
        resolutionList.clear();
        resolutionLabels.clear();
        for (int i = 0; i < RESOLUTIONS.length; i++) {
            resolutionList.add(new int[]{RESOLUTIONS[i][0], RESOLUTIONS[i][1]});
            resolutionLabels.add(RESOLUTION_LABELS[i]);
        }
        loadSavedCustomResolutions();
        resolutionLabels.add(getString(R.string.res_custom_option));

        resAdapter = new ArrayAdapter<>(
                this, R.layout.spinner_item, resolutionLabels);
        resAdapter.setDropDownViewResource(R.layout.spinner_dropdown_item);
        spResolution.setAdapter(resAdapter);
        suppressResListener = true;
        lastSelectedResPos = 2; // Default 1024x1024
        spResolution.setSelection(lastSelectedResPos);
        spResolution.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(AdapterView<?> parent, View view, int position, long id) {
                if (suppressResListener) {
                    suppressResListener = false;
                    return;
                }
                if (position == resolutionList.size()) {
                    // User tapped "Custom..."
                    showCustomResolutionDialog();
                } else {
                    lastSelectedResPos = position;
                }
            }
            @Override
            public void onNothingSelected(AdapterView<?> parent) {}
        });

        ArrayAdapter<String> beAdapter = new ArrayAdapter<>(
                this, R.layout.spinner_item, BACKEND_LABELS);
        beAdapter.setDropDownViewResource(R.layout.spinner_dropdown_item);
        spBackend.setAdapter(beAdapter);
        spBackend.setSelection(0); // Auto

        ArrayAdapter<String> precAdapter = new ArrayAdapter<>(
                this, R.layout.spinner_item, PRECISION_LABELS);
        precAdapter.setDropDownViewResource(R.layout.spinner_dropdown_item);
        spPrecision.setAdapter(precAdapter);
        spPrecision.setSelection(0); // W16A16 default
    }

    private void loadSavedCustomResolutions() {
        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        String saved = prefs.getString(KEY_CUSTOM_RES, "");
        if (saved == null || saved.trim().isEmpty()) return;
        for (String entry : saved.split(",")) {
            String[] parts = entry.trim().split("x");
            if (parts.length == 2) {
                try {
                    int w = Integer.parseInt(parts[0]);
                    int h = Integer.parseInt(parts[1]);
                    if (w >= MIN_RES_SIDE && h >= MIN_RES_SIDE && findResolutionIndex(w, h) < 0) {
                        resolutionList.add(new int[]{w, h});
                        resolutionLabels.add(w + " × " + h + " (Custom)");
                    }
                } catch (Exception ignored) {}
            }
        }
    }

    private void saveCustomResolutions() {
        StringBuilder sb = new StringBuilder();
        for (int i = RESOLUTIONS.length; i < resolutionList.size(); i++) {
            if (sb.length() > 0) sb.append(",");
            sb.append(resolutionList.get(i)[0]).append("x").append(resolutionList.get(i)[1]);
        }
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .edit()
                .putString(KEY_CUSTOM_RES, sb.toString())
                .apply();
    }

    private int findResolutionIndex(int w, int h) {
        for (int i = 0; i < resolutionList.size(); i++) {
            if (resolutionList.get(i)[0] == w && resolutionList.get(i)[1] == h) return i;
        }
        return -1;
    }

    private int addOrSelectCustomResolution(int w, int h) {
        int existing = findResolutionIndex(w, h);
        if (existing >= 0) {
            suppressResListener = true;
            lastSelectedResPos = existing;
            spResolution.setSelection(existing);
            return existing;
        }
        int insertIdx = resolutionList.size();
        resolutionList.add(new int[]{w, h});
        resolutionLabels.add(insertIdx, w + " × " + h + " (Custom)");
        saveCustomResolutions();
        resAdapter.notifyDataSetChanged();
        suppressResListener = true;
        lastSelectedResPos = insertIdx;
        spResolution.setSelection(insertIdx);
        return insertIdx;
    }

    private void showCustomResolutionDialog() {
        LinearLayout container = new LinearLayout(this);
        container.setOrientation(LinearLayout.VERTICAL);
        container.setPadding(48, 24, 48, 12);

        TextView tvLimits = new TextView(this);
        tvLimits.setText(R.string.res_custom_dialog_limits);
        tvLimits.setTextColor(getColor(R.color.text_secondary));
        tvLimits.setTextSize(12f);
        tvLimits.setLineSpacing(4f, 1f);
        container.addView(tvLimits);

        int[] cur = resolutionList.get(Math.max(0, Math.min(lastSelectedResPos, resolutionList.size() - 1)));

        EditText etW = new EditText(this);
        etW.setHint(R.string.res_custom_width_hint);
        etW.setInputType(InputType.TYPE_CLASS_NUMBER);
        etW.setText(String.valueOf(cur[0]));
        LinearLayout.LayoutParams lpW = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpW.setMargins(0, 20, 0, 8);
        etW.setLayoutParams(lpW);
        container.addView(etW);

        EditText etH = new EditText(this);
        etH.setHint(R.string.res_custom_height_hint);
        etH.setInputType(InputType.TYPE_CLASS_NUMBER);
        etH.setText(String.valueOf(cur[1]));
        container.addView(etH);

        new AlertDialog.Builder(this)
                .setTitle(R.string.res_custom_dialog_title)
                .setView(container)
                .setPositiveButton(android.R.string.ok, (d, which) -> {
                    int rawW = cur[0], rawH = cur[1];
                    try { rawW = Integer.parseInt(etW.getText().toString().trim()); } catch (Exception ignored) {}
                    try { rawH = Integer.parseInt(etH.getText().toString().trim()); } catch (Exception ignored) {}

                    // Round to nearest multiple of 32 and clamp side to [256, 2048]
                    int rw = Math.max(MIN_RES_SIDE, Math.min(MAX_RES_SIDE, ((rawW + 16) / 32) * 32));
                    int rh = Math.max(MIN_RES_SIDE, Math.min(MAX_RES_SIDE, ((rawH + 16) / 32) * 32));

                    // Enforce max total area (<= 1.57 MP) while keeping multiples of 32
                    if ((long) rw * rh > MAX_RES_PIXELS) {
                        double scale = Math.sqrt((double) MAX_RES_PIXELS / ((double) rw * rh));
                        rw = Math.max(MIN_RES_SIDE, ((int) Math.floor((rw * scale) / 32.0)) * 32);
                        rh = Math.max(MIN_RES_SIDE, ((int) Math.floor((rh * scale) / 32.0)) * 32);
                    }

                    addOrSelectCustomResolution(rw, rh);
                    Toast.makeText(this, getString(R.string.res_custom_added, rw, rh), Toast.LENGTH_SHORT).show();
                })
                .setNegativeButton(android.R.string.cancel, (d, which) -> {
                    suppressResListener = true;
                    spResolution.setSelection(lastSelectedResPos);
                })
                .setOnCancelListener(d -> {
                    suppressResListener = true;
                    spResolution.setSelection(lastSelectedResPos);
                })
                .show();
    }

    private void setupLicensesList() {
        licensesListContainer.removeAllViews();
        for (String[] item : LICENSE_ITEMS) {
            final String label = item[0];
            final String url = item[1];
            LinearLayout row = new LinearLayout(this);
            LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rlp.setMargins(0, 0, 0, 8);
            row.setLayoutParams(rlp);
            row.setBackgroundColor(getColor(R.color.surface_dark));
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(24, 22, 24, 22);
            row.setClickable(true);
            row.setFocusable(true);
            row.setOnClickListener(v -> openUrl(url));

            LinearLayout textCol = new LinearLayout(this);
            textCol.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            textCol.setOrientation(LinearLayout.VERTICAL);

            TextView tvTitle = new TextView(this);
            tvTitle.setText(label);
            tvTitle.setTextColor(getColor(R.color.text_primary));
            tvTitle.setTextSize(13f);
            tvTitle.setTypeface(null, android.graphics.Typeface.BOLD);
            textCol.addView(tvTitle);

            TextView tvSub = new TextView(this);
            tvSub.setText(url);
            tvSub.setTextColor(getColor(R.color.text_secondary));
            tvSub.setTextSize(11f);
            tvSub.setPadding(0, 4, 0, 0);
            textCol.addView(tvSub);

            row.addView(textCol);

            TextView icon = new TextView(this);
            icon.setText("↗");
            icon.setTextColor(getColor(R.color.accent_primary));
            icon.setTextSize(15f);
            icon.setPadding(16, 4, 4, 4);
            row.addView(icon);

            licensesListContainer.addView(row);
        }
    }

    private void setupRefSlots() {
        refSlotsRow.removeAllViews();
        for (int i = 0; i < 4; i++) {
            final int slot = i;
            FrameLayout card = new FrameLayout(this);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f);
            lp.setMargins(4, 0, 4, 0);
            card.setLayoutParams(lp);
            card.setBackgroundColor(getColor(R.color.surface_elevated));

            ImageView iv = new ImageView(this);
            iv.setLayoutParams(new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
            iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
            card.addView(iv);
            refThumbViews[i] = iv;

            TextView lbl = new TextView(this);
            lbl.setText(getString(R.string.ref_slot_prefix) + " " + (i + 1));
            lbl.setTextColor(Color.WHITE);
            lbl.setTextSize(10f);
            lbl.setBackgroundColor(0x88000000);
            lbl.setPadding(6, 2, 6, 2);
            FrameLayout.LayoutParams llp = new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.START);
            card.addView(lbl, llp);

            card.setOnClickListener(v -> {
                pendingPickSlot = slot;
                pickImageLauncher.launch("image/*");
            });
            card.setOnLongClickListener(v -> {
                refBitmaps[slot] = null;
                refThumbViews[slot].setImageBitmap(null);
                Toast.makeText(this, getString(R.string.ref_clear) + " Ref " + (slot + 1), Toast.LENGTH_SHORT).show();
                return true;
            });

            refSlotsRow.addView(card);
        }
    }

    private void setupListeners() {
        bottomNav.setOnItemSelectedListener(item -> {
            int id = item.getItemId();
            panelGenerate.setVisibility(id == R.id.nav_generate ? View.VISIBLE : View.GONE);
            panelQueue.setVisibility(id == R.id.nav_queue ? View.VISIBLE : View.GONE);
            panelModels.setVisibility(id == R.id.nav_models ? View.VISIBLE : View.GONE);
            panelAbout.setVisibility(id == R.id.nav_about ? View.VISIBLE : View.GONE);
            if (id == R.id.nav_models) refreshModelStatus();
            if (id == R.id.nav_queue) refreshQueueUi();
            return true;
        });

        btnModeT2i.setOnClickListener(v -> setModeI2i(false));
        btnModeI2i.setOnClickListener(v -> setModeI2i(true));

        // Clicking Random clears seed back to Random mode (empty = auto random each enqueue)
        findViewById(R.id.btnRandomSeed).setOnClickListener(v -> etSeed.setText(""));
        findViewById(R.id.btnPromptHistory).setOnClickListener(v -> showPromptHistoryDialog());

        btnOpenCanvasEditor.setOnClickListener(v -> {
            if (refBitmaps[0] == null) {
                pendingPickSlot = 0;
                pickImageLauncher.launch("image/*");
            } else {
                openInteractiveCanvasDialog(refBitmaps[0]);
            }
        });

        btnGenerate.setOnClickListener(v -> enqueueGeneration());
        btnCancel.setOnClickListener(v -> queueManager.cancelRunning());
        btnSaveImage.setOnClickListener(v -> saveBitmapToGallery(lastOutputBitmap));
        ivOutput.setOnClickListener(v -> {
            if (lastOutputBitmap != null) {
                openFullscreenImageDialog(lastOutputBitmap);
            }
        });
        btnSendToEdit.setOnClickListener(v -> {
            if (lastOutputBitmap != null) {
                refBitmaps[0] = lastOutputBitmap.copy(Bitmap.Config.ARGB_8888, false);
                refThumbViews[0].setImageBitmap(refBitmaps[0]);
                setModeI2i(true);
                openInteractiveCanvasDialog(refBitmaps[0]);
            }
        });

        btnTogglePauseQueue.setOnClickListener(v -> queueManager.setPaused(!queueManager.isPaused()));
        btnClearFinishedQueue.setOnClickListener(v -> queueManager.clearFinished());
        btnRunBenchmark.setOnClickListener(v -> runGemmBenchmarkAsync());

        findViewById(R.id.rowAsftLink).setOnClickListener(v -> openUrl("https://huggingface.co/evankuo/ASFT/tree/main"));

        btnDownloadModels.setOnClickListener(v -> startDownloadModels());
        btnCancelDownload.setOnClickListener(v -> {
            if (downloader != null) downloader.cancel();
        });
        findViewById(R.id.btnScanLocal).setOnClickListener(v -> refreshModelStatus());
        findViewById(R.id.btnDeleteModels).setOnClickListener(v -> confirmDeleteModels());
    }

    private void showPromptHistoryDialog() {
        List<QueueJob> jobs = queueManager.getJobsSnapshot();
        List<String> uniquePrompts = new ArrayList<>();
        for (QueueJob j : jobs) {
            if (j.prompt != null) {
                String p = j.prompt.trim();
                if (!p.isEmpty() && !uniquePrompts.contains(p)) {
                    uniquePrompts.add(p);
                }
            }
        }
        if (uniquePrompts.isEmpty()) {
            Toast.makeText(this, R.string.prompt_history_empty, Toast.LENGTH_SHORT).show();
            return;
        }
        String[] items = uniquePrompts.toArray(new String[0]);
        new AlertDialog.Builder(this)
                .setTitle(R.string.prompt_history_title)
                .setItems(items, (d, which) -> {
                    etPrompt.setText(items[which]);
                    etPrompt.setSelection(etPrompt.getText().length());
                })
                .setNegativeButton(R.string.btn_cancel, null)
                .show();
    }

    private void setModeI2i(boolean i2i) {
        isI2iMode = i2i;
        panelRefImages.setVisibility(i2i ? View.VISIBLE : View.GONE);
        btnModeT2i.setBackgroundTintList(getColorStateList(i2i ? R.color.surface_elevated : R.color.accent_primary));
        btnModeI2i.setBackgroundTintList(getColorStateList(i2i ? R.color.accent_primary : R.color.surface_elevated));
    }

    private void enqueueGeneration() {
        File modelDir = getModelDir();
        int ditPrecision = spPrecision.getSelectedItemPosition();
        if (!DreamLite2Engine.areModelsReady(modelDir, ditPrecision)) {
            Toast.makeText(this, R.string.models_not_ready_msg, Toast.LENGTH_LONG).show();
            return;
        }
        String prompt = etPrompt.getText().toString().trim();
        if (prompt.isEmpty()) {
            Toast.makeText(this, R.string.prompt_hint, Toast.LENGTH_SHORT).show();
            return;
        }

        int resIdx = spResolution.getSelectedItemPosition();
        if (resIdx < 0 || resIdx >= resolutionList.size()) resIdx = lastSelectedResPos;
        int width = resolutionList.get(resIdx)[0];
        int height = resolutionList.get(resIdx)[1];
        int backendId = spBackend.getSelectedItemPosition();
        int steps = 4;
        try { steps = Math.max(1, Math.min(50, Integer.parseInt(etSteps.getText().toString().trim()))); } catch (Exception ignored) {}

        // Seed defaults to Random when empty; uses user's manual number if typed
        String seedText = etSeed.getText().toString().trim();
        long seed;
        if (seedText.isEmpty()) {
            seed = 1L + Math.abs(random.nextInt(999_999_999));
        } else {
            try {
                seed = Long.parseLong(seedText);
            } catch (Exception e) {
                seed = 1L + Math.abs(random.nextInt(999_999_999));
            }
        }

        List<Bitmap> refs = new ArrayList<>();
        if (isI2iMode) {
            for (Bitmap b : refBitmaps) {
                if (b != null) refs.add(b);
            }
        }

        boolean useLiteCa = cbUseLiteCa != null && cbUseLiteCa.isChecked();
        QueueJob job = queueManager.enqueue(isI2iMode, prompt, width, height, steps, seed, backendId, ditPrecision, useLiteCa, refs);
        int pending = queueManager.getPendingCount();
        Toast.makeText(this, getString(R.string.queue_added_toast, job.seed, pending), Toast.LENGTH_SHORT).show();
        refreshQueueUi();
    }

    private void refreshQueueUi() {
        boolean paused = queueManager.isPaused();
        tvQueueState.setText(paused ? R.string.queue_status_paused : R.string.queue_status_running);
        tvQueueState.setTextColor(getColor(paused ? R.color.accent_danger : R.color.accent_secondary));
        btnTogglePauseQueue.setText(paused ? R.string.btn_resume_queue : R.string.btn_pause_queue);
        btnTogglePauseQueue.setBackgroundTintList(getColorStateList(paused ? R.color.accent_secondary : R.color.accent_primary));

        List<QueueJob> jobs = queueManager.getJobsSnapshot();
        int pending = queueManager.getPendingCount();
        String badge = pending > 0 ? ("Queue: " + pending) : "ASFT Streaming";
        if (paused && pending > 0) badge += " (Paused)";
        tvTopBackendBadge.setText(badge);

        // Update Generate tab live status if a job is actively running
        QueueJob running = null;
        for (QueueJob j : jobs) {
            if (QueueJob.STATUS_RUNNING.equals(j.status)) { running = j; break; }
        }
        if (running != null) {
            btnCancel.setVisibility(View.VISIBLE);
            progressGen.setVisibility(View.VISIBLE);
            progressGen.setIndeterminate(true);
            tvStatus.setText(running.progressText.isEmpty() ? getString(R.string.status_loading) : running.progressText);
        } else {
            btnCancel.setVisibility(View.GONE);
            progressGen.setVisibility(View.GONE);
            if (paused && pending > 0) {
                tvStatus.setText(getString(R.string.queue_status_paused) + " (" + pending + ")");
            }
        }

        // Mutual exclusion: disable GEMM Benchmark while Queue is running (or benchmark already running)
        boolean queueBusy = (running != null) || queueManager.isRunning();
        boolean benchBusy = queueManager.isBenchmarkRunning();
        btnRunBenchmark.setEnabled(!queueBusy && !benchBusy);
        btnRunBenchmark.setAlpha((queueBusy || benchBusy) ? 0.5f : 1.0f);
        if (queueBusy && !benchBusy && tblBenchmark.getVisibility() != View.VISIBLE) {
            tvBenchmarkResult.setVisibility(View.VISIBLE);
            tvBenchmarkResult.setText(R.string.bench_blocked_by_queue);
            tvBenchmarkResult.setTextColor(getColor(R.color.text_secondary));
        }

        // Render Queue tab cards
        tvQueueEmpty.setVisibility(jobs.isEmpty() ? View.VISIBLE : View.GONE);
        queueListContainer.removeAllViews();
        LayoutInflater inflater = LayoutInflater.from(this);
        for (QueueJob job : jobs) {
            View card = inflater.inflate(R.layout.item_queue_job, queueListContainer, false);
            ImageView ivThumb = card.findViewById(R.id.ivJobThumb);
            ImageView ivRefThumb = card.findViewById(R.id.ivJobRefThumb);
            TextView tvStat = card.findViewById(R.id.tvJobStatus);
            TextView tvMode = card.findViewById(R.id.tvJobMode);
            TextView tvTime = card.findViewById(R.id.tvJobTime);
            TextView tvPrompt = card.findViewById(R.id.tvJobPrompt);
            TextView tvMeta = card.findViewById(R.id.tvJobMeta);
            TextView tvTiming = card.findViewById(R.id.tvJobTiming);
            View btnMore = card.findViewById(R.id.btnJobMore);

            tvStat.setText(job.status);
            if (QueueJob.STATUS_DONE.equals(job.status)) {
                tvStat.setTextColor(getColor(R.color.accent_secondary));
            } else if (QueueJob.STATUS_RUNNING.equals(job.status)) {
                tvStat.setTextColor(getColor(R.color.accent_primary));
            } else if (QueueJob.STATUS_FAILED.equals(job.status) || QueueJob.STATUS_CANCELLED.equals(job.status)) {
                tvStat.setTextColor(getColor(R.color.accent_danger));
            } else {
                tvStat.setTextColor(getColor(R.color.text_secondary));
            }

            String modeStr = job.isI2i ? ("I2I (" + job.refPaths.size() + " ref)") : "T2I";
            tvMode.setText(modeStr);
            tvTime.setText(job.createdAtMs > 0 ? timeFmt.format(new Date(job.createdAtMs)) : "");
            tvPrompt.setText(job.prompt);
            String precTag = (job.ditPrecision == 1) ? "W8A16" : "W16A16";
            if (job.useLiteCa) precTag += "+LiteCa";
            tvMeta.setText(String.format(Locale.US, "%dx%d | %s | Steps %d | Seed %d | %s",
                    job.width, job.height, precTag, job.steps, job.seed,
                    job.backendName.isEmpty() ? BACKEND_LABELS[Math.max(0, Math.min(job.backendId, BACKEND_LABELS.length - 1))] : job.backendName));

            if (QueueJob.STATUS_RUNNING.equals(job.status)) {
                tvTiming.setText(job.progressText);
            } else if (job.totalMs > 0) {
                tvTiming.setText(String.format(Locale.US, "Total %.2fs (TE %.1fs | DiT %.1fs | VAE %.1fs)",
                        job.totalMs / 1000.0, job.teMs / 1000.0, job.ditMs / 1000.0, job.vaeMs / 1000.0));
            } else {
                tvTiming.setText("");
            }

            final boolean hasOut = !job.outputPath.isEmpty() && new File(job.outputPath).exists();
            final Bitmap refCollage = (job.isI2i && !job.refPaths.isEmpty())
                    ? buildRefCollageBitmap(job.refPaths, 256, 256)
                    : null;

            if (hasOut) {
                Bitmap thumb = decodeSampledBitmap(job.outputPath, 160, 160);
                if (thumb != null) ivThumb.setImageBitmap(thumb);
                ivThumb.setOnClickListener(v -> {
                    Bitmap full = BitmapFactory.decodeFile(job.outputPath);
                    if (full != null) {
                        openFullscreenImageDialog(full);
                    }
                });
                if (refCollage != null) {
                    Bitmap miniRefs = buildRefCollageBitmap(job.refPaths, 256, 152);
                    ivRefThumb.setVisibility(View.VISIBLE);
                    ivRefThumb.setImageBitmap(miniRefs != null ? miniRefs : refCollage);
                    ivRefThumb.setOnClickListener(v -> openFullscreenImageDialog(
                            buildRefCollageBitmap(job.refPaths, 1024, 1024)));
                } else {
                    ivRefThumb.setVisibility(View.GONE);
                }
            } else if (refCollage != null) {
                ivThumb.setImageBitmap(refCollage);
                ivThumb.setOnClickListener(v -> openFullscreenImageDialog(
                        buildRefCollageBitmap(job.refPaths, 1024, 1024)));
                ivRefThumb.setVisibility(View.GONE);
            } else {
                ivRefThumb.setVisibility(View.GONE);
            }

            btnMore.setOnClickListener(v -> {
                PopupMenu popup = new PopupMenu(this, v);
                popup.getMenu().add(Menu.NONE, 1, 1, R.string.btn_queue_edit);
                if (hasOut) {
                    popup.getMenu().add(Menu.NONE, 2, 2, R.string.btn_save);
                }
                popup.getMenu().add(Menu.NONE, 3, 3, R.string.btn_delete);
                popup.setOnMenuItemClickListener(item -> {
                    int itemId = item.getItemId();
                    if (itemId == 1) {
                        restoreJobForEditing(job);
                        return true;
                    } else if (itemId == 2 && hasOut) {
                        Bitmap full = BitmapFactory.decodeFile(job.outputPath);
                        saveBitmapToGallery(full);
                        return true;
                    } else if (itemId == 3) {
                        queueManager.deleteJob(job.id);
                        return true;
                    }
                    return false;
                });
                popup.show();
            });

            queueListContainer.addView(card);
        }
    }

    private void openFullscreenImageDialog(Bitmap bmp) {
        if (bmp == null) return;
        Dialog dialog = new Dialog(this, android.R.style.Theme_Black_NoTitleBar_Fullscreen);
        dialog.setContentView(R.layout.dialog_fullscreen_image);

        ZoomableImageView zoomIv = dialog.findViewById(R.id.zoomableImageView);
        View topBar = dialog.findViewById(R.id.fullscreenTopBar);
        View btnBack = dialog.findViewById(R.id.btnFullscreenBack);

        zoomIv.setImageBitmap(bmp);
        btnBack.setOnClickListener(v -> dialog.dismiss());
        zoomIv.setOnSingleTapListener(() -> {
            if (topBar.getVisibility() == View.VISIBLE) {
                topBar.animate().alpha(0f).setDuration(150)
                        .withEndAction(() -> topBar.setVisibility(View.GONE)).start();
            } else {
                topBar.setAlpha(0f);
                topBar.setVisibility(View.VISIBLE);
                topBar.animate().alpha(1f).setDuration(150).start();
            }
        });

        dialog.show();
    }

    private void restoreJobForEditing(QueueJob job) {
        // Restore mode (T2I vs I2I/Edit), Prompt, Resolution, Steps, Seed, Backend, and saved Ref images!
        setModeI2i(job.isI2i);
        etPrompt.setText(job.prompt);
        etSteps.setText(String.valueOf(job.steps));
        etSeed.setText(String.valueOf(job.seed));

        addOrSelectCustomResolution(job.width, job.height);
        if (job.backendId >= 0 && job.backendId < BACKEND_LABELS.length) {
            spBackend.setSelection(job.backendId);
        }
        if (job.ditPrecision >= 0 && job.ditPrecision < PRECISION_LABELS.length) {
            spPrecision.setSelection(job.ditPrecision);
        }
        if (cbUseLiteCa != null) {
            cbUseLiteCa.setChecked(job.useLiteCa);
        }

        // Clear & restore reference images if I2I
        for (int i = 0; i < 4; i++) {
            refBitmaps[i] = null;
            refThumbViews[i].setImageBitmap(null);
        }
        if (job.isI2i) {
            for (int i = 0; i < Math.min(job.refPaths.size(), 4); i++) {
                Bitmap b = BitmapFactory.decodeFile(job.refPaths.get(i));
                if (b != null) {
                    refBitmaps[i] = b;
                    refThumbViews[i].setImageBitmap(b);
                }
            }
        }

        bottomNav.setSelectedItemId(R.id.nav_generate);
        String targetMode = job.isI2i ? getString(R.string.mode_i2i) : getString(R.string.mode_t2i);
        Toast.makeText(this, getString(R.string.queue_restored_toast, targetMode), Toast.LENGTH_SHORT).show();
    }

    private Bitmap decodeSampledBitmap(String path, int reqW, int reqH) {
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(path, opts);
        int inSample = 1;
        while ((opts.outWidth / inSample) > reqW * 2 && (opts.outHeight / inSample) > reqH * 2) {
            inSample *= 2;
        }
        opts.inJustDecodeBounds = false;
        opts.inSampleSize = inSample;
        return BitmapFactory.decodeFile(path, opts);
    }

    /**
     * Build a 1–4 image collage thumbnail for Edit Image (I2I) queue items:
     *   1 ref: full single cell
     *   2 refs: left | right
     *   3 refs: top-left | top-right, bottom full width
     *   4 refs: 2x2 grid
     */
    private Bitmap buildRefCollageBitmap(List<String> refPaths, int outW, int outH) {
        List<Bitmap> bmps = new ArrayList<>();
        int reqCell = Math.max(outW, outH) / 2;
        for (int i = 0; i < Math.min(refPaths.size(), 4); i++) {
            String p = refPaths.get(i);
            if (p != null && new File(p).exists()) {
                Bitmap b = decodeSampledBitmap(p, reqCell, reqCell);
                if (b != null) bmps.add(b);
            }
        }
        if (bmps.isEmpty()) return null;

        Bitmap out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(out);
        canvas.drawColor(Color.rgb(17, 19, 26));
        Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG | Paint.ANTI_ALIAS_FLAG);

        float gap = Math.max(2f, Math.min(outW, outH) * 0.015f);
        float halfW = (outW - gap) * 0.5f;
        float halfH = (outH - gap) * 0.5f;

        int n = bmps.size();
        if (n == 1) {
            drawCenterCropped(canvas, bmps.get(0), new RectF(0, 0, outW, outH), paint);
        } else if (n == 2) {
            drawCenterCropped(canvas, bmps.get(0), new RectF(0, 0, halfW, outH), paint);
            drawCenterCropped(canvas, bmps.get(1), new RectF(halfW + gap, 0, outW, outH), paint);
        } else if (n == 3) {
            drawCenterCropped(canvas, bmps.get(0), new RectF(0, 0, halfW, halfH), paint);
            drawCenterCropped(canvas, bmps.get(1), new RectF(halfW + gap, 0, outW, halfH), paint);
            drawCenterCropped(canvas, bmps.get(2), new RectF(0, halfH + gap, outW, outH), paint);
        } else {
            drawCenterCropped(canvas, bmps.get(0), new RectF(0, 0, halfW, halfH), paint);
            drawCenterCropped(canvas, bmps.get(1), new RectF(halfW + gap, 0, outW, halfH), paint);
            drawCenterCropped(canvas, bmps.get(2), new RectF(0, halfH + gap, halfW, outH), paint);
            drawCenterCropped(canvas, bmps.get(3), new RectF(halfW + gap, halfH + gap, outW, outH), paint);
        }
        return out;
    }

    private void drawCenterCropped(Canvas canvas, Bitmap src, RectF dst, Paint paint) {
        int sw = src.getWidth();
        int sh = src.getHeight();
        if (sw <= 0 || sh <= 0) return;
        float dstRatio = dst.width() / dst.height();
        float srcRatio = (float) sw / (float) sh;
        Rect srcRect;
        if (srcRatio > dstRatio) {
            int cropW = Math.max(1, Math.round(sh * dstRatio));
            int left = (sw - cropW) / 2;
            srcRect = new Rect(left, 0, left + cropW, sh);
        } else {
            int cropH = Math.max(1, Math.round(sw / dstRatio));
            int top = (sh - cropH) / 2;
            srcRect = new Rect(0, top, sw, top + cropH);
        }
        canvas.drawBitmap(src, srcRect, dst, paint);
    }

    private void onImagePicked(Uri uri) {
        if (uri == null) return;
        try (InputStream is = getContentResolver().openInputStream(uri)) {
            Bitmap bmp = BitmapFactory.decodeStream(is);
            if (bmp != null) {
                refBitmaps[pendingPickSlot] = bmp;
                refThumbViews[pendingPickSlot].setImageBitmap(bmp);
            }
        } catch (Exception e) {
            Toast.makeText(this, "Error loading image: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    private void openInteractiveCanvasDialog(Bitmap sourceBitmap) {
        Dialog dialog = new Dialog(this, android.R.style.Theme_Black_NoTitleBar_Fullscreen);
        dialog.setContentView(R.layout.dialog_canvas_editor);

        InteractiveEditCanvasView canvas = dialog.findViewById(R.id.interactiveCanvas);
        Button btnLine = dialog.findViewById(R.id.btnToolLine);
        Button btnBox = dialog.findViewById(R.id.btnToolBox);
        Button btnUndo = dialog.findViewById(R.id.btnCanvasUndo);
        Button btnClear = dialog.findViewById(R.id.btnCanvasClear);
        Button btnCancelDlg = dialog.findViewById(R.id.btnCanvasCancel);
        Button btnApply = dialog.findViewById(R.id.btnCanvasApply);
        SeekBar seekStroke = dialog.findViewById(R.id.seekStrokeWidth);
        LinearLayout swatchRow = dialog.findViewById(R.id.colorSwatchRow);
        EditText etCanvasPrompt = dialog.findViewById(R.id.etCanvasPrompt);

        etCanvasPrompt.setText(etPrompt.getText().toString());
        canvas.setBaseBitmap(sourceBitmap);
        canvas.setColor(COLOR_VALUES[0], COLOR_KEYS_EN[0]);

        final View[] swatchViews = new View[COLOR_VALUES.length];
        for (int i = 0; i < COLOR_VALUES.length; i++) {
            final int idx = i;
            Button sw = new Button(this);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(92, 64);
            lp.setMargins(6, 0, 6, 0);
            sw.setLayoutParams(lp);
            sw.setBackgroundColor(COLOR_VALUES[i]);
            sw.setText(idx == 0 ? "✓" : "");
            sw.setTextColor(COLOR_VALUES[i] == Color.WHITE || COLOR_VALUES[i] == Color.YELLOW ? Color.BLACK : Color.WHITE);
            sw.setOnClickListener(v -> {
                canvas.setColor(COLOR_VALUES[idx], COLOR_KEYS_EN[idx]);
                for (int j = 0; j < swatchViews.length; j++) {
                    ((Button) swatchViews[j]).setText(j == idx ? "✓" : "");
                }
            });
            swatchViews[i] = sw;
            swatchRow.addView(sw);
        }

        btnLine.setOnClickListener(v -> {
            canvas.setMode(InteractiveEditCanvasView.MODE_LINE);
            btnLine.setBackgroundTintList(getColorStateList(R.color.accent_primary));
            btnBox.setBackgroundTintList(getColorStateList(R.color.surface_elevated));
        });
        btnBox.setOnClickListener(v -> {
            canvas.setMode(InteractiveEditCanvasView.MODE_BOX);
            btnBox.setBackgroundTintList(getColorStateList(R.color.accent_primary));
            btnLine.setBackgroundTintList(getColorStateList(R.color.surface_elevated));
        });

        seekStroke.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar sb, int progress, boolean fromUser) {
                canvas.setStrokeWidthNorm(0.004f + (progress / 40.0f) * 0.036f);
            }
            @Override public void onStartTrackingTouch(SeekBar sb) {}
            @Override public void onStopTrackingTouch(SeekBar sb) {}
        });

        canvas.setOnBoxDrawnListener((colorKeyEn, colorInt) -> {
            String displayColor = colorKeyEn;
            for (int i = 0; i < COLOR_KEYS_EN.length; i++) {
                if (COLOR_KEYS_EN[i].equals(colorKeyEn)) {
                    displayColor = getString(COLOR_NAME_RES[i]);
                    break;
                }
            }
            EditText input = new EditText(this);
            input.setHint(R.string.box_prompt_dialog_hint);
            input.setPadding(36, 24, 36, 24);

            new AlertDialog.Builder(this)
                    .setTitle(getString(R.string.box_prompt_dialog_title, displayColor))
                    .setView(input)
                    .setPositiveButton(R.string.btn_ok, (d, which) -> {
                        String action = input.getText().toString().trim();
                        if (!action.isEmpty()) {
                            String clause = getString(R.string.box_prompt_template, colorKeyEn, action);
                            String cur = etCanvasPrompt.getText().toString().trim();
                            etCanvasPrompt.setText(cur.isEmpty() ? clause : (cur + " " + clause));
                            etCanvasPrompt.setSelection(etCanvasPrompt.getText().length());
                        }
                    })
                    .setNegativeButton(R.string.btn_skip, null)
                    .show();
        });

        btnUndo.setOnClickListener(v -> canvas.undo());
        btnClear.setOnClickListener(v -> canvas.clearAll());
        btnCancelDlg.setOnClickListener(v -> dialog.dismiss());
        btnApply.setOnClickListener(v -> {
            Bitmap composited = canvas.renderCompositeBitmap();
            if (composited != null) {
                refBitmaps[0] = composited;
                refThumbViews[0].setImageBitmap(composited);
            }
            etPrompt.setText(etCanvasPrompt.getText().toString());
            dialog.dismiss();
        });

        dialog.show();
    }

    private File getModelDir() {
        File ext = getExternalFilesDir("models");
        return ext != null ? ext : new File(getFilesDir(), "models");
    }

    private String getQnnLibDir() {
        return getApplicationInfo().nativeLibraryDir;
    }

    private void openUrl(String url) {
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)));
        } catch (Exception e) {
            Toast.makeText(this, url, Toast.LENGTH_SHORT).show();
        }
    }

    private void runGemmBenchmarkAsync() {
        if (!queueManager.tryAcquireForBenchmark()) {
            Toast.makeText(this, R.string.bench_blocked_by_queue, Toast.LENGTH_SHORT).show();
            refreshQueueUi();
            return;
        }
        btnRunBenchmark.setEnabled(false);
        btnRunBenchmark.setAlpha(0.5f);
        tvBenchmarkResult.setVisibility(View.VISIBLE);
        tvBenchmarkResult.setText(R.string.bench_running);
        tblBenchmark.setVisibility(View.GONE);
        probeExecutor.execute(() -> {
            String report;
            try {
                report = DreamLite2Engine.runGemmBenchmark(getQnnLibDir());
            } finally {
                queueManager.releaseBenchmark();
            }
            final String finalReport = report;
            runOnUiThread(() -> {
                renderBenchmarkTable(finalReport);
                refreshQueueUi();
            });
        });
    }

    private void renderBenchmarkTable(String report) {
        tblBenchmark.removeAllViews();
        String[] lines = report.split("\n");
        String meta = "";
        String fastest = "";

        // Header Row
        TableRow header = new TableRow(this);
        header.setBackgroundColor(getColor(R.color.surface_elevated));
        String[] cols = {"Prec", "Backend", "ms", "GFLOPS", "Speed", "Err"};
        for (String c : cols) {
            TextView tv = makeBenchCell(c, true, getColor(R.color.accent_primary));
            header.addView(tv);
        }
        tblBenchmark.addView(header);

        int rowIdx = 0;
        for (String line : lines) {
            String[] p = line.split("\\|");
            if (p.length >= 3 && "META".equals(p[0])) {
                meta = "Shape: " + p[1] + " (" + p[2] + " iters)";
            } else if (p.length >= 3 && "FASTEST".equals(p[0])) {
                fastest = "Fastest: " + p[1] + " (" + p[2] + ")";
            } else if (p.length >= 7 && "ROW".equals(p[0])) {
                TableRow tr = new TableRow(this);
                tr.setBackgroundColor(getColor((rowIdx % 2 == 0) ? R.color.surface_dark : R.color.bg_dark));
                boolean unavail = "N/A".equals(p[3]);
                int txtCol = getColor(unavail ? R.color.text_secondary : R.color.text_primary);
                for (int i = 1; i <= 6; i++) {
                    int colColor = (i == 4 && !unavail) ? getColor(R.color.accent_secondary) : txtCol;
                    tr.addView(makeBenchCell(p[i], i == 1 || i == 2, colColor));
                }
                tblBenchmark.addView(tr);
                rowIdx++;
            }
        }

        tblBenchmark.setVisibility(rowIdx > 0 ? View.VISIBLE : View.GONE);
        String summary = (meta.isEmpty() ? "" : meta + "\n") + fastest;
        tvBenchmarkResult.setText(summary.isEmpty() ? report : summary);
        tvBenchmarkResult.setTextColor(getColor(R.color.accent_secondary));
    }

    private TextView makeBenchCell(String text, boolean bold, int color) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(color);
        tv.setTextSize(11f);
        tv.setPadding(8, 12, 8, 12);
        if (bold) tv.setTypeface(null, android.graphics.Typeface.BOLD);
        return tv;
    }

    private void probeHardwareAsync() {
        probeExecutor.execute(() -> {
            DreamLite2Engine.DeviceInfo info = DreamLite2Engine.detectDevice(getQnnLibDir());
            runOnUiThread(() -> {
                String soc = (info.summary != null && !info.summary.isEmpty()) ? info.summary : "Android ARM64";
                StringBuilder sb = new StringBuilder();
                sb.append("SoC: ").append(soc).append("\n");
                sb.append("OpenCL:\n  ").append(info.hasOpenCL ? info.openclDevice : "Unavailable").append("\n");
                sb.append("Vulkan:\n  ").append(info.hasVulkan ? info.vulkanDevice : "Unavailable").append("\n");
                sb.append("QNN NPU:\n  ").append(info.qnnStatus);
                tvHardwareInfo.setText(sb.toString());
            });
        });
    }

    private void refreshModelStatus() {
        File dir = getModelDir();
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < DreamLite2Engine.MODEL_FILES.length; i++) {
            String name = DreamLite2Engine.MODEL_FILES[i];
            File f = new File(dir, name);
            boolean ok = f.exists() && f.length() >= DreamLite2Engine.EXPECTED_MIN_BYTES[i];
            double mb = f.exists() ? (f.length() / (1024.0 * 1024.0)) : 0.0;
            sb.append(ok ? "[OK] " : "[--] ")
              .append(name)
              .append(String.format(Locale.US, " (%.1f MB) — %s\n",
                      mb, getString(ok ? R.string.status_ready : R.string.status_missing)));
        }
        tvModelFilesStatus.setText(sb.toString().trim());
    }

    private void startDownloadModels() {
        String url = etDownloadUrl.getText().toString().trim();
        File dir = getModelDir();
        btnDownloadModels.setEnabled(false);
        btnCancelDownload.setVisibility(View.VISIBLE);
        progressDownload.setVisibility(View.VISIBLE);
        progressDownload.setProgress(0);

        downloader = new ModelDownloader();
        dlExecutor.execute(() -> {
            try {
                downloader.downloadAll(dir, url, (filename, idx, totalFiles, done, total) ->
                        runOnUiThread(() -> {
                            int pct = total > 0 ? (int) (done * 100L / total) : 0;
                            progressDownload.setProgress(pct);
                            tvDownloadStatus.setText(String.format(Locale.US,
                                    "[%d/%d] %s: %.1f / %.1f MB (%d%%)",
                                    idx + 1, totalFiles, filename,
                                    done / 1048576.0, total / 1048576.0, pct));
                        }));
                runOnUiThread(() -> {
                    tvDownloadStatus.setText(R.string.status_ready);
                    refreshModelStatus();
                });
            } catch (Exception e) {
                runOnUiThread(() -> tvDownloadStatus.setText("Error: " + e.getMessage()));
            } finally {
                runOnUiThread(() -> {
                    btnDownloadModels.setEnabled(true);
                    btnCancelDownload.setVisibility(View.GONE);
                });
            }
        });
    }

    private void confirmDeleteModels() {
        File dir = getModelDir();
        if (dir.exists()) {
            File[] files = dir.listFiles();
            if (files != null) {
                for (File f : files) f.delete();
            }
        }
        engine.unload();
        refreshModelStatus();
        Toast.makeText(this, "Deleted local ASFT files", Toast.LENGTH_SHORT).show();
    }

    private void saveBitmapToGallery(Bitmap bmp) {
        if (bmp == null) return;
        String filename = "DreamLite2_" + System.currentTimeMillis() + ".png";
        try {
            ContentValues cv = new ContentValues();
            cv.put(MediaStore.Images.Media.DISPLAY_NAME, filename);
            cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                cv.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/DreamLite2");
            }
            Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
            if (uri != null) {
                try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, out);
                }
                Toast.makeText(this, getString(R.string.saved_to_gallery, filename), Toast.LENGTH_LONG).show();
            }
        } catch (Exception e) {
            Toast.makeText(this, "Save failed: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (queueManager != null) queueManager.shutdown();
        engine.unload();
        probeExecutor.shutdownNow();
        dlExecutor.shutdownNow();
    }
}
