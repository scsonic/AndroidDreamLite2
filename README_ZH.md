# AndroidDreamLite2 — 專注 Android Edge 離線運算，採用 ASFT 分層讀寫、4GB RAM 手機也能跑的 DreamLite2

**[English README](README.md)** | **[隱私權政策 (Privacy Policy)](PRIVACY_POLICY.md)**

專注於 **Android Edge 邊緣運算**、**100% 完全離線**的 **文生圖 (Text-to-Image)**、**圖生圖 (Image-to-Image)**、**四圖參考合成 (Multi-Image Compose)** 及 **互動畫線／畫格子快速修圖** App（`com.scsonic.dreamlite2`）。整合 **ByteDance DreamLite2-mobile (0.39B Hybrid DiT)**、**Qwen3.5-0.8B (W8A16)** 與 **TAEF2 Tiny VAE (FP16)**，透過 **ASFT (`.asft`) 分層讀寫（Layer-by-Layer Streaming）** 技術大幅壓低記憶體峰值，**即使是 4GB RAM 入門手機也能穩定運行不 OOM**（已於 4GB RAM 的 Samsung Galaxy A22 5G / MT6833 實機驗證：`512×512` 峰值僅 `527.5 MB`、連 `1024×1024` 貓耳修圖也全程零 OOM！）。

---

## 為什麼要使用 ASFT (`.asft`)？— 解決手機 RAM 不足的分層 Streaming 設計

Android 手機對單一 App 的記憶體上限非常嚴格（超過即觸發 LMKD 閃退）。若將 Text Encoder、DiT、VAE 與高解析度中間張量一次全部載入 RAM，極容易發生 OOM（記憶體不足）。

**ASFT (Android-Optimized Streaming Format for Tensors)** 正是為了解決手機 RAM 不足而設計的 **分層 Streaming 讀取格式**：
- **4KB 頁對齊逐層封裝**：將 **Qwen3.5-0.8B Text Encoder**（24 層）與 **DreamLite2 Hybrid DiT**（20 層，每層約 33 MiB）的每一層權重打包為獨立、連續且 4KB 對齊的區塊。
- **邊讀邊算、算完即釋放 (`pread` + `posix_fadvise`)**：推論時 C++ 引擎只配置**單一層的可重用緩衝區**，逐層從 UFS 儲存讀取、送進 CPU / GPU / NPU 計算，算完立刻呼叫 `POSIX_FADV_DONTNEED` 釋放系統 page cache，讓峰值 RAM 維持在極低水位，不隨模型總容量膨脹。
- **Embedding 零常駐 RAM**：Qwen3.5 的 `embed_tokens` 詞表（`248,320 × 1024`）以逐列 Q8_0（每 token 1,088 bytes）存放，只針對輸入的 Prompt token 透過 `pread()` 直接從檔案查表讀取，完全不需整張載入記憶體。

---

## 模型架構與精度配置

| 元件 | 架構說明 | 精度 | ASFT 檔案 | 檔案大小 | Streaming 峰值 RAM |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Text Encoder** | Qwen3.5-0.8B 純文字（18 層 GatedDeltaNet + 6 層 Full Attn，已剔除 Vision Tower） | **W8A16 (`Q8_0`)** | `qwen3.5-0.8b-q8.asft` | 763.9 MiB | ~40–60 MiB |
| **DiT Backbone (W16A16)** | DreamLite2-mobile 0.39B Hybrid DiT（前 2 Full + 中 16 RoPE Linear + 後 2 Full，4-step CFG-free） | **W16A16 (`FP16`)** | `dreamlite2-mobile-fp16.asft` | 739.7 MiB | ~120–180 MiB |
| **DiT Backbone (W8A16)** | DreamLite2-mobile 0.39B Hybrid DiT（權重量化版，檔案更小、Streaming 讀取更快） | **W8A16 (`Q8_0`)** | `dreamlite2-mobile-q8.asft` | 431.2 MiB | ~70–110 MiB |
| **VAE** | TAEF2 Tiny VAE（32-ch latent，8× 空間縮放） | **FP16** | `taef2-fp16.asft` | 5.1 MiB | ~30 MiB |
| **Tokenizer** | Qwen2 / Qwen3.5 Byte-Level BPE | — | `tokenizer.json` | 12.2 MiB | ~15 MiB |

ASFT 模型託管位置：[huggingface.co/evankuo/ASFT](https://huggingface.co/evankuo/ASFT/tree/main)

---

## 多硬體後端支援（CPU / GPU / Qualcomm NPU）

同一組 `.asft` 模型檔案支援四種推論後端（App 內可選 `Auto` 自動偵測或手動切換）：
- **Qualcomm NPU (`QNN HTP` / Hexagon V73+)**：透過動態載入 `libQnnHtp.so`，預編譯可重用的 HMX FP16 分塊 `MatMul` 圖（`K={1152, 2880}`）加速 DiT 核心矩陣運算。
- **GPU — OpenCL (`Adreno / Mali`)**：原生 FP16 (`cl_khr_fp16`) 與 W8A16 GEMM Kernel。
- **GPU — Vulkan 1.3 Compute**：預編譯 SPIR-V (`GL_EXT_shader_16bit_storage`) W16A16 與 W8A16 Compute Shader。
- **CPU (`ARM64 NEON + FP16`)**：多執行緒 `vfmaq_f32` / `vcvt_f32_f16` 運算與全算子保底。

---

## Qualcomm QCS8550 (Snapdragon 8 Gen 2) 實機驗證成果

以下所有圖片皆於 **Qualcomm QCS8550 (`Aida3` / `kalama`)** 實機離線生成（皆為 4-step CFG-free）：

### 1. 文生圖 (T2I) — NPU / OpenCL / Vulkan 三後端實測

| Qualcomm QNN HTP NPU (512×512, `32.5s`) | OpenCL Adreno 740 (768×768, `103.0s`) | Vulkan 1.3 Adreno 740 (640×480, `62.5s`) |
| :---: | :---: | :---: |
| ![東京夜景人像](docs/gallery/01_t2i_npu_tokyo.png) | ![櫻花日本城](docs/gallery/02_t2i_opencl_castle.png) | ![深夜拉麵店](docs/gallery/03_t2i_vulkan_ramen.png) |

### 2. 圖生圖修圖、多色畫格子、畫線草圖與多圖合成（QNN HTP NPU）

| 模式 | 輸入標記／參考圖 | QCS8550 實機輸出 (4-step QNN NPU) |
| :--- | :---: | :---: |
| **圖生圖風格轉換** (`53.3s`)<br>轉為日系動畫賽璐珞風格 | ![原圖](docs/gallery/01_t2i_npu_tokyo.png) | ![動畫風修圖](docs/gallery/04_i2i_anime_edit.png) |
| **雙色畫格子編輯 (Box Mode)** (`54.1s`)<br>紅框加上金框太陽眼鏡、綠框換成翡翠綠飛行外套 | ![雙色框輸入](docs/gallery/05_box_input.png) | ![雙色框結果](docs/gallery/05_box_edit_result.png) |
| **畫線草圖編輯 (Line Mode)** (`53.6s`)<br>頭頂畫藍色貓耳線條生成毛絨貓耳髮箍 | ![藍線草圖輸入](docs/gallery/06_sketch_input.png) | ![藍線草圖結果](docs/gallery/06_sketch_edit_result.png) |
| **多圖參考合成 (Compose)** (`73.2s`)<br>將圖 1 女子合成進圖 3 拉麵店吧檯吃拉麵 | Ref 1 (`01`) + Ref 2 (`03`) | ![多圖合成結果](docs/gallery/07_compose_2ref.png) |

### 3. 1024×1024 三圖參考多圖編輯（亞洲女孩 + 草帽 + 金框眼鏡）

同時輸入三張 `1024×1024` 參考圖，將草帽（`Ref 2`）與金框圓眼鏡（`Ref 3`）自然戴上亞洲女孩（`Ref 1`）的臉部與頭頂，完整保留人物神韻、針織毛衣與自然光影：

| Ref 1：亞洲女孩 (`1024×1024`) | Ref 2：編織草帽 (`1024×1024`) | Ref 3：金框眼鏡 (`1024×1024`) | 三圖合成結果 (`1024×1024`) |
| :---: | :---: | :---: | :---: |
| ![亞洲女孩參考圖](docs/gallery/08_compose3_girl.png) | ![草帽參考圖](docs/gallery/08_compose3_hat.png) | ![金框眼鏡參考圖](docs/gallery/08_compose3_glasses.png) | ![三圖合成結果](docs/gallery/08_compose3_result.png) |

### 4. LiteCa (`ICLR 2027`) 特徵快取實測對比 — Google Pixel 7 (`1024×1024`, OpenCL Mali-G710)

同組 `1024×1024`、`W16A16`、4-step、`Seed 777` 開關 **LiteCa** 對比（僅占 `<10 MB` Rank-1 AdaLN 快取），**`PSNR = 29.81 dB`**（`平均像素誤差 3.80 / 255`）：

| LiteCa 關閉 (`1024×1024`, DiT `181.6s`) | LiteCa 開啟 (`1024×1024`, DiT `164.3s`, `29.81 dB` PSNR) |
| :---: | :---: |
| ![LiteCa OFF 1024](docs/gallery/10_liteca_off_1024.png) | ![LiteCa ON 1024](docs/gallery/10_liteca_on_1024.png) |

### 5. 三機全後端 `1024×1024` 統一基準測試（GPU VAE + 非同步分層預取 + 持久 ThreadPool + 異質多引擎並聯）

以下所有數據皆以相同 Prompt、`Seed 42`、`4-step CFG-free`、`W16A16`（不改動現有 `W16A16 / W8A16` 模型）實機測得，整合以下核心加速：
- **分塊 GPU `im2col + GEMM` TAEF2 VAE**（單次 strip 上限 `24 MiB`，VAE 解碼快 **3.2×** 且 **4 GB RAM 手機全程 0 OOM**）
- **雙槽非同步分層預取 (`2-Slot Async RingStreamer`)**：背景執行緒預讀下一層權重並交錯釋放 Page Cache，隱藏磁碟 I/O
- **持久執行緒池 (`Dl2ThreadPool`)**：消除每次 `Conv2d` / `GEMM` / `Attention` 重複建立與銷毀執行緒的開銷
- **動態異質多引擎並聯 (`AUTO`)**：高通平台並聯 **QNN NPU + OpenCL GPU**，Mali / Tensor 平台並聯 **OpenCL GPU + NEON CPU**（EMA 動態切分比例）
- **QNN HTP NPU `BURST` 滿速 + `rpcmem` ION 零拷貝 (`MEMHANDLE`) + 精準形狀 HMX Graphs（同步支援 `W16A16` & `W8A16`）**：`W16A16` GEMM 飆破 **`1,034.6 GFLOPS`（1.03 TFLOPS、`0.66 ms`）**、`W8A16` 達 **`723.8 GFLOPS`（`0.94 ms`）**，比原本 QNN NPU 快 **8.1×**！

| 裝置（SoC / RAM） | Backend | **T2I `1024×1024`**（DiT / VAE / **Total**） | **藍線貓耳修圖 `1024×1024`**（DiT / **Total**） | 相比優化前加速 |
| :--- | :--- | :---: | :---: | :---: |
| **QCS8550** (SD 8 Gen 2 · 16 GB) | **OpenCL** (Adreno 740) | DiT `42.59s` · VAE `18.20s` · **`66.85s`（1m 07s）** | — | **`1.77×`**（`118.3s → 66.9s`） |
| **QCS8550** (SD 8 Gen 2 · 16 GB) | **QNN HTP NPU**（`BURST` + ION 零拷貝，`W16A16`） | DiT `48.68s` · VAE `16.90s` · **`68.53s`（1m 09s）** | DiT `83.31s` · **`120.57s`（2m 01s）** | **`2.05×`**（`247.2s → 120.6s`） |
| **QCS8550** (SD 8 Gen 2 · 16 GB) | **QNN HTP NPU**（`BURST` + ION 零拷貝，**`W8A16`**） | DiT `50.17s` · VAE `17.93s` · **`71.05s`（1m 11s）** | — | **`723.8 GFLOPS`**（`21.0×` CPU） |
| **QCS8550** (SD 8 Gen 2 · 16 GB) | **Hybrid AUTO** (QNN NPU + OpenCL) | DiT `53.43s` · VAE `17.17s` · **`73.49s`（1m 13s）** | DiT `93.75s` · **`133.62s`（2m 14s）** | **`1.71×`**（`227.9s → 133.6s`） |
| **Google Pixel 7** (Tensor G2 · 8 GB) | **Hybrid AUTO** (Mali-G710 UMA 零拷貝 + CPU) | DiT `115.65s` · VAE `33.95s` · **`154.50s`（2m 35s）** | DiT `278.92s` · **`367.06s`（6m 07s）** | **`1.98×`**（`306.5s → 154.5s`） |
| **Galaxy A22 5G** (MT6833 · **4 GB RAM**) | **Hybrid AUTO** (Mali-G57 UMA 零拷貝 + CPU) | DiT `206.57s` · VAE `77.84s` · **`296.83s`（4m 57s）** | *（`1024×1024` 全程 0 OOM）* | **`2.13×–2.38×`**（`631s/705s → 296.8s`） |

*（QCS8550 `256×1152×1152` GEMM：**QNN NPU `1,048.8 GF` (`W16A16`) / `717.1 GF` (`W8A16`)**、**OpenCL `250.9 GF` (`W16A16`) / `221.3 GF` (`W8A16`)**（含 `CL_PERF_HINT_HIGH_QCOM` 與無溢位 kernel）、**Vulkan `129.1 GF` / `95.1 GF`**、**CPU `46.1 GF` / `35.1 GF`**；Pixel 7 Mali-G710：**OpenCL `31.0 GF` / `33.9 GF`**、**Vulkan `30.5 GF` / `25.7 GF`**。4 GB RAM 的 Galaxy A22 5G 在 `512×512` `W8A16` 模式下峰值記憶體 `Peak PSS` 僅 **`527.5 MB`** — [柴犬實測圖](docs/gallery/12_mtk_4gb_shiba_512.png)、[MTK Benchmark 截圖](docs/screenshots/08_mtk_a22_benchmark.png)。）*

#### 同一張女生原圖 + 3 種不同手繪線條 → 3 張 `1024×1024` 實機修圖結果（QCS8550 QNN HTP NPU，各約 `120s`）

| 女生原圖（`1024×1024` · `70.3s`） | 畫貓耳線條 → 貓耳（`119.7s`） | 畫眼鏡線條 → 金框眼鏡（`120.3s`） | 畫帽子線條 → 編織草帽（`120.2s`） |
| :---: | :---: | :---: | :---: |
| ![女生原圖](docs/gallery/sketch3_base_girl.png) | ![貓耳線條輸入](docs/gallery/sketch3_1_catears_in.png) | ![眼鏡線條輸入](docs/gallery/sketch3_2_glasses_in.png) | ![帽子線條輸入](docs/gallery/sketch3_3_hat_in.png) |
| **QCS8550 QNN NPU 生成結果（`1024×1024`）** | ![貓耳生成結果](docs/gallery/sketch3_1_catears_out.png) | ![眼鏡生成結果](docs/gallery/sketch3_2_glasses_out.png) | ![帽子生成結果](docs/gallery/sketch3_3_hat_out.png) |

---

## Android App 功能 (`com.scsonic.dreamlite2`)

- **文生圖 (Text-to-Image)**：支援中英文 `Prompt`、**歷史 Prompt 清單快速選取**、內建與永久保存 **`Custom…` 自訂解析度**（32 倍數、單邊最高 `2048 px`）、`Steps`、預設隨機可自訂 `Seed`、`W16A16 / W8A16` DiT 精度切換、可開關 **LiteCa (`ICLR 2027`) Rank-1 AdaLN 特徵快取加速**（僅占 `<10 MB` RAM，4 步 DiT 約快 `1.25×`）與 `Backend` 選擇。
- **圖生圖與四圖參考 (Image-to-Image / Compose)**：提供 **4 組參考圖槽位 (`Ref 1`–`Ref 4`)**，生成結果可一鍵「送去編輯」。
- **互動照片編輯器 (`InteractiveEditCanvasView`)**：
  - **畫線模式 (Line Mode)**：純自由筆刷（8 色 + 粗細可調、復原／清空），線就是線，不會自動改動 `Prompt`。
  - **畫格子模式 (Box Mode)**：在照片上拉出彩色方框後，自動跳出對話框讓你輸入該顏色格子要做什麼，並自動將 `In the <color> box, ...` 補進 `Prompt`。
- **生成排程佇列 (Queue 分頁)**：可連續加入多個 T2I / I2I 生成任務，預設自動依序執行並支援 **暫停 / 繼續**；卡片精簡化並於右上角提供 **`⋯` 選單**（`Edit` / `儲存 PNG` / `刪除`），點擊已完成圖片可開啟 **全螢幕雙指縮放看圖介面**（輕點一下切換顯示／隱藏左上角 `← Back`）。
- **模型管理與下載介面**：支援從 HuggingFace (`evankuo/ASFT`) 斷點續傳下載 `W16A16` 與 `W8A16` 模型，並支援掃描本機目錄（方便離線或 `adb push` 測試）。
- **About 與 GEMM Benchmark**：即時硬體偵測、表格化 **GEMM Benchmark**（CPU / OpenCL / Vulkan / NPU 實測 `W16A16` 與 `W8A16` 速度與誤差）、ASFT 4GB 手機 Streaming 說明與連結授權列表。

### Google Pixel 7 實機 App 截圖

| 圖生圖 / 四圖參考合成 | 互動畫線／畫格子編輯器 | Queue 佇列與右上角 `⋯` 選單 |
| :---: | :---: | :---: |
| ![圖生圖與四圖參考](docs/screenshots/01_edit_i2i_screen.png) | ![互動畫格子編輯器](docs/screenshots/02_edit_canvas_box.png) | ![Queue 分頁](docs/screenshots/03_queue_screen.png) |

| 全螢幕雙指縮放看圖介面 | GEMM Benchmark (`W16A16` / `W8A16`) | ASFT 模型下載管理 |
| :---: | :---: | :---: |
| ![全螢幕看圖](docs/screenshots/04_fullscreen_viewer.png) | ![GEMM Benchmark](docs/screenshots/05_about_benchmark.png) | ![模型管理介面](docs/screenshots/06_models_screen.png) |

---

## 建置與轉檔指令

### 1. 轉換模型為 `.asft`
```bash
python3 converter/convert_dreamlite2_to_asft.py \
  --qwen35-gguf models_src/Qwen3.5-0.8B-Q8_0.gguf \
  --dit-st models_src/dreamlite2_mobile_dit.safetensors \
  --vae-st models_src/dreamlite2_mobile_vae.safetensors \
  --out-dir models_asft
```

### 2. 編譯 Android APK 並透過 ADB 推入模型實測
```bash
./gradlew :app:assembleDebug
./scripts/push_models.sh
```

---

## 授權與致謝 (Licenses)
- **DreamLite2**：ByteDance (`CC-BY-NC-4.0`) — [專案首頁](https://echrao.github.io/DreamLite2/) | [Hugging Face (`ByteDance/DreamLite2`)](https://huggingface.co/ByteDance/DreamLite2)
- **Qwen3.5-0.8B**：Alibaba Qwen Team (`Apache-2.0`)
- **TAEF2 / TAESD**：Ollin Boer Bohan (`MIT`)
- **ASFT 容器與 Android 引擎**：`com.scsonic.dreamlite2` (`Apache-2.0`) — [ASFT 模型庫 (`evankuo/ASFT`)](https://huggingface.co/evankuo/ASFT/tree/main)
