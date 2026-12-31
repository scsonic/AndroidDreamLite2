# AndroidDreamLite2 — 基於 ASFT 分層 Streaming 的手機端 DreamLite2 引擎與 App

**[English README](README.md)**

專為 Android 打造的離線 **文生圖 (Text-to-Image)**、**圖生圖 (Image-to-Image)**、**四圖參考合成 (Multi-Image Compose)** 及 **互動畫線／畫格子快速修圖** App（`com.scsonic.dreamlite2`）。整合 **ByteDance DreamLite2-mobile (0.39B Hybrid DiT)**、**Qwen3.5-0.8B (W8A16)** 與 **TAEF2 Tiny VAE (FP16)**，並全部轉換為 **ASFT (`.asft`) 分層 Streaming 格式**。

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

### 4. QCS8550 (`a8a03486`) 最新實機計時範例與 GEMM Benchmark

| 範例 | Backend 與解析度 | 各階段實測耗時 (4-step) | 輸出結果 |
| :--- | :--- | :--- | :---: |
| **文生圖 (T2I)：太空白貓** | Qualcomm QNN HTP NPU<br>`512×512` (W16A16) | **Total `33.68s`**<br>TE `5.00s` · DiT `20.79s` · VAE `7.88s` | ![太空白貓 NPU](docs/gallery/09_qcs8550_t2i_cat_npu.png) |
| **修圖 (Edit Image)：吉卜力水彩風** | Qualcomm QNN HTP NPU<br>`512×512` (W16A16) | **Total `53.16s`**<br>TE `5.88s` · VAE_enc `7.27s` · DiT `32.09s` · VAE_dec `7.92s` | ![水彩風格修圖 NPU](docs/gallery/10_qcs8550_edit_watercolor_npu.png) |
| **文生圖 (T2I)：楓紅瀑布茶屋** | Vulkan 1.3 Adreno 740<br>`1024×1024` (W16A16) | **Total `203.27s`**<br>TE `5.10s` · DiT `140.28s` · VAE `57.87s` | ![茶屋 1024 Vulkan](docs/gallery/11_qcs8550_t2i_1024_vulkan.png) |

**QCS8550 (`a8a03486`) App 內建 GEMM Benchmark（`256×1152×1152`，3 次預熱 + 15 次實測取最快 80%）** — 最快為 **Vulkan W8A16 `13.72 ms`（`49.5 GFLOPS`、`1.61×`、`err=0.0000`）**：

![QCS8550 GEMM Benchmark](docs/screenshots/07_qcs8550_benchmark.png)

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
- **DreamLite2**：ByteDance (`CC-BY-NC-4.0`) — [echrao.github.io/DreamLite2](https://echrao.github.io/DreamLite2/)
- **Qwen3.5-0.8B**：Alibaba Qwen Team (`Apache-2.0`)
- **TAEF2 / TAESD**：Ollin Boer Bohan (`MIT`)
- **ASFT 容器與 Android 引擎**：`com.scsonic.dreamlite2` (`Apache-2.0`)
