# AndroidDreamLite2 — On-Device DreamLite2 with ASFT Layer-Streaming

**[繁體中文 README (Traditional Chinese)](README_ZH.md)**

On-device **Text-to-Image**, **Image-to-Image**, **Multi-Image Compose (up to 4 references)**, and **Interactive Sketch / Colored-Box Photo Editing** for Android (`com.scsonic.dreamlite2`), powered by **ByteDance DreamLite2-mobile (0.39B Hybrid DiT)**, **Qwen3.5-0.8B (W8A16)**, and **TAEF2 Tiny VAE (FP16)** in the **ASFT (`.asft`) layer-streaming format**.

---

## Why ASFT (`.asft`)? — Solving Mobile RAM Limits via Layer-by-Layer Streaming

Mobile smartphones have strict per-process RAM budgets enforced by Android's LMKD (Low Memory Killer). Loading a full diffusion pipeline (Text Encoder + Hybrid DiT + VAE + high-res activations) all at once into RAM causes out-of-memory (OOM) crashes on many devices.

**ASFT (Android-Optimized Streaming Format for Tensors)** is designed specifically to solve RAM exhaustion through **layer-by-layer streaming**:
- **4KB Page-Aligned Per-Layer Blobs**: Each transformer layer in both the **Qwen3.5-0.8B Text Encoder** (24 layers) and **DreamLite2 Hybrid DiT** (20 layers, ~33 MiB/layer) is packed into a contiguous 4KB-aligned blob.
- **Stream & Evict (`pread` + `posix_fadvise`)**: At runtime, the C++ engine reads **only 1 layer at a time** from UFS storage into a single reusable buffer, computes the layer, and immediately evicts the OS page cache (`POSIX_FADV_DONTNEED`). Peak resident RAM stays strictly bounded instead of growing with total model size.
- **Zero-RAM Embedding Lookup**: Qwen3.5's `embed_tokens` table (`248,320 × 1024`) is stored row-wise in Q8_0 (1,088 bytes/token) and looked up directly from disk via `pread()` only for the active prompt tokens—never mapped into RAM.

---

## Model Architecture & Quantization

| Component | Architecture | Precision | ASFT File | Size | Peak Streaming RAM |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Text Encoder** | Qwen3.5-0.8B Text-Only (18 GatedDeltaNet + 6 Full Attn, Vision Tower stripped) | **W8A16 (`Q8_0`)** | `qwen3.5-0.8b-q8.asft` | 763.9 MiB | ~40–60 MiB |
| **DiT Backbone (W16A16)** | DreamLite2-mobile 0.39B Hybrid DiT (2 Full + 16 RoPE Linear + 2 Full, 4-step CFG-free) | **W16A16 (`FP16`)** | `dreamlite2-mobile-fp16.asft` | 739.7 MiB | ~120–180 MiB |
| **DiT Backbone (W8A16)** | DreamLite2-mobile 0.39B Hybrid DiT (quantized weights for lower storage & faster streaming) | **W8A16 (`Q8_0`)** | `dreamlite2-mobile-q8.asft` | 431.2 MiB | ~70–110 MiB |
| **VAE** | TAEF2 Tiny VAE (32-ch latent, 8× spatial scale) | **FP16** | `taef2-fp16.asft` | 5.1 MiB | ~30 MiB |
| **Tokenizer** | Qwen2 / Qwen3.5 Byte-Level BPE | — | `tokenizer.json` | 12.2 MiB | ~15 MiB |

Pre-converted ASFT weights host: [huggingface.co/evankuo/ASFT](https://huggingface.co/evankuo/ASFT/tree/main)

---

## Multi-Backend Hardware Acceleration

One single `.asft` model set natively runs across all 4 compute backends (selectable in-app or via `Auto` detection):
- **Qualcomm NPU (`QNN HTP` / Hexagon V73+)**: Compiles reusable HMX FP16 tiled `MatMul` graphs (`K={1152, 2880}`) dynamically via `libQnnHtp.so`.
- **GPU — OpenCL (`Adreno / Mali`)**: Native FP16 (`cl_khr_fp16`) & W8A16 GEMM compute kernels.
- **GPU — Vulkan 1.3 Compute**: Compiled SPIR-V (`GL_EXT_shader_16bit_storage`) W16A16 & W8A16 compute shaders.
- **CPU (`ARM64 NEON + FP16`)**: Multi-threaded `vfmaq_f32` / `vcvt_f32_f16` fallback & small-tensor ops.

---

## Verified Qualcomm QCS8550 (Snapdragon 8 Gen 2) Showcase

All images below were generated **100% on-device** on a **Qualcomm QCS8550 (`Aida3` / `kalama`)** using 4-step CFG-free inference:

### 1. Text-to-Image across NPU, OpenCL, and Vulkan

| Qualcomm QNN HTP NPU (512×512, `32.5s`) | OpenCL Adreno 740 (768×768, `103.0s`) | Vulkan 1.3 Adreno 740 (640×480, `62.5s`) |
| :---: | :---: | :---: |
| ![Tokyo Portrait NPU](docs/gallery/01_t2i_npu_tokyo.png) | ![Japanese Castle OpenCL](docs/gallery/02_t2i_opencl_castle.png) | ![Ramen Shop Vulkan](docs/gallery/03_t2i_vulkan_ramen.png) |

### 2. Image-to-Image, Multi-Color Box Edit, Line Sketch Edit & Multi-Image Compose (QNN HTP NPU)

| Mode | Input Annotation / Reference | On-Device Result (4-step QNN NPU) |
| :--- | :---: | :---: |
| **I2I Style Edit** (`53.3s`)<br>*"Transform into vibrant Japanese anime cel-shaded illustration"* | ![Input](docs/gallery/01_t2i_npu_tokyo.png) | ![Anime Edit](docs/gallery/04_i2i_anime_edit.png) |
| **Multi-Color Box Mode** (`54.1s`)<br>*"In the red box, add gold-rimmed sunglasses. In the green box, change clothing to bright emerald green bomber jacket."* | ![Box Input](docs/gallery/05_box_input.png) | ![Box Result](docs/gallery/05_box_edit_result.png) |
| **Line / Sketch Mode** (`53.6s`)<br>*"Generate a realistic cute black fluffy cat-ears headband following the blue drawn sketch."* | ![Sketch Input](docs/gallery/06_sketch_input.png) | ![Sketch Result](docs/gallery/06_sketch_edit_result.png) |
| **Multi-Image Compose** (`73.2s`)<br>*"Place the woman from image 1 sitting happily inside the ramen shop from image 2, eating ramen."* | Ref 1 (`01`) + Ref 2 (`03`) | ![Compose Result](docs/gallery/07_compose_2ref.png) |

### 3. 1024×1024 3-Reference Multi-Image Compose (Asian Girl + Straw Hat + Round Glasses)

Composing 3 separate `1024×1024` reference images — placing the woven straw hat (`Ref 2`) and gold-rimmed round glasses (`Ref 3`) naturally onto the Asian woman (`Ref 1`) while preserving identity, sweater, and lighting:

| Ref 1: Asian Girl (`1024×1024`) | Ref 2: Straw Hat (`1024×1024`) | Ref 3: Round Glasses (`1024×1024`) | Composed Output (`1024×1024`) |
| :---: | :---: | :---: | :---: |
| ![Asian Girl Ref](docs/gallery/08_compose3_girl.png) | ![Straw Hat Ref](docs/gallery/08_compose3_hat.png) | ![Round Glasses Ref](docs/gallery/08_compose3_glasses.png) | ![3-Ref Compose Result](docs/gallery/08_compose3_result.png) |

### 4. LiteCa (`ICLR 2027`) Feature Caching Comparison on Google Pixel 7 (`1024×1024`, OpenCL Mali-G710)

Comparing 4-step `W16A16` generation with **LiteCa OFF** vs **LiteCa ON** (`Seed 777`, `<10 MB` rank-1 AdaLN cache) — **`PSNR = 29.81 dB`** (`MeanAbsDiff = 3.80 / 255`):

| LiteCa OFF (`1024×1024`, DiT `181.6s`) | LiteCa ON (`1024×1024`, DiT `164.3s`, `29.81 dB` PSNR) |
| :---: | :---: |
| ![LiteCa OFF 1024](docs/gallery/10_liteca_off_1024.png) | ![LiteCa ON 1024](docs/gallery/10_liteca_on_1024.png) |

### 4. Additional Timed T2I & Edit Image Runs + GEMM Benchmark on QCS8550 (`a8a03486`)

| Example | Backend & Resolution | Exact Stage Timings (4-step) | Result |
| :--- | :--- | :--- | :---: |
| **T2I: White Cat Astronaut** | Qualcomm QNN HTP NPU<br>`512×512` (W16A16) | **Total `33.68s`**<br>TE `5.00s` · DiT `20.79s` · VAE `7.88s` | ![Cat Astronaut NPU](docs/gallery/09_qcs8550_t2i_cat_npu.png) |
| **Edit Image (I2I): Watercolor Style** | Qualcomm QNN HTP NPU<br>`512×512` (W16A16) | **Total `53.16s`**<br>TE `5.88s` · VAE_enc `7.27s` · DiT `32.09s` · VAE_dec `7.92s` | ![Watercolor Edit NPU](docs/gallery/10_qcs8550_edit_watercolor_npu.png) |
| **T2I: Autumn Mountain Tea House** | Vulkan 1.3 Adreno 740<br>`1024×1024` (W16A16) | **Total `203.27s`**<br>TE `5.10s` · DiT `140.28s` · VAE `57.87s` | ![Tea House 1024 Vulkan](docs/gallery/11_qcs8550_t2i_1024_vulkan.png) |

**In-App Stabilized GEMM Benchmark (`256×1152×1152`, 3 warmup + 15 runs, trimmed mean of fastest 80%) on QCS8550 (`a8a03486`)** — fastest: **Vulkan W8A16 `13.72 ms` (`49.5 GFLOPS`, `1.61×`, `err=0.0000`)**:

![QCS8550 GEMM Benchmark](docs/screenshots/07_qcs8550_benchmark.png)

---

## Android App Features (`com.scsonic.dreamlite2`)

- **Text-to-Image (T2I)**: Prompt input with **Prompt History** quick-picker (re-use any previous prompt from your Queue), resolution buckets (`512×512` up to `2048×256` via persistent `Custom…` dialog), Steps, Random-by-default Seed, DiT Precision (`W16A16` / `W8A16`), optional **LiteCa (`ICLR 2027`) Rank-1 AdaLN Feature Caching** checkbox (`~1.25×` faster DiT on 4 steps with `<10 MB` cache), and Backend selector (`Auto` / `CPU` / `OpenCL` / `Vulkan` / `Qualcomm NPU`).
- **Image-to-Image & 4-Reference Compose**: Up to **4 reference image slots** (`Ref 1`–`Ref 4`) with one-tap "Send to Edit" from generated outputs.
- **Interactive Photo Editor (`InteractiveEditCanvasView`)**:
  - **Line Mode**: Freehand sketch strokes with 8 colors and adjustable stroke width (lines stay purely visual without altering your prompt).
  - **Box Mode**: Drag colored bounding boxes on the photo—automatically prompts you for what each colored box should do and appends `In the <color> box, ...` directly into the `Prompt`.
- **Generation Queue Tab**: Enqueue multiple T2I/I2I jobs back-to-back, auto-run or **Pause/Resume** execution, compact cards with top-right **`⋯` More menu** (`Edit` / `Save PNG` / `Delete`), and tap any completed image to open the **Full-Screen Pinch-Zoom Viewer** (with single-tap toggleable top-left `← Back` bar).
- **ASFT Model Manager**: Resumable HuggingFace downloader (`evankuo/ASFT`) for both `W16A16` and `W8A16` DiT weights + local directory scanning for offline / `adb push` testing.
- **About & GEMM Benchmark**: Live hardware capability probe, structured **GEMM Benchmark** table (`W16A16` & `W8A16` across CPU / OpenCL / Vulkan / NPU), ASFT 4GB streaming overview, and unified Links & Licenses.

### Real-Device App Screenshots (Google Pixel 7)

| Edit Image / 4-Ref Compose | Interactive Box & Line Editor | Generation Queue (`⋯` Menu) |
| :---: | :---: | :---: |
| ![Edit Image 4-Ref](docs/screenshots/01_edit_i2i_screen.png) | ![Interactive Box Editor](docs/screenshots/02_edit_canvas_box.png) | ![Queue Screen](docs/screenshots/03_queue_screen.png) |

| Full-Screen Pinch-Zoom Viewer | GEMM Benchmark (`W16A16` / `W8A16`) | ASFT Model Manager |
| :---: | :---: | :---: |
| ![Full-Screen Viewer](docs/screenshots/04_fullscreen_viewer.png) | ![GEMM Benchmark](docs/screenshots/05_about_benchmark.png) | ![Model Manager](docs/screenshots/06_models_screen.png) |

---

## Build & Model Conversion

### 1. Convert Weights to ASFT
```bash
python3 converter/convert_dreamlite2_to_asft.py \
  --qwen35-gguf models_src/Qwen3.5-0.8B-Q8_0.gguf \
  --dit-st models_src/dreamlite2_mobile_dit.safetensors \
  --vae-st models_src/dreamlite2_mobile_vae.safetensors \
  --out-dir models_asft
```

### 2. Build Android APK & Push Models via ADB
```bash
./gradlew :app:assembleDebug
./scripts/push_models.sh
```

---

## Licenses & Credits
- **DreamLite2**: ByteDance (`CC-BY-NC-4.0`) — [echrao.github.io/DreamLite2](https://echrao.github.io/DreamLite2/)
- **Qwen3.5-0.8B**: Alibaba Qwen Team (`Apache-2.0`)
- **TAEF2 / TAESD**: Ollin Boer Bohan (`MIT`)
- **ASFT Container & Android Engine**: `com.scsonic.dreamlite2` (`Apache-2.0`)
