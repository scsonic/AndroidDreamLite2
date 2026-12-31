# Privacy Policy — DreamLite2 ASFT (`com.scsonic.dreamlite2`)

**Effective Date:** December 31, 2026  
**Developer:** scsonic (`https://github.com/scsonic/AndroidDreamLite2`)  
**Package Name:** `com.scsonic.dreamlite2`

---

## English

### 1. 100% On-Device Edge Computing — No Data Collection
**DreamLite2 ASFT** is designed exclusively for **offline, on-device Android Edge AI computing**.
- All Text-to-Image, Image-to-Image, Multi-Image Compose, Sketch/Box photo editing, and GEMM Benchmarks run **100% locally on your device** (CPU / GPU / Qualcomm NPU).
- **We do not collect, store, transmit, sell, or share any personal data, prompts, reference photos, generated images, device identifiers, analytics, or crash telemetry.**
- The app has **no user accounts, no login, no ads, and no third-party analytics or tracking SDKs**.

### 2. Permissions Used
- **Internet (`INTERNET`)**: Used **only** when you explicitly tap **"Download ASFT Models"** to fetch open-weight `.asft` model files from Hugging Face (`https://huggingface.co/evankuo/ASFT`) or when you tap an external link in the About tab. Your prompts and images are never sent over the internet.
- **Photos / Media Access (`READ_MEDIA_IMAGES` / Android Photo Picker)**: Used **only** when you explicitly select reference photos for Image-to-Image or Multi-Image Compose, or when you save a generated PNG to your device's Gallery (`Pictures/DreamLite2`).

### 3. Local Storage & Data Deletion
- Downloaded ASFT model files, Queue history (`queue_history.json`), and temporary reference/output images are stored strictly on your device in the app's private storage (`/Android/data/com.scsonic.dreamlite2/files/`).
- You can delete individual Queue items, clear finished Queue history, or delete all downloaded models directly inside the app at any time. Uninstalling the app removes all app-private files.

### 4. Third-Party Links & Model Hosts
When you choose to download model weights from Hugging Face (`huggingface.co`) or open external links (GitHub, Hugging Face), those third-party services operate under their own privacy policies.

### 5. Children's Privacy
This app does not knowingly collect any personal information from anyone, including children under the age of 13.

### 6. Changes to This Policy & Contact
Any updates to this Privacy Policy will be posted on this page with an updated effective date.  
If you have questions or privacy inquiries, please open an issue on GitHub:  
**https://github.com/scsonic/AndroidDreamLite2/issues**

---

## 繁體中文（隱私權政策）

### 1. 100% 裝置端 Edge 邊緣運算，不蒐集任何個人資料
**DreamLite2 ASFT**（套件名稱：`com.scsonic.dreamlite2`）是一款專注於 **Android Edge 邊緣運算、完全離線執行** 的 AI 生圖與修圖應用程式。
- 所有文生圖、圖生圖、四圖參考合成、畫線／畫格子修圖與 GEMM Benchmark 皆 **100% 在您的手機本機端完成運算**（CPU / GPU / Qualcomm NPU）。
- **本應用程式不會蒐集、上傳、儲存、販售或分享任何個人資料、Prompt 文字、參考照片、生成圖片、裝置識別碼或使用行為分析數據。**
- 本應用程式 **無需註冊帳號、無廣告、亦未整合任何第三方追蹤或分析 SDK**。

### 2. 權限使用說明
- **網際網路（`INTERNET`）**：**僅在**您主動點擊「下載 ASFT 模型」從 Hugging Face（`https://huggingface.co/evankuo/ASFT`）下載模型權重檔案，或點擊 About 頁面外部連結時使用。您的輸入文字與圖片絕不會上傳至任何伺服器。
- **相片與媒體存取（`READ_MEDIA_IMAGES` / 系統相片選擇器）**：**僅在**您主動挑選參考圖進行修圖／多圖合成，或手動點擊「儲存 PNG」將生成圖片存至手機相簿（`Pictures/DreamLite2`）時使用。

### 3. 本機儲存與資料刪除
- 下載的 ASFT 模型檔案、Queue 歷史紀錄與暫存圖片皆僅存放於您手機的應用程式私有目錄（`/Android/data/com.scsonic.dreamlite2/files/`）。
- 您可隨時於 App 內刪除單筆 Queue 紀錄、清除已完成紀錄或刪除本機模型檔案；解除安裝 App 時，系統亦會清除上述私有資料。

### 4. 第三方服務連結
當您主動下載託管於 Hugging Face 的模型檔案，或點擊前往 GitHub / Hugging Face 等外部網站時，該第三方網站將依其各自之隱私權政策運作。

### 5. 聯絡方式
如對本隱私權政策有任何疑問，請透過 GitHub Issues 聯繫我們：  
**https://github.com/scsonic/AndroidDreamLite2/issues**
