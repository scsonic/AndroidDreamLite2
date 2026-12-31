#!/usr/bin/env python3
"""Upload signed AndroidDreamLite2 .aab + Play Store icon/featureGraphic/screenshots/listings via Google Play API."""
import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


def get_access_token(sa_path: str) -> str:
    sa = json.load(open(sa_path))
    b64u = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    now = int(time.time())
    hdr = b64u(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
    clm = b64u(json.dumps({
        "iss": sa["client_email"],
        "scope": "https://www.googleapis.com/auth/androidpublisher",
        "aud": sa["token_uri"],
        "iat": now,
        "exp": now + 3600,
    }).encode())
    msg = f"{hdr}.{clm}".encode()
    with tempfile.NamedTemporaryFile("w", delete=False) as kf:
        kf.write(sa["private_key"])
        kpath = kf.name
    try:
        sig = subprocess.check_output(["openssl", "dgst", "-sha256", "-sign", kpath], input=msg)
    finally:
        os.unlink(kpath)
    req = urllib.request.Request(
        sa["token_uri"],
        data=urllib.parse.urlencode({
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": f"{hdr}.{clm}.{b64u(sig)}",
        }).encode(),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=30).read())["access_token"]


def api_json(url: str, token: str, method: str = "GET", payload=None):
    data = json.dumps(payload).encode() if payload is not None else (b"{}" if method == "POST" else None)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def upload_image(package: str, edit_id: str, lang: str, image_type: str, png_path: str, token: str):
    raw = open(png_path, "rb").read()
    url = (
        f"https://androidpublisher.googleapis.com/upload/androidpublisher/v3/applications/"
        f"{package}/edits/{edit_id}/listings/{lang}/{image_type}?uploadType=media"
    )
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "image/png",
            "Content-Length": str(len(raw)),
        },
    )
    res = json.loads(urllib.request.urlopen(req, timeout=60).read())
    print(f"[Play] Uploaded {lang}/{image_type}: {os.path.basename(png_path)} (id={res.get('image', {}).get('id')})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Google Play service account JSON path")
    ap.add_argument("--aab", default="", help="Signed release .aab path (optional when updating listings only)")
    ap.add_argument("--listing-only", action="store_true", help="Only update store listings/graphics without uploading a new AAB")
    ap.add_argument("--package", default="com.scsonic.dreamlite2")
    ap.add_argument("--track", default="internal", choices=["internal", "alpha", "beta", "production"])
    ap.add_argument("--icon", help="512x512 PNG icon")
    ap.add_argument("--feature", help="1024x500 PNG feature graphic")
    ap.add_argument("--screenshots", nargs="*", default=[], help="Phone screenshot PNGs")
    ap.add_argument("--notes", default="Initial arm64-v8a release: DreamLite2-mobile 0.39B Hybrid DiT (W16A16) + Qwen3.5-0.8B (W8A16) + TAEF2 ASFT layer-streaming engine with CPU/OpenCL/Vulkan/Qualcomm NPU, Queue, 4-Ref Compose & Sketch/Box Editing.")
    args = ap.parse_args()

    token = get_access_token(args.json)
    base = f"https://androidpublisher.googleapis.com/androidpublisher/v3/applications/{args.package}"

    try:
        edit = api_json(f"{base}/edits", token, method="POST", payload={})
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", "ignore")
        print(f"[Play] Failed to create edit for {args.package} (HTTP {e.code}): {err}", file=sys.stderr)
        sys.exit(1)

    edit_id = edit["id"]
    print(f"[Play] Created edit {edit_id} for {args.package}", flush=True)

    # 1. Upload AAB bundle (unless --listing-only)
    vcode = None
    if not args.listing_only and args.aab:
        aab_bytes = open(args.aab, "rb").read()
        up_url = f"https://androidpublisher.googleapis.com/upload/androidpublisher/v3/applications/{args.package}/edits/{edit_id}/bundles?uploadType=media"
        up_req = urllib.request.Request(
            up_url,
            data=aab_bytes,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(aab_bytes)),
            },
        )
        try:
            bundle = json.loads(urllib.request.urlopen(up_req, timeout=180).read())
        except urllib.error.HTTPError as e:
            print(f"[Play] Bundle upload failed HTTP {e.code}: {e.read().decode('utf-8', 'ignore')}", file=sys.stderr)
            sys.exit(1)

        vcode = bundle["versionCode"]
        print(f"[Play] Uploaded bundle! versionCode={vcode}, sha256={bundle.get('sha256')}", flush=True)

    # 2. Update en-US & zh-TW store listings + graphics
    listings = {
        "en-US": {
            "language": "en-US",
            "title": "DreamLite2 ASFT - AI Studio",
            "shortDescription": "Offline AI image gen & local photo editor—even runs on 4GB RAM phones, 0 OOM!",
            "fullDescription": (
                "100% OFFLINE LOCAL AI PHOTO EDITING & GENERATION — EVEN ON 4 GB RAM PHONES!\n\n"
                "DreamLite2 ASFT runs ByteDance DreamLite2-mobile (0.39B Hybrid DiT) + Qwen3.5-0.8B (W8A16) + TAEF2 VAE "
                "completely on-device with zero cloud servers and zero privacy leaks. Powered by our ASFT 4KB-aligned "
                "layer-by-layer streaming engine (pread + page-cache eviction), even entry-level 4 GB RAM Android phones "
                "can smoothly run local AI photo editing and 1024x1024 image generation with zero OOM crashes (~527 MB Peak RAM at 512x512).\n\n"
                "Key Features:\n"
                "- Runs on 4 GB RAM Phones: Layer-by-layer ASFT streaming + chunked GPU VAE keeps peak memory ultra-low\n"
                "- 100% Offline Local Photo Editing: Edit photos privately on-device with zero internet required\n"
                "- Interactive Sketch (Line Mode) & Colored Box Mode: Draw colored boxes to auto-build targeted edit prompts\n"
                "- Multi-Image Compose: Combine up to 4 reference images (Ref 1-4) into one coherent scene\n"
                "- Fast 4-Step Text-to-Image (T2I): Choose W16A16 or compact W8A16 precision, plus custom resolutions up to 2048px\n"
                "- Generation Queue: Auto-run, pause/resume, prompt history, one-tap Edit restore & full-screen pinch-zoom viewer\n"
                "- Full Hardware Acceleration: Qualcomm QNN HTP NPU (up to 1.05 TFLOPS), OpenCL UMA Zero-Copy, Vulkan 1.3, Hybrid Multi-Engine AUTO & ARM64 NEON CPU\n"
                "- Multilingual UI (English / Traditional Chinese / Simplified Chinese)"
            ),
        },
        "zh-TW": {
            "language": "zh-TW",
            "title": "DreamLite2 ASFT - 本機 AI 生圖修圖",
            "shortDescription": "連 4GB RAM 手機也能跑的離線本機 AI 生圖與修圖！支援畫線／畫格子修圖與四圖合成。",
            "fullDescription": (
                "【連 4 GB RAM 手機也能流暢跑 100% 離線本機 AI 修圖與生圖！】\n\n"
                "DreamLite2 ASFT 專為 Android Edge 邊緣運算打造，全程免聯網、不上傳照片，在手機本機直接運行 "
                "ByteDance DreamLite2-mobile (0.39B Hybrid DiT) + Qwen3.5-0.8B (W8A16) + TAEF2 VAE。\n"
                "獨家採用 ASFT 4KB 對齊分層 Streaming 讀取與分塊 GPU VAE 技術，實測連入門 4 GB RAM 手機也能零閃退完成本機修圖與 1024×1024 高解析度生圖（512×512 峰值記憶體僅約 527 MB）！\n\n"
                "主要功能：\n"
                "- 4 GB RAM 手機也能跑本機修圖：ASFT 分層讀寫 + 即時釋放 Page Cache，徹底告別 OOM 閃退\n"
                "- 100% 離線本機運算：所有推論與照片編輯皆在裝置內完成，完全保護隱私\n"
                "- 互動畫線模式與彩色畫格子模式：框選局部區域自動補齊色框編輯 Prompt，快速精準修圖\n"
                "- 四圖參考合成 (Multi-Image Compose)：最多支援 4 張參考圖自由組合\n"
                "- 4-step 快速文生圖 (T2I)：可切換 W16A16 / 省空間 W8A16 模型，支援自訂解析度（最高 2048px）\n"
                "- 完整 Queue 佇列排程：連續送圖、暫停／繼續、歷史 Prompt 選單、一鍵 Edit 帶回與全螢幕雙指縮放看圖\n"
                "- 全方位硬體加速：支援 Qualcomm QNN HTP NPU（破 1 TFLOPS）、OpenCL UMA 零拷貝、Vulkan 1.3、異質多引擎 AUTO 並聯與 ARM64 NEON CPU"
            ),
        },
    }
    for lang, body in listings.items():
        try:
            api_json(f"{base}/edits/{edit_id}/listings/{lang}", token, method="PUT", payload=body)
            print(f"[Play] Updated listing {lang}", flush=True)
            if args.icon and os.path.exists(args.icon):
                upload_image(args.package, edit_id, lang, "icon", args.icon, token)
            if args.feature and os.path.exists(args.feature):
                upload_image(args.package, edit_id, lang, "featureGraphic", args.feature, token)
            if args.screenshots:
                try:
                    api_json(f"{base}/edits/{edit_id}/listings/{lang}/phoneScreenshots", token, method="DELETE")
                    print(f"[Play] Cleared old {lang}/phoneScreenshots", flush=True)
                except urllib.error.HTTPError:
                    pass
            for sc in args.screenshots:
                if os.path.exists(sc):
                    upload_image(args.package, edit_id, lang, "phoneScreenshots", sc, token)
        except urllib.error.HTTPError as e:
            print(f"[Play] Listing/asset warning for {lang} HTTP {e.code}: {e.read().decode('utf-8', 'ignore')}", file=sys.stderr)

    # 3. Assign track & commit
    if vcode is None:
        api_json(f"{base}/edits/{edit_id}:commit", token, method="POST", payload={})
        print(f"[Play] SUCCESS! Committed updated store listings (en-US & zh-TW)!")
        return

    def set_track(status: str):
        body = {
            "track": args.track,
            "releases": [{
                "name": f"v{vcode} (arm64-v8a)",
                "versionCodes": [str(vcode)],
                "status": status,
                "releaseNotes": [{"language": "en-US", "text": args.notes}],
            }],
        }
        return api_json(f"{base}/edits/{edit_id}/tracks/{args.track}", token, method="PUT", payload=body)

    final_status = "completed"
    try:
        set_track("completed")
        api_json(f"{base}/edits/{edit_id}:commit", token, method="POST", payload={})
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", "ignore")
        if "draft" in err_text.lower():
            print("[Play] App is in draft state on Play Console; switching release status to 'draft'...", flush=True)
            final_status = "draft"
            set_track("draft")
            api_json(f"{base}/edits/{edit_id}:commit", token, method="POST", payload={})
        else:
            print(f"[Play] Track/commit failed HTTP {e.code}: {err_text}", file=sys.stderr)
            sys.exit(2)

    print(f"[Play] SUCCESS! Committed versionCode={vcode} to track='{args.track}' (status='{final_status}')!")


if __name__ == "__main__":
    main()
