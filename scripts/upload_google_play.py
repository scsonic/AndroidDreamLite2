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
    ap.add_argument("--aab", required=True, help="Signed release .aab path")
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

    # 1. Upload AAB bundle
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
            "shortDescription": "On-device AI image generation, sketch/box photo editing & 4-ref compose.",
            "fullDescription": (
                "DreamLite2 ASFT runs ByteDance DreamLite2-mobile (0.39B Hybrid DiT) + Qwen3.5-0.8B (W8A16) + TAEF2 VAE "
                "completely on-device using ASFT 4KB-aligned layer-by-layer streaming to prevent mobile RAM OOM.\n\n"
                "Features:\n"
                "- Text-to-Image (T2I) 4-step CFG-free generation\n"
                "- Image-to-Image & Multi-Image Compose (up to 4 reference images)\n"
                "- Interactive Sketch (Line Mode) & Colored Box Mode with auto color-box prompts\n"
                "- Generation Queue with auto-run, pause/resume, history & one-tap Edit restore\n"
                "- Multi-backend acceleration: CPU (ARM64 NEON), OpenCL, Vulkan 1.3 & Qualcomm QNN HTP NPU\n"
                "- Multilingual UI (English / Traditional Chinese / Simplified Chinese)"
            ),
        },
        "zh-TW": {
            "language": "zh-TW",
            "title": "DreamLite2 ASFT - 本機 AI 生圖修圖",
            "shortDescription": "手機離線 AI 文生圖、畫線／畫格子修圖與四圖合成，採 ASFT 分層 Streaming 省 RAM。",
            "fullDescription": (
                "DreamLite2 ASFT 在手機端離線執行 ByteDance DreamLite2-mobile (0.39B Hybrid DiT) + Qwen3.5-0.8B (W8A16) + TAEF2 VAE，"
                "採用 ASFT 4KB 對齊分層 Streaming 讀取技術，有效避免手機 RAM 不足閃退。\n\n"
                "主要功能：\n"
                "- 文生圖 (T2I) 4-step 快速出圖\n"
                "- 圖生圖與四圖參考合成 (Multi-Image Compose)\n"
                "- 互動畫線模式與彩色畫格子模式（自動補齊色框 Prompt）\n"
                "- 完整 Queue 佇列排程（自動運算、暫停／繼續、歷史紀錄與 Edit 帶回編輯）\n"
                "- 支援 CPU (ARM64 NEON)、OpenCL、Vulkan 與 Qualcomm QNN HTP NPU 硬體加速"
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
