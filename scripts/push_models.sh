#!/usr/bin/env bash
set -euo pipefail

ADB="${ADB:-$HOME/Library/Android/sdk/platform-tools/adb}"
DIR="$(cd "$(dirname "$0")/.." && pwd)"
PKG="com.scsonic.dreamlite2"
REMOTE_DIR="/sdcard/Android/data/${PKG}/files/models"

echo "=== Installing APK ==="
"$ADB" install -r "$DIR/app/build/outputs/apk/debug/app-debug.apk"

echo "=== Pushing ASFT models to $REMOTE_DIR ==="
"$ADB" shell "mkdir -p $REMOTE_DIR"
for f in tokenizer.json taef2-fp16.asft qwen3.5-0.8b-q8.asft dreamlite2-mobile-fp16.asft dreamlite2-mobile-q8.asft; do
    echo "Pushing $f ..."
    "$ADB" push "$DIR/models_asft/$f" "$REMOTE_DIR/$f"
done

echo "=== Done! Launching $PKG ==="
"$ADB" shell monkey -p "$PKG" -c android.intent.category.LAUNCHER 1
