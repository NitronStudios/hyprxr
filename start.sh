#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Auto-enable ultra-low-latency USB tunnel whenever Moto G54 is plugged in via ADB
if command -v adb >/dev/null && adb get-state >/dev/null 2>&1; then
  adb reverse tcp:8443 tcp:8443 >/dev/null 2>&1 || true
  adb reverse tcp:8080 tcp:8080 >/dev/null 2>&1 || true
  echo "  [USB] adb reverse active -> open https://localhost:8443 on phone Chrome!"
fi

if [ ! -x target/release/hyprxr ]; then
  echo "Building HyprXR (release mode)..."
  cargo build --release
fi

exec ./target/release/hyprxr
