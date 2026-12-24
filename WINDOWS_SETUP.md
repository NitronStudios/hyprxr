# HyprXR — Windows Setup Guide (for Antigravity / User)

This repo is already cross-platform (Linux Hyprland + Windows 10/11) and includes offline MediaPipe hand-tracking assets (`web/vendor/mediapipe/`, `models/hand_landmarker.task`) and the Depth Anything V2 Small FP16 model (`models/depth_anything_v2_small_fp16.onnx`).

## Steps to Set Up on Windows
1. Ensure prerequisites are installed:
   - **Rust toolchain (MSVC):** `rustup` / `cargo` (with Visual Studio Build Tools C++ workload)
   - **ffmpeg** in `PATH` (for RTX 3050 `h264_nvenc` hardware encoding; MJPEG fallback works without it)
   - **adb** (Android Platform Tools) in `PATH` if connecting phone via USB (`https://localhost:8443`)
   - *(Optional)* CUDA / cuDNN if running `ort` Depth Anything V2 on GPU; CPU fallback works automatically.
2. Build & run:
   ```bat
   cargo build --release
   ```
   - Fix any minor Windows `windows-sys` compile issues in `src/capture.rs`, `src/hyprland.rs`, or `src/input.rs` (these were authored on Linux without mingw cross-compilation).
   - Launch with `start.bat` (auto-runs `adb reverse tcp:8443 tcp:8443` and `tcp:8080 tcp:8080` when phone is plugged in via USB).
3. Firewall: allow inbound TCP port `8443` if connecting over Wi-Fi/hotspot instead of USB.
4. Open on phone Chrome/Brave:
   - USB: `https://localhost:8443`
   - Wi-Fi: `https://<PC-IP>:8443` (printed with QR code in terminal)
   - PC Control Panel: `http://127.0.0.1:8080`

## Note
- HyprXR streams your desktop into a VR/XR headset with hand tracking and 3D worlds.
- For **true 360° Roblox VR**, use **SteamVR + OpenXR** with **ALVR + PhoneVR** (free) or **iVRy**.
