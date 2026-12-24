# HyprXR

Cross-platform (**Linux + Windows**) wireless/USB VR/XR spatial desktop built in **Rust** for an Android phone inside a ₹600 VR headset (with front camera cutout).

## Features
- **100% Rust backend** (`axum`, `rustls`, `rcgen`, `ort` CUDA Depth Anything V2, `jpeg-encoder`)
  - **Linux (Arch + Hyprland):** `wayland-client` (`zwlr_screencopy_manager_v1`), `evdev` `/dev/uinput`, Hyprland Lua socket IPC, headless virtual monitors
  - **Windows (10/11):** Pure Win32 GDI `BitBlt` + cursor composite, `SetCursorPos`, `mouse_event`, `MoveWindow`, `CTRL+WIN+Left/Right` virtual desktops
- **Hardware-accelerated streaming** via NVIDIA **`h264_nvenc`** (1080p@60 VBR → Chrome WebCodecs) with pure-Rust **MJPEG fallback**
- **USB ultra-low-latency mode** via `adb reverse tcp:8443 tcp:8443` (`https://localhost:8443`)
- **True stereo SBS + Barrel Distortion + 20:9 Eye Separation (`eye_sep_mm`)** + Fusion Crosshair calibration
- **Real 3D Virtual Worlds:**
  - `Real Room 3D Scan` (`room_3d`): persistent 360° voxel room built on RTX 3050 CUDA via Depth Anything V2 + head quaternion
  - `3D Block World` (`blocks_3d`): sunlit Minecraft/MagicaVoxel-style blocks from your real room scan
  - `3D Virtual Studio` (`studio_3d`) & `3D Orbital Space Deck` (`space_3d`): zero-camera 60 FPS procedural VR environments
- **Offline MediaPipe Hand Tracking** (single & dual-hand gestures: cursor, left/double/right/middle click, drag, 2D scroll, window move, float/tile, workspace switch, dual-palm recenter)

## Quick Start — Linux
```bash
./start.sh
```
- USB: `https://localhost:8443` • Wi-Fi: `https://<IP>:8443` • PC Control: `http://127.0.0.1:8080`

## Quick Start — Windows
Requirements: [Rust toolchain](https://rustup.rs/) (MSVC), optional `ffmpeg` in `PATH` (for `h264_nvenc`), optional `adb` for USB tunnel, and Windows Firewall allow for port `8443` if using Wi-Fi.
```bat
start.bat
```
*(See [WINDOWS_SETUP.md](WINDOWS_SETUP.md) for Windows setup steps and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for full architecture, protocol, and debugging history.)*
*(Note: HyprXR is a spatial desktop / 3D XR app — playing true 360° **Roblox VR** on Windows still requires SteamVR/OpenXR via ALVR+PhoneVR or iVRy.)*
