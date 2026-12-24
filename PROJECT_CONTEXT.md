# HyprXR — Shared Project Context

Complete context for continuing development or setting up HyprXR on Windows (or Linux) without losing any prior debugging history or architecture decisions.

## 1. Goal & Target Hardware
- **Goal:** Use an Android phone inside a budget ₹600 Google Cardboard / VR Box headset (with front camera cutout) as a **USB or wireless VR/XR spatial desktop** connected to a Linux or Windows PC, with real-time hand tracking and 3D virtual worlds.
- **Tested Host Hardware:** Laptop with **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`h264_nvenc` + CUDA + cuDNN 9), `1920x1080@144Hz` panel (scale `1.25` on Hyprland).
- **Tested Phone Hardware:** **Motorola Moto G54 5G** (Android 15, `1080x2400` @ `405.1 dpi` -> **`150.5 mm` physical landscape width**, 120Hz-capable screen, real hardware **ST `lsm6dso` 200Hz Gyroscope + Accelerometer**, ARCore installed, 2 rear cameras, Chrome/Brave/Firefox).
- **Primary Language Requirement:** Entire backend is written in **Rust** (`edition = "2024"`). Frontend is zero-build-step HTML/CSS/WebGL JS served directly by the Rust binary.

## 2. Architecture Overview
```
PC (Rust binary: hyprxr)
├── HTTPS server (0.0.0.0:8443, self-signed EC/RSA cert via rcgen, auto-regenerated per LAN IP)
│   └── Serves web/ (index.html, xr.js, style.css, offline MediaPipe WASM) + models/
├── HTTP PC Control Panel (127.0.0.1:8080 -> /control.html)
│   └── Live calibration sync while wearing the headset + dual-hand skeleton debug canvas
├── Desktop Capture (src/capture.rs)
│   ├── Linux: Pure-Rust Wayland zwlr_screencopy_manager_v1 + memfd shm (cursor painted)
│   └── Windows: Pure Win32 GDI BitBlt + GetDIBits (top-down BGRA) + GetCursorInfo/DrawIconEx
├── Video Streamer (src/stream.rs)
│   ├── Primary: ffmpeg h264_nvenc (1920x1080@60, preset p4, tune ull, zerolatency, VBR -cq 19, GOP 30)
│   └── Fallback: Pure-Rust jpeg-encoder MJPEG
├── Input & Window Manager Bridge (src/hyprland.rs, src/input.rs)
│   ├── Linux: Hyprland 0.57+ Lua Unix socket IPC + evdev /dev/uinput virtual pointer
│   └── Windows: EnumDisplayMonitors, SetCursorPos, mouse_event (18ms hold), MoveWindow, CTRL+WIN+L/R
├── Hand Gesture State Machine (src/hands.rs)
│   └── 1€ adaptive smoothing, palm-scale-invariant pinch hysteresis, single & dual-hand gestures
└── 3D Room Reconstruction Engine (src/world_render.rs)
    └── ort 2.0.0-rc.15 (CUDA -> CPU fallback) running Depth Anything V2 Small FP16 (308x224)
        -> back-projects pixels through head quaternion into persistent 360° neighbor-culled voxels
```

### Binary WebSocket Protocol (`/ws/xr`)
| Type | Direction | Format |
|---|---|---|
| `0x01` | PC -> Phone | `[type(1), flags(1: bit0=key), mon_idx(1), codec(1: 1=h264, 2=mjpeg), w(u16 LE), h(u16 LE), seq(u32 LE), payload]` |
| `0x02` | Phone -> PC | `[type(1), qx(f32 LE), qy(f32 LE), qz(f32 LE), qw(f32 LE), camera_jpeg_bytes]` |
| `0x04` | PC -> Phone | `[type(1), flags(1), voxel_mm(u16 LE), count(u32 LE), count * (ix:i16, iy:i16, iz:i16, r:u8, g:u8, b:u8, face_mask:u8)]` |

JSON messages handle config sync (`config_patch`), head telemetry (`head`), hand landmarks (`hand` / `hand_lost`), gaze (`gaze`), clicks/scroll, monitor management (`create_headless` / `remove_headless`), `recenter`, and `clear_world`.

## 3. Critical Fixes Already Solved (Do Not Regress!)
1. **Stereo Double Vision on 20:9 Phones:**
   - Default `0.25`/`0.75` eye centers sit `75.2 mm` apart on a `150.5 mm` wide phone, forcing wall-eye divergence.
   - Solved with `eye_sep_mm` (default `61.0 mm`), `phone_width_mm` (`150.5 mm`), `lens_center_x/y`, and a `Fusion Crosshair` toggle in the distortion shader (`distProg`).
2. **10–20 Second Video Delay:**
   - Root cause was MediaPipe `delegate: "GPU"` stalling Moto G54's WebGL render thread down to `~12 FPS` while the server sent `~60 FPS`.
   - Solved by decoupling MediaPipe into a throttled `setTimeout` loop on a `224x168` canvas using `delegate: "CPU"`, shrinking server `out_tx` queue to `4` with drop-until-next-IDR recovery (`GOP = 30`), adding `decodeQueueSize > 1` IDR skip on client, and sending `0x04` 3D voxel snapshots over a separate `watch` channel so they never stall H.264 keyframes.
3. **Pixelated Text:**
   - Upgraded from `1280x720` `preset p1` CBR `5.5 Mbps` to full native `1920x1080@60` `preset p4` VBR `-cq 19`, disabled `chromatic_aberration` by default, enabled WebGL anisotropic filtering, and enlarged virtual screen (`screen_width: 2.60 m` @ `1.50 m`).
4. **Head Tracking Drift / Lag:**
   - Upgraded from Euler `deviceorientation` to W3C **`RelativeOrientationSensor` (60 Hz hardware quaternion, zero gimbal lock)** with `deviceorientation` fallback and `head_track_gain` slider (`1.0x` default).
5. **Hyprland 0.57+ Cursor Move Bug:**
   - Legacy `dispatch movecursor X Y` fails on Hyprland 0.57.2 (Lua IPC). Fixed to `dispatch hl.dsp.cursor.move({x=X, y=Y})`. Also uses `hl.dsp.focus({workspace="r+1"})` and `hl.dsp.window.float({action="toggle"})`.
6. **Left-Click Detection at Low Hand FPS (~3 FPS):**
   - Raised drag promotion from `260 ms` to **`650 ms` AND `moved > 0.032`**, raised `on_lost` timeout from `260 ms` to **`750 ms`** (completing pending tap clicks on brief dropouts), set default `pinch_threshold: 0.48`, added `18 ms` press-release hold + `REL_X`/`REL_Y` on `uinput`, and added live `pinch_ratio` to the in-VR gesture badge.
7. **3D Virtual Worlds (Not 2D Camera Filters):**
   - Replaced 2D edge/neon camera filters with true 360° world-space 3D modes:
     - `room_3d`: persistent neighbor-culled 3D voxel room fused from rear camera + Depth Anything V2 CUDA + head quaternion.
     - `blocks_3d`: chunky sunlit Minecraft/MagicaVoxel-style 3D blocks from the room scan.
     - `studio_3d` / `space_3d`: zero-camera procedural 3D VR environments at 60 FPS.
8. **USB Tunnel Mode:**
   - `start.sh` and `start.bat` auto-run `adb reverse tcp:8443 tcp:8443` and `tcp:8080 tcp:8080` so phone Chrome opens **`https://localhost:8443`** over USB with minimal latency.

## 4. Current Gesture Mapping
- **Single-hand:**
  - Index / Open hand -> move real OS cursor + stereo 3D virtual cursor + laser ray
  - Thumb + Index pinch tap -> Left Click (2 quick taps within `650 ms` -> Double Click; hold >`650 ms` + move -> Left Drag)
  - Thumb + Middle pinch -> Right Click (edge-triggered, `480 ms` cooldown)
  - Thumb + Ring pinch -> Middle Click (`520 ms` cooldown)
  - Peace sign -> smooth 2D scroll (`REL_WHEEL` / `REL_HWHEEL`)
  - Closed fist (hold >`120 ms` & drag) -> Move/Swap active desktop window (`SUPER + BTN_LEFT` on Linux; `MoveWindow` on Windows)
- **Dual-hand** (when `dual_hands: true` and `input_mode == "hands"`):
  - Both hands Thumb + Index pinch -> **Move / Reposition** active desktop window (*window resize was intentionally removed per user request*)
  - Both hands Peace signs (hold `350 ms`) -> Toggle Float/Tile (Linux) or Maximize/Restore (Windows)
  - Both fists swipe Left/Right -> Switch Workspace / Virtual Desktop
  - Both open palms steady hold (`1.1s`) -> Recenter XR view

*(All desktop-mutating gestures are gated behind `input_mode == "hands"`.)*

## 5. Offline Bundled Assets
- `models/hand_landmarker.task` (7.5 MB) — MediaPipe HandLandmarker model
- `models/depth_anything_v2_small_fp16.onnx` (48 MB) — Depth Anything V2 Small FP16 (`pixel_values` f32 `[1,3,224,308]` -> `predicted_depth` f32 `[1,224,308]`, multiples of 14)
- `web/vendor/mediapipe/` — offline JS/WASM runtime (no internet needed on phone hotspot or USB)

## 6. Verification Status & Known Caveats
- **Verified on Linux (Arch + Hyprland 0.57.2 + RTX 3050):**
  - `cargo build --release` passes (`0` errors; 2 harmless warnings: unused `anyhow::Result` import in `src/hyprland.rs` and unused `scanning` field in `src/world_render.rs`).
  - Live tested: TLS cert generation, `1920x1080@60` `h264_nvenc` Annex-B stream + MJPEG fallback, Hyprland Lua cursor move, all single/dual-hand gestures + 420ms slow-pinch left click, `ort` CUDA Depth Anything V2 (`~13–32 ms`/frame after ~4.4s warmup), and 360° 3D voxel room fusion (`999 -> 2972` voxels, clear -> `0`).
  - JS syntax checked (`node --check web/xr.js` and inline script in `web/control.html`).
- **Windows (Pending First Native Build):**
  - `#[cfg(target_os = "windows")]` backends (`capture.rs`, `hyprland.rs`, `input.rs`) and `start.bat` were authored on Linux without mingw cross-compilation. Symbols/constants were checked against `windows-sys = "0.101.0"`, but the first native `cargo build --release` on Windows should be verified and any small type/import tweaks fixed.
  - Note: Virtual headless monitors (`create_headless` / `remove_headless`) are Linux/Hyprland-only unless a Windows virtual display driver (e.g. `IddSampleDriver`) is installed.
- **Roblox VR Note:**
  - HyprXR runs Roblox on a giant floating curved screen (desktop streaming). Playing **true 360° Roblox VR** on Windows requires SteamVR/OpenXR via ALVR+PhoneVR (free) or iVRy.
