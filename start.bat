@echo off
setlocal
cd /d "%~dp0"

where adb >nul 2>nul
if %errorlevel%==0 (
  adb get-state >nul 2>nul
  if %errorlevel%==0 (
    adb reverse tcp:8443 tcp:8443 >nul 2>nul
    adb reverse tcp:8080 tcp:8080 >nul 2>nul
    echo   [USB] adb reverse active -> open https://localhost:8443 on phone Chrome!
  )
)

where ffmpeg >nul 2>nul
if %errorlevel% neq 0 (
  echo   [NOTE] ffmpeg not found in PATH. H.264 NVENC needs ffmpeg; MJPEG fallback still works!
)

if not exist "target\release\hyprxr.exe" (
  echo Building HyprXR ^(Windows release mode^)...
  cargo build --release || exit /b 1
)

target\release\hyprxr.exe
