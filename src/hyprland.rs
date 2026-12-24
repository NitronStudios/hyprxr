use crate::state::MonitorInfo;
use anyhow::Result;

#[cfg(target_os = "linux")]
mod platform {
    use super::MonitorInfo;
    use anyhow::{anyhow, Context, Result};
    use serde::Deserialize;
    use std::path::PathBuf;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixStream;

    #[derive(Clone)]
    pub struct HyprlandIpc {
        socket_path: Option<PathBuf>,
    }

    #[derive(Deserialize)]
    struct RawMonitor {
        id: i64,
        name: String,
        width: i32,
        height: i32,
        x: i32,
        y: i32,
        scale: f64,
        #[serde(rename = "refreshRate")]
        refresh_rate: f64,
        focused: bool,
    }

    impl HyprlandIpc {
        pub fn discover() -> Self {
            let socket_path = std::env::var("HYPRLAND_INSTANCE_SIGNATURE")
                .ok()
                .and_then(|sig| {
                    let xdg = std::env::var("XDG_RUNTIME_DIR")
                        .unwrap_or_else(|_| "/run/user/1000".into());
                    let p1 = PathBuf::from(&xdg)
                        .join("hypr")
                        .join(&sig)
                        .join(".socket.sock");
                    if p1.exists() {
                        return Some(p1);
                    }
                    let p2 = PathBuf::from("/tmp/hypr").join(&sig).join(".socket.sock");
                    if p2.exists() {
                        return Some(p2);
                    }
                    None
                });
            Self { socket_path }
        }

        pub async fn request(&self, cmd: &str) -> Result<String> {
            let Some(path) = &self.socket_path else {
                return Err(anyhow!("Hyprland IPC socket not found"));
            };
            let mut stream = UnixStream::connect(path)
                .await
                .with_context(|| format!("connecting to Hyprland socket {}", path.display()))?;
            stream.write_all(cmd.as_bytes()).await?;
            let mut buf = Vec::with_capacity(4096);
            stream.read_to_end(&mut buf).await?;
            Ok(String::from_utf8_lossy(&buf).into_owned())
        }

        pub async fn monitors(&self) -> Result<Vec<MonitorInfo>> {
            let raw = self.request("j/monitors").await?;
            let parsed: Vec<RawMonitor> =
                serde_json::from_str(&raw).context("parsing Hyprland j/monitors JSON")?;
            let mut out: Vec<MonitorInfo> = parsed
                .into_iter()
                .enumerate()
                .map(|(i, m)| MonitorInfo {
                    id: m.id,
                    index: i as u8,
                    is_headless: m.name.starts_with("HEADLESS-"),
                    name: m.name,
                    width: m.width,
                    height: m.height,
                    x: m.x,
                    y: m.y,
                    scale: m.scale,
                    refresh_rate: m.refresh_rate,
                    focused: m.focused,
                })
                .collect();
            out.sort_by_key(|m| (m.is_headless, m.id));
            for (idx, m) in out.iter_mut().enumerate() {
                m.index = idx as u8;
            }
            Ok(out)
        }

        pub async fn move_cursor(&self, x: i32, y: i32) -> Result<()> {
            let _ = self
                .request(&format!("dispatch hl.dsp.cursor.move({{x={x}, y={y}}})"))
                .await?;
            Ok(())
        }

        pub async fn switch_workspace_relative(&self, delta: i32) -> Result<()> {
            let target = if delta >= 0 {
                format!("r+{delta}")
            } else {
                format!("r{delta}")
            };
            let _ = self
                .request(&format!("dispatch hl.dsp.focus({{workspace=\"{target}\"}})"))
                .await?;
            Ok(())
        }

        pub async fn toggle_active_float(&self) -> Result<()> {
            let _ = self
                .request("dispatch hl.dsp.window.float({action=\"toggle\"})")
                .await?;
            Ok(())
        }

        pub async fn active_window_is_floating(&self) -> bool {
            if let Ok(raw) = self.request("j/activewindow").await {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    return val.get("floating").and_then(|v| v.as_bool()).unwrap_or(false);
                }
            }
            false
        }

        pub async fn move_active_window(&self, dx: i32, dy: i32, auto_float: bool) -> Result<()> {
            if auto_float && !self.active_window_is_floating().await {
                let _ = self.toggle_active_float().await;
            }
            if dx != 0 || dy != 0 {
                let _ = self
                    .request(&format!("dispatch hl.dsp.window.move({{x={dx}, y={dy}}})"))
                    .await;
            }
            Ok(())
        }

        pub async fn create_headless(&self, width: u32, height: u32, fps: u32) -> Result<String> {
            let before: std::collections::HashSet<String> = self
                .monitors()
                .await
                .unwrap_or_default()
                .into_iter()
                .map(|m| m.name)
                .collect();

            let resp = self.request("output create headless").await?;
            let created_hint = resp.trim().to_string();

            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            let after = self.monitors().await.unwrap_or_default();
            let new_mon = after
                .iter()
                .find(|m| !before.contains(&m.name))
                .map(|m| m.name.clone())
                .or_else(|| {
                    if created_hint.starts_with("HEADLESS-") {
                        Some(created_hint)
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "HEADLESS-1".to_string());

            let w = width.clamp(800, 2560);
            let h = height.clamp(600, 1440);
            let r = fps.clamp(30, 120);
            let _ = self
                .request(&format!("keyword monitor {new_mon},{w}x{h}@{r},auto,1"))
                .await;
            Ok(new_mon)
        }

        pub async fn remove_headless(&self, name: &str) -> Result<()> {
            if !name.starts_with("HEADLESS-") {
                return Err(anyhow!("refusing to remove non-headless monitor '{name}'"));
            }
            let _ = self.request(&format!("output remove {name}")).await?;
            Ok(())
        }

        #[allow(dead_code)]
        pub async fn focus_monitor(&self, name: &str) -> Result<()> {
            let _ = self
                .request(&format!("dispatch hl.dsp.focus({{monitor=\"{name}\"}})"))
                .await?;
            Ok(())
        }
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::MonitorInfo;
    use anyhow::{anyhow, Result};
    use windows_sys::Win32::Foundation::{LPARAM, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO, MONITORINFOEXW,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        keybd_event, KEYEVENTF_KEYUP, VK_LCONTROL, VK_LEFT, VK_LWIN, VK_RIGHT,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowRect, IsZoomed, MoveWindow, SetCursorPos, ShowWindow,
        MONITORINFOF_PRIMARY, SW_MAXIMIZE, SW_RESTORE,
    };

    #[derive(Clone)]
    pub struct HyprlandIpc;

    unsafe extern "system" fn enum_mon_proc(
        hmon: HMONITOR,
        _hdc: HDC,
        _rc: *mut RECT,
        data: LPARAM,
    ) -> i32 {
        let out = unsafe { &mut *(data as *mut Vec<MonitorInfo>) };
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        if unsafe { GetMonitorInfoW(hmon, &mut info.monitorInfo as *mut MONITORINFO) } != 0 {
            let r = info.monitorInfo.rcMonitor;
            let len = info
                .szDevice
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(info.szDevice.len());
            let name = String::from_utf16_lossy(&info.szDevice[..len]);
            let primary = (info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY) != 0;
            let id = out.len() as i64;
            out.push(MonitorInfo {
                id,
                index: id as u8,
                name,
                width: (r.right - r.left).max(1),
                height: (r.bottom - r.top).max(1),
                x: r.left,
                y: r.top,
                scale: 1.0,
                refresh_rate: 60.0,
                focused: primary,
                is_headless: false,
            });
        }
        1
    }

    impl HyprlandIpc {
        pub fn discover() -> Self {
            Self
        }

        pub fn list_monitors_sync() -> Vec<MonitorInfo> {
            let mut mons: Vec<MonitorInfo> = Vec::new();
            unsafe {
                EnumDisplayMonitors(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    Some(enum_mon_proc),
                    &mut mons as *mut Vec<MonitorInfo> as LPARAM,
                );
            }
            mons.sort_by_key(|m| !m.focused);
            for (i, m) in mons.iter_mut().enumerate() {
                m.index = i as u8;
            }
            mons
        }

        pub async fn monitors(&self) -> Result<Vec<MonitorInfo>> {
            Ok(Self::list_monitors_sync())
        }

        pub async fn move_cursor(&self, x: i32, y: i32) -> Result<()> {
            unsafe {
                SetCursorPos(x, y);
            }
            Ok(())
        }

        pub async fn switch_workspace_relative(&self, delta: i32) -> Result<()> {
            let arrow = if delta >= 0 { VK_RIGHT } else { VK_LEFT } as u8;
            unsafe {
                keybd_event(VK_LCONTROL as u8, 0, 0, 0);
                keybd_event(VK_LWIN as u8, 0, 0, 0);
                keybd_event(arrow, 0, 0, 0);
                keybd_event(arrow, 0, KEYEVENTF_KEYUP, 0);
                keybd_event(VK_LWIN as u8, 0, KEYEVENTF_KEYUP, 0);
                keybd_event(VK_LCONTROL as u8, 0, KEYEVENTF_KEYUP, 0);
            }
            Ok(())
        }

        pub async fn toggle_active_float(&self) -> Result<()> {
            unsafe {
                let hwnd = GetForegroundWindow();
                if !hwnd.is_null() {
                    if IsZoomed(hwnd) != 0 {
                        ShowWindow(hwnd, SW_RESTORE);
                    } else {
                        ShowWindow(hwnd, SW_MAXIMIZE);
                    }
                }
            }
            Ok(())
        }

        pub async fn move_active_window(&self, dx: i32, dy: i32, _auto_float: bool) -> Result<()> {
            unsafe {
                let hwnd = GetForegroundWindow();
                if !hwnd.is_null() {
                    if IsZoomed(hwnd) != 0 {
                        ShowWindow(hwnd, SW_RESTORE);
                    }
                    let mut rc = RECT::default();
                    if GetWindowRect(hwnd, &mut rc) != 0 {
                        let w = (rc.right - rc.left).max(120);
                        let h = (rc.bottom - rc.top).max(80);
                        MoveWindow(hwnd, rc.left + dx, rc.top + dy, w, h, 1);
                    }
                }
            }
            Ok(())
        }

        pub async fn create_headless(&self, _width: u32, _height: u32, _fps: u32) -> Result<String> {
            Err(anyhow!(
                "Virtual headless monitors on Windows require a virtual display driver (e.g. IddSampleDriver)."
            ))
        }

        pub async fn remove_headless(&self, _name: &str) -> Result<()> {
            Err(anyhow!("Virtual headless monitors are Linux/Hyprland only."))
        }
    }
}

pub use platform::HyprlandIpc;
