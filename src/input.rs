use crate::hyprland::HyprlandIpc;
use crate::state::MonitorInfo;

#[cfg(target_os = "linux")]
mod platform {
    use super::{HyprlandIpc, MonitorInfo};
    use evdev::uinput::VirtualDevice;
    use evdev::{AttributeSet, EventType, InputEvent, KeyCode, RelativeAxisCode};
    use tracing::{info, warn};

    pub struct InputBridge {
        device: Option<VirtualDevice>,
        left_down: bool,
        right_down: bool,
        win_drag_down: bool,
        last_pos: Option<(i32, i32)>,
    }

    impl InputBridge {
        pub fn new() -> Self {
            let mut keys = AttributeSet::<KeyCode>::new();
            keys.insert(KeyCode::BTN_LEFT);
            keys.insert(KeyCode::BTN_RIGHT);
            keys.insert(KeyCode::BTN_MIDDLE);
            keys.insert(KeyCode::KEY_LEFTMETA);

            let mut rel = AttributeSet::<RelativeAxisCode>::new();
            rel.insert(RelativeAxisCode::REL_X);
            rel.insert(RelativeAxisCode::REL_Y);
            rel.insert(RelativeAxisCode::REL_WHEEL);
            rel.insert(RelativeAxisCode::REL_HWHEEL);

            let device = VirtualDevice::builder()
                .and_then(|b| b.name("HyprXR Virtual Pointer").with_keys(&keys))
                .and_then(|b| b.with_relative_axes(&rel))
                .and_then(|b| b.build());

            match device {
                Ok(dev) => {
                    info!("Created /dev/uinput virtual pointer (HyprXR Virtual Pointer)");
                    Self {
                        device: Some(dev),
                        left_down: false,
                        right_down: false,
                        win_drag_down: false,
                        last_pos: None,
                    }
                }
                Err(e) => {
                    warn!("Could not open /dev/uinput ({e}); clicks/scroll will be disabled");
                    Self {
                        device: None,
                        left_down: false,
                        right_down: false,
                        win_drag_down: false,
                        last_pos: None,
                    }
                }
            }
        }

        pub fn is_available(&self) -> bool {
            self.device.is_some()
        }

        pub async fn move_to_normalized(
            &mut self,
            hypr: &HyprlandIpc,
            monitors: &[MonitorInfo],
            monitor_name: &str,
            nx: f32,
            ny: f32,
        ) {
            let target = monitors
                .iter()
                .find(|m| m.name == monitor_name)
                .or_else(|| monitors.first());
            let Some(m) = target else { return };

            let scale = if m.scale > 0.05 { m.scale } else { 1.0 };
            let logical_w = (m.width as f64 / scale).round().max(1.0);
            let logical_h = (m.height as f64 / scale).round().max(1.0);
            let gx = m.x + (nx.clamp(0.0, 1.0) as f64 * (logical_w - 1.0)).round() as i32;
            let gy = m.y + (ny.clamp(0.0, 1.0) as f64 * (logical_h - 1.0)).round() as i32;

            if self.last_pos == Some((gx, gy)) {
                return;
            }
            self.last_pos = Some((gx, gy));
            let _ = hypr.move_cursor(gx, gy).await;
        }

        pub fn set_left(&mut self, down: bool) {
            if self.left_down == down {
                return;
            }
            self.left_down = down;
            self.emit_key(KeyCode::BTN_LEFT, down);
        }

        pub fn set_right(&mut self, down: bool) {
            if self.right_down == down {
                return;
            }
            self.right_down = down;
            self.emit_key(KeyCode::BTN_RIGHT, down);
        }

        pub fn set_window_drag(&mut self, active: bool) {
            if self.win_drag_down == active {
                return;
            }
            if active {
                if self.left_down {
                    self.set_left(false);
                }
                self.win_drag_down = true;
                self.emit_key(KeyCode::KEY_LEFTMETA, true);
                self.emit_key(KeyCode::BTN_LEFT, true);
            } else {
                self.win_drag_down = false;
                self.emit_key(KeyCode::BTN_LEFT, false);
                self.emit_key(KeyCode::KEY_LEFTMETA, false);
            }
        }

        pub fn click(&mut self, button: &str) {
            let code = match button {
                "right" => KeyCode::BTN_RIGHT,
                "middle" => KeyCode::BTN_MIDDLE,
                _ => KeyCode::BTN_LEFT,
            };
            self.emit_key(code, true);
            std::thread::sleep(std::time::Duration::from_millis(18));
            self.emit_key(code, false);
        }

        pub fn double_click(&mut self) {
            self.click("left");
            std::thread::sleep(std::time::Duration::from_millis(45));
            self.click("left");
        }

        pub fn scroll_xy(&mut self, dx: i32, dy: i32) {
            if let Some(dev) = &mut self.device {
                let mut events = Vec::with_capacity(2);
                if dy != 0 {
                    events.push(InputEvent::new(
                        EventType::RELATIVE.0,
                        RelativeAxisCode::REL_WHEEL.0,
                        dy.clamp(-8, 8),
                    ));
                }
                if dx != 0 {
                    events.push(InputEvent::new(
                        EventType::RELATIVE.0,
                        RelativeAxisCode::REL_HWHEEL.0,
                        dx.clamp(-8, 8),
                    ));
                }
                if !events.is_empty() {
                    let _ = dev.emit(&events);
                }
            }
        }

        pub fn scroll(&mut self, dy: i32) {
            self.scroll_xy(0, dy);
        }

        pub fn release_all(&mut self) {
            if self.win_drag_down {
                self.set_window_drag(false);
            }
            if self.left_down {
                self.set_left(false);
            }
            if self.right_down {
                self.set_right(false);
            }
        }

        fn emit_key(&mut self, code: KeyCode, down: bool) {
            if let Some(dev) = &mut self.device {
                let ev = [InputEvent::new(
                    EventType::KEY.0,
                    code.code(),
                    if down { 1 } else { 0 },
                )];
                let _ = dev.emit(&ev);
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::{HyprlandIpc, MonitorInfo};
    use tracing::info;
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        mouse_event, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
        MOUSEEVENTF_WHEEL,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowRect, IsZoomed, MoveWindow, ShowWindow, SW_RESTORE,
        WHEEL_DELTA,
    };

    pub struct InputBridge {
        left_down: bool,
        right_down: bool,
        win_drag_down: bool,
        last_pos: Option<(i32, i32)>,
        drag_start_cursor: Option<(i32, i32)>,
        drag_start_rect: Option<(i32, i32, i32, i32)>,
    }

    impl InputBridge {
        pub fn new() -> Self {
            info!("Windows Win32 pointer bridge active");
            Self {
                left_down: false,
                right_down: false,
                win_drag_down: false,
                last_pos: None,
                drag_start_cursor: None,
                drag_start_rect: None,
            }
        }

        pub fn is_available(&self) -> bool {
            true
        }

        pub async fn move_to_normalized(
            &mut self,
            hypr: &HyprlandIpc,
            monitors: &[MonitorInfo],
            monitor_name: &str,
            nx: f32,
            ny: f32,
        ) {
            let target = monitors
                .iter()
                .find(|m| m.name == monitor_name)
                .or_else(|| monitors.first());
            let Some(m) = target else { return };

            let gx = m.x + (nx.clamp(0.0, 1.0) as f64 * (m.width.max(1) - 1) as f64).round() as i32;
            let gy = m.y + (ny.clamp(0.0, 1.0) as f64 * (m.height.max(1) - 1) as f64).round() as i32;

            if self.last_pos == Some((gx, gy)) {
                return;
            }
            self.last_pos = Some((gx, gy));
            let _ = hypr.move_cursor(gx, gy).await;

            // Smooth single-hand fist window reposition on Windows without hijacking Win key
            if self.win_drag_down {
                if let (Some((sx, sy)), Some((rx, ry, rw, rh))) =
                    (self.drag_start_cursor, self.drag_start_rect)
                {
                    unsafe {
                        let hwnd = GetForegroundWindow();
                        if !hwnd.is_null() {
                            MoveWindow(hwnd, rx + (gx - sx), ry + (gy - sy), rw, rh, 1);
                        }
                    }
                }
            }
        }

        pub fn set_left(&mut self, down: bool) {
            if self.left_down == down {
                return;
            }
            self.left_down = down;
            unsafe {
                mouse_event(
                    if down {
                        MOUSEEVENTF_LEFTDOWN
                    } else {
                        MOUSEEVENTF_LEFTUP
                    },
                    0,
                    0,
                    0,
                    0,
                );
            }
        }

        pub fn set_right(&mut self, down: bool) {
            if self.right_down == down {
                return;
            }
            self.right_down = down;
            unsafe {
                mouse_event(
                    if down {
                        MOUSEEVENTF_RIGHTDOWN
                    } else {
                        MOUSEEVENTF_RIGHTUP
                    },
                    0,
                    0,
                    0,
                    0,
                );
            }
        }

        pub fn set_window_drag(&mut self, active: bool) {
            if self.win_drag_down == active {
                return;
            }
            if active {
                if self.left_down {
                    self.set_left(false);
                }
                self.win_drag_down = true;
                self.drag_start_cursor = self.last_pos;
                unsafe {
                    let hwnd = GetForegroundWindow();
                    if !hwnd.is_null() {
                        if IsZoomed(hwnd) != 0 {
                            ShowWindow(hwnd, SW_RESTORE);
                        }
                        let mut rc = RECT::default();
                        if GetWindowRect(hwnd, &mut rc) != 0 {
                            self.drag_start_rect = Some((
                                rc.left,
                                rc.top,
                                (rc.right - rc.left).max(120),
                                (rc.bottom - rc.top).max(80),
                            ));
                        }
                    }
                }
            } else {
                self.win_drag_down = false;
                self.drag_start_cursor = None;
                self.drag_start_rect = None;
            }
        }

        pub fn click(&mut self, button: &str) {
            let (down_f, up_f) = match button {
                "right" => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                "middle" => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
                _ => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            };
            unsafe {
                mouse_event(down_f, 0, 0, 0, 0);
                std::thread::sleep(std::time::Duration::from_millis(18));
                mouse_event(up_f, 0, 0, 0, 0);
            }
        }

        pub fn double_click(&mut self) {
            self.click("left");
            std::thread::sleep(std::time::Duration::from_millis(45));
            self.click("left");
        }

        pub fn scroll_xy(&mut self, dx: i32, dy: i32) {
            let step = WHEEL_DELTA as i32;
            unsafe {
                if dy != 0 {
                    mouse_event(MOUSEEVENTF_WHEEL, 0, 0, dy.clamp(-8, 8) * step, 0);
                }
                if dx != 0 {
                    mouse_event(MOUSEEVENTF_HWHEEL, 0, 0, dx.clamp(-8, 8) * step, 0);
                }
            }
        }

        pub fn scroll(&mut self, dy: i32) {
            self.scroll_xy(0, dy);
        }

        pub fn release_all(&mut self) {
            if self.win_drag_down {
                self.set_window_drag(false);
            }
            if self.left_down {
                self.set_left(false);
            }
            if self.right_down {
                self.set_right(false);
            }
        }
    }
}

pub use platform::InputBridge;
