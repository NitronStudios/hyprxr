use anyhow::Result;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Bgra, // Xrgb8888 / Argb8888 on Linux little-endian; BI_RGB 32-bit on Windows
    #[allow(dead_code)]
    Rgba, // Xbgr8888 / Abgr8888 on Linux little-endian
}

pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub pixels: Vec<u8>,
}

/// Runs a persistent desktop capture loop on the current OS thread.
/// Calls `on_frame` for each captured frame until `stop` becomes true or `on_frame` returns false.
pub fn run_capture_loop<F>(
    output_name: &str,
    fps: u32,
    stop: Arc<AtomicBool>,
    on_frame: F,
) -> Result<()>
where
    F: FnMut(CapturedFrame) -> bool,
{
    #[cfg(target_os = "linux")]
    {
        linux::run_capture_loop(output_name, fps, stop, on_frame)
    }
    #[cfg(target_os = "windows")]
    {
        windows::run_capture_loop(output_name, fps, stop, on_frame)
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{CapturedFrame, PixelFormat};
    use anyhow::{anyhow, Context, Result};
    use memmap2::MmapMut;
    use rustix::fs::{ftruncate, memfd_create, MemfdFlags};
    use std::os::fd::{AsFd, OwnedFd};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use tracing::{info, warn};
    use wayland_client::protocol::wl_buffer::WlBuffer;
    use wayland_client::protocol::wl_output::{self, WlOutput};
    use wayland_client::protocol::wl_registry::{self, WlRegistry};
    use wayland_client::protocol::wl_shm::{self, WlShm};
    use wayland_client::protocol::wl_shm_pool::WlShmPool;
    use wayland_client::{delegate_noop, Connection, Dispatch, QueueHandle, WEnum};
    use wayland_protocols_wlr::screencopy::v1::client::zwlr_screencopy_frame_v1::{
        self, Flags, ZwlrScreencopyFrameV1,
    };
    use wayland_protocols_wlr::screencopy::v1::client::zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1;

    struct OutputEntry {
        global_name: u32,
        obj: WlOutput,
        name: Option<String>,
    }

    struct BufferState {
        width: u32,
        height: u32,
        stride: u32,
        format: wl_shm::Format,
        pixel_format: PixelFormat,
        _fd: OwnedFd,
        mmap: MmapMut,
        pool: WlShmPool,
        buffer: WlBuffer,
    }

    enum FrameStatus {
        Pending,
        Ready(bool),
        Failed,
    }

    struct CaptureApp {
        shm: Option<WlShm>,
        screencopy: Option<ZwlrScreencopyManagerV1>,
        screencopy_ver: u32,
        outputs: Vec<OutputEntry>,
        buf_spec: Option<(wl_shm::Format, u32, u32, u32)>,
        buffer_done: bool,
        y_invert: bool,
        frame_status: FrameStatus,
        buffer_state: Option<BufferState>,
    }

    impl CaptureApp {
        fn new() -> Self {
            Self {
                shm: None,
                screencopy: None,
                screencopy_ver: 0,
                outputs: Vec::new(),
                buf_spec: None,
                buffer_done: false,
                y_invert: false,
                frame_status: FrameStatus::Pending,
                buffer_state: None,
            }
        }

        fn ensure_buffer(&mut self, qh: &QueueHandle<Self>) -> Result<()> {
            let Some((fmt, w, h, stride)) = self.buf_spec else {
                return Err(anyhow!("no buffer spec received from compositor"));
            };
            let pixel_format = match fmt {
                wl_shm::Format::Xrgb8888 | wl_shm::Format::Argb8888 => PixelFormat::Bgra,
                wl_shm::Format::Xbgr8888 | wl_shm::Format::Abgr8888 => PixelFormat::Rgba,
                other => return Err(anyhow!("unsupported wl_shm format: {other:?}")),
            };

            let size = (stride as usize) * (h as usize);
            let needs_alloc = match &self.buffer_state {
                Some(b) => b.width != w || b.height != h || b.stride != stride || b.format != fmt,
                None => true,
            };

            if needs_alloc {
                if let Some(old) = self.buffer_state.take() {
                    old.buffer.destroy();
                    old.pool.destroy();
                }
                let fd = memfd_create(c"hyprxr-frame", MemfdFlags::CLOEXEC)
                    .context("memfd_create failed")?;
                ftruncate(&fd, size as u64).context("ftruncate failed")?;
                let mmap = unsafe { MmapMut::map_mut(&fd) }.context("mmap failed")?;
                let shm = self.shm.as_ref().ok_or_else(|| anyhow!("wl_shm missing"))?;
                let pool = shm.create_pool(fd.as_fd(), size as i32, qh, ());
                let buffer =
                    pool.create_buffer(0, w as i32, h as i32, stride as i32, fmt, qh, ());
                self.buffer_state = Some(BufferState {
                    width: w,
                    height: h,
                    stride,
                    format: fmt,
                    pixel_format,
                    _fd: fd,
                    mmap,
                    pool,
                    buffer,
                });
            }
            Ok(())
        }
    }

    delegate_noop!(CaptureApp: ignore WlShm);
    delegate_noop!(CaptureApp: ignore WlShmPool);
    delegate_noop!(CaptureApp: ignore WlBuffer);
    delegate_noop!(CaptureApp: ignore ZwlrScreencopyManagerV1);

    impl Dispatch<WlRegistry, ()> for CaptureApp {
        fn event(
            state: &mut Self,
            registry: &WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            match event {
                wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                } => match interface.as_str() {
                    "wl_shm" => {
                        state.shm =
                            Some(registry.bind::<WlShm, _, _>(name, version.min(1), qh, ()));
                    }
                    "zwlr_screencopy_manager_v1" => {
                        let v = version.min(3);
                        state.screencopy_ver = v;
                        state.screencopy = Some(
                            registry.bind::<ZwlrScreencopyManagerV1, _, _>(name, v, qh, ()),
                        );
                    }
                    "wl_output" => {
                        let obj = registry.bind::<WlOutput, _, _>(name, version.min(4), qh, name);
                        state.outputs.push(OutputEntry {
                            global_name: name,
                            obj,
                            name: None,
                        });
                    }
                    _ => {}
                },
                wl_registry::Event::GlobalRemove { name } => {
                    state.outputs.retain(|o| o.global_name != name);
                }
                _ => {}
            }
        }
    }

    impl Dispatch<WlOutput, u32> for CaptureApp {
        fn event(
            state: &mut Self,
            _: &WlOutput,
            event: wl_output::Event,
            global_name: &u32,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wl_output::Event::Name { name } = event {
                if let Some(entry) = state.outputs.iter_mut().find(|o| o.global_name == *global_name)
                {
                    entry.name = Some(name);
                }
            }
        }
    }

    impl Dispatch<ZwlrScreencopyFrameV1, ()> for CaptureApp {
        fn event(
            state: &mut Self,
            _: &ZwlrScreencopyFrameV1,
            event: zwlr_screencopy_frame_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match event {
                zwlr_screencopy_frame_v1::Event::Buffer {
                    format,
                    width,
                    height,
                    stride,
                } => {
                    if let WEnum::Value(fmt) = format {
                        if matches!(
                            fmt,
                            wl_shm::Format::Xrgb8888
                                | wl_shm::Format::Argb8888
                                | wl_shm::Format::Xbgr8888
                                | wl_shm::Format::Abgr8888
                        ) {
                            state.buf_spec = Some((fmt, width, height, stride));
                        }
                    }
                    if state.screencopy_ver < 3 {
                        state.buffer_done = true;
                    }
                }
                zwlr_screencopy_frame_v1::Event::BufferDone => {
                    state.buffer_done = true;
                }
                zwlr_screencopy_frame_v1::Event::Flags { flags } => {
                    state.y_invert = match flags {
                        WEnum::Value(f) => f.contains(Flags::YInvert),
                        _ => false,
                    };
                }
                zwlr_screencopy_frame_v1::Event::Ready { .. } => {
                    state.frame_status = FrameStatus::Ready(state.y_invert);
                }
                zwlr_screencopy_frame_v1::Event::Failed => {
                    state.frame_status = FrameStatus::Failed;
                }
                _ => {}
            }
        }
    }

    pub fn run_capture_loop<F>(
        output_name: &str,
        fps: u32,
        stop: Arc<AtomicBool>,
        mut on_frame: F,
    ) -> Result<()>
    where
        F: FnMut(CapturedFrame) -> bool,
    {
        let conn = Connection::connect_to_env().context("failed to connect to Wayland display")?;
        let mut event_queue = conn.new_event_queue();
        let qh = event_queue.handle();

        let mut app = CaptureApp::new();
        let _registry = conn.display().get_registry(&qh, ());

        event_queue.roundtrip(&mut app)?;
        event_queue.roundtrip(&mut app)?;

        let manager = app
            .screencopy
            .clone()
            .ok_or_else(|| anyhow!("compositor lacks zwlr_screencopy_manager_v1"))?;

        let target_output = app
            .outputs
            .iter()
            .find(|o| o.name.as_deref() == Some(output_name))
            .or_else(|| app.outputs.first())
            .ok_or_else(|| anyhow!("Wayland output '{output_name}' not found"))?
            .obj
            .clone();

        let matched_name = app
            .outputs
            .iter()
            .find(|o| o.obj == target_output)
            .and_then(|o| o.name.as_deref())
            .unwrap_or(output_name)
            .to_string();

        info!("Wayland screencopy started for output '{matched_name}' at {fps} fps");

        let frame_interval = Duration::from_secs_f64(1.0 / fps.clamp(5, 120) as f64);
        let mut consecutive_failures = 0u32;

        while !stop.load(Ordering::Relaxed) {
            let tick_start = Instant::now();
            app.buf_spec = None;
            app.buffer_done = false;
            app.y_invert = false;
            app.frame_status = FrameStatus::Pending;

            let frame = manager.capture_output(1, &target_output, &qh, ());

            while !app.buffer_done && !matches!(app.frame_status, FrameStatus::Failed) {
                if stop.load(Ordering::Relaxed) {
                    frame.destroy();
                    return Ok(());
                }
                event_queue.blocking_dispatch(&mut app)?;
            }

            if matches!(app.frame_status, FrameStatus::Failed) {
                frame.destroy();
                consecutive_failures += 1;
                if consecutive_failures > 15 {
                    return Err(anyhow!("screencopy failed repeatedly for '{matched_name}'"));
                }
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }

            if let Err(e) = app.ensure_buffer(&qh) {
                frame.destroy();
                return Err(e);
            }

            let buf_ref = app.buffer_state.as_ref().unwrap();
            frame.copy(&buf_ref.buffer);

            while matches!(app.frame_status, FrameStatus::Pending) {
                if stop.load(Ordering::Relaxed) {
                    frame.destroy();
                    return Ok(());
                }
                event_queue.blocking_dispatch(&mut app)?;
            }

            let status = std::mem::replace(&mut app.frame_status, FrameStatus::Pending);
            frame.destroy();

            match status {
                FrameStatus::Ready(y_invert) => {
                    consecutive_failures = 0;
                    let buf = app.buffer_state.as_ref().unwrap();
                    let w = buf.width as usize;
                    let h = buf.height as usize;
                    let stride = buf.stride as usize;
                    let row_bytes = w * 4;
                    let mut pixels = vec![0u8; row_bytes * h];
                    if !y_invert && stride == row_bytes {
                        pixels.copy_from_slice(&buf.mmap[..row_bytes * h]);
                    } else {
                        for y in 0..h {
                            let src_y = if y_invert { h - 1 - y } else { y };
                            let src_off = src_y * stride;
                            let dst_off = y * row_bytes;
                            pixels[dst_off..dst_off + row_bytes]
                                .copy_from_slice(&buf.mmap[src_off..src_off + row_bytes]);
                        }
                    }
                    let ok = on_frame(CapturedFrame {
                        width: buf.width,
                        height: buf.height,
                        format: buf.pixel_format,
                        pixels,
                    });
                    if !ok {
                        break;
                    }
                }
                FrameStatus::Failed => {
                    consecutive_failures += 1;
                    if consecutive_failures > 15 {
                        warn!("Stopping capture after repeated failures on '{matched_name}'");
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(40));
                }
                FrameStatus::Pending => {}
            }

            let elapsed = tick_start.elapsed();
            if elapsed < frame_interval {
                std::thread::sleep(frame_interval - elapsed);
            }
        }

        if let Some(buf) = app.buffer_state.take() {
            buf.buffer.destroy();
            buf.pool.destroy();
        }
        info!("Wayland screencopy stopped for '{matched_name}'");
        Ok(())
    }
}

#[cfg(target_os = "windows")]
mod windows {
    use super::{CapturedFrame, PixelFormat};
    use crate::hyprland::HyprlandIpc;
    use anyhow::{anyhow, Result};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use tracing::info;
    use windows_sys::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
        SRCCOPY,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DrawIconEx, GetCursorInfo, CURSORINFO, CURSOR_SHOWING, DI_NORMAL,
    };

    pub fn run_capture_loop<F>(
        output_name: &str,
        fps: u32,
        stop: Arc<AtomicBool>,
        mut on_frame: F,
    ) -> Result<()>
    where
        F: FnMut(CapturedFrame) -> bool,
    {
        let monitors = HyprlandIpc::list_monitors_sync();
        let target = monitors
            .iter()
            .find(|m| m.name == output_name)
            .or_else(|| monitors.first())
            .ok_or_else(|| anyhow!("no Windows display monitors found"))?;

        let mx = target.x;
        let my = target.y;
        let w = target.width.max(1);
        let h = target.height.max(1);
        let mname = target.name.clone();

        info!("Windows GDI capture started for '{mname}' ({w}x{h} at {mx},{my}) at {fps} fps");
        let frame_interval = Duration::from_secs_f64(1.0 / fps.clamp(5, 120) as f64);

        unsafe {
            let hdc_screen = GetDC(std::ptr::null_mut());
            if hdc_screen.is_null() {
                return Err(anyhow!("GetDC failed"));
            }
            let hdc_mem = CreateCompatibleDC(hdc_screen);
            let hbm = CreateCompatibleBitmap(hdc_screen, w, h);
            let old_obj = SelectObject(hdc_mem, hbm);

            let mut bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w,
                    biHeight: -h, // top-down BGRA
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB,
                    biSizeImage: 0,
                    biXPelsPerMeter: 0,
                    biYPelsPerMeter: 0,
                    biClrUsed: 0,
                    biClrImportant: 0,
                },
                bmiColors: [std::mem::zeroed()],
            };

            while !stop.load(Ordering::Relaxed) {
                let tick_start = Instant::now();
                BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, mx, my, SRCCOPY);

                // Composite live Windows mouse cursor
                let mut ci = CURSORINFO {
                    cbSize: std::mem::size_of::<CURSORINFO>() as u32,
                    ..Default::default()
                };
                if GetCursorInfo(&mut ci) != 0 && (ci.flags & CURSOR_SHOWING) != 0 {
                    let cx = ci.ptScreenPos.x - mx;
                    let cy = ci.ptScreenPos.y - my;
                    DrawIconEx(
                        hdc_mem,
                        cx,
                        cy,
                        ci.hCursor,
                        0,
                        0,
                        0,
                        std::ptr::null_mut(),
                        DI_NORMAL,
                    );
                }

                let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
                let lines = GetDIBits(
                    hdc_mem,
                    hbm,
                    0,
                    h as u32,
                    pixels.as_mut_ptr() as *mut c_void,
                    &mut bmi,
                    DIB_RGB_COLORS,
                );
                if lines > 0 {
                    let ok = on_frame(CapturedFrame {
                        width: w as u32,
                        height: h as u32,
                        format: PixelFormat::Bgra,
                        pixels,
                    });
                    if !ok {
                        break;
                    }
                }

                let elapsed = tick_start.elapsed();
                if elapsed < frame_interval {
                    std::thread::sleep(frame_interval - elapsed);
                }
            }

            SelectObject(hdc_mem, old_obj);
            DeleteObject(hbm);
            DeleteDC(hdc_mem);
            ReleaseDC(std::ptr::null_mut(), hdc_screen);
        }

        info!("Windows GDI capture stopped for '{mname}'");
        Ok(())
    }
}
