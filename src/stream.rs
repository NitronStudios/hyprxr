use crate::capture::{run_capture_loop, PixelFormat};
use crate::state::CalibrationConfig;
use bytes::Bytes;
use jpeg_encoder::{ColorType, Encoder};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{broadcast, RwLock};
use tracing::{info, warn};

/// Binary packet header sent to WebXR clients (12 bytes LE):
/// [0]    msg_type = 0x01 (video frame)
/// [1]    flags    (bit 0 = keyframe)
/// [2]    mon_idx  (u8)
/// [3]    codec    (1 = h264 annex-b, 2 = jpeg)
/// [4..6] width    (u16 LE)
/// [6..8] height   (u16 LE)
/// [8..12] seq     (u32 LE)
pub fn build_video_packet(
    is_key: bool,
    mon_idx: u8,
    codec: u8,
    width: u16,
    height: u16,
    seq: u32,
    payload: &[u8],
) -> Bytes {
    let mut buf = Vec::with_capacity(12 + payload.len());
    buf.push(0x01);
    buf.push(if is_key { 1 } else { 0 });
    buf.push(mon_idx);
    buf.push(codec);
    buf.extend_from_slice(&width.to_le_bytes());
    buf.extend_from_slice(&height.to_le_bytes());
    buf.extend_from_slice(&seq.to_le_bytes());
    buf.extend_from_slice(payload);
    Bytes::from(buf)
}

#[derive(Clone)]
pub struct StreamTelemetry {
    pub fps: f32,
    pub kbps: f32,
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub encoder_name: String,
}

struct MonitorWorker {
    monitor_index: u8,
    tx: broadcast::Sender<Bytes>,
    latest_keyframe: Arc<std::sync::Mutex<Option<Bytes>>>,
    stop: Arc<AtomicBool>,
    subscribers: Arc<AtomicUsize>,
    telemetry: Arc<std::sync::Mutex<StreamTelemetry>>,
}

pub struct StreamManager {
    workers: RwLock<HashMap<String, Arc<MonitorWorker>>>,
    latest_cfg: RwLock<CalibrationConfig>,
}

pub struct StreamSubscription {
    pub rx: broadcast::Receiver<Bytes>,
    pub keyframe: Option<Bytes>,
    subscribers: Arc<AtomicUsize>,
}

impl Drop for StreamSubscription {
    fn drop(&mut self) {
        self.subscribers.fetch_sub(1, Ordering::Relaxed);
    }
}

impl StreamManager {
    pub fn new(initial: CalibrationConfig) -> Self {
        Self {
            workers: RwLock::new(HashMap::new()),
            latest_cfg: RwLock::new(initial),
        }
    }

    pub async fn subscribe(&self, monitor_name: &str, monitor_index: u8) -> StreamSubscription {
        let cfg = self.latest_cfg.read().await.clone();
        let mut map = self.workers.write().await;

        let worker = match map.get(monitor_name) {
            Some(w) if !w.stop.load(Ordering::Relaxed) => w.clone(),
            _ => {
                let w = spawn_worker(monitor_name.to_string(), monitor_index, cfg);
                map.insert(monitor_name.to_string(), w.clone());
                w
            }
        };
        worker.subscribers.fetch_add(1, Ordering::Relaxed);
        let keyframe = worker.latest_keyframe.lock().ok().and_then(|g| g.clone());
        StreamSubscription {
            rx: worker.tx.subscribe(),
            keyframe,
            subscribers: worker.subscribers.clone(),
        }
    }

    pub async fn reconfigure_all(&self, new_cfg: &CalibrationConfig) {
        *self.latest_cfg.write().await = new_cfg.clone();
        let mut map = self.workers.write().await;
        let active: Vec<(String, u8, usize)> = map
            .iter()
            .map(|(k, v)| (k.clone(), v.monitor_index, v.subscribers.load(Ordering::Relaxed)))
            .collect();
        for (_, w) in map.drain() {
            w.stop.store(true, Ordering::Relaxed);
        }
        // Only respawn monitors that actually have subscribers (subscribers re-attach via broadcast)
        drop(map);
        if !active.is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        }
    }

    pub async fn stop_monitor(&self, monitor_name: &str) {
        let mut map = self.workers.write().await;
        if let Some(w) = map.remove(monitor_name) {
            w.stop.store(true, Ordering::Relaxed);
        }
    }

    pub async fn stop_all(&self) {
        let mut map = self.workers.write().await;
        for (_, w) in map.drain() {
            w.stop.store(true, Ordering::Relaxed);
        }
    }

    pub async fn primary_telemetry(&self) -> Option<StreamTelemetry> {
        let map = self.workers.read().await;
        let w = map.values().next()?;
        w.telemetry.lock().ok().map(|t| t.clone())
    }
}

fn spawn_worker(monitor_name: String, monitor_index: u8, cfg: CalibrationConfig) -> Arc<MonitorWorker> {
    let (tx, _rx) = broadcast::channel::<Bytes>(48);
    let stop = Arc::new(AtomicBool::new(false));
    let subscribers = Arc::new(AtomicUsize::new(0));
    let latest_keyframe = Arc::new(std::sync::Mutex::new(None));
    let telemetry = Arc::new(std::sync::Mutex::new(StreamTelemetry {
        fps: 0.0,
        kbps: 0.0,
        codec: cfg.stream_codec.clone(),
        width: cfg.stream_width,
        height: 0,
        encoder_name: if cfg.stream_codec == "mjpeg" {
            "rust-jpeg".to_string()
        } else {
            "h264_nvenc".to_string()
        },
    }));

    let worker = Arc::new(MonitorWorker {
        monitor_index,
        tx: tx.clone(),
        latest_keyframe: latest_keyframe.clone(),
        stop: stop.clone(),
        subscribers: subscribers.clone(),
        telemetry: telemetry.clone(),
    });

    std::thread::Builder::new()
        .name(format!("xr-cap-{monitor_name}"))
        .spawn(move || {
            let res = if cfg.stream_codec == "mjpeg" {
                run_mjpeg_worker(&monitor_name, monitor_index, &cfg, stop.clone(), tx, latest_keyframe, telemetry)
            } else {
                run_h264_worker(&monitor_name, monitor_index, &cfg, stop.clone(), tx, latest_keyframe, telemetry)
            };
            stop.store(true, Ordering::Relaxed);
            if let Err(e) = res {
                warn!("Stream worker for '{monitor_name}' exited: {e}");
            }
        })
        .expect("spawn stream worker");

    worker
}

fn compute_scaled_dims(src_w: u32, src_h: u32, target_w: u32) -> (u32, u32) {
    let tw = target_w.min(src_w).max(320) & !1;
    let th = (((src_h as f64 * tw as f64) / src_w.max(1) as f64).round() as u32).max(180) & !1;
    (tw, th)
}

fn run_mjpeg_worker(
    monitor_name: &str,
    monitor_index: u8,
    cfg: &CalibrationConfig,
    stop: Arc<AtomicBool>,
    tx: broadcast::Sender<Bytes>,
    latest_keyframe: Arc<std::sync::Mutex<Option<Bytes>>>,
    telemetry: Arc<std::sync::Mutex<StreamTelemetry>>,
) -> anyhow::Result<()> {
    let mut seq: u32 = 0;
    let mut win_start = Instant::now();
    let mut win_frames = 0u32;
    let mut win_bytes = 0usize;
    let mut rgb_buf: Vec<u8> = Vec::new();
    let mut jpg_buf: Vec<u8> = Vec::new();

    run_capture_loop(monitor_name, cfg.stream_fps, stop.clone(), |frame| {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        let (dw, dh) = compute_scaled_dims(frame.width, frame.height, cfg.stream_width);
        let needed = (dw as usize) * (dh as usize) * 3;
        if rgb_buf.len() != needed {
            rgb_buf.resize(needed, 0);
        }
        let sw = frame.width as usize;
        let sh = frame.height as usize;
        let bgr = frame.format == PixelFormat::Bgra;
        for y in 0..dh as usize {
            let sy = (y * sh) / dh as usize;
            let row_src = sy * sw * 4;
            let row_dst = y * dw as usize * 3;
            for x in 0..dw as usize {
                let sx = (x * sw) / dw as usize;
                let p = row_src + sx * 4;
                let o = row_dst + x * 3;
                if bgr {
                    rgb_buf[o] = frame.pixels[p + 2];
                    rgb_buf[o + 1] = frame.pixels[p + 1];
                    rgb_buf[o + 2] = frame.pixels[p];
                } else {
                    rgb_buf[o] = frame.pixels[p];
                    rgb_buf[o + 1] = frame.pixels[p + 1];
                    rgb_buf[o + 2] = frame.pixels[p + 2];
                }
            }
        }
        jpg_buf.clear();
        let encoder = Encoder::new(&mut jpg_buf, cfg.mjpeg_quality);
        if encoder
            .encode(&rgb_buf, dw as u16, dh as u16, ColorType::Rgb)
            .is_err()
        {
            return true;
        }

        seq = seq.wrapping_add(1);
        let pkt = build_video_packet(true, monitor_index, 2, dw as u16, dh as u16, seq, &jpg_buf);
        if let Ok(mut k) = latest_keyframe.lock() {
            *k = Some(pkt.clone());
        }
        let _ = tx.send(pkt);

        win_frames += 1;
        win_bytes += jpg_buf.len();
        let elapsed = win_start.elapsed().as_secs_f32();
        if elapsed >= 0.75 {
            if let Ok(mut t) = telemetry.lock() {
                t.fps = win_frames as f32 / elapsed;
                t.kbps = (win_bytes as f32 * 8.0 / 1000.0) / elapsed;
                t.codec = "mjpeg".to_string();
                t.width = dw;
                t.height = dh;
                t.encoder_name = "rust-jpeg".to_string();
            }
            win_frames = 0;
            win_bytes = 0;
            win_start = Instant::now();
        }
        true
    })
}

fn spawn_ffmpeg_h264(
    src_w: u32,
    src_h: u32,
    pix_fmt: &str,
    dst_w: u32,
    dst_h: u32,
    fps: u32,
    bitrate_kbps: u32,
    use_nvenc: bool,
) -> std::io::Result<Child> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        &format!("{src_w}x{src_h}"),
        "-r",
        &fps.to_string(),
        "-i",
        "pipe:0",
    ]);

    if src_w != dst_w || src_h != dst_h {
        cmd.args(["-vf", &format!("scale={dst_w}:{dst_h}:flags=fast_bilinear")]);
    }

    let br = format!("{bitrate_kbps}k");
    let max_br = format!("{}k", (bitrate_kbps * 3 / 2).max(4000));
    let buf = format!("{}k", (bitrate_kbps / 2).max(2000));
    // 0.5s GOP gives near-instant recovery if a frame drops under heavy load
    let gop = (fps / 2).clamp(15, 30).to_string();

    if use_nvenc {
        cmd.args([
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-tune",
            "ull",
            "-zerolatency",
            "1",
            "-delay",
            "0",
            "-rc",
            "vbr",
            "-cq",
            "19",
            "-b:v",
            &br,
            "-maxrate",
            &max_br,
            "-bufsize",
            &buf,
            "-g",
            &gop,
            "-keyint_min",
            &gop,
            "-forced-idr",
            "1",
            "-bf",
            "0",
            "-aud",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "h264",
            "pipe:1",
        ]);
    } else {
        cmd.args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-b:v",
            &br,
            "-maxrate",
            &br,
            "-bufsize",
            &buf,
            "-g",
            &gop,
            "-keyint_min",
            &gop,
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            "-aud",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "h264",
            "pipe:1",
        ]);
    }

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
}

/// Finds Annex-B start code positions (returns `(start_pos, header_len)`).
fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, 3));
            }
            if i + 4 < data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                return Some((i, 4));
            }
        }
        i += 1;
    }
    None
}

fn run_h264_worker(
    monitor_name: &str,
    monitor_index: u8,
    cfg: &CalibrationConfig,
    stop: Arc<AtomicBool>,
    tx: broadcast::Sender<Bytes>,
    latest_keyframe: Arc<std::sync::Mutex<Option<Bytes>>>,
    telemetry: Arc<std::sync::Mutex<StreamTelemetry>>,
) -> anyhow::Result<()> {
    let mut child: Option<Child> = None;
    let mut child_stdin: Option<std::process::ChildStdin> = None;
    let mut reader_handle: Option<std::thread::JoinHandle<()>> = None;
    let mut current_src: (u32, u32, PixelFormat) = (0, 0, PixelFormat::Bgra);
    let mut use_nvenc = true;

    let res = run_capture_loop(monitor_name, cfg.stream_fps, stop.clone(), |frame| {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        if child.is_none() || current_src != (frame.width, frame.height, frame.format) {
            if let Some(mut c) = child.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
            drop(child_stdin.take());
            if let Some(h) = reader_handle.take() {
                let _ = h.join();
            }

            let (dw, dh) = compute_scaled_dims(frame.width, frame.height, cfg.stream_width);
            let pix_fmt = match frame.format {
                PixelFormat::Bgra => "bgra",
                PixelFormat::Rgba => "rgba",
            };
            let spawned = spawn_ffmpeg_h264(
                frame.width,
                frame.height,
                pix_fmt,
                dw,
                dh,
                cfg.stream_fps,
                cfg.stream_bitrate_kbps,
                use_nvenc,
            )
            .or_else(|_| {
                use_nvenc = false;
                spawn_ffmpeg_h264(
                    frame.width,
                    frame.height,
                    pix_fmt,
                    dw,
                    dh,
                    cfg.stream_fps,
                    cfg.stream_bitrate_kbps,
                    false,
                )
            });

            match spawned {
                Ok(mut c) => {
                    let enc_name = if use_nvenc { "h264_nvenc" } else { "libx264" };
                    info!(
                        "Started {enc_name} for '{monitor_name}': {}x{} -> {}x{} @ {}fps {}kbps",
                        frame.width, frame.height, dw, dh, cfg.stream_fps, cfg.stream_bitrate_kbps
                    );
                    let stdin = c.stdin.take();
                    let stdout = c.stdout.take().unwrap();
                    let tx_r = tx.clone();
                    let key_r = latest_keyframe.clone();
                    let tel_r = telemetry.clone();
                    let stop_r = stop.clone();
                    let enc_s = enc_name.to_string();
                    reader_handle = Some(std::thread::spawn(move || {
                        read_annex_b_loop(stdout, monitor_index, dw, dh, enc_s, stop_r, tx_r, key_r, tel_r);
                    }));
                    child_stdin = stdin;
                    child = Some(c);
                    current_src = (frame.width, frame.height, frame.format);
                }
                Err(e) => {
                    warn!("Failed to spawn ffmpeg H.264 encoder: {e}");
                    return false;
                }
            }
        }

        if let Some(stdin) = &mut child_stdin {
            if stdin.write_all(&frame.pixels).is_err() {
                warn!("ffmpeg stdin closed for '{monitor_name}'");
                return false;
            }
        }
        true
    });

    drop(child_stdin);
    if let Some(mut c) = child.take() {
        let _ = c.kill();
        let _ = c.wait();
    }
    if let Some(h) = reader_handle.take() {
        let _ = h.join();
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn read_annex_b_loop(
    mut stdout: std::process::ChildStdout,
    monitor_index: u8,
    width: u32,
    height: u32,
    enc_name: String,
    stop: Arc<AtomicBool>,
    tx: broadcast::Sender<Bytes>,
    latest_keyframe: Arc<std::sync::Mutex<Option<Bytes>>>,
    telemetry: Arc<std::sync::Mutex<StreamTelemetry>>,
) {
    let mut read_buf = vec![0u8; 131072];
    let mut stream_buf: Vec<u8> = Vec::with_capacity(262144);
    let mut current_au: Vec<u8> = Vec::with_capacity(131072);
    let mut last_sps: Vec<u8> = Vec::new();
    let mut last_pps: Vec<u8> = Vec::new();
    let mut au_has_idr = false;
    let mut au_has_vcl = false;
    let mut seq: u32 = 0;

    let mut win_start = Instant::now();
    let mut win_frames = 0u32;
    let mut win_bytes = 0usize;

    let flush_au = |au: &mut Vec<u8>,
                    is_key: bool,
                    sps: &[u8],
                    pps: &[u8],
                    seq: &mut u32,
                    win_frames: &mut u32,
                    win_bytes: &mut usize| {
        if au.is_empty() {
            return;
        }
        let payload: Vec<u8> = if is_key {
            let mut has_sps = false;
            let mut pos = 0;
            while let Some((idx, hl)) = find_start_code(au, pos) {
                if idx + hl < au.len() && (au[idx + hl] & 0x1F) == 7 {
                    has_sps = true;
                    break;
                }
                pos = idx + hl;
            }
            if !has_sps && !sps.is_empty() && !pps.is_empty() {
                let mut combined = Vec::with_capacity(sps.len() + pps.len() + au.len());
                combined.extend_from_slice(sps);
                combined.extend_from_slice(pps);
                combined.extend_from_slice(au);
                combined
            } else {
                std::mem::take(au)
            }
        } else {
            std::mem::take(au)
        };
        au.clear();

        *seq = seq.wrapping_add(1);
        let pkt = build_video_packet(
            is_key,
            monitor_index,
            1,
            width as u16,
            height as u16,
            *seq,
            &payload,
        );
        if is_key {
            if let Ok(mut k) = latest_keyframe.lock() {
                *k = Some(pkt.clone());
            }
        }
        *win_frames += 1;
        *win_bytes += payload.len();
        let _ = tx.send(pkt);
    };

    while !stop.load(Ordering::Relaxed) {
        let n = match stdout.read(&mut read_buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        stream_buf.extend_from_slice(&read_buf[..n]);

        loop {
            let Some((s0, h0)) = find_start_code(&stream_buf, 0) else {
                break;
            };
            let Some((s1, _)) = find_start_code(&stream_buf, s0 + h0) else {
                // Keep from s0 onwards until next start code arrives
                if s0 > 0 {
                    stream_buf.drain(..s0);
                }
                break;
            };
            let nal = &stream_buf[s0..s1];
            let nal_type = if h0 < nal.len() { nal[h0] & 0x1F } else { 0 };

            // Start of a new Access Unit when encountering AUD (9) or SPS/PPS after VCL
            if (nal_type == 9 && au_has_vcl) || ((nal_type == 7 || nal_type == 5) && au_has_vcl) {
                flush_au(
                    &mut current_au,
                    au_has_idr,
                    &last_sps,
                    &last_pps,
                    &mut seq,
                    &mut win_frames,
                    &mut win_bytes,
                );
                au_has_idr = false;
                au_has_vcl = false;
            }

            match nal_type {
                7 => {
                    last_sps.clear();
                    last_sps.extend_from_slice(nal);
                }
                8 => {
                    last_pps.clear();
                    last_pps.extend_from_slice(nal);
                }
                5 => {
                    au_has_idr = true;
                    au_has_vcl = true;
                }
                1 => {
                    au_has_vcl = true;
                }
                _ => {}
            }

            current_au.extend_from_slice(nal);
            stream_buf.drain(..s1);
        }

        let elapsed = win_start.elapsed().as_secs_f32();
        if elapsed >= 0.75 {
            if let Ok(mut t) = telemetry.lock() {
                t.fps = win_frames as f32 / elapsed;
                t.kbps = (win_bytes as f32 * 8.0 / 1000.0) / elapsed;
                t.codec = "h264".to_string();
                t.width = width;
                t.height = height;
                t.encoder_name = enc_name.clone();
            }
            win_frames = 0;
            win_bytes = 0;
            win_start = Instant::now();
        }
    }
}
