use bytes::Bytes;
use image::imageops::FilterType;
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;
use tracing::{info, warn};

pub const DEPTH_W: u32 = 308; // 22 * 14 (Depth Anything V2 requires multiples of 14)
pub const DEPTH_H: u32 = 224; // 16 * 14
const MAX_VOXELS: usize = 9000;
const MIN_HIT_DIST: f32 = 0.72; // skip hands/close lens occluders when reconstructing room walls/furniture
const MAX_HIT_DIST: f32 = 4.6;

#[derive(Clone)]
pub struct WorldTelemetry {
    pub active: bool,
    pub style: String,
    pub backend: String,
    pub fps: f32,
    pub infer_ms: f32,
    pub kb_per_frame: f32,
    pub voxel_count: usize,
}

impl Default for WorldTelemetry {
    fn default() -> Self {
        Self {
            active: false,
            style: "off".to_string(),
            backend: "idle".to_string(),
            fps: 0.0,
            infer_ms: 0.0,
            kb_per_frame: 0.0,
            voxel_count: 0,
        }
    }
}

struct Voxel {
    r: f32,
    g: f32,
    b: f32,
    hits: u32,
    last_seen: u32,
}

struct ScanJob {
    quat: [f32; 4], // [x, y, z, w] camera -> world (recentered)
    jpeg_bytes: Bytes,
    style: String,
    depth_strength: f32,
    voxel_mm: u16,
    scanning: bool,
}

struct WorldShared {
    latest: Mutex<Option<ScanJob>>,
    clear_flag: Mutex<bool>,
    cv: Condvar,
    telemetry: Mutex<WorldTelemetry>,
    latest_snapshot: Mutex<Option<Bytes>>,
}

pub struct WorldRenderer {
    shared: Arc<WorldShared>,
    pub tx: broadcast::Sender<Bytes>,
}

impl WorldRenderer {
    pub fn start(model_path: PathBuf) -> Self {
        let shared = Arc::new(WorldShared {
            latest: Mutex::new(None),
            clear_flag: Mutex::new(false),
            cv: Condvar::new(),
            telemetry: Mutex::new(WorldTelemetry::default()),
            latest_snapshot: Mutex::new(None),
        });
        let (tx, _) = broadcast::channel::<Bytes>(4);
        let tx_w = tx.clone();
        let sh_w = shared.clone();

        std::thread::Builder::new()
            .name("hyprxr-world-3d".into())
            .spawn(move || worker_loop(model_path, sh_w, tx_w))
            .expect("spawn 3D world reconstruction thread");

        Self { shared, tx }
    }

    pub fn submit_scan_frame(
        &self,
        quat: [f32; 4],
        jpeg_bytes: Bytes,
        style: String,
        depth_strength: f32,
        voxel_mm: u16,
        scanning: bool,
    ) {
        if !scanning || !matches!(style.as_str(), "room_3d" | "blocks_3d") {
            return;
        }
        if let Ok(mut g) = self.shared.latest.lock() {
            *g = Some(ScanJob {
                quat,
                jpeg_bytes,
                style,
                depth_strength,
                voxel_mm: voxel_mm.clamp(60, 220),
                scanning,
            });
            self.shared.cv.notify_one();
        }
    }

    pub fn clear_scan(&self) {
        if let Ok(mut c) = self.shared.clear_flag.lock() {
            *c = true;
        }
        if let Ok(mut snap) = self.shared.latest_snapshot.lock() {
            *snap = None;
        }
        self.shared.cv.notify_one();
        // Send an empty voxel packet immediately so clients clear the 3D scene
        let empty = encode_voxel_snapshot(&HashMap::new(), 100);
        let _ = self.tx.send(empty);
    }

    pub fn latest_snapshot(&self) -> Option<Bytes> {
        self.shared.latest_snapshot.lock().ok().and_then(|g| g.clone())
    }

    pub fn telemetry(&self) -> WorldTelemetry {
        self.shared
            .telemetry
            .lock()
            .map(|t| t.clone())
            .unwrap_or_default()
    }
}

fn build_session(model_path: &PathBuf) -> Option<(Session, String)> {
    if !model_path.exists() {
        warn!("Depth model not found at {}", model_path.display());
        return None;
    }
    // 1) Try CUDA (RTX 3050 Tensor Cores)
    let cuda_env = ort::init()
        .with_name("hyprxr-3d-cuda")
        .with_execution_providers([ort::ep::CUDA::default().build()])
        .build();
    if let Ok(env) = cuda_env {
        if let Ok(mut builder) = Session::builder(&env) {
            if let Ok(session) = builder.commit_from_file(model_path) {
                info!("Depth Anything V2 3D reconstructor loaded on CUDA (RTX 3050)");
                return Some((session, "CUDA".to_string()));
            }
        }
    }
    // 2) Graceful CPU fallback
    warn!("CUDA EP unavailable; loading Depth Anything V2 on CPU");
    let cpu_env = ort::init().with_name("hyprxr-3d-cpu").build().ok()?;
    let mut builder = Session::builder(&cpu_env).ok()?;
    let session = builder.commit_from_file(model_path).ok()?;
    Some((session, "CPU".to_string()))
}

#[inline]
fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [qx, qy, qz, qw] = q;
    let [vx, vy, vz] = v;
    let tx = 2.0 * (qy * vz - qz * vy);
    let ty = 2.0 * (qz * vx - qx * vz);
    let tz = 2.0 * (qx * vy - qy * vx);
    [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]
}

#[inline]
fn norm_quat(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len < 1e-5 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    }
}

/// Binary packet 0x04: [0x04, flags, voxel_mm LE(2), count LE(4), (ix:i16, iy:i16, iz:i16, r, g, b, face_mask)*]
/// Face mask bits: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z (neighbor-culled so phone GPU renders blazing fast!)
fn encode_voxel_snapshot(map: &HashMap<(i16, i16, i16), Voxel>, voxel_mm: u16) -> Bytes {
    let mut pkt = Vec::with_capacity(8 + map.len() * 10);
    pkt.push(0x04);
    pkt.push(0);
    pkt.extend_from_slice(&voxel_mm.to_le_bytes());
    let count_pos = pkt.len();
    pkt.extend_from_slice(&0_u32.to_le_bytes());

    let mut emitted = 0_u32;
    for (&(ix, iy, iz), v) in map {
        let mut mask = 0_u8;
        if !map.contains_key(&(ix.saturating_add(1), iy, iz)) { mask |= 1 << 0; }
        if !map.contains_key(&(ix.saturating_sub(1), iy, iz)) { mask |= 1 << 1; }
        if !map.contains_key(&(ix, iy.saturating_add(1), iz)) { mask |= 1 << 2; }
        if !map.contains_key(&(ix, iy.saturating_sub(1), iz)) { mask |= 1 << 3; }
        if !map.contains_key(&(ix, iy, iz.saturating_add(1))) { mask |= 1 << 4; }
        if !map.contains_key(&(ix, iy, iz.saturating_sub(1))) { mask |= 1 << 5; }
        if mask == 0 {
            continue; // completely hidden interior voxel
        }
        pkt.extend_from_slice(&ix.to_le_bytes());
        pkt.extend_from_slice(&iy.to_le_bytes());
        pkt.extend_from_slice(&iz.to_le_bytes());
        pkt.push(v.r.clamp(0.0, 255.0) as u8);
        pkt.push(v.g.clamp(0.0, 255.0) as u8);
        pkt.push(v.b.clamp(0.0, 255.0) as u8);
        pkt.push(mask);
        emitted += 1;
    }
    pkt[count_pos..count_pos + 4].copy_from_slice(&emitted.to_le_bytes());
    Bytes::from(pkt)
}

fn worker_loop(model_path: PathBuf, shared: Arc<WorldShared>, tx: broadcast::Sender<Bytes>) {
    let mut session_opt: Option<(Session, String)> = None;
    let mut tried_load = false;

    let w = DEPTH_W as usize;
    let h = DEPTH_H as usize;
    let n = w * h;
    let mut nchw = vec![0.0_f32; 3 * n];
    let mut voxels: HashMap<(i16, i16, i16), Voxel> = HashMap::with_capacity(MAX_VOXELS);
    let mut current_voxel_mm: u16 = 100;
    let mut frame_seq: u32 = 0;

    let mut min_ema = 0.0_f32;
    let mut max_ema = 1.0_f32;
    let mut ema_init = false;
    let mut last_emit = Instant::now();
    let mut fps_start = Instant::now();
    let mut fps_count = 0_u32;

    loop {
        let job = {
            let mut g = match shared.latest.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            while g.is_none() {
                if let Ok(mut c) = shared.clear_flag.lock() {
                    if *c {
                        *c = false;
                        voxels.clear();
                        ema_init = false;
                        if let Ok(mut t) = shared.telemetry.lock() {
                            t.voxel_count = 0;
                            t.kb_per_frame = 0.0;
                        }
                    }
                }
                g = match shared.cv.wait(g) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            g.take().unwrap()
        };

        if let Ok(mut c) = shared.clear_flag.lock() {
            if *c {
                *c = false;
                voxels.clear();
                ema_init = false;
            }
        }
        if current_voxel_mm != job.voxel_mm {
            current_voxel_mm = job.voxel_mm;
            voxels.clear();
        }

        if !tried_load {
            tried_load = true;
            if let Ok(mut t) = shared.telemetry.lock() {
                t.backend = "loading...".to_string();
            }
            session_opt = build_session(&model_path);
            if session_opt.is_none() {
                if let Ok(mut t) = shared.telemetry.lock() {
                    t.backend = "no-model".to_string();
                }
            }
        }

        let Some((session, bname)) = session_opt.as_mut() else {
            continue;
        };

        let t0 = Instant::now();
        let img = match image::load_from_memory(&job.jpeg_bytes) {
            Ok(i) => i.resize_exact(DEPTH_W, DEPTH_H, FilterType::Triangle).to_rgb8(),
            Err(_) => continue,
        };
        let rgb = img.as_raw();

        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        for i in 0..n {
            let p = i * 3;
            nchw[i] = (rgb[p] as f32 / 255.0 - MEAN[0]) / STD[0];
            nchw[n + i] = (rgb[p + 1] as f32 / 255.0 - MEAN[1]) / STD[1];
            nchw[2 * n + i] = (rgb[p + 2] as f32 / 255.0 - MEAN[2]) / STD[2];
        }

        let raw_d = match (|| -> anyhow::Result<Vec<f32>> {
            let input = Tensor::from_array(([1_usize, 3, h, w], nchw.clone()))?;
            let outputs = session.run(ort::inputs!["pixel_values" => input])?;
            let (_shape, slice) = outputs["predicted_depth"].try_extract_tensor::<f32>()?;
            if slice.len() >= n {
                Ok(slice[..n].to_vec())
            } else {
                Err(anyhow::anyhow!("unexpected depth len {}", slice.len()))
            }
        })() {
            Ok(d) => d,
            Err(e) => {
                warn!("Depth inference error: {e}");
                continue;
            }
        };

        // Robust percentile normalization with slow EMA so world scale stays stable across 360° scans
        let mut sample: Vec<f32> = raw_d.iter().step_by(17).copied().collect();
        sample.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let lo = sample.get(sample.len() / 25).copied().unwrap_or(0.0);
        let hi = sample
            .get((sample.len() * 24) / 25)
            .copied()
            .unwrap_or(lo + 1.0)
            .max(lo + 1e-4);
        if !ema_init {
            min_ema = lo;
            max_ema = hi;
            ema_init = true;
        } else {
            min_ema = min_ema * 0.90 + lo * 0.10;
            max_ema = max_ema * 0.90 + hi * 0.10;
        }
        let inv = 1.0 / (max_ema - min_ema).max(1e-4);

        // Back-project pixels through head quaternion into persistent 3D world-space voxels!
        frame_seq = frame_seq.wrapping_add(1);
        let q = norm_quat(job.quat);
        let v_size = (job.voxel_mm as f32) / 1000.0;
        let inv_vs = 1.0 / v_size;
        let tan_v = (26.0_f32.to_radians()).tan(); // Moto G54 rear main ~52° vertical FOV
        let tan_h = tan_v * (DEPTH_W as f32 / DEPTH_H as f32);
        let depth_span = (2.8 * job.depth_strength.clamp(0.3, 1.8)).clamp(1.0, 4.2);

        let step = 5_usize; // ~61 x 44 = ~2,600 rays fused per frame
        for y in (step..h - step).step_by(step) {
            let ndc_y = 1.0 - 2.0 * (y as f32 / h as f32);
            for x in (step..w - step).step_by(step) {
                let idx = y * w + x;
                let d_norm = ((raw_d[idx] - min_ema) * inv).clamp(0.0, 1.0);
                // Ignore very near transient blobs (waving hands!) & noisy extreme background
                if d_norm > 0.96 || d_norm < 0.03 {
                    continue;
                }
                let dist = (1.1 + (1.0 - d_norm) * depth_span).clamp(MIN_HIT_DIST, MAX_HIT_DIST);
                let ndc_x = 2.0 * (x as f32 / w as f32) - 1.0;

                // Camera looks down -Z, +X right, +Y up
                let rx = ndc_x * tan_h;
                let ry = ndc_y * tan_v;
                let rz = -1.0_f32;
                let rlen = (rx * rx + ry * ry + rz * rz).sqrt();
                let dir_w = quat_rotate(q, [rx / rlen, ry / rlen, rz / rlen]);

                let px = dir_w[0] * dist;
                let py = dir_w[1] * dist;
                let pz = dir_w[2] * dist;

                let key = (
                    (px * inv_vs).round().clamp(-300.0, 300.0) as i16,
                    (py * inv_vs).round().clamp(-300.0, 300.0) as i16,
                    (pz * inv_vs).round().clamp(-300.0, 300.0) as i16,
                );
                let p = idx * 3;
                let cr = rgb[p] as f32;
                let cg = rgb[p + 1] as f32;
                let cb = rgb[p + 2] as f32;

                if let Some(vox) = voxels.get_mut(&key) {
                    let a = 1.0 / (vox.hits.min(10) as f32 + 1.0);
                    vox.r = vox.r * (1.0 - a) + cr * a;
                    vox.g = vox.g * (1.0 - a) + cg * a;
                    vox.b = vox.b * (1.0 - a) + cb * a;
                    vox.hits = vox.hits.saturating_add(1);
                    vox.last_seen = frame_seq;
                } else if voxels.len() < MAX_VOXELS {
                    voxels.insert(
                        key,
                        Voxel {
                            r: cr,
                            g: cg,
                            b: cb,
                            hits: 1,
                            last_seen: frame_seq,
                        },
                    );
                }
            }
        }

        // Evict oldest single-hit noise voxels if map reaches cap
        if voxels.len() >= MAX_VOXELS - 200 {
            let cutoff = frame_seq.saturating_sub(25);
            voxels.retain(|_, v| v.hits >= 2 || v.last_seen >= cutoff);
        }

        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut snap_kb = 0.0_f32;
        if last_emit.elapsed() >= Duration::from_millis(220) {
            let snap = encode_voxel_snapshot(&voxels, job.voxel_mm);
            snap_kb = snap.len() as f32 / 1024.0;
            if let Ok(mut s) = shared.latest_snapshot.lock() {
                *s = Some(snap.clone());
            }
            let _ = tx.send(snap);
            last_emit = Instant::now();
        }

        fps_count += 1;
        let elapsed = fps_start.elapsed().as_secs_f32();
        if elapsed >= 0.7 {
            if let Ok(mut t) = shared.telemetry.lock() {
                t.active = true;
                t.style = job.style;
                t.backend = bname.clone();
                t.fps = fps_count as f32 / elapsed;
                t.infer_ms = infer_ms;
                if snap_kb > 0.0 {
                    t.kb_per_frame = snap_kb;
                }
                t.voxel_count = voxels.len();
            }
            fps_count = 0;
            fps_start = Instant::now();
        }
    }
}
