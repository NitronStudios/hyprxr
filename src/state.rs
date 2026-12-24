use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CalibrationConfig {
    // Lens & stereo parameters (tuned for generic ₹600 VR Box / Cardboard headsets on 20:9 phones)
    pub ipd_mm: f32,
    pub eye_sep_mm: f32,
    pub phone_width_mm: f32,
    pub lens_center_x: f32,
    pub lens_center_y: f32,
    pub fusion_test: bool,
    pub head_track_gain: f32,
    pub k1: f32,
    pub k2: f32,
    pub fov_deg: f32,
    pub eye_scale: f32,
    pub chromatic_aberration: bool,
    pub stereo_enabled: bool,

    // Virtual monitor placement in 3D space
    pub screen_distance: f32,
    pub screen_width: f32,
    pub screen_curve: f32,
    pub screen_x_offset: f32,
    pub screen_y_offset: f32,
    pub screen_separation: f32,
    pub active_monitor: String,
    pub show_grid: bool,
    pub show_hud: bool,

    // XR passthrough & rear camera
    pub passthrough: bool,
    pub passthrough_dim: f32,
    pub passthrough_scale: f32,
    pub preferred_camera_id: String,

    // Real 3D Virtual World & Persistent Room Reconstruction (Depth Anything V2 CUDA -> 3D Voxels!)
    pub world_style: String, // "off" | "room_3d" | "blocks_3d" | "studio_3d" | "space_3d"
    pub world_depth_strength: f32,
    pub world_fps: u32,
    pub world_scanning: bool,
    pub world_voxel_mm: u16,

    // Hand tracking & input
    pub hand_tracking: bool,
    pub dual_hands: bool,
    pub input_mode: String, // "hands" | "gaze" | "off"
    pub hand_gain: f32,
    pub hand_mirror_x: bool,
    pub hand_fps: u32,
    pub pinch_threshold: f32,
    pub dwell_click: bool,
    pub dwell_ms: u32,

    // Video streaming
    pub stream_codec: String, // "h264" | "mjpeg"
    pub stream_width: u32,
    pub stream_fps: u32,
    pub stream_bitrate_kbps: u32,
    pub mjpeg_quality: u8,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            ipd_mm: 63.0,
            eye_sep_mm: 61.0,
            phone_width_mm: 150.5, // Moto G54 5G landscape width (2400px / 405.1dpi * 25.4)
            lens_center_x: 0.0,
            lens_center_y: 0.0,
            fusion_test: false,
            head_track_gain: 1.0,
            k1: 0.22,
            k2: 0.06,
            fov_deg: 86.0,
            eye_scale: 0.90,
            chromatic_aberration: false, // off by default for razor-sharp desktop text
            stereo_enabled: true,

            screen_distance: 1.50,
            screen_width: 2.60,
            screen_curve: 0.30,
            screen_x_offset: 0.0,
            screen_y_offset: 0.0,
            screen_separation: 0.16,
            active_monitor: String::new(),
            show_grid: true,
            show_hud: true,

            passthrough: true,
            passthrough_dim: 0.26,
            passthrough_scale: 1.08,
            preferred_camera_id: String::new(),

            world_style: "off".to_string(),
            world_depth_strength: 1.0,
            world_fps: 8,
            world_scanning: true,
            world_voxel_mm: 110,

            hand_tracking: true,
            dual_hands: true,
            input_mode: "hands".to_string(),
            hand_gain: 1.45,
            hand_mirror_x: false,
            hand_fps: 8,
            pinch_threshold: 0.48,
            dwell_click: false,
            dwell_ms: 750,

            stream_codec: "h264".to_string(),
            stream_width: 1920,
            stream_fps: 60,
            stream_bitrate_kbps: 14000,
            mjpeg_quality: 75,
        }
    }
}

impl CalibrationConfig {
    pub fn load_or_default(path: &Path) -> Self {
        if let Ok(data) = std::fs::read_to_string(path) {
            if let Ok(cfg) = serde_json::from_str::<Self>(&data) {
                return cfg;
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorInfo {
    pub id: i64,
    pub index: u8,
    pub name: String,
    pub width: i32,
    pub height: i32,
    pub x: i32,
    pub y: i32,
    pub scale: f64,
    pub refresh_rate: f64,
    pub focused: bool,
    pub is_headless: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HandTelemetry {
    pub detected: bool,
    pub hands_count: u8,
    pub gesture: String,
    pub click_event: String,
    pub recenter_progress: f32,
    pub cursor_x: f32,
    pub cursor_y: f32,
    pub monitor: String,
    pub pinch_ratio: f32,
    pub right_pinch_ratio: f32,
    pub pinching: bool,
    pub right_pinching: bool,
    pub middle_pinching: bool,
    pub scrolling: bool,
    pub window_moving: bool,
    pub dual_transforming: bool,
    pub handedness: String,
    pub fps: f32,
    pub landmarks: Vec<[f32; 3]>,
    pub secondary_landmarks: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HeadTelemetry {
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub gyro_active: bool,
    pub render_fps: f32,
    pub decode_fps: f32,
    pub codec_active: String,
    pub camera_label: String,
    pub sensor_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RuntimeStats {
    pub xr_clients: usize,
    pub control_clients: usize,
    pub stream_fps: f32,
    pub stream_kbps: f32,
    pub stream_codec: String,
    pub stream_width: u32,
    pub stream_height: u32,
    pub encoder_name: String,
    pub uinput_available: bool,
    pub urls: Vec<String>,
    pub head: HeadTelemetry,
    pub hand: HandTelemetry,
    pub world_active: bool,
    pub world_style: String,
    pub world_backend: String,
    pub world_fps: f32,
    pub world_infer_ms: f32,
    pub world_kb: f32,
    pub world_voxels: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    Config { config: CalibrationConfig },
    Monitors { monitors: Vec<MonitorInfo> },
    Stats { stats: RuntimeStats },
    Hand { hand: HandTelemetry },
    Recenter,
    RequestKeyframe,
    Toast { message: String },
}

pub struct AppState {
    pub config_path: PathBuf,
    pub config: RwLock<CalibrationConfig>,
    pub monitors: RwLock<Vec<MonitorInfo>>,
    pub stats: RwLock<RuntimeStats>,
    pub events: broadcast::Sender<ServerEvent>,
    pub hypr: crate::hyprland::HyprlandIpc,
    pub input: tokio::sync::Mutex<crate::input::InputBridge>,
    pub hands: tokio::sync::Mutex<crate::hands::HandProcessor>,
    pub streams: Arc<crate::stream::StreamManager>,
    pub world: Arc<crate::world_render::WorldRenderer>,
    #[allow(dead_code)]
    pub project_root: PathBuf,
    pub primary_url: String,
    pub all_urls: Vec<String>,
}

impl AppState {
    pub fn broadcast(&self, ev: ServerEvent) {
        let _ = self.events.send(ev);
    }

    pub async fn update_config_patch(&self, patch: serde_json::Value) -> Result<CalibrationConfig> {
        let mut cfg = self.config.write().await;
        let mut current = serde_json::to_value(&*cfg)?;
        if let (Some(dst), Some(src)) = (current.as_object_mut(), patch.as_object()) {
            for (k, v) in src {
                if dst.contains_key(k) {
                    dst.insert(k.clone(), v.clone());
                }
            }
        }
        let mut updated: CalibrationConfig = serde_json::from_value(current)?;
        // Clamp safety bounds
        updated.ipd_mm = updated.ipd_mm.clamp(45.0, 80.0);
        updated.eye_sep_mm = updated.eye_sep_mm.clamp(38.0, 85.0);
        updated.phone_width_mm = updated.phone_width_mm.clamp(110.0, 190.0);
        updated.lens_center_x = updated.lens_center_x.clamp(-0.10, 0.10);
        updated.lens_center_y = updated.lens_center_y.clamp(-0.18, 0.18);
        updated.head_track_gain = updated.head_track_gain.clamp(0.5, 2.5);
        updated.k1 = updated.k1.clamp(-0.3, 0.9);
        updated.k2 = updated.k2.clamp(-0.3, 0.6);
        updated.fov_deg = updated.fov_deg.clamp(55.0, 125.0);
        updated.eye_scale = updated.eye_scale.clamp(0.45, 1.3);
        updated.screen_distance = updated.screen_distance.clamp(0.7, 5.0);
        updated.screen_width = updated.screen_width.clamp(0.6, 6.0);
        updated.screen_curve = updated.screen_curve.clamp(0.0, 1.0);
        updated.screen_x_offset = updated.screen_x_offset.clamp(-2.0, 2.0);
        updated.screen_y_offset = updated.screen_y_offset.clamp(-1.2, 1.2);
        updated.screen_separation = updated.screen_separation.clamp(0.0, 0.8);
        updated.passthrough_dim = updated.passthrough_dim.clamp(0.0, 0.9);
        updated.passthrough_scale = updated.passthrough_scale.clamp(0.5, 2.5);
        updated.hand_gain = updated.hand_gain.clamp(0.7, 3.0);
        updated.hand_fps = updated.hand_fps.clamp(5, 30);
        updated.pinch_threshold = updated.pinch_threshold.clamp(0.18, 0.8);
        updated.dwell_ms = updated.dwell_ms.clamp(300, 2000);
        updated.stream_width = updated.stream_width.clamp(640, 1920) & !1;
        updated.stream_fps = updated.stream_fps.clamp(15, 90);
        updated.stream_bitrate_kbps = updated.stream_bitrate_kbps.clamp(1000, 25000);
        updated.mjpeg_quality = updated.mjpeg_quality.clamp(30, 92);
        if updated.stream_codec != "mjpeg" {
            updated.stream_codec = "h264".to_string();
        }
        if !matches!(updated.input_mode.as_str(), "hands" | "gaze" | "off") {
            updated.input_mode = "hands".to_string();
        }
        if !matches!(
            updated.world_style.as_str(),
            "off" | "room_3d" | "blocks_3d" | "studio_3d" | "space_3d"
        ) {
            updated.world_style = "off".to_string();
        }
        updated.world_depth_strength = updated.world_depth_strength.clamp(0.3, 1.8);
        updated.world_fps = updated.world_fps.clamp(2, 20);
        updated.world_voxel_mm = updated.world_voxel_mm.clamp(60, 220);

        let stream_changed = cfg.stream_codec != updated.stream_codec
            || cfg.stream_width != updated.stream_width
            || cfg.stream_fps != updated.stream_fps
            || cfg.stream_bitrate_kbps != updated.stream_bitrate_kbps
            || cfg.mjpeg_quality != updated.mjpeg_quality;

        *cfg = updated.clone();
        let _ = cfg.save(&self.config_path);
        drop(cfg);

        if updated.input_mode == "off" {
            self.input.lock().await.release_all();
        }
        self.broadcast(ServerEvent::Config {
            config: updated.clone(),
        });
        if stream_changed {
            self.streams.reconfigure_all(&updated).await;
        }
        Ok(updated)
    }

    pub async fn refresh_monitors(&self) -> Vec<MonitorInfo> {
        let mons = self.hypr.monitors().await.unwrap_or_default();
        *self.monitors.write().await = mons.clone();
        self.broadcast(ServerEvent::Monitors {
            monitors: mons.clone(),
        });
        mons
    }
}
