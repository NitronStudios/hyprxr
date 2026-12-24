mod capture;
mod hands;
mod hyprland;
mod input;
mod state;
mod stream;
mod tls;
mod world_render;

use anyhow::Result;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, State};
use axum::http::header;
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use qrcode::render::unicode;
use qrcode::QrCode;
use serde::Deserialize;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tracing::{info, warn};

use crate::hands::HandProcessor;
use crate::hyprland::HyprlandIpc;
use crate::input::InputBridge;
use crate::state::{AppState, CalibrationConfig, HeadTelemetry, RuntimeStats, ServerEvent};
use crate::stream::StreamManager;

static XR_CLIENTS: AtomicUsize = AtomicUsize::new(0);
static CTRL_CLIENTS: AtomicUsize = AtomicUsize::new(0);

const HTTPS_PORT: u16 = 8443;
const CONTROL_PORT: u16 = 8080;

#[derive(Deserialize)]
struct HandInputJson {
    landmarks: Vec<[f32; 3]>,
    #[serde(default)]
    handedness: String,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientMsg {
    Subscribe {
        monitors: Vec<String>,
    },
    ConfigPatch {
        patch: serde_json::Value,
    },
    Head {
        yaw: f32,
        pitch: f32,
        roll: f32,
        gyro_active: bool,
        render_fps: f32,
        decode_fps: f32,
        codec_active: String,
        #[serde(default)]
        camera_label: String,
        #[serde(default)]
        sensor_mode: String,
    },
    Hand {
        #[serde(default)]
        landmarks: Vec<[f32; 3]>,
        #[serde(default)]
        handedness: String,
        #[serde(default)]
        hands: Vec<HandInputJson>,
        #[serde(default)]
        monitor: String,
    },
    HandLost {
        #[serde(default)]
        monitor: String,
    },
    Gaze {
        monitor: String,
        x: f32,
        y: f32,
    },
    MouseClick {
        button: String,
    },
    MouseDown {
        button: String,
    },
    MouseUp {
        button: String,
    },
    Scroll {
        dy: i32,
    },
    Recenter,
    CreateHeadless {
        width: Option<u32>,
        height: Option<u32>,
        fps: Option<u32>,
    },
    RemoveHeadless {
        name: String,
    },
    RefreshMonitors,
    ClearWorld,
}

#[derive(Deserialize)]
struct CreateMonitorReq {
    width: Option<u32>,
    height: Option<u32>,
    fps: Option<u32>,
}

fn print_banner(primary_url: &str, all_urls: &[String], control_url: &str) {
    println!("\n========================================================");
    println!("  HyprXR — Wireless Linux XR Spatial Desktop (Rust)");
    println!("========================================================");
    println!("  Phone XR URL  : {primary_url}");
    if all_urls.len() > 1 {
        println!("  Other LAN URLs: {}", all_urls[1..].join(", "));
    }
    println!("  PC Control UI : {control_url}");
    println!("  Note          : Chrome warns once for self-signed HTTPS");
    println!("                  Tap 'Advanced' -> 'Proceed' on phone.");
    println!("  Tip           : Use Moto G54 5GHz hotspot for lowest lag!");
    println!("--------------------------------------------------------");
    if let Ok(code) = QrCode::new(primary_url.as_bytes()) {
        let img = code
            .render::<unicode::Dense1x2>()
            .dark_color(unicode::Dense1x2::Light)
            .light_color(unicode::Dense1x2::Dark)
            .build();
        println!("{img}");
    }
    println!("========================================================\n");
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let config_path = project_root.join("config.json");
    let certs_dir = project_root.join("certs");

    let ips = tls::detect_lan_ipv4s();
    let all_urls: Vec<String> = if ips.is_empty() {
        vec![format!("https://127.0.0.1:{HTTPS_PORT}")]
    } else {
        ips.iter()
            .map(|ip| format!("https://{ip}:{HTTPS_PORT}"))
            .collect()
    };
    let primary_url = all_urls[0].clone();
    let tls_cfg = tls::load_or_generate_tls(&certs_dir, &ips).await?;

    let initial_cfg = CalibrationConfig::load_or_default(&config_path);
    let hypr = HyprlandIpc::discover();
    let initial_monitors = hypr.monitors().await.unwrap_or_default();
    if initial_monitors.is_empty() {
        warn!("No Hyprland monitors discovered yet (is HYPRLAND_INSTANCE_SIGNATURE set?)");
    } else {
        info!(
            "Discovered {} Hyprland monitor(s): {}",
            initial_monitors.len(),
            initial_monitors
                .iter()
                .map(|m| format!("{}({}x{}@{:.0})", m.name, m.width, m.height, m.refresh_rate))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    let input = InputBridge::new();
    let uinput_ok = input.is_available();
    let streams = Arc::new(StreamManager::new(initial_cfg.clone()));
    let depth_model = project_root.join("models/depth_anything_v2_small_fp16.onnx");
    let world = Arc::new(world_render::WorldRenderer::start(depth_model));
    let (events_tx, _) = tokio::sync::broadcast::channel::<ServerEvent>(64);

    let state = Arc::new(AppState {
        config_path,
        config: tokio::sync::RwLock::new(initial_cfg.clone()),
        monitors: tokio::sync::RwLock::new(initial_monitors),
        stats: tokio::sync::RwLock::new(RuntimeStats {
            stream_codec: initial_cfg.stream_codec.clone(),
            uinput_available: uinput_ok,
            urls: all_urls.clone(),
            ..Default::default()
        }),
        events: events_tx,
        hypr,
        input: tokio::sync::Mutex::new(input),
        hands: tokio::sync::Mutex::new(HandProcessor::new()),
        streams,
        world,
        project_root: project_root.clone(),
        primary_url: primary_url.clone(),
        all_urls: all_urls.clone(),
    });

    // Periodic stats broadcaster
    {
        let st = state.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(650));
            loop {
                ticker.tick().await;
                let stream_t = st.streams.primary_telemetry().await;
                let world_t = st.world.telemetry();
                let mut stats = st.stats.write().await;
                stats.xr_clients = XR_CLIENTS.load(Ordering::Relaxed);
                stats.control_clients = CTRL_CLIENTS.load(Ordering::Relaxed);
                stats.world_active = world_t.active;
                stats.world_style = world_t.style;
                stats.world_backend = world_t.backend;
                stats.world_fps = world_t.fps;
                stats.world_infer_ms = world_t.infer_ms;
                stats.world_kb = world_t.kb_per_frame;
                stats.world_voxels = world_t.voxel_count;
                if let Some(t) = stream_t {
                    stats.stream_fps = t.fps;
                    stats.stream_kbps = t.kbps;
                    stats.stream_codec = t.codec;
                    stats.stream_width = t.width;
                    stats.stream_height = t.height;
                    stats.encoder_name = t.encoder_name;
                }
                let snapshot = stats.clone();
                drop(stats);
                if snapshot.xr_clients > 0 || snapshot.control_clients > 0 {
                    st.broadcast(ServerEvent::Stats { stats: snapshot });
                }
            }
        });
    }

    let web_dir = project_root.join("web");
    let models_dir = project_root.join("models");

    let xr_router = Router::new()
        .route("/ws/xr", get(ws_xr_handler))
        .route("/ws/control", get(ws_control_handler))
        .route("/api/status", get(api_status))
        .route("/api/config", get(api_get_config).post(api_patch_config))
        .route("/api/monitors", get(api_list_monitors))
        .route("/api/monitors/create", post(api_create_monitor))
        .route("/api/monitors/{name}", delete(api_remove_monitor))
        .route("/api/recenter", post(api_recenter))
        .nest_service("/models", ServeDir::new(models_dir.clone()))
        .fallback_service(ServeDir::new(web_dir.clone()).append_index_html_on_directories(true))
        .layer(CorsLayer::permissive())
        .with_state(state.clone());

    let control_router = Router::new()
        .route("/", get(|| async { Redirect::temporary("/control.html") }))
        .route("/ws/control", get(ws_control_handler))
        .route("/api/status", get(api_status))
        .route("/api/config", get(api_get_config).post(api_patch_config))
        .route("/api/monitors", get(api_list_monitors))
        .route("/api/monitors/create", post(api_create_monitor))
        .route("/api/monitors/{name}", delete(api_remove_monitor))
        .route("/api/recenter", post(api_recenter))
        .nest_service("/models", ServeDir::new(models_dir))
        .fallback_service(ServeDir::new(web_dir))
        .layer(CorsLayer::permissive())
        .with_state(state.clone());

    let control_url = format!("http://127.0.0.1:{CONTROL_PORT}");
    print_banner(&primary_url, &all_urls, &control_url);

    let https_addr = SocketAddr::from(([0, 0, 0, 0], HTTPS_PORT));
    let ctrl_addr = SocketAddr::from(([127, 0, 0, 1], CONTROL_PORT));

    let ctrl_server = tokio::spawn(async move {
        let listener = tokio::net::TcpListener::bind(ctrl_addr).await?;
        axum::serve(listener, control_router).await?;
        Ok::<(), anyhow::Error>(())
    });

    let xr_server = axum_server::bind_rustls(https_addr, tls_cfg)
        .serve(xr_router.into_make_service());

    tokio::select! {
        res = xr_server => {
            if let Err(e) = res {
                warn!("HTTPS server stopped with error: {e}");
            }
        }
        res = ctrl_server => {
            if let Err(e) = res {
                warn!("Control server task error: {e}");
            }
        }
        _ = tokio::signal::ctrl_c() => {
            info!("Shutting down HyprXR...");
        }
    }

    state.input.lock().await.release_all();
    state.streams.stop_all().await;
    Ok(())
}

async fn api_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let stats = state.stats.read().await.clone();
    let cfg = state.config.read().await.clone();
    let monitors = state.monitors.read().await.clone();
    Json(serde_json::json!({
        "primary_url": state.primary_url,
        "urls": state.all_urls,
        "stats": stats,
        "config": cfg,
        "monitors": monitors,
    }))
}

async fn api_get_config(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.config.read().await.clone())
}

async fn api_patch_config(
    State(state): State<Arc<AppState>>,
    Json(patch): Json<serde_json::Value>,
) -> Response {
    match state.update_config_patch(patch).await {
        Ok(cfg) => Json(cfg).into_response(),
        Err(e) => (
            axum::http::StatusCode::BAD_REQUEST,
            [(header::CONTENT_TYPE, "application/json")],
            serde_json::json!({ "error": e.to_string() }).to_string(),
        )
            .into_response(),
    }
}

async fn api_list_monitors(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mons = state.refresh_monitors().await;
    Json(mons)
}

async fn api_create_monitor(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreateMonitorReq>,
) -> Response {
    let w = req.width.unwrap_or(1920);
    let h = req.height.unwrap_or(1080);
    let fps = req.fps.unwrap_or(60);
    match state.hypr.create_headless(w, h, fps).await {
        Ok(name) => {
            let mons = state.refresh_monitors().await;
            state.broadcast(ServerEvent::Toast {
                message: format!("Created virtual monitor {name} ({w}x{h})"),
            });
            Json(serde_json::json!({ "created": name, "monitors": mons })).into_response()
        }
        Err(e) => (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn api_remove_monitor(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    state.streams.stop_monitor(&name).await;
    match state.hypr.remove_headless(&name).await {
        Ok(_) => {
            let mons = state.refresh_monitors().await;
            state.broadcast(ServerEvent::Toast {
                message: format!("Removed virtual monitor {name}"),
            });
            Json(serde_json::json!({ "removed": name, "monitors": mons })).into_response()
        }
        Err(e) => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn api_recenter(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.broadcast(ServerEvent::Recenter);
    Json(serde_json::json!({ "ok": true }))
}

async fn ws_control_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_control_socket(socket, state))
}

async fn handle_control_socket(socket: WebSocket, state: Arc<AppState>) {
    CTRL_CLIENTS.fetch_add(1, Ordering::Relaxed);
    let (mut sender, mut receiver) = socket.split();
    let mut events_rx = state.events.subscribe();

    // Send initial snapshot
    let init_cfg = ServerEvent::Config {
        config: state.config.read().await.clone(),
    };
    let init_mon = ServerEvent::Monitors {
        monitors: state.refresh_monitors().await,
    };
    let init_stats = ServerEvent::Stats {
        stats: state.stats.read().await.clone(),
    };
    for ev in [init_cfg, init_mon, init_stats] {
        if let Ok(txt) = serde_json::to_string(&ev) {
            let _ = sender.send(Message::Text(txt.into())).await;
        }
    }

    loop {
        tokio::select! {
            ev = events_rx.recv() => {
                match ev {
                    Ok(e) => {
                        if let Ok(txt) = serde_json::to_string(&e) {
                            if sender.send(Message::Text(txt.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
            incoming = receiver.next() => {
                match incoming {
                    Some(Ok(Message::Binary(bin))) => {
                        // 0x02 = [type=2, qx f32, qy f32, qz f32, qw f32, camera JPEG...]
                        if bin.len() > 17 && bin[0] == 0x02 {
                            let cfg = state.config.read().await;
                            if cfg.world_scanning && matches!(cfg.world_style.as_str(), "room_3d" | "blocks_3d") {
                                let qx = f32::from_le_bytes([bin[1], bin[2], bin[3], bin[4]]);
                                let qy = f32::from_le_bytes([bin[5], bin[6], bin[7], bin[8]]);
                                let qz = f32::from_le_bytes([bin[9], bin[10], bin[11], bin[12]]);
                                let qw = f32::from_le_bytes([bin[13], bin[14], bin[15], bin[16]]);
                                state.world.submit_scan_frame(
                                    [qx, qy, qz, qw],
                                    bin.slice(17..),
                                    cfg.world_style.clone(),
                                    cfg.world_depth_strength,
                                    cfg.world_voxel_mm,
                                    cfg.world_scanning,
                                );
                            }
                        }
                    }
                    Some(Ok(Message::Text(txt))) => {
                        if let Ok(msg) = serde_json::from_str::<ClientMsg>(&txt) {
                            handle_client_msg(msg, &state).await;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }
    CTRL_CLIENTS.fetch_sub(1, Ordering::Relaxed);
}

async fn ws_xr_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_xr_socket(socket, state))
}

async fn handle_xr_socket(socket: WebSocket, state: Arc<AppState>) {
    let count = XR_CLIENTS.fetch_add(1, Ordering::Relaxed) + 1;
    info!("Phone XR client connected ({count} active)");

    let (mut sender, mut receiver) = socket.split();
    let mut events_rx = state.events.subscribe();

    let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<Message>(4);
    let (world_tx, mut world_rx_out) = tokio::sync::watch::channel::<Option<bytes::Bytes>>(None);

    // Writer task: prioritizes desktop video/control messages, interleaves latest Virtual World frame
    let writer = tokio::spawn(async move {
        loop {
            tokio::select! {
                biased;
                msg = out_rx.recv() => {
                    match msg {
                        Some(m) => {
                            if sender.send(m).await.is_err() { break; }
                        }
                        None => break,
                    }
                }
                res = world_rx_out.changed() => {
                    if res.is_err() { break; }
                    let pkt = world_rx_out.borrow_and_update().clone();
                    if let Some(p) = pkt {
                        if sender.send(Message::Binary(p)).await.is_err() { break; }
                    }
                }
            }
        }
    });

    // Send initial config + monitors
    let init_cfg = state.config.read().await.clone();
    let mons = state.refresh_monitors().await;
    for ev in [
        ServerEvent::Config {
            config: init_cfg.clone(),
        },
        ServerEvent::Monitors {
            monitors: mons.clone(),
        },
    ] {
        if let Ok(txt) = serde_json::to_string(&ev) {
            let _ = out_tx.send(Message::Text(txt.into())).await;
        }
    }

    // Track active video forwarding tasks so switching monitors/codecs restarts cleanly
    let mut video_tasks: Vec<tokio::task::JoinHandle<()>> = Vec::new();
    let mut subscribed_monitors: Vec<String> = if !mons.is_empty() {
        mons.iter().take(2).map(|m| m.name.clone()).collect()
    } else {
        vec![]
    };

    let spawn_video_forwarders =
        |targets: &[String],
         mons: &[crate::state::MonitorInfo],
         state: &Arc<AppState>,
         out_tx: &tokio::sync::mpsc::Sender<Message>,
         tasks: &mut Vec<tokio::task::JoinHandle<()>>| {
            for t in tasks.drain(..) {
                t.abort();
            }
            for name in targets {
                let idx = mons
                    .iter()
                    .find(|m| &m.name == name)
                    .map(|m| m.index)
                    .unwrap_or(0);
                let st = state.clone();
                let mname = name.clone();
                let tx = out_tx.clone();
                tasks.push(tokio::spawn(async move {
                    let mut sub = st.streams.subscribe(&mname, idx).await;
                    let mut need_keyframe = true;
                    if let Some(kf) = sub.keyframe.take() {
                        if tx.try_send(Message::Binary(kf)).is_ok() {
                            need_keyframe = false;
                        }
                    }
                    loop {
                        match sub.rx.recv().await {
                            Ok(frame) => {
                                let is_key = frame.len() > 1 && (frame[1] & 1) == 1;
                                let is_mjpeg = frame.len() > 3 && frame[3] == 2;
                                if need_keyframe && !is_key && !is_mjpeg {
                                    continue;
                                }
                                match tx.try_send(Message::Binary(frame)) {
                                    Ok(()) => {
                                        if is_key || is_mjpeg {
                                            need_keyframe = false;
                                        }
                                    }
                                    Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {
                                        // Drop stale delta frames until next IDR keyframe so latency NEVER builds up!
                                        need_keyframe = true;
                                    }
                                    Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => break,
                                }
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                                need_keyframe = true;
                                continue;
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                        }
                    }
                }));
            }
        };

    spawn_video_forwarders(&subscribed_monitors, &mons, &state, &out_tx, &mut video_tasks);

    // Forward PC-reconstructed 3D Voxel World snapshots (0x04) on a dedicated latest-only watch channel
    // so they NEVER interfere with H.264 desktop keyframes!
    let mut world_rx = state.world.tx.subscribe();
    if let Some(existing) = state.world.latest_snapshot() {
        let _ = world_tx.send(Some(existing));
    }
    let world_fwd = tokio::spawn(async move {
        loop {
            match world_rx.recv().await {
                Ok(pkt) => {
                    let _ = world_tx.send(Some(pkt));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    let mut last_codec = init_cfg.stream_codec.clone();
    let mut last_stream_sig = (
        init_cfg.stream_width,
        init_cfg.stream_fps,
        init_cfg.stream_bitrate_kbps,
        init_cfg.mjpeg_quality,
    );

    loop {
        tokio::select! {
            ev = events_rx.recv() => {
                match ev {
                    Ok(event) => {
                        let needs_resub = match &event {
                            ServerEvent::Config { config } => {
                                let sig = (config.stream_width, config.stream_fps, config.stream_bitrate_kbps, config.mjpeg_quality);
                                let changed = config.stream_codec != last_codec || sig != last_stream_sig;
                                last_codec = config.stream_codec.clone();
                                last_stream_sig = sig;
                                changed
                            }
                            _ => false,
                        };
                        if let Ok(txt) = serde_json::to_string(&event) {
                            if out_tx.try_send(Message::Text(txt.into())).is_err() {
                                // Control events are tiny; skip only if totally backed up
                            }
                        }
                        if needs_resub && !out_tx.is_closed() {
                            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                            if !out_tx.is_closed() {
                                let latest_mons = state.monitors.read().await.clone();
                                spawn_video_forwarders(&subscribed_monitors, &latest_mons, &state, &out_tx, &mut video_tasks);
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
            incoming = receiver.next() => {
                match incoming {
                    Some(Ok(Message::Binary(bin))) => {
                        // 0x02 = [type=2, qx f32, qy f32, qz f32, qw f32, camera JPEG...]
                        if bin.len() > 17 && bin[0] == 0x02 {
                            let cfg = state.config.read().await;
                            if cfg.world_scanning && matches!(cfg.world_style.as_str(), "room_3d" | "blocks_3d") {
                                let qx = f32::from_le_bytes([bin[1], bin[2], bin[3], bin[4]]);
                                let qy = f32::from_le_bytes([bin[5], bin[6], bin[7], bin[8]]);
                                let qz = f32::from_le_bytes([bin[9], bin[10], bin[11], bin[12]]);
                                let qw = f32::from_le_bytes([bin[13], bin[14], bin[15], bin[16]]);
                                state.world.submit_scan_frame(
                                    [qx, qy, qz, qw],
                                    bin.slice(17..),
                                    cfg.world_style.clone(),
                                    cfg.world_depth_strength,
                                    cfg.world_voxel_mm,
                                    cfg.world_scanning,
                                );
                            }
                        }
                    }
                    Some(Ok(Message::Text(txt))) => {
                        if let Ok(msg) = serde_json::from_str::<ClientMsg>(&txt) {
                            match msg {
                                ClientMsg::Subscribe { monitors } => {
                                    subscribed_monitors = monitors;
                                    let latest_mons = state.refresh_monitors().await;
                                    spawn_video_forwarders(&subscribed_monitors, &latest_mons, &state, &out_tx, &mut video_tasks);
                                }
                                other => {
                                    handle_client_msg(other, &state).await;
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }

    for t in video_tasks {
        t.abort();
    }
    world_fwd.abort();
    writer.abort();
    state.input.lock().await.release_all();
    let rem = XR_CLIENTS.fetch_sub(1, Ordering::Relaxed) - 1;
    info!("Phone XR client disconnected ({rem} active)");
    if rem == 0 {
        state.streams.stop_all().await;
    }
}

async fn handle_client_msg(msg: ClientMsg, state: &Arc<AppState>) {
    match msg {
        ClientMsg::ConfigPatch { patch } => {
            let _ = state.update_config_patch(patch).await;
        }
        ClientMsg::Head {
            yaw,
            pitch,
            roll,
            gyro_active,
            render_fps,
            decode_fps,
            codec_active,
            camera_label,
            sensor_mode,
        } => {
            let mut stats = state.stats.write().await;
            stats.head = HeadTelemetry {
                yaw,
                pitch,
                roll,
                gyro_active,
                render_fps,
                decode_fps,
                codec_active,
                camera_label,
                sensor_mode,
            };
        }
        ClientMsg::Hand {
            landmarks,
            handedness,
            hands,
            monitor,
        } => {
            let cfg = state.config.read().await.clone();
            if !cfg.hand_tracking {
                return;
            }
            let target_mon = if monitor.is_empty() {
                cfg.active_monitor.clone()
            } else {
                monitor
            };
            let samples: Vec<crate::hands::HandSample<'_>> = if !hands.is_empty() {
                hands
                    .iter()
                    .map(|h| crate::hands::HandSample {
                        landmarks: &h.landmarks,
                        handedness: &h.handedness,
                    })
                    .collect()
            } else {
                vec![crate::hands::HandSample {
                    landmarks: &landmarks,
                    handedness: &handedness,
                }]
            };

            let action = state.hands.lock().await.process_hands(
                &samples,
                &target_mon,
                cfg.hand_gain,
                cfg.hand_mirror_x,
                cfg.pinch_threshold,
                cfg.dual_hands,
            );

            if action.recenter {
                state.broadcast(ServerEvent::Recenter);
                state.broadcast(ServerEvent::Toast {
                    message: "XR view recentered (dual palms)".into(),
                });
            }

            if cfg.input_mode == "hands" {
                if let Some((dx, dy)) = action.win_move {
                    let _ = state.hypr.move_active_window(dx, dy, true).await;
                }
                if action.toggle_float {
                    let _ = state.hypr.toggle_active_float().await;
                    state.broadcast(ServerEvent::Toast {
                        message: "Toggled window Float / Tile".into(),
                    });
                }
                if action.ws_delta != 0 {
                    let _ = state.hypr.switch_workspace_relative(action.ws_delta).await;
                }
            }

            if cfg.input_mode == "hands" && action.telemetry.detected {
                let mons = state.monitors.read().await.clone();
                let mut input = state.input.lock().await;
                if action.move_cursor {
                    input
                        .move_to_normalized(
                            &state.hypr,
                            &mons,
                            &target_mon,
                            action.telemetry.cursor_x,
                            action.telemetry.cursor_y,
                        )
                        .await;
                }
                input.set_window_drag(action.win_drag);
                input.set_left(action.left_down);
                if action.double_click {
                    input.double_click();
                } else if action.click_left {
                    input.click("left");
                }
                if action.click_right {
                    input.click("right");
                }
                if action.click_middle {
                    input.click("middle");
                }
                if action.scroll_dx != 0 || action.scroll_dy != 0 {
                    input.scroll_xy(action.scroll_dx, action.scroll_dy);
                }
            } else {
                state.input.lock().await.release_all();
            }

            state.stats.write().await.hand = action.telemetry.clone();
            state.broadcast(ServerEvent::Hand {
                hand: action.telemetry,
            });
        }
        ClientMsg::HandLost { monitor } => {
            let cfg = state.config.read().await.clone();
            let action = state
                .hands
                .lock()
                .await
                .on_lost(&monitor, Instant::now());
            if cfg.input_mode == "hands" && action.click_left {
                state.input.lock().await.click("left");
            }
            if !action.left_down && !action.win_drag {
                state.input.lock().await.release_all();
            }
            state.stats.write().await.hand = action.telemetry.clone();
            state.broadcast(ServerEvent::Hand {
                hand: action.telemetry,
            });
        }
        ClientMsg::Gaze { monitor, x, y } => {
            let cfg = state.config.read().await.clone();
            if cfg.input_mode == "gaze" {
                let mons = state.monitors.read().await.clone();
                state
                    .input
                    .lock()
                    .await
                    .move_to_normalized(&state.hypr, &mons, &monitor, x, y)
                    .await;
            }
        }
        ClientMsg::MouseClick { button } => {
            state.input.lock().await.click(&button);
        }
        ClientMsg::MouseDown { button } => {
            let mut input = state.input.lock().await;
            if button == "right" {
                input.set_right(true);
            } else {
                input.set_left(true);
            }
        }
        ClientMsg::MouseUp { button } => {
            let mut input = state.input.lock().await;
            if button == "right" {
                input.set_right(false);
            } else {
                input.set_left(false);
            }
        }
        ClientMsg::Scroll { dy } => {
            state.input.lock().await.scroll(dy);
        }
        ClientMsg::Recenter => {
            state.broadcast(ServerEvent::Recenter);
        }
        ClientMsg::CreateHeadless { width, height, fps } => {
            if let Ok(name) = state
                .hypr
                .create_headless(width.unwrap_or(1920), height.unwrap_or(1080), fps.unwrap_or(60))
                .await
            {
                let _ = state.refresh_monitors().await;
                state.broadcast(ServerEvent::Toast {
                    message: format!("Created {name}"),
                });
            }
        }
        ClientMsg::RemoveHeadless { name } => {
            state.streams.stop_monitor(&name).await;
            if state.hypr.remove_headless(&name).await.is_ok() {
                let _ = state.refresh_monitors().await;
                state.broadcast(ServerEvent::Toast {
                    message: format!("Removed {name}"),
                });
            }
        }
        ClientMsg::RefreshMonitors => {
            let _ = state.refresh_monitors().await;
        }
        ClientMsg::ClearWorld => {
            state.world.clear_scan();
            state.broadcast(ServerEvent::Toast {
                message: "Cleared 3D room scan".into(),
            });
        }
        ClientMsg::Subscribe { .. } => {}
    }
}
