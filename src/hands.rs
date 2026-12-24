use crate::state::HandTelemetry;
use std::f32::consts::TAU;
use std::time::Instant;

/// Adaptive 1€ Filter for rock-steady yet snappy XR cursor tracking.
struct OneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
    t_prev: Option<Instant>,
}

impl OneEuroFilter {
    fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: 0.0,
            t_prev: None,
        }
    }

    fn alpha(dt: f32, cutoff: f32) -> f32 {
        let r = TAU * cutoff * dt;
        r / (r + 1.0)
    }

    fn filter(&mut self, x: f32, now: Instant) -> f32 {
        let Some(t_prev) = self.t_prev else {
            self.t_prev = Some(now);
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            return x;
        };
        let dt = now.duration_since(t_prev).as_secs_f32().clamp(0.001, 0.25);
        let x_prev = self.x_prev.unwrap_or(x);
        let dx = (x - x_prev) / dt;
        let a_d = Self::alpha(dt, self.d_cutoff);
        let edx = a_d * dx + (1.0 - a_d) * self.dx_prev;
        let cutoff = self.min_cutoff + self.beta * edx.abs();
        let a = Self::alpha(dt, cutoff);
        let out = a * x + (1.0 - a) * x_prev;
        self.t_prev = Some(now);
        self.x_prev = Some(out);
        self.dx_prev = edx;
        out
    }

    fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
        self.t_prev = None;
    }
}

pub struct HandSample<'a> {
    pub landmarks: &'a [[f32; 3]],
    pub handedness: &'a str,
}

pub struct HandAction {
    pub telemetry: HandTelemetry,
    pub move_cursor: bool,
    pub left_down: bool,
    pub click_left: bool,
    pub double_click: bool,
    pub click_right: bool,
    pub click_middle: bool,
    pub win_drag: bool,
    pub scroll_dx: i32,
    pub scroll_dy: i32,
    pub ws_delta: i32,
    pub toggle_float: bool,
    pub recenter: bool,
    /// Relative move delta applied to active Hyprland desktop window: (dx_px, dy_px)
    pub win_move: Option<(i32, i32)>,
}

impl HandAction {
    fn empty(telemetry: HandTelemetry) -> Self {
        Self {
            telemetry,
            move_cursor: false,
            left_down: false,
            click_left: false,
            double_click: false,
            click_right: false,
            click_middle: false,
            win_drag: false,
            scroll_dx: 0,
            scroll_dy: 0,
            ws_delta: 0,
            toggle_float: false,
            recenter: false,
            win_move: None,
        }
    }
}

struct Pose {
    pinch_ratio: f32,
    right_ratio: f32,
    middle_ratio: f32,
    index_up: bool,
    middle_up: bool,
    ring_up: bool,
    pinky_up: bool,
    palm_x: f32,
    palm_y: f32,
    is_fist: bool,
    is_open: bool,
    is_peace: bool,
}

pub struct HandProcessor {
    fx: OneEuroFilter,
    fy: OneEuroFilter,

    // Single-hand left pinch click vs drag vs double-click state
    pinching: bool,
    pinch_down_at: Option<Instant>,
    pinch_start_pos: (f32, f32),
    left_dragging: bool,
    last_click_at: Option<Instant>,

    // Edge-triggered secondary pinches
    right_pinching: bool,
    last_right_at: Option<Instant>,
    middle_pinching: bool,
    last_middle_at: Option<Instant>,

    // 2D Scroll state (peace sign)
    scrolling: bool,
    last_scroll_pos: Option<(f32, f32)>,
    scroll_accum_x: f32,
    scroll_accum_y: f32,

    // Window move/reposition (single-hand closed fist)
    fist_since: Option<Instant>,
    window_moving: bool,

    // Dual-hand Hyprland window move/reposition (both hands pinch — no resize)
    dual_transforming: bool,
    dual_prev_mid: Option<(f32, f32)>,

    // Dual-hand peace sign -> toggle window float/tile
    dual_peace_since: Option<Instant>,
    last_float_toggle_at: Option<Instant>,

    // Dual-hand workspace swipe (both fists)
    dual_fist_prev_x: Option<f32>,
    last_ws_swipe_at: Option<Instant>,

    // Dual-hand open palms steady hold -> Recenter XR view
    dual_open_since: Option<Instant>,
    dual_recenter_fired: bool,

    last_cursor: (f32, f32),
    last_seen: Option<Instant>,
    fps_window_start: Instant,
    fps_frames: u32,
    current_fps: f32,
}

impl HandProcessor {
    pub fn new() -> Self {
        Self {
            fx: OneEuroFilter::new(1.35, 16.0, 1.0),
            fy: OneEuroFilter::new(1.35, 16.0, 1.0),
            pinching: false,
            pinch_down_at: None,
            pinch_start_pos: (0.5, 0.5),
            left_dragging: false,
            last_click_at: None,
            right_pinching: false,
            last_right_at: None,
            middle_pinching: false,
            last_middle_at: None,
            scrolling: false,
            last_scroll_pos: None,
            scroll_accum_x: 0.0,
            scroll_accum_y: 0.0,
            fist_since: None,
            window_moving: false,
            dual_transforming: false,
            dual_prev_mid: None,
            dual_peace_since: None,
            last_float_toggle_at: None,
            dual_fist_prev_x: None,
            last_ws_swipe_at: None,
            dual_open_since: None,
            dual_recenter_fired: false,
            last_cursor: (0.5, 0.5),
            last_seen: None,
            fps_window_start: Instant::now(),
            fps_frames: 0,
            current_fps: 0.0,
        }
    }

    fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        (dx * dx + dy * dy).sqrt()
    }

    fn analyze_pose(lm: &[[f32; 3]]) -> Pose {
        let wrist = lm[0];
        let thumb_tip = lm[4];
        let index_pip = lm[6];
        let index_tip = lm[8];
        let middle_mcp = lm[9];
        let middle_pip = lm[10];
        let middle_tip = lm[12];
        let ring_pip = lm[14];
        let ring_tip = lm[16];
        let pinky_pip = lm[18];
        let pinky_tip = lm[20];

        let palm_size = Self::dist2(wrist, middle_mcp).max(0.03);
        let pinch_ratio = Self::dist2(thumb_tip, index_tip) / palm_size;
        let right_ratio = Self::dist2(thumb_tip, middle_tip) / palm_size;
        let middle_ratio = Self::dist2(thumb_tip, ring_tip) / palm_size;

        // Tip distance from wrist relative to PIP distance works even when hand tilts toward/away from camera!
        let ext = |tip: [f32; 3], pip: [f32; 3]| -> bool {
            Self::dist2(wrist, tip) > Self::dist2(wrist, pip) * 1.12
        };
        let curl = |tip: [f32; 3], pip: [f32; 3]| -> bool {
            Self::dist2(wrist, tip) < Self::dist2(wrist, pip) * 1.05
        };

        let index_up = ext(index_tip, index_pip);
        let middle_up = ext(middle_tip, middle_pip);
        let ring_up = ext(ring_tip, ring_pip);
        let pinky_up = ext(pinky_tip, pinky_pip);

        let is_fist = curl(index_tip, index_pip)
            && curl(middle_tip, middle_pip)
            && curl(ring_tip, ring_pip)
            && curl(pinky_tip, pinky_pip);
        let is_open = index_up && middle_up && ring_up && pinky_up;
        let is_peace = index_up
            && middle_up
            && curl(ring_tip, ring_pip)
            && curl(pinky_tip, pinky_pip);

        Pose {
            pinch_ratio,
            right_ratio,
            middle_ratio,
            index_up,
            middle_up,
            ring_up,
            pinky_up,
            palm_x: (wrist[0] + middle_mcp[0]) * 0.5,
            palm_y: (wrist[1] + middle_mcp[1]) * 0.5,
            is_fist,
            is_open,
            is_peace,
        }
    }

    pub fn process_hands(
        &mut self,
        hands: &[HandSample<'_>],
        monitor: &str,
        gain: f32,
        mirror_x: bool,
        pinch_threshold: f32,
        dual_enabled: bool,
    ) -> HandAction {
        let now = Instant::now();
        self.fps_frames += 1;
        let elapsed = now.duration_since(self.fps_window_start).as_secs_f32();
        if elapsed >= 0.75 {
            self.current_fps = self.fps_frames as f32 / elapsed;
            self.fps_frames = 0;
            self.fps_window_start = now;
        }

        let valid: Vec<&HandSample<'_>> = hands.iter().filter(|h| h.landmarks.len() >= 21).collect();
        if valid.is_empty() {
            return self.on_lost(monitor, now);
        }
        self.last_seen = Some(now);

        // Sort so primary cursor hand is consistent (prefer "Right", else rightmost in view)
        let (primary, secondary) = if valid.len() >= 2 {
            if valid[0].handedness.eq_ignore_ascii_case("Right") {
                (valid[0], Some(valid[1]))
            } else if valid[1].handedness.eq_ignore_ascii_case("Right") {
                (valid[1], Some(valid[0]))
            } else if valid[0].landmarks[0][0] >= valid[1].landmarks[0][0] {
                (valid[0], Some(valid[1]))
            } else {
                (valid[1], Some(valid[0]))
            }
        } else {
            (valid[0], None)
        };

        let p1 = Self::analyze_pose(primary.landmarks);
        let p2_opt = secondary.map(|s| Self::analyze_pose(s.landmarks));
        let secondary_lm = secondary.map(|s| s.landmarks.to_vec()).unwrap_or_default();

        // ---------------- DUAL-HAND GESTURES ----------------
        if dual_enabled {
            if let Some(p2) = &p2_opt {
                let both_pinched = p1.pinch_ratio < pinch_threshold * 1.15
                    && p2.pinch_ratio < pinch_threshold * 1.15;
                let both_fists = p1.is_fist && p2.is_fist;
                let both_peace = p1.is_peace && p2.is_peace && !both_pinched;
                let both_open = p1.is_open && p2.is_open && !both_pinched;

                let norm_x = |x: f32| if mirror_x { 1.0 - x } else { x };
                let x1 = norm_x(p1.palm_x);
                let x2 = norm_x(p2.palm_x);
                let mid = ((x1 + x2) * 0.5, (p1.palm_y + p2.palm_y) * 0.5);

                // 1) Dual-hand pinch -> Move / Reposition the active Hyprland window inside the desktop (no resize)
                if both_pinched {
                    self.release_single_states();
                    self.dual_fist_prev_x = None;
                    self.dual_peace_since = None;
                    self.dual_open_since = None;
                    self.dual_recenter_fired = false;

                    let mut win_move = None;
                    if self.dual_transforming {
                        if let Some(pm) = self.dual_prev_mid {
                            let dx = ((mid.0 - pm.0) * 1800.0).round() as i32;
                            let dy = ((mid.1 - pm.1) * 1150.0).round() as i32;
                            let fdx = if dx.abs() >= 3 { dx.clamp(-180, 180) } else { 0 };
                            let fdy = if dy.abs() >= 3 { dy.clamp(-140, 140) } else { 0 };
                            if fdx != 0 || fdy != 0 {
                                win_move = Some((fdx, fdy));
                            }
                        }
                    }
                    self.dual_transforming = true;
                    self.dual_prev_mid = Some(mid);

                    let mut out = HandAction::empty(HandTelemetry {
                        detected: true,
                        hands_count: 2,
                        gesture: "win_move".to_string(),
                        click_event: if win_move.is_some() { "win_move".into() } else { String::new() },
                        cursor_x: mid.0,
                        cursor_y: mid.1,
                        monitor: monitor.to_string(),
                        pinch_ratio: p1.pinch_ratio,
                        right_pinch_ratio: p1.right_ratio,
                        window_moving: true,
                        dual_transforming: true,
                        handedness: "Both".to_string(),
                        fps: self.current_fps,
                        landmarks: primary.landmarks.to_vec(),
                        secondary_landmarks: secondary_lm,
                        ..Default::default()
                    });
                    out.win_move = win_move;
                    return out;
                } else {
                    self.dual_transforming = false;
                    self.dual_prev_mid = None;
                }

                // 2) Dual-hand peace signs (hold 350ms) -> Toggle Hyprland Window Float <-> Tile!
                if both_peace {
                    self.release_single_states();
                    self.dual_fist_prev_x = None;
                    self.dual_open_since = None;
                    self.dual_recenter_fired = false;

                    let start = *self.dual_peace_since.get_or_insert(now);
                    let cooldown_ok = self
                        .last_float_toggle_at
                        .map(|t| now.duration_since(t).as_millis() > 800)
                        .unwrap_or(true);
                    let mut toggle_float = false;
                    let mut click_event = String::new();
                    if cooldown_ok && now.duration_since(start).as_millis() >= 350 {
                        toggle_float = true;
                        click_event = "toggle_float".into();
                        self.last_float_toggle_at = Some(now);
                        self.dual_peace_since = None;
                    }
                    let mut out = HandAction::empty(HandTelemetry {
                        detected: true,
                        hands_count: 2,
                        gesture: "toggle_float".to_string(),
                        click_event,
                        cursor_x: mid.0,
                        cursor_y: mid.1,
                        monitor: monitor.to_string(),
                        handedness: "Both".to_string(),
                        fps: self.current_fps,
                        landmarks: primary.landmarks.to_vec(),
                        secondary_landmarks: secondary_lm,
                        ..Default::default()
                    });
                    out.toggle_float = toggle_float;
                    return out;
                } else {
                    self.dual_peace_since = None;
                }

                // 3) Dual-hand fists swipe -> Switch Hyprland Workspace left/right!
                if both_fists {
                    self.release_single_states();
                    self.dual_open_since = None;
                    self.dual_recenter_fired = false;

                    let mut ws_delta = 0;
                    let mut click_event = String::new();
                    let ready = self
                        .last_ws_swipe_at
                        .map(|t| now.duration_since(t).as_millis() > 650)
                        .unwrap_or(true);
                    if let Some(prev_x) = self.dual_fist_prev_x {
                        let dx = mid.0 - prev_x;
                        if ready && dx.abs() > 0.14 {
                            ws_delta = if dx > 0.0 { 1 } else { -1 };
                            click_event = if ws_delta > 0 { "ws_next".into() } else { "ws_prev".into() };
                            self.last_ws_swipe_at = Some(now);
                            self.dual_fist_prev_x = Some(mid.0);
                        }
                    } else {
                        self.dual_fist_prev_x = Some(mid.0);
                    }

                    let mut out = HandAction::empty(HandTelemetry {
                        detected: true,
                        hands_count: 2,
                        gesture: "ws_swipe".to_string(),
                        click_event,
                        cursor_x: mid.0,
                        cursor_y: mid.1,
                        monitor: monitor.to_string(),
                        handedness: "Both".to_string(),
                        fps: self.current_fps,
                        landmarks: primary.landmarks.to_vec(),
                        secondary_landmarks: secondary_lm,
                        ..Default::default()
                    });
                    out.ws_delta = ws_delta;
                    return out;
                } else {
                    self.dual_fist_prev_x = None;
                }

                // 3) Dual-hand open palms steady hold (1.1s) -> Recenter XR View!
                if both_open {
                    let start = *self.dual_open_since.get_or_insert(now);
                    let prog = (now.duration_since(start).as_secs_f32() / 1.1).clamp(0.0, 1.0);
                    let mut recenter = false;
                    let mut click_event = String::new();
                    if prog >= 1.0 && !self.dual_recenter_fired {
                        self.dual_recenter_fired = true;
                        recenter = true;
                        click_event = "recenter".into();
                    }
                    let mut out = HandAction::empty(HandTelemetry {
                        detected: true,
                        hands_count: 2,
                        gesture: "recenter_hold".to_string(),
                        click_event,
                        recenter_progress: prog,
                        cursor_x: self.last_cursor.0,
                        cursor_y: self.last_cursor.1,
                        monitor: monitor.to_string(),
                        handedness: "Both".to_string(),
                        fps: self.current_fps,
                        landmarks: primary.landmarks.to_vec(),
                        secondary_landmarks: secondary_lm,
                        ..Default::default()
                    });
                    out.recenter = recenter;
                    return out;
                } else {
                    self.dual_open_since = None;
                    self.dual_recenter_fired = false;
                }
            } else {
                self.dual_transforming = false;
                self.dual_prev_mid = None;
                self.dual_peace_since = None;
                self.dual_fist_prev_x = None;
                self.dual_open_since = None;
                self.dual_recenter_fired = false;
            }
        }

        // ---------------- SINGLE-HAND GESTURES ----------------
        let thumb_tip = primary.landmarks[4];
        let index_mcp = primary.landmarks[5];
        let index_tip = primary.landmarks[8];

        // Anchor shifts slightly toward MCP during pinch so pinching barely nudges cursor!
        let anchor_x = if self.pinching || self.right_pinching || self.middle_pinching {
            index_mcp[0] * 0.65 + (thumb_tip[0] + index_tip[0]) * 0.5 * 0.35
        } else if p1.is_fist {
            p1.palm_x
        } else {
            index_tip[0] * 0.72 + index_mcp[0] * 0.28
        };
        let anchor_y = if self.pinching || self.right_pinching || self.middle_pinching {
            index_mcp[1] * 0.65 + (thumb_tip[1] + index_tip[1]) * 0.5 * 0.35
        } else if p1.is_fist {
            p1.palm_y
        } else {
            index_tip[1] * 0.72 + index_mcp[1] * 0.28
        };

        let raw_x = if mirror_x { 1.0 - anchor_x } else { anchor_x };
        let gained_x = ((raw_x - 0.5) * gain + 0.5).clamp(0.0, 1.0);
        let gained_y = ((anchor_y - 0.5) * gain + 0.5).clamp(0.0, 1.0);
        let cursor_x = self.fx.filter(gained_x, now).clamp(0.0, 1.0);
        let cursor_y = self.fy.filter(gained_y, now).clamp(0.0, 1.0);
        self.last_cursor = (cursor_x, cursor_y);

        let mut click_left = false;
        let mut double_click = false;
        let mut click_right = false;
        let mut click_middle = false;
        let mut scroll_dx = 0;
        let mut scroll_dy = 0;
        let mut click_event = String::new();

        // 1) Closed Fist held > 120ms -> Move / Reposition Hyprland Window (SUPER + BTN_LEFT drag)
        if p1.is_fist && !self.pinching {
            let start = *self.fist_since.get_or_insert(now);
            if now.duration_since(start).as_millis() > 120 {
                self.window_moving = true;
            }
            self.scrolling = false;
            self.last_scroll_pos = None;
            self.right_pinching = false;
            self.middle_pinching = false;
        } else {
            self.fist_since = None;
            self.window_moving = false;
        }

        // 2) Peace Sign -> Smooth 2D Scroll (with deadzone)
        if !self.window_moving && p1.is_peace && p1.pinch_ratio > pinch_threshold * 1.15 {
            self.scrolling = true;
            self.pinching = false;
            self.left_dragging = false;
            self.pinch_down_at = None;
            if let Some((px, py)) = self.last_scroll_pos {
                let dx = cursor_x - px;
                let dy = py - cursor_y;
                if dy.abs() > 0.006 {
                    self.scroll_accum_y += dy * 30.0;
                    if self.scroll_accum_y.abs() >= 1.0 {
                        scroll_dy = self.scroll_accum_y.trunc() as i32;
                        self.scroll_accum_y -= scroll_dy as f32;
                    }
                }
                if dx.abs() > 0.008 {
                    self.scroll_accum_x += dx * 20.0;
                    if self.scroll_accum_x.abs() >= 1.0 {
                        scroll_dx = self.scroll_accum_x.trunc() as i32;
                        self.scroll_accum_x -= scroll_dx as f32;
                    }
                }
            }
            self.last_scroll_pos = Some((cursor_x, cursor_y));
        } else {
            self.scrolling = false;
            self.last_scroll_pos = None;
            self.scroll_accum_x = 0.0;
            self.scroll_accum_y = 0.0;
        }

        // 3) Thumb + Index Pinch -> Tap = Left Click / Double-Click, Hold/Move = Drag!
        let enter_p = pinch_threshold;
        let exit_p = pinch_threshold * 1.38;
        if !self.window_moving && !self.scrolling {
            if !self.pinching && p1.pinch_ratio < enter_p {
                self.pinching = true;
                self.pinch_down_at = Some(now);
                self.pinch_start_pos = (cursor_x, cursor_y);
                self.left_dragging = false;
            } else if self.pinching {
                let held_ms = self
                    .pinch_down_at
                    .map(|t| now.duration_since(t).as_millis())
                    .unwrap_or(0);
                let moved = ((cursor_x - self.pinch_start_pos.0).powi(2)
                    + (cursor_y - self.pinch_start_pos.1).powi(2))
                .sqrt();
                if p1.pinch_ratio > exit_p {
                    // Pinch released: if it wasn't promoted to a drag, fire crisp Left or Double Click!
                    if !self.left_dragging {
                        let is_dbl = self
                            .last_click_at
                            .map(|t| now.duration_since(t).as_millis() < 650)
                            .unwrap_or(false);
                        if is_dbl {
                            double_click = true;
                            click_event = "double".into();
                            self.last_click_at = None;
                        } else {
                            click_left = true;
                            click_event = "left".into();
                            self.last_click_at = Some(now);
                        }
                    }
                    self.pinching = false;
                    self.left_dragging = false;
                    self.pinch_down_at = None;
                } else if held_ms > 650 && moved > 0.032 {
                    // Only promote to hold-and-drag after an intentional hold + move (works cleanly even at 3-5 hand FPS!)
                    self.left_dragging = true;
                }
            }
        }

        // 4) Thumb + Middle Pinch -> Single edge-triggered Right Click (480ms cooldown)
        let enter_r = (pinch_threshold * 0.90).max(0.22);
        let exit_r = enter_r * 1.40;
        if !self.window_moving && !self.scrolling && !self.pinching {
            if !self.right_pinching && p1.right_ratio < enter_r {
                self.right_pinching = true;
                let ready = self
                    .last_right_at
                    .map(|t| now.duration_since(t).as_millis() > 480)
                    .unwrap_or(true);
                if ready {
                    click_right = true;
                    click_event = "right".into();
                    self.last_right_at = Some(now);
                }
            } else if self.right_pinching && p1.right_ratio > exit_r {
                self.right_pinching = false;
            }
        } else {
            self.right_pinching = false;
        }

        // 5) Thumb + Ring Pinch -> Single edge-triggered Middle Click (520ms cooldown)
        let enter_m = (pinch_threshold * 0.88).max(0.22);
        let exit_m = enter_m * 1.40;
        if !self.window_moving && !self.scrolling && !self.pinching && !self.right_pinching {
            if !self.middle_pinching && p1.middle_ratio < enter_m {
                self.middle_pinching = true;
                let ready = self
                    .last_middle_at
                    .map(|t| now.duration_since(t).as_millis() > 520)
                    .unwrap_or(true);
                if ready {
                    click_middle = true;
                    click_event = "middle".into();
                    self.last_middle_at = Some(now);
                }
            } else if self.middle_pinching && p1.middle_ratio > exit_m {
                self.middle_pinching = false;
            }
        } else {
            self.middle_pinching = false;
        }

        let gesture = if self.window_moving {
            "window_move"
        } else if self.left_dragging {
            "drag"
        } else if self.pinching {
            "pinch"
        } else if self.right_pinching {
            "right_click"
        } else if self.middle_pinching {
            "middle_click"
        } else if self.scrolling {
            "scroll"
        } else if p1.index_up && !p1.middle_up && !p1.ring_up && !p1.pinky_up {
            "point"
        } else {
            "open"
        };

        HandAction {
            telemetry: HandTelemetry {
                detected: true,
                hands_count: valid.len().min(2) as u8,
                gesture: gesture.to_string(),
                click_event,
                recenter_progress: 0.0,
                cursor_x,
                cursor_y,
                monitor: monitor.to_string(),
                pinch_ratio: p1.pinch_ratio,
                right_pinch_ratio: p1.right_ratio,
                pinching: self.pinching,
                right_pinching: self.right_pinching,
                middle_pinching: self.middle_pinching,
                scrolling: self.scrolling,
                window_moving: self.window_moving,
                dual_transforming: false,
                handedness: primary.handedness.to_string(),
                fps: self.current_fps,
                landmarks: primary.landmarks.to_vec(),
                secondary_landmarks: secondary_lm,
            },
            move_cursor: !self.scrolling,
            left_down: self.left_dragging,
            click_left,
            double_click,
            click_right,
            click_middle,
            win_drag: self.window_moving,
            scroll_dx,
            scroll_dy,
            ws_delta: 0,
            toggle_float: false,
            recenter: false,
            win_move: None,
        }
    }

    fn release_single_states(&mut self) {
        self.pinching = false;
        self.left_dragging = false;
        self.pinch_down_at = None;
        self.right_pinching = false;
        self.middle_pinching = false;
        self.scrolling = false;
        self.last_scroll_pos = None;
        self.fist_since = None;
        self.window_moving = false;
    }

    pub fn on_lost(&mut self, monitor: &str, now: Instant) -> HandAction {
        let timed_out = self
            .last_seen
            .map(|t| now.duration_since(t).as_millis() > 750)
            .unwrap_or(true);
        if timed_out {
            // If a brief single-frame tracking dropout happened during a pinch tap, complete the left click!
            let was_pinch_tap = self.pinching && !self.left_dragging;
            self.release_single_states();
            self.dual_transforming = false;
            self.dual_prev_mid = None;
            self.dual_peace_since = None;
            self.dual_fist_prev_x = None;
            self.dual_open_since = None;
            self.dual_recenter_fired = false;
            self.fx.reset();
            self.fy.reset();
            if was_pinch_tap {
                let mut out = HandAction::empty(HandTelemetry {
                    detected: false,
                    hands_count: 0,
                    gesture: "left_click".to_string(),
                    click_event: "left".to_string(),
                    cursor_x: self.last_cursor.0,
                    cursor_y: self.last_cursor.1,
                    monitor: monitor.to_string(),
                    fps: self.current_fps,
                    ..Default::default()
                });
                out.click_left = true;
                return out;
            }
        }
        HandAction::empty(HandTelemetry {
            detected: false,
            hands_count: 0,
            gesture: "none".to_string(),
            cursor_x: self.last_cursor.0,
            cursor_y: self.last_cursor.1,
            monitor: monitor.to_string(),
            fps: self.current_fps,
            ..Default::default()
        })
    }
}
