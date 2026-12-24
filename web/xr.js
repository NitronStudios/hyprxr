// HyprXR — Zero-dependency WebGL Stereo XR Desktop Client
// Local rear-camera passthrough + Offline MediaPipe HandLandmarker + WebCodecs H.264 / MJPEG

const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17],
];

const PRESETS = {
  vrbox:      { stereo_enabled: true,  ipd_mm: 63.0, eye_sep_mm: 61.0, k1: 0.22, k2: 0.06, eye_scale: 0.90, fov_deg: 86, chromatic_aberration: false },
  cardboard2: { stereo_enabled: true,  ipd_mm: 64.0, eye_sep_mm: 62.0, k1: 0.34, k2: 0.14, eye_scale: 0.86, fov_deg: 84, chromatic_aberration: false },
  irusu:      { stereo_enabled: true,  ipd_mm: 63.5, eye_sep_mm: 62.5, k1: 0.18, k2: 0.04, eye_scale: 0.92, fov_deg: 92, chromatic_aberration: false },
  flat:       { stereo_enabled: false, k1: 0.0,  k2: 0.0,  eye_scale: 1.0,  fov_deg: 80, chromatic_aberration: false },
};

const FMT = {
  ipd_mm: v => `${Number(v).toFixed(1)} mm`,
  eye_sep_mm: v => `${Number(v).toFixed(1)} mm`,
  phone_width_mm: v => `${Number(v).toFixed(1)} mm`,
  lens_center_x: v => `${(Number(v) * 100).toFixed(1)}%`,
  lens_center_y: v => `${(Number(v) * 100).toFixed(1)}%`,
  head_track_gain: v => `${Number(v).toFixed(2)}×`,
  k1: v => Number(v).toFixed(2),
  k2: v => Number(v).toFixed(2),
  eye_scale: v => Number(v).toFixed(2),
  fov_deg: v => `${Math.round(v)}°`,
  screen_distance: v => `${Number(v).toFixed(2)} m`,
  screen_width: v => `${Number(v).toFixed(2)} m`,
  screen_curve: v => Number(v).toFixed(2),
  screen_x_offset: v => `${Number(v).toFixed(2)} m`,
  screen_y_offset: v => `${Number(v).toFixed(2)} m`,
  passthrough_dim: v => Number(v).toFixed(2),
  passthrough_scale: v => Number(v).toFixed(2),
  world_depth_strength: v => Number(v).toFixed(2),
  world_fps: v => `${Math.round(v)}`,
  world_voxel_mm: v => `${Math.round(v / 10)} cm`,
  hand_gain: v => Number(v).toFixed(2),
  pinch_threshold: v => Number(v).toFixed(2),
};

// ---------------- State ----------------
let cfg = {
  ipd_mm: 63.0, eye_sep_mm: 61.0, phone_width_mm: 150.5,
  lens_center_x: 0.0, lens_center_y: 0.0, fusion_test: false, head_track_gain: 1.0,
  k1: 0.22, k2: 0.06, fov_deg: 86.0, eye_scale: 0.90,
  chromatic_aberration: false, stereo_enabled: true,
  screen_distance: 1.50, screen_width: 2.60, screen_curve: 0.30,
  screen_x_offset: 0.0, screen_y_offset: 0.0, screen_separation: 0.16, active_monitor: "",
  show_grid: true, show_hud: true,
  passthrough: true, passthrough_dim: 0.26, passthrough_scale: 1.08,
  preferred_camera_id: "",
  world_style: "off", world_depth_strength: 1.0, world_fps: 8,
  world_scanning: true, world_voxel_mm: 110,
  hand_tracking: true, dual_hands: true, input_mode: "hands", hand_gain: 1.45, hand_mirror_x: false,
  hand_fps: 8, pinch_threshold: 0.48, dwell_click: false, dwell_ms: 750,
  stream_codec: "h264", stream_width: 1920, stream_fps: 60,
  stream_bitrate_kbps: 14000, mjpeg_quality: 75,
};

let monitors = [];
let ws = null;
let wakeLock = null;
let patchTimer = null;
let pendingPatch = {};
let inXR = false;

// Video decode state per monitor index
const monStates = new Map(); // idx -> { tex, w, h, decoder, gotKey, configuredCodec, lastFrameAt }
let codecActive = "init";
let decodeFrameCount = 0;
let decodeFps = 0;
let renderFrameCount = 0;
let renderFps = 0;
let fpsWindowAt = performance.now();

// Head tracking state (quaternion [x,y,z,w])
let gyroActive = false;
let sensorMode = "touch";
let relSensor = null;
let rawQuat = [0, 0, 0, 1];
let recenterYaw = 0;
let headYaw = 0, headPitch = 0, headRoll = 0;
let dragYaw = 0, dragPitch = 0;
let dragging = false, lastTouchX = 0, lastTouchY = 0;

// Camera + PC Virtual World + MediaPipe state
const videoEl = document.getElementById("passthrough-video");
const handCanvas = document.createElement("canvas");
handCanvas.width = 224;
handCanvas.height = 168;
const handCtx = handCanvas.getContext("2d", { willReadFrequently: false });

const worldSendCanvas = document.createElement("canvas");
worldSendCanvas.width = 308;
worldSendCanvas.height = 224;
const worldSendCtx = worldSendCanvas.getContext("2d");
let worldSending = false;
let worldTimerId = null;
let voxelCount = 0;
let voxelVertCount = 0;
let cameraStream = null;
let cameraLabel = "";
let handLandmarker = null;
let handInitStarted = false;
let lastVideoTime = -1;
let handTimerId = null;
let localHand = {
  detected: false, hands_count: 0,
  landmarks: [], secondary_landmarks: [],
  gesture: "none", cursor_x: 0.5, cursor_y: 0.5,
  pinching: false, right_pinching: false, middle_pinching: false,
  scrolling: false, window_moving: false, dual_transforming: false,
  recenter_progress: 0,
};
let lastHandSentLost = true;
let clickFlashAt = 0;
let clickFlashColor = [0.2, 0.95, 0.6];
let gazeCursor = { active: false, x: 0.5, y: 0.5 };

// Gaze dwell
let lastGazeSentAt = 0;
let dwellAnchor = null;
let dwellStartAt = 0;
let dwellFired = false;

// ---------------- Small Math Library ----------------
function quatFromAxisAngle(ax, ay, az, rad) {
  const half = rad * 0.5;
  const s = Math.sin(half);
  return [ax * s, ay * s, az * s, Math.cos(half)];
}
function quatMul(a, b) {
  return [
    a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1],
    a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0],
    a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3],
    a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2],
  ];
}
function quatConj(q) { return [-q[0], -q[1], -q[2], q[3]]; }
function quatFromEulerYXZ(x, y, z) {
  const c1 = Math.cos(x/2), c2 = Math.cos(y/2), c3 = Math.cos(z/2);
  const s1 = Math.sin(x/2), s2 = Math.sin(y/2), s3 = Math.sin(z/2);
  return [
    s1*c2*c3 + c1*s2*s3,
    c1*s2*c3 - s1*c2*s3,
    c1*c2*s3 - s1*s2*c3,
    c1*c2*c3 + s1*s2*s3,
  ];
}
function quatRotateVec(q, v) {
  const t = quatMul(quatMul(q, [v[0], v[1], v[2], 0]), quatConj(q));
  return [t[0], t[1], t[2]];
}
function yawOfQuat(q) {
  const fwd = quatRotateVec(q, [0, 0, -1]);
  return Math.atan2(-fwd[0], -fwd[2]);
}
function mat4Identity() {
  return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
}
function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = (2 * far * near) * nf;
  return out;
}
function mat4FromQuat(q) {
  const [x, y, z, w] = q;
  const x2 = x+x, y2 = y+y, z2 = z+z;
  const xx = x*x2, xy = x*y2, xz = x*z2;
  const yy = y*y2, yz = y*z2, zz = z*z2;
  const wx = w*x2, wy = w*y2, wz = w*z2;
  const m = new Float32Array(16);
  m[0] = 1 - (yy + zz); m[1] = xy + wz;       m[2] = xz - wy;       m[3] = 0;
  m[4] = xy - wz;       m[5] = 1 - (xx + zz); m[6] = yz + wx;       m[7] = 0;
  m[8] = xz + wy;       m[9] = yz - wx;       m[10] = 1 - (xx + yy); m[11] = 0;
  m[12] = 0;            m[13] = 0;            m[14] = 0;            m[15] = 1;
  return m;
}
function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c*4 + r] =
        a[0*4 + r]*b[c*4 + 0] +
        a[1*4 + r]*b[c*4 + 1] +
        a[2*4 + r]*b[c*4 + 2] +
        a[3*4 + r]*b[c*4 + 3];
    }
  }
  return out;
}
function mat4Translate(tx, ty, tz) {
  const m = mat4Identity();
  m[12] = tx; m[13] = ty; m[14] = tz;
  return m;
}
function mat4RotateY(rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  const m = mat4Identity();
  m[0] = c; m[2] = -s; m[8] = s; m[10] = c;
  return m;
}

// ---------------- UI Helpers ----------------
let toastTimer = null;
function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2400);
}

function sendMsg(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function sendPatch(patch, immediate = false) {
  Object.assign(cfg, patch);
  syncUI();
  Object.assign(pendingPatch, patch);
  clearTimeout(patchTimer);
  if (immediate) {
    sendMsg({ type: "config_patch", patch: pendingPatch });
    pendingPatch = {};
    return;
  }
  patchTimer = setTimeout(() => {
    sendMsg({ type: "config_patch", patch: pendingPatch });
    pendingPatch = {};
  }, 55);
}

function syncUI() {
  document.querySelectorAll("[data-cfg]").forEach(el => {
    const k = el.dataset.cfg;
    if (cfg[k] !== undefined) {
      if (document.activeElement !== el) el.value = cfg[k];
      const lbl = document.getElementById(`val-${k}`);
      if (lbl && FMT[k]) lbl.textContent = FMT[k](cfg[k]);
    }
  });
  const tog = (id, on, text) => {
    const b = document.getElementById(id);
    if (!b) return;
    b.classList.toggle("active", !!on);
    if (text) b.textContent = text;
  };
  tog("tog-stereo", cfg.stereo_enabled);
  tog("tog-passthrough", cfg.passthrough);
  tog("tog-hands", cfg.hand_tracking);
  tog("tog-dual", cfg.dual_hands);
  tog("tog-mode", cfg.input_mode !== "off", `Input: ${cfg.input_mode}`);
  tog("tog-dwell", cfg.dwell_click);
  tog("tog-ca", cfg.chromatic_aberration);
  tog("tog-grid", cfg.show_grid);
  tog("tog-fusion", cfg.fusion_test);
  tog("tog-codec", cfg.stream_codec === "h264", `Codec: ${cfg.stream_codec.toUpperCase()}`);
  tog("tog-scan", cfg.world_scanning, cfg.world_scanning ? "Scan: LIVE" : "Scan: FROZEN");
  const wSel = document.getElementById("world-style-select");
  if (wSel && cfg.world_style) wSel.value = cfg.world_style;
  const camSel = document.getElementById("camera-select");
  if (cfg.preferred_camera_id && [...camSel.options].some(o => o.value === cfg.preferred_camera_id)) {
    camSel.value = cfg.preferred_camera_id;
  }
}

// ---------------- WebGL Renderer ----------------
const canvas = document.getElementById("xr-canvas");
const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" })
        || canvas.getContext("webgl",  { antialias: false, alpha: false, powerPreference: "high-performance" });

if (!gl) {
  toast("WebGL unavailable in this browser!");
}

function compileShader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    console.error("Shader compile error:", gl.getShaderInfoLog(s));
  }
  return s;
}
function createProgram(vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    console.error("Program link error:", gl.getProgramInfoLog(p));
  }
  return p;
}

// 1) Scene textured shader (monitors, passthrough quad)
const texProg = createProgram(
  `attribute vec3 aPos;
   attribute vec2 aUv;
   uniform mat4 uMvp;
   varying vec2 vUv;
   void main() { vUv = aUv; gl_Position = uMvp * vec4(aPos, 1.0); }`,
  `precision mediump float;
   varying vec2 vUv;
   uniform sampler2D uTex;
   uniform float uDim;
   uniform float uAlpha;
   uniform vec2 uUvScale;
   void main() {
     vec2 uv = (vUv - 0.5) * uUvScale + 0.5;
     if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
       gl_FragColor = vec4(0.02, 0.03, 0.05, 1.0);
       return;
     }
     vec4 c = texture2D(uTex, uv);
     gl_FragColor = vec4(c.rgb * (1.0 - uDim), c.a * uAlpha);
   }`
);

// 2) Solid color shader (grid, hand skeleton, reticle, crosshair)
const colProg = createProgram(
  `attribute vec3 aPos;
   uniform mat4 uMvp;
   uniform float uPointSize;
   void main() {
     gl_Position = uMvp * vec4(aPos, 1.0);
     gl_PointSize = uPointSize;
   }`,
  `precision mediump float;
   uniform vec4 uColor;
   void main() { gl_FragColor = uColor; }`
);

// 3) True 3D World-Space Lit Geometry Shader (for reconstructed 3D room voxels + procedural VR worlds!)
const lit3dProg = createProgram(
  `attribute vec3 aPos;
   attribute vec3 aNormal;
   attribute vec3 aColor;
   uniform mat4 uMvp;
   varying vec3 vColor;
   varying vec3 vNormal;
   varying float vDist;
   void main() {
     vColor = aColor;
     vNormal = aNormal;
     vDist = length(aPos);
     gl_Position = uMvp * vec4(aPos, 1.0);
   }`,
  `precision mediump float;
   varying vec3 vColor;
   varying vec3 vNormal;
   varying float vDist;
   uniform vec3 uSunDir;
   uniform vec3 uFogColor;
   uniform float uFogStart;
   uniform float uFogEnd;
   uniform float uLightMix;
   void main() {
     float diff = max(dot(normalize(vNormal), normalize(uSunDir)), 0.0);
     float hemi = 0.55 + 0.45 * normalize(vNormal).y;
     float shade = mix(1.0, (0.42 + 0.48 * diff + 0.28 * hemi), uLightMix);
     vec3 c = vColor * shade;
     float fog = clamp((vDist - uFogStart) / max(uFogEnd - uFogStart, 0.1), 0.0, 1.0);
     gl_FragColor = vec4(mix(c, uFogColor, fog), 1.0);
   }`
);

// 4) Barrel distortion post-pass shader (physical eye-center separation for 20:9 phones!)
const distProg = createProgram(
  `attribute vec2 aPos;
   varying vec2 vUv;
   void main() { vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`,
  `precision mediump float;
   varying vec2 vUv;
   uniform sampler2D uScene;
   uniform float uK1;
   uniform float uK2;
   uniform float uScale;
   uniform float uStereo;
   uniform float uCA;
   uniform float uAspect;
   uniform float uEyeSepRatio;
   uniform float uCenterX;
   uniform float uCenterY;
   uniform float uFusion;
   vec2 barrel(vec2 p, float k1, float k2) {
     float r2 = dot(p, p);
     return p * (1.0 + k1 * r2 + k2 * r2 * r2);
   }
   void main() {
     if (uStereo < 0.5) {
       gl_FragColor = texture2D(uScene, vUv);
       return;
     }
     float isRight = vUv.x >= 0.5 ? 1.0 : 0.0;
     float cx = 0.5 + uCenterX + (isRight < 0.5 ? -0.5 : 0.5) * uEyeSepRatio;
     float cy = 0.5 + uCenterY;
     // Map quarter screen width (0.25) -> 1.0 so eye images keep exact true aspect
     vec2 p = vec2((vUv.x - cx) * 4.0, (vUv.y - cy) * 2.0);
     vec2 ps = vec2(p.x * uAspect, p.y) / max(uScale, 0.3);
     vec2 dR = barrel(ps, uK1 + uCA * 0.015, uK2);
     vec2 dG = barrel(ps, uK1, uK2);
     vec2 dB = barrel(ps, uK1 - uCA * 0.015, uK2);
     vec2 uvR = vec2(dR.x / uAspect, dR.y) * 0.5 + 0.5;
     vec2 uvG = vec2(dG.x / uAspect, dG.y) * 0.5 + 0.5;
     vec2 uvB = vec2(dB.x / uAspect, dB.y) * 0.5 + 0.5;
     vec3 col = vec3(0.0);
     if (uvG.x >= 0.0 && uvG.x <= 1.0 && uvG.y >= 0.0 && uvG.y <= 1.0) {
       float r = texture2D(uScene, vec2(clamp(uvR.x, 0.0, 1.0) * 0.5 + isRight * 0.5, clamp(uvR.y, 0.0, 1.0))).r;
       float g = texture2D(uScene, vec2(uvG.x * 0.5 + isRight * 0.5, uvG.y)).g;
       float b = texture2D(uScene, vec2(clamp(uvB.x, 0.0, 1.0) * 0.5 + isRight * 0.5, clamp(uvB.y, 0.0, 1.0))).b;
       float edge = smoothstep(1.0, 0.94, max(abs(dG.x / uAspect), abs(dG.y)));
       col = vec3(r, g, b) * edge;
     }
     // Fusion alignment crosshair at each lens's exact optical center
     if (uFusion > 0.5) {
       float ax = abs(p.x * uAspect);
       float ay = abs(p.y);
       float cross = ((ax < 0.012 && ay < 0.28) || (ay < 0.012 && ax < 0.28)) ? 1.0 : 0.0;
       float ring = abs(length(vec2(p.x * uAspect, p.y)) - 0.14) < 0.010 ? 1.0 : 0.0;
       float mark = max(cross, ring);
       col = mix(col, vec3(0.15, 1.0, 0.55), mark);
     }
     gl_FragColor = vec4(col, 1.0);
   }`
);

// Static buffers
const quadBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
  -1,-1,0, 0,0,   1,-1,0, 1,0,   -1,1,0, 0,1,
   1,-1,0, 1,0,   1, 1,0, 1,1,   -1,1,0, 0,1,
]), gl.STATIC_DRAW);

const fullQuadBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, fullQuadBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
  -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1,
]), gl.STATIC_DRAW);

const dynamicLineBuf = gl.createBuffer();
const screenMeshBuf = gl.createBuffer();
const screenUvBuf = gl.createBuffer();
const screenIdxBuf = gl.createBuffer();

// Prebuilt perspective VR floor grid
const gridVerts = [];
for (let i = -10; i <= 10; i++) {
  const p = i * 0.65;
  gridVerts.push(-6.5, -1.25, p,  6.5, -1.25, p);
  gridVerts.push(p, -1.25, -6.5,  p, -1.25, 6.5);
}
const gridBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gridVerts), gl.STATIC_DRAW);
const gridCount = gridVerts.length / 3;

const anisoExt = gl ? (gl.getExtension("EXT_texture_filter_anisotropic") || gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic")) : null;
const maxAniso = anisoExt ? Math.min(8, gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) : 0;

function createTexture(isPlaceholder = false) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  if (anisoExt && maxAniso > 1) {
    gl.texParameterf(gl.TEXTURE_2D, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
  }
  if (isPlaceholder) {
    const px = new Uint8Array([16, 26, 44, 255]);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
  }
  return tex;
}

const camTex = createTexture(true);

// Dynamic WebGL buffers for PC-reconstructed 3D Voxel Room (pos + normal + color interleaved, 9 floats/vert)
const voxelBuf = gl.createBuffer();

// Procedural 3D Environments (built once at boot, zero CPU cost!)
function pushBox(out, cx, cy, cz, sx, sy, sz, col) {
  const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
  const faces = [
    { n:[ 1, 0, 0], v:[[ hx,-hy, hz],[ hx,-hy,-hz],[ hx, hy,-hz],[ hx, hy, hz]] },
    { n:[-1, 0, 0], v:[[-hx,-hy,-hz],[-hx,-hy, hz],[-hx, hy, hz],[-hx, hy,-hz]] },
    { n:[ 0, 1, 0], v:[[-hx, hy, hz],[ hx, hy, hz],[ hx, hy,-hz],[-hx, hy,-hz]] },
    { n:[ 0,-1, 0], v:[[-hx,-hy,-hz],[ hx,-hy,-hz],[ hx,-hy, hz],[-hx,-hy, hz]] },
    { n:[ 0, 0, 1], v:[[-hx,-hy, hz],[ hx,-hy, hz],[ hx, hy, hz],[-hx, hy, hz]] },
    { n:[ 0, 0,-1], v:[[ hx,-hy,-hz],[-hx,-hy,-hz],[-hx, hy,-hz],[ hx, hy,-hz]] },
  ];
  for (const f of faces) {
    const t = [0,1,2, 0,2,3];
    for (const k of t) {
      const p = f.v[k];
      out.push(cx + p[0], cy + p[1], cz + p[2], f.n[0], f.n[1], f.n[2], col[0], col[1], col[2]);
    }
  }
}

// 1) Minimal 3D Virtual Studio (architectural pillars + distant mountain ring + platform floor)
const studioVerts = [];
pushBox(studioVerts, 0, -1.35, 0, 16.0, 0.14, 16.0, [0.16, 0.20, 0.28]);
pushBox(studioVerts, 0, -1.27, -1.5, 4.4, 0.05, 2.2, [0.24, 0.30, 0.42]);
for (let i = 0; i < 8; i++) {
  const a = (i / 8) * Math.PI * 2 + 0.39;
  const px = Math.cos(a) * 6.8, pz = Math.sin(a) * 6.8;
  pushBox(studioVerts, px, 1.4, pz, 0.55, 5.4, 0.55, [0.26, 0.32, 0.44]);
  pushBox(studioVerts, px, 4.15, pz, 0.85, 0.18, 0.85, [0.35, 0.65, 0.95]);
}
for (let i = 0; i < 24; i++) {
  const a = (i / 24) * Math.PI * 2;
  const r = 15.0 + (i % 3) * 2.5;
  const mh = 2.6 + ((i * 7) % 5) * 1.15;
  pushBox(studioVerts, Math.cos(a) * r, -1.3 + mh * 0.5, Math.sin(a) * r, 3.8, mh, 3.8, [0.18, 0.23, 0.36]);
}
const studioBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, studioBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(studioVerts), gl.STATIC_DRAW);
const studioVertCount = studioVerts.length / 9;

// 2) Deep Space Orbital Deck (floating ring deck + glowing planet + 3D stars!)
const spaceVerts = [];
for (let i = 0; i < 28; i++) {
  const a = (i / 28) * Math.PI * 2;
  pushBox(spaceVerts, Math.cos(a) * 5.2, -1.35, Math.sin(a) * 5.2, 1.25, 0.12, 0.48, [0.12, 0.22, 0.36]);
}
// Distant glowing planet monolith blocks
pushBox(spaceVerts, 7.0, 2.8, -16.0, 4.6, 4.6, 4.6, [0.28, 0.48, 0.92]);
pushBox(spaceVerts, 7.0, 2.8, -16.0, 8.2, 0.18, 8.2, [0.55, 0.72, 1.0]);
// 3D Star cubes in 360° around viewer
let starSeed = 1337;
const sRand = () => { starSeed = (starSeed * 16807) % 2147483647; return starSeed / 2147483647; };
for (let i = 0; i < 260; i++) {
  const th = sRand() * Math.PI * 2;
  const ph = (sRand() - 0.38) * Math.PI * 0.85;
  const rr = 14.0 + sRand() * 10.0;
  const sx = Math.cos(ph) * Math.cos(th) * rr;
  const sy = Math.sin(ph) * rr;
  const sz = Math.cos(ph) * Math.sin(th) * rr;
  const szStar = 0.06 + sRand() * 0.10;
  const br = 0.75 + sRand() * 0.25;
  pushBox(spaceVerts, sx, sy, sz, szStar, szStar, szStar, [br * 0.88, br * 0.94, br]);
}
const spaceBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, spaceBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(spaceVerts), gl.STATIC_DRAW);
const spaceVertCount = spaceVerts.length / 9;

function drawLit3DBuffer(buf, vertCount, vp, sunDir, fogColor, fogStart, fogEnd, lightMix) {
  if (!vertCount) return;
  gl.useProgram(lit3dProg);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  const stride = 9 * 4;
  const aPos = gl.getAttribLocation(lit3dProg, "aPos");
  const aNorm = gl.getAttribLocation(lit3dProg, "aNormal");
  const aCol = gl.getAttribLocation(lit3dProg, "aColor");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, stride, 0);
  gl.enableVertexAttribArray(aNorm);
  gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, stride, 12);
  gl.enableVertexAttribArray(aCol);
  gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, stride, 24);
  gl.uniformMatrix4fv(gl.getUniformLocation(lit3dProg, "uMvp"), false, vp);
  gl.uniform3f(gl.getUniformLocation(lit3dProg, "uSunDir"), sunDir[0], sunDir[1], sunDir[2]);
  gl.uniform3f(gl.getUniformLocation(lit3dProg, "uFogColor"), fogColor[0], fogColor[1], fogColor[2]);
  gl.uniform1f(gl.getUniformLocation(lit3dProg, "uFogStart"), fogStart);
  gl.uniform1f(gl.getUniformLocation(lit3dProg, "uFogEnd"), fogEnd);
  gl.uniform1f(gl.getUniformLocation(lit3dProg, "uLightMix"), lightMix);
  gl.drawArrays(gl.TRIANGLES, 0, vertCount);
}

// Floating in-VR Gesture Badge texture (only redrawn when gesture text changes!)
const badgeCanvas = document.createElement("canvas");
badgeCanvas.width = 512;
badgeCanvas.height = 84;
const badgeCtx = badgeCanvas.getContext("2d");
const badgeTex = createTexture(true);
let lastBadgeKey = "";
function updateBadgeTexture(label, accentHex) {
  const key = `${label}|${accentHex}`;
  if (key === lastBadgeKey) return;
  lastBadgeKey = key;
  badgeCtx.clearRect(0, 0, 512, 84);
  badgeCtx.fillStyle = "rgba(8, 13, 24, 0.84)";
  badgeCtx.strokeStyle = accentHex;
  badgeCtx.lineWidth = 4;
  badgeCtx.beginPath();
  badgeCtx.roundRect(10, 8, 492, 68, 34);
  badgeCtx.fill();
  badgeCtx.stroke();
  badgeCtx.fillStyle = accentHex;
  badgeCtx.font = "700 32px system-ui, -apple-system, sans-serif";
  badgeCtx.textAlign = "center";
  badgeCtx.textBaseline = "middle";
  badgeCtx.fillText(label, 256, 43);
  gl.bindTexture(gl.TEXTURE_2D, badgeTex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, badgeCanvas);
}

// Helper to draw crisp triangle-strip 3D rings (never clipped / never ugly gl.POINTS squares!)
function drawRing3D(mvp, cx, cy, cz, rIn, rOut, color, arcFrac = 1.0, segs = 32) {
  const verts = [];
  const count = Math.max(2, Math.floor(segs * Math.max(0.02, Math.min(1.0, arcFrac))));
  const start = Math.PI * 0.5;
  for (let i = 0; i <= count; i++) {
    const a = start - (i / segs) * Math.PI * 2.0;
    const ca = Math.cos(a), sa = Math.sin(a);
    verts.push(cx + ca * rOut, cy + sa * rOut, cz);
    verts.push(cx + ca * rIn,  cy + sa * rIn,  cz);
  }
  gl.useProgram(colProg);
  gl.bindBuffer(gl.ARRAY_BUFFER, dynamicLineBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.DYNAMIC_DRAW);
  const aPos = gl.getAttribLocation(colProg, "aPos");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.uniformMatrix4fv(gl.getUniformLocation(colProg, "uMvp"), false, mvp);
  gl.uniform4f(gl.getUniformLocation(colProg, "uColor"), color[0], color[1], color[2], color[3]);
  gl.uniform1f(gl.getUniformLocation(colProg, "uPointSize"), 1.0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, verts.length / 3);
}

function drawDisc3D(mvp, cx, cy, cz, radius, color) {
  drawRing3D(mvp, cx, cy, cz, 0.0, radius, color, 1.0, 20);
}

function drawLineList(mvp, flatVerts, color) {
  if (!flatVerts.length) return;
  gl.useProgram(colProg);
  gl.bindBuffer(gl.ARRAY_BUFFER, dynamicLineBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(flatVerts), gl.DYNAMIC_DRAW);
  const aPos = gl.getAttribLocation(colProg, "aPos");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.uniformMatrix4fv(gl.getUniformLocation(colProg, "uMvp"), false, mvp);
  gl.uniform4f(gl.getUniformLocation(colProg, "uColor"), color[0], color[1], color[2], color[3]);
  gl.uniform1f(gl.getUniformLocation(colProg, "uPointSize"), 1.0);
  gl.drawArrays(gl.LINES, 0, flatVerts.length / 3);
}

function gestureColor(g) {
  switch (g) {
    case "drag":
    case "pinch":        return { rgb: [0.20, 0.95, 0.58], hex: "#34d399", label: g === "drag" ? "DRAG" : "PINCH" };
    case "right_click":  return { rgb: [0.92, 0.45, 0.98], hex: "#e879f9", label: "RIGHT CLICK" };
    case "middle_click": return { rgb: [0.68, 0.52, 0.99], hex: "#a78bfa", label: "MIDDLE CLICK" };
    case "scroll":       return { rgb: [0.98, 0.78, 0.16], hex: "#fbbf24", label: "SCROLL 2D" };
    case "window_move":  return { rgb: [0.99, 0.57, 0.24], hex: "#fb923c", label: "MOVE WINDOW" };
    case "win_move":     return { rgb: [0.20, 0.96, 0.76], hex: "#2dd4bf", label: "MOVE WINDOW (2H)" };
    case "toggle_float": return { rgb: [0.68, 0.52, 0.99], hex: "#a78bfa", label: "FLOAT / TILE" };
    case "ws_swipe":     return { rgb: [0.99, 0.57, 0.24], hex: "#fb923c", label: "WORKSPACE SWIPE" };
    case "recenter_hold":return { rgb: [0.22, 0.85, 1.00], hex: "#38bdf8", label: "RECENTERING..." };
    case "point":        return { rgb: [0.22, 0.85, 1.00], hex: "#38bdf8", label: "POINT" };
    default:             return { rgb: [0.22, 0.80, 1.00], hex: "#38bdf8", label: "HAND ACTIVE" };
  }
}

// Offscreen FBO for distortion pass
let fbo = null, fboTex = null, fboDepth = null, fboW = 0, fboH = 0;
function ensureFBO(w, h) {
  if (fbo && fboW === w && fboH === h) return;
  if (fbo) { gl.deleteFramebuffer(fbo); gl.deleteTexture(fboTex); gl.deleteRenderbuffer(fboDepth); }
  fboW = w; fboH = h;
  fboTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, fboTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

  fboDepth = gl.createRenderbuffer();
  gl.bindRenderbuffer(gl.RENDERBUFFER, fboDepth);
  gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);

  fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fboTex, 0);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, fboDepth);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
  let w = Math.round(window.innerWidth * dpr);
  let h = Math.round(window.innerHeight * dpr);
  if (w > 2400) { const s = 2400 / w; w = 2400; h = Math.round(h * s); }
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ensureFBO(canvas.width, canvas.height);
}
window.addEventListener("resize", resizeCanvas);
resizeCanvas();

// Builds curved monitor geometry in local space centered at (xOffset, yOffset, -dist)
function buildCurvedScreen(width, aspect, dist, curve, xOffset, yOffset, yawRad) {
  const segs = 28;
  const h = width / Math.max(aspect, 0.5);
  const pos = [];
  const uv = [];
  const idx = [];
  const R = curve > 0.005 ? Math.max(width * 0.58, width / (curve * 1.65)) : 1e6;
  const cy = Math.cos(yawRad), sy = Math.sin(yawRad);

  for (let i = 0; i <= segs; i++) {
    const u = i / segs;
    const s = (u - 0.5) * width;
    let lx, lz;
    if (curve > 0.005) {
      const th = s / R;
      lx = R * Math.sin(th) + xOffset;
      lz = -dist + R * (1.0 - Math.cos(th));
    } else {
      lx = s + xOffset;
      lz = -dist;
    }
    const wx = lx * cy + lz * sy;
    const wz = -lx * sy + lz * cy;

    pos.push(wx, yOffset + h * 0.5, wz);
    uv.push(u, 0.0);
    pos.push(wx, yOffset - h * 0.5, wz);
    uv.push(u, 1.0);

    if (i < segs) {
      const b = i * 2;
      idx.push(b, b + 1, b + 2,  b + 1, b + 3, b + 2);
    }
  }
  return {
    pos: new Float32Array(pos),
    uv: new Float32Array(uv),
    idx: new Uint16Array(idx),
    pointAt(nx, ny, push = 0.025) {
      const s = (nx - 0.5) * width;
      let lx, lz;
      if (curve > 0.005) {
        const th = s / R;
        lx = R * Math.sin(th) + xOffset;
        lz = -dist + R * (1.0 - Math.cos(th)) + push;
      } else {
        lx = s + xOffset;
        lz = -dist + push;
      }
      const ly = yOffset + (0.5 - ny) * h;
      return [lx * cy + lz * sy, ly, -lx * sy + lz * cy];
    },
    height: h,
  };
}

function quatScaleAngle(q, gain) {
  if (Math.abs(gain - 1.0) < 0.01) return q;
  const w = Math.max(-1, Math.min(1, q[3] < 0 ? -q[3] : q[3]));
  const sgn = q[3] < 0 ? -1 : 1;
  const half = Math.acos(w);
  const sinHalf = Math.sin(half);
  if (sinHalf < 1e-5) return q;
  const ax = (q[0] * sgn) / sinHalf;
  const ay = (q[1] * sgn) / sinHalf;
  const az = (q[2] * sgn) / sinHalf;
  return quatFromAxisAngle(ax, ay, az, half * 2.0 * gain);
}

// Compute current viewer world quaternion
function getViewQuat() {
  if (gyroActive) {
    const yawFix = quatFromAxisAngle(0, 1, 0, -recenterYaw);
    const centered = quatMul(yawFix, rawQuat);
    return quatScaleAngle(centered, cfg.head_track_gain || 1.0);
  }
  return quatFromEulerYXZ(dragPitch, dragYaw, 0);
}

// Raycast head forward onto primary monitor plane for Gaze Mode
function computeGazeHit(viewQ) {
  const fwd = quatRotateVec(viewQ, [0, 0, -1]);
  if (fwd[2] >= -0.05) return null;
  const mon = monitors[0];
  const aspect = mon ? (mon.width / Math.max(mon.height, 1)) : (16 / 9);
  const w = cfg.screen_width;
  const h = w / aspect;
  const t = -cfg.screen_distance / fwd[2];
  const hx = fwd[0] * t - (cfg.screen_x_offset || 0);
  const hy = fwd[1] * t - (cfg.screen_y_offset || 0);
  const nx = hx / w + 0.5;
  const ny = 0.5 - hy / h;
  if (nx < -0.08 || nx > 1.08 || ny < -0.08 || ny > 1.08) return null;
  return {
    monitor: mon ? mon.name : "",
    x: Math.max(0, Math.min(1, nx)),
    y: Math.max(0, Math.min(1, ny)),
  };
}

// ---------------- Rendering ----------------
function drawSceneForEye(vpX, vpY, vpW, vpH, eyeOffset, viewQ, aspect) {
  gl.viewport(vpX, vpY, vpW, vpH);
  gl.enable(gl.SCISSOR_TEST);
  gl.scissor(vpX, vpY, vpW, vpH);
  gl.clearColor(0.025, 0.038, 0.068, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  // Camera View-Projection matrix with real IPD offset
  const proj = mat4Perspective((cfg.fov_deg * Math.PI) / 180.0, aspect, 0.08, 45.0);
  const viewRot = mat4FromQuat(quatConj(viewQ));
  const eyeTrans = mat4Translate(-eyeOffset, 0, 0);
  const vp = mat4Mul(proj, mat4Mul(eyeTrans, viewRot));

  // Clear sky/background color according to active 3D world
  if (cfg.world_style === "blocks_3d") {
    gl.clearColor(0.46, 0.68, 0.92, 1.0); // crisp daylight voxel sky
  } else if (cfg.world_style === "studio_3d") {
    gl.clearColor(0.11, 0.14, 0.24, 1.0); // twilight studio horizon
  } else if (cfg.world_style === "space_3d") {
    gl.clearColor(0.015, 0.02, 0.045, 1.0); // deep space
  } else if (cfg.world_style === "room_3d") {
    gl.clearColor(0.05, 0.07, 0.11, 1.0); // clean dark slate around scanned 3D room
  } else {
    gl.clearColor(0.025, 0.038, 0.068, 1.0);
  }
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  // 1) TRUE 3D WORLD SPACE ENVIRONMENT (moves 1:1 with your head in 360°!)
  if (cfg.world_style === "studio_3d") {
    gl.enable(gl.DEPTH_TEST);
    drawLit3DBuffer(studioBuf, studioVertCount, vp, [0.4, 0.85, 0.5], [0.11, 0.14, 0.24], 5.5, 22.0, 0.85);
  } else if (cfg.world_style === "space_3d") {
    gl.enable(gl.DEPTH_TEST);
    drawLit3DBuffer(spaceBuf, spaceVertCount, vp, [0.6, 0.4, 0.7], [0.015, 0.02, 0.045], 16.0, 36.0, 0.55);
  } else if (cfg.world_style === "room_3d" || cfg.world_style === "blocks_3d") {
    gl.enable(gl.DEPTH_TEST);
    if (voxelVertCount > 0) {
      if (cfg.world_style === "blocks_3d") {
        drawLit3DBuffer(voxelBuf, voxelVertCount, vp, [0.45, 0.85, 0.35], [0.46, 0.68, 0.92], 3.8, 9.5, 0.95);
      } else {
        drawLit3DBuffer(voxelBuf, voxelVertCount, vp, [0.3, 0.8, 0.5], [0.05, 0.07, 0.11], 4.2, 9.5, 0.55);
      }
    }
  } else if (cfg.passthrough && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(texProg);
    const vAsp = videoEl.videoWidth / videoEl.videoHeight;
    let sx = 1.0 / cfg.passthrough_scale;
    let sy = 1.0 / cfg.passthrough_scale;
    if (vAsp > aspect) sx *= aspect / vAsp;
    else sy *= vAsp / aspect;

    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    const aPos = gl.getAttribLocation(texProg, "aPos");
    const aUv = gl.getAttribLocation(texProg, "aUv");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(aUv);
    gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 20, 12);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, camTex);
    gl.uniform1i(gl.getUniformLocation(texProg, "uTex"), 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(texProg, "uMvp"), false, new Float32Array([
      1,0,0,0, 0,-1,0,0, 0,0,1,0, 0,0,0,1
    ]));
    gl.uniform1f(gl.getUniformLocation(texProg, "uDim"), cfg.passthrough_dim);
    gl.uniform1f(gl.getUniformLocation(texProg, "uAlpha"), 1.0);
    gl.uniform2f(gl.getUniformLocation(texProg, "uUvScale"), sx, sy);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  // 2) Floor VR spatial grid
  if (cfg.show_grid) {
    gl.useProgram(colProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
    const aPos = gl.getAttribLocation(colProg, "aPos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 12, 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(colProg, "uMvp"), false, vp);
    gl.uniform4f(gl.getUniformLocation(colProg, "uColor"), 0.22, 0.74, 0.97, cfg.passthrough ? 0.16 : 0.28);
    gl.uniform1f(gl.getUniformLocation(colProg, "uPointSize"), 1.0);
    gl.drawArrays(gl.LINES, 0, gridCount);
  }

  // 3) Curved floating Hyprland monitors
  const list = monitors.length > 0 ? monitors : [{ index: 0, name: "eDP-1", width: 1920, height: 1080 }];
  let primaryGeo = null;
  const arcPerScreen = (cfg.screen_width / Math.max(cfg.screen_distance, 0.7)) + cfg.screen_separation;

  list.slice(0, 3).forEach((m, i) => {
    const yawOff = i === 0 ? 0 : (i % 2 === 1 ? 1 : -1) * Math.ceil(i / 2) * arcPerScreen;
    const mAspect = m.width / Math.max(m.height, 1);
    const geo = buildCurvedScreen(cfg.screen_width, mAspect, cfg.screen_distance, cfg.screen_curve, cfg.screen_x_offset || 0, cfg.screen_y_offset || 0, yawOff);
    if (i === 0) primaryGeo = geo;

    const st = getMonState(m.index);
    gl.useProgram(texProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, screenMeshBuf);
    gl.bufferData(gl.ARRAY_BUFFER, geo.pos, gl.DYNAMIC_DRAW);
    const aPos = gl.getAttribLocation(texProg, "aPos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, screenUvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, geo.uv, gl.DYNAMIC_DRAW);
    const aUv = gl.getAttribLocation(texProg, "aUv");
    gl.enableVertexAttribArray(aUv);
    gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, screenIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.idx, gl.DYNAMIC_DRAW);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, st.tex);
    gl.uniform1i(gl.getUniformLocation(texProg, "uTex"), 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(texProg, "uMvp"), false, vp);
    gl.uniform1f(gl.getUniformLocation(texProg, "uDim"), 0.0);
    gl.uniform1f(gl.getUniformLocation(texProg, "uAlpha"), 0.98);
    gl.uniform2f(gl.getUniformLocation(texProg, "uUvScale"), 1.0, 1.0);
    gl.drawElements(gl.TRIANGLES, geo.idx.length, gl.UNSIGNED_SHORT, 0);
  });

  // 4) Always-visible Stereo Virtual Cursor + Click Pulse + Gesture Badge (DEPTH_TEST OFF so never clipped!)
  gl.disable(gl.DEPTH_TEST);
  const headVp = mat4Mul(proj, eyeTrans);
  const gInfo = gestureColor(localHand.gesture);
  const pulseAge = (performance.now() - clickFlashAt) / 280.0;

  if (primaryGeo && cfg.input_mode === "hands" && localHand.detected) {
    const pt = primaryGeo.pointAt(localHand.cursor_x, localHand.cursor_y, 0.03);
    const active = localHand.pinching || localHand.right_pinching || localHand.middle_pinching || localHand.window_moving;
    const baseR = active ? 0.032 : 0.026;
    // Soft outer halo + crisp ring + bright center dot
    drawRing3D(vp, pt[0], pt[1], pt[2], baseR * 0.62, baseR, [...gInfo.rgb, 0.96], 1.0, 28);
    drawDisc3D(vp, pt[0], pt[1], pt[2], 0.0085, [1.0, 1.0, 1.0, 0.98]);
    if (pulseAge >= 0 && pulseAge < 1.0) {
      const pr = baseR + pulseAge * 0.085;
      drawRing3D(vp, pt[0], pt[1], pt[2], pr * 0.82, pr, [...clickFlashColor, (1.0 - pulseAge) * 0.85], 1.0, 28);
    }
    // World-space laser ray from virtual hand origin toward the monitor cursor!
    if (localHand.landmarks.length >= 21) {
      const idxTip = localHand.landmarks[8];
      const hx = (cfg.hand_mirror_x ? (0.5 - idxTip[0]) : (idxTip[0] - 0.5)) * 0.95;
      const hy = (0.5 - idxTip[1]) * 0.62;
      const tipWorld = quatRotateVec(viewQ, [hx, hy, -0.78]);
      drawLineList(vp, [tipWorld[0], tipWorld[1], tipWorld[2], pt[0], pt[1], pt[2]], [...gInfo.rgb, active ? 0.72 : 0.36]);
    }
  } else if (primaryGeo && cfg.input_mode === "gaze" && gazeCursor.active) {
    const pt = primaryGeo.pointAt(gazeCursor.x, gazeCursor.y, 0.03);
    drawRing3D(vp, pt[0], pt[1], pt[2], 0.018, 0.026, [0.22, 0.88, 1.0, 0.94], 1.0, 24);
    drawDisc3D(vp, pt[0], pt[1], pt[2], 0.007, [1.0, 1.0, 1.0, 0.96]);
    if (cfg.dwell_click && dwellAnchor && !dwellFired) {
      const frac = Math.min(1.0, (performance.now() - dwellStartAt) / Math.max(cfg.dwell_ms, 200));
      drawRing3D(vp, pt[0], pt[1], pt[2], 0.030, 0.042, [0.20, 0.95, 0.60, 0.9], frac, 28);
    }
  }

  // Floating in-VR Gesture Status Badge directly below primary monitor
  if (primaryGeo && cfg.show_hud && cfg.hand_tracking && localHand.detected) {
    const ratioTxt = localHand.pinch_ratio ? ` ${localHand.pinch_ratio.toFixed(2)}` : "";
    updateBadgeTexture(`${gInfo.label}${ratioTxt}`, gInfo.hex);
    const bx = cfg.screen_x_offset || 0;
    const by = (cfg.screen_y_offset || 0) - primaryGeo.height * 0.5 - 0.14;
    const bz = -cfg.screen_distance + 0.06;
    const bw = 0.58, bh = 0.095;
    gl.useProgram(texProg);
    const bVerts = new Float32Array([
      bx - bw*0.5, by + bh*0.5, bz, 0,0,
      bx + bw*0.5, by + bh*0.5, bz, 1,0,
      bx - bw*0.5, by - bh*0.5, bz, 0,1,
      bx + bw*0.5, by + bh*0.5, bz, 1,0,
      bx + bw*0.5, by - bh*0.5, bz, 1,1,
      bx - bw*0.5, by - bh*0.5, bz, 0,1,
    ]);
    gl.bindBuffer(gl.ARRAY_BUFFER, dynamicLineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, bVerts, gl.DYNAMIC_DRAW);
    const aPos = gl.getAttribLocation(texProg, "aPos");
    const aUv = gl.getAttribLocation(texProg, "aUv");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(aUv);
    gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 20, 12);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, badgeTex);
    gl.uniform1i(gl.getUniformLocation(texProg, "uTex"), 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(texProg, "uMvp"), false, vp);
    gl.uniform1f(gl.getUniformLocation(texProg, "uDim"), 0.0);
    gl.uniform1f(gl.getUniformLocation(texProg, "uAlpha"), 0.96);
    gl.uniform2f(gl.getUniformLocation(texProg, "uUvScale"), 1.0, 1.0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  // 5) Head-locked 3D Dual Hand Skeletons + Dual Pinch Beam + Recenter Progress Ring
  const drawSkeleton = (lms, colRgb) => {
    if (!lms || lms.length < 21) return null;
    const pts = [];
    const bones = [];
    const depth = -0.80, spanX = 0.95, spanY = 0.62;
    for (let i = 0; i < 21; i++) {
      const lm = lms[i];
      const lx = (cfg.hand_mirror_x ? (0.5 - lm[0]) : (lm[0] - 0.5)) * spanX;
      const ly = (0.5 - lm[1]) * spanY;
      const lz = depth - (lm[2] || 0) * 0.35;
      pts.push(lx, ly, lz);
    }
    for (const [a, b] of HAND_CONNECTIONS) {
      bones.push(pts[a*3], pts[a*3+1], pts[a*3+2], pts[b*3], pts[b*3+1], pts[b*3+2]);
    }
    drawLineList(headVp, bones, [...colRgb, 0.85]);
    // Highlight thumb + index + middle fingertips as crisp small discs
    for (const j of [4, 8, 12, 16]) {
      drawDisc3D(headVp, pts[j*3], pts[j*3+1], pts[j*3+2], j === 8 ? 0.011 : 0.008, [1, 1, 1, 0.92]);
    }
    return {
      palm: [(pts[0]+pts[27])*0.5, (pts[1]+pts[28])*0.5, (pts[2]+pts[29])*0.5],
      tip: [pts[24], pts[25], pts[26]],
    };
  };

  if (cfg.hand_tracking && localHand.detected) {
    const h1 = drawSkeleton(localHand.landmarks, gInfo.rgb);
    const h2 = localHand.secondary_landmarks?.length >= 21
      ? drawSkeleton(localHand.secondary_landmarks, localHand.dual_transforming ? gInfo.rgb : [0.45, 0.72, 1.0])
      : null;
    // Dual-hand XR Move/Resize connecting beam + twin anchor rings
    if (localHand.dual_transforming && h1 && h2) {
      drawLineList(headVp, [...h1.palm, ...h2.palm], [0.18, 0.96, 0.76, 0.92]);
      drawRing3D(headVp, h1.palm[0], h1.palm[1], h1.palm[2], 0.020, 0.028, [0.18, 0.96, 0.76, 0.95], 1.0, 24);
      drawRing3D(headVp, h2.palm[0], h2.palm[1], h2.palm[2], 0.020, 0.028, [0.18, 0.96, 0.76, 0.95], 1.0, 24);
    }
    // Dual-palm Recenter progress ring right in front of user
    if (localHand.gesture === "recenter_hold" && localHand.recenter_progress > 0.01) {
      drawRing3D(headVp, 0, 0, -0.75, 0.048, 0.062, [0.22, 0.85, 1.0, 0.96], localHand.recenter_progress, 36);
    }
  }

  if (cfg.input_mode === "gaze") {
    drawRing3D(headVp, 0, 0, -0.72, 0.006, 0.009, [0.22, 0.9, 1.0, 0.65], 1.0, 16);
  }

  gl.disable(gl.SCISSOR_TEST);
}

function renderFrame(now) {
  requestAnimationFrame(renderFrame);
  if (!gl) return;

  // Update rear camera GPU texture at display rate (0 ms wireless lag!)
  if (cfg.passthrough && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
    gl.bindTexture(gl.TEXTURE_2D, camTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    try { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, videoEl); } catch {}
  }

  // Hand tracking runs on its own decoupled timer (see scheduleHandLoop) so render stays locked @ 60fps!

  const viewQ = getViewQuat();
  const fwd = quatRotateVec(viewQ, [0, 0, -1]);
  headYaw = yawOfQuat(viewQ);
  headPitch = Math.asin(Math.max(-1, Math.min(1, fwd[1])));
  const rightV = quatRotateVec(viewQ, [1, 0, 0]);
  headRoll = Math.asin(Math.max(-1, Math.min(1, rightV[1])));

  // Gaze mode cursor + optional dwell click
  if (cfg.input_mode === "gaze") {
    const hit = computeGazeHit(viewQ);
    if (hit) {
      gazeCursor = { active: true, x: hit.x, y: hit.y };
      if (now - lastGazeSentAt > 16) {
        lastGazeSentAt = now;
        sendMsg({ type: "gaze", monitor: hit.monitor, x: hit.x, y: hit.y });
      }
      if (cfg.dwell_click) {
        if (!dwellAnchor || Math.hypot(hit.x - dwellAnchor.x, hit.y - dwellAnchor.y) > 0.032) {
          dwellAnchor = { x: hit.x, y: hit.y };
          dwellStartAt = now;
          dwellFired = false;
        } else if (!dwellFired && now - dwellStartAt > cfg.dwell_ms) {
          dwellFired = true;
          sendMsg({ type: "mouse_click", button: "left" });
        }
      }
    } else {
      gazeCursor.active = false;
    }
  } else {
    gazeCursor.active = false;
  }

  const w = canvas.width, h = canvas.height;
  ensureFBO(w, h);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);

  if (cfg.stereo_enabled) {
    const half = Math.floor(w * 0.5);
    const eyeHalf = (cfg.ipd_mm / 1000.0) * 0.5;
    const eyeAsp = half / Math.max(h, 1);
    drawSceneForEye(0, 0, half, h, -eyeHalf, viewQ, eyeAsp);
    drawSceneForEye(half, 0, w - half, h, eyeHalf, viewQ, eyeAsp);
  } else {
    drawSceneForEye(0, 0, w, h, 0, viewQ, w / Math.max(h, 1));
  }

  // Pass 2: Barrel distortion to screen
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, w, h);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.BLEND);
  gl.useProgram(distProg);

  gl.bindBuffer(gl.ARRAY_BUFFER, fullQuadBuf);
  const aPos = gl.getAttribLocation(distProg, "aPos");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, fboTex);
  gl.uniform1i(gl.getUniformLocation(distProg, "uScene"), 0);
  gl.uniform1f(gl.getUniformLocation(distProg, "uK1"), cfg.k1);
  gl.uniform1f(gl.getUniformLocation(distProg, "uK2"), cfg.k2);
  gl.uniform1f(gl.getUniformLocation(distProg, "uScale"), cfg.eye_scale);
  gl.uniform1f(gl.getUniformLocation(distProg, "uStereo"), cfg.stereo_enabled ? 1.0 : 0.0);
  gl.uniform1f(gl.getUniformLocation(distProg, "uCA"), cfg.chromatic_aberration ? 1.0 : 0.0);
  gl.uniform1f(gl.getUniformLocation(distProg, "uAspect"), (cfg.stereo_enabled ? (w * 0.5) : w) / Math.max(h, 1));
  gl.uniform1f(gl.getUniformLocation(distProg, "uEyeSepRatio"), (cfg.eye_sep_mm || 61.0) / Math.max(cfg.phone_width_mm || 150.5, 80.0));
  gl.uniform1f(gl.getUniformLocation(distProg, "uCenterX"), cfg.lens_center_x || 0.0);
  gl.uniform1f(gl.getUniformLocation(distProg, "uCenterY"), cfg.lens_center_y || 0.0);
  gl.uniform1f(gl.getUniformLocation(distProg, "uFusion"), cfg.fusion_test ? 1.0 : 0.0);
  gl.drawArrays(gl.TRIANGLES, 0, 6);

  // FPS stats
  renderFrameCount++;
  if (now - fpsWindowAt >= 800) {
    const dt = (now - fpsWindowAt) / 1000.0;
    renderFps = renderFrameCount / dt;
    decodeFps = decodeFrameCount / dt;
    renderFrameCount = 0;
    decodeFrameCount = 0;
    fpsWindowAt = now;
    document.getElementById("hud-stream").textContent = `${Math.round(decodeFps)} fps (${codecActive})`;
    document.getElementById("hud-hand").textContent = !cfg.hand_tracking ? "Hand: off" : localHand.detected ? `Hand: ${localHand.gesture}` : "Hand: searching";
    sendMsg({
      type: "head",
      yaw: headYaw, pitch: headPitch, roll: headRoll,
      gyro_active: gyroActive,
      render_fps: renderFps,
      decode_fps: decodeFps,
      codec_active: codecActive,
      camera_label: cameraLabel,
      sensor_mode: sensorMode,
    });
  }
}

// ---------------- Video Frame Decoding ----------------
function getMonState(idx) {
  let st = monStates.get(idx);
  if (!st) {
    st = { tex: createTexture(true), w: 0, h: 0, decoder: null, gotKey: false, configuredCodec: "" };
    monStates.set(idx, st);
  }
  return st;
}

function parseSpsCodecString(data) {
  for (let i = 0; i + 7 < data.length; i++) {
    let startLen = 0;
    if (data[i] === 0 && data[i+1] === 0 && data[i+2] === 1) startLen = 3;
    else if (data[i] === 0 && data[i+1] === 0 && data[i+2] === 0 && data[i+3] === 1) startLen = 4;
    if (startLen > 0) {
      const hdr = data[i + startLen];
      if ((hdr & 0x1f) === 7 && i + startLen + 3 < data.length) {
        const hex = n => n.toString(16).padStart(2, "0").toUpperCase();
        return `avc1.${hex(data[i+startLen+1])}${hex(data[i+startLen+2])}${hex(data[i+startLen+3])}`;
      }
      i += startLen;
    }
  }
  return null;
}

const VOXEL_FACES = [
  { bit: 1,  n:[ 1, 0, 0], v:[[ 0.5,-0.5, 0.5],[ 0.5,-0.5,-0.5],[ 0.5, 0.5,-0.5],[ 0.5, 0.5, 0.5]] },
  { bit: 2,  n:[-1, 0, 0], v:[[-0.5,-0.5,-0.5],[-0.5,-0.5, 0.5],[-0.5, 0.5, 0.5],[-0.5, 0.5,-0.5]] },
  { bit: 4,  n:[ 0, 1, 0], v:[[-0.5, 0.5, 0.5],[ 0.5, 0.5, 0.5],[ 0.5, 0.5,-0.5],[-0.5, 0.5,-0.5]] },
  { bit: 8,  n:[ 0,-1, 0], v:[[-0.5,-0.5,-0.5],[ 0.5,-0.5,-0.5],[ 0.5,-0.5, 0.5],[-0.5,-0.5, 0.5]] },
  { bit: 16, n:[ 0, 0, 1], v:[[-0.5,-0.5, 0.5],[ 0.5,-0.5, 0.5],[ 0.5, 0.5, 0.5],[-0.5, 0.5, 0.5]] },
  { bit: 32, n:[ 0, 0,-1], v:[[ 0.5,-0.5,-0.5],[-0.5,-0.5,-0.5],[-0.5, 0.5,-0.5],[ 0.5, 0.5,-0.5]] },
];

function handleVoxelSnapshot(buf) {
  const view = new DataView(buf);
  if (buf.byteLength < 8 || view.getUint8(0) !== 0x04) return;
  const voxelSize = view.getUint16(2, true) / 1000.0;
  const count = view.getUint32(4, true);
  if (8 + count * 10 > buf.byteLength) return;

  const quantize = cfg.world_style === "blocks_3d";
  const verts = [];
  let off = 8;
  for (let i = 0; i < count; i++) {
    const cx = view.getInt16(off, true) * voxelSize;
    const cy = view.getInt16(off + 2, true) * voxelSize;
    const cz = view.getInt16(off + 4, true) * voxelSize;
    let r = view.getUint8(off + 6) / 255.0;
    let g = view.getUint8(off + 7) / 255.0;
    let b = view.getUint8(off + 8) / 255.0;
    const mask = view.getUint8(off + 9);
    off += 10;

    if (quantize) {
      // Chunky voxel block palette (Minecraft / MagicaVoxel feel!)
      r = Math.round(r * 4) / 4;
      g = Math.round(g * 4) / 4;
      b = Math.round(b * 4) / 4;
    }

    for (const f of VOXEL_FACES) {
      if ((mask & f.bit) === 0) continue;
      const tri = [0, 1, 2, 0, 2, 3];
      for (const k of tri) {
        const p = f.v[k];
        verts.push(
          cx + p[0] * voxelSize, cy + p[1] * voxelSize, cz + p[2] * voxelSize,
          f.n[0], f.n[1], f.n[2],
          r, g, b
        );
      }
    }
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, voxelBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.DYNAMIC_DRAW);
  voxelCount = count;
  voxelVertCount = verts.length / 9;
}

function scheduleWorldUploadLoop() {
  if (worldTimerId) clearTimeout(worldTimerId);
  const tick = () => {
    const delay = Math.round(1000 / Math.max(cfg.world_fps || 8, 2));
    const isScanMode = cfg.world_style === "room_3d" || cfg.world_style === "blocks_3d";
    if (
      isScanMode && cfg.world_scanning &&
      ws && ws.readyState === WebSocket.OPEN &&
      videoEl.readyState >= 2 && videoEl.videoWidth > 0 && !worldSending
    ) {
      worldSending = true;
      const q = getViewQuat(); // exact recentered head quaternion when photo is captured!
      try {
        worldSendCtx.drawImage(videoEl, 0, 0, worldSendCanvas.width, worldSendCanvas.height);
        worldSendCanvas.toBlob(blob => {
          if (!blob || !ws || ws.readyState !== WebSocket.OPEN) {
            worldSending = false;
            return;
          }
          blob.arrayBuffer().then(ab => {
            const out = new Uint8Array(17 + ab.byteLength);
            const dv = new DataView(out.buffer);
            dv.setUint8(0, 0x02);
            dv.setFloat32(1, q[0], true);
            dv.setFloat32(5, q[1], true);
            dv.setFloat32(9, q[2], true);
            dv.setFloat32(13, q[3], true);
            out.set(new Uint8Array(ab), 17);
            try { ws.send(out.buffer); } catch {}
            worldSending = false;
          }).catch(() => { worldSending = false; });
        }, "image/jpeg", 0.65);
      } catch {
        worldSending = false;
      }
    }
    worldTimerId = setTimeout(tick, delay);
  };
  worldTimerId = setTimeout(tick, 140);
}

function handleVideoPacket(buf) {
  const view = new DataView(buf);
  if (buf.byteLength < 8) return;
  const msgType = view.getUint8(0);
  if (msgType === 0x04) {
    handleVoxelSnapshot(buf);
    return;
  }
  if (buf.byteLength < 12 || msgType !== 0x01) return;
  const isKey = (view.getUint8(1) & 1) === 1;
  const monIdx = view.getUint8(2);
  const codec = view.getUint8(3);
  const width = view.getUint16(4, true);
  const height = view.getUint16(6, true);
  const payload = new Uint8Array(buf, 12);
  const st = getMonState(monIdx);

  if (codec === 2) {
    codecActive = "mjpeg";
    const blob = new Blob([payload], { type: "image/jpeg" });
    createImageBitmap(blob).then(bmp => {
      gl.bindTexture(gl.TEXTURE_2D, st.tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
      bmp.close();
      decodeFrameCount++;
    }).catch(() => {});
    return;
  }

  // H.264 Annex-B via WebCodecs hardware decoder
  if (typeof VideoDecoder === "undefined") {
    codecActive = "mjpeg-fallback";
    toast("Browser lacks WebCodecs; switching to MJPEG");
    sendPatch({ stream_codec: "mjpeg" }, true);
    return;
  }

  if (!st.decoder || st.decoder.state === "closed") {
    st.gotKey = false;
    st.configuredCodec = "";
    st.decoder = new VideoDecoder({
      output: frame => {
        gl.bindTexture(gl.TEXTURE_2D, st.tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        try {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame);
        } catch {}
        frame.close();
        decodeFrameCount++;
        codecActive = "h264";
      },
      error: e => {
        console.warn("VideoDecoder error:", e);
        st.gotKey = false;
        st.configuredCodec = "";
        codecActive = "h264-err";
      },
    });
  }

  if (isKey) {
    const codecStr = parseSpsCodecString(payload) || "avc1.42E01F";
    if (st.configuredCodec !== codecStr || st.w !== width || st.h !== height) {
      try {
        st.decoder.configure({
          codec: codecStr,
          codedWidth: width,
          codedHeight: height,
          hardwareAcceleration: "prefer-hardware",
          optimizeForLatency: true,
        });
        st.configuredCodec = codecStr;
        st.w = width;
        st.h = height;
      } catch (e) {
        console.warn("Decoder configure failed, falling back to MJPEG:", e);
        sendPatch({ stream_codec: "mjpeg" }, true);
        return;
      }
    }
    st.gotKey = true;
  }

  if (!st.gotKey || st.decoder.state !== "configured") return;
  if (st.decoder.decodeQueueSize > 1 && !isKey) {
    // Drop backlog immediately and jump straight to next IDR (0.5s GOP) for ultra-low latency!
    st.gotKey = false;
    return;
  }
  try {
    st.decoder.decode(new EncodedVideoChunk({
      type: isKey ? "key" : "delta",
      timestamp: performance.now() * 1000,
      data: payload,
    }));
  } catch {
    st.gotKey = false;
  }
}

// ---------------- Rear Camera & Offline MediaPipe ----------------
async function listCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devs = await navigator.mediaDevices.enumerateDevices();
  const cams = devs.filter(d => d.kind === "videoinput");
  const sel = document.getElementById("camera-select");
  const prev = cfg.preferred_camera_id || sel.value;
  sel.innerHTML = `<option value="">Auto Rear Camera</option>`;
  cams.forEach((c, i) => {
    const opt = document.createElement("option");
    opt.value = c.deviceId;
    opt.textContent = c.label || `Camera ${i + 1}`;
    sel.appendChild(opt);
  });
  if (prev && cams.some(c => c.deviceId === prev)) sel.value = prev;
}

async function startCamera(deviceId = "") {
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("Camera API requires HTTPS!");
    return;
  }
  if (cameraStream) {
    cameraStream.getTracks().forEach(t => t.stop());
    cameraStream = null;
  }
  const constraints = {
    audio: false,
    video: deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }
      : { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
  };
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia(constraints);
    videoEl.srcObject = cameraStream;
    await videoEl.play();
    const track = cameraStream.getVideoTracks()[0];
    cameraLabel = track?.label || "Rear Camera";
    await listCameras();
    initHandLandmarker();
    scheduleWorldUploadLoop();
  } catch (e) {
    toast(`Camera error: ${e.message}`);
  }
}

async function initHandLandmarker() {
  if (handInitStarted || handLandmarker) return;
  handInitStarted = true;
  try {
    const visionMod = await import("/vendor/mediapipe/vision_bundle.mjs");
    const { FilesetResolver, HandLandmarker } = visionMod;
    const fileset = await FilesetResolver.forVisionTasks("/vendor/mediapipe/wasm");
    // Use CPU delegate by default so MediaPipe does NOT stall Moto G54's WebGL GPU rendering thread!
    handLandmarker = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "/models/hand_landmarker.task", delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.48,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.42,
    });
    toast("Dual-hand tracking ready (CPU low-impact)");
    scheduleHandLoop();
  } catch (e) {
    console.warn("HandLandmarker init failed:", e);
    toast("Hand model failed to load");
    handInitStarted = false;
  }
}

function scheduleHandLoop() {
  if (handTimerId) clearTimeout(handTimerId);
  let lastNumHands = 2;
  const run = () => {
    const now = performance.now();
    const targetFps = renderFps > 0 && renderFps < 26 ? Math.min(cfg.hand_fps || 8, 5) : (cfg.hand_fps || 8);
    const delay = Math.round(1000 / Math.max(targetFps, 3));
    if (cfg.hand_tracking && handLandmarker && videoEl.readyState >= 2 && videoEl.currentTime !== lastVideoTime) {
      const wantHands = cfg.dual_hands ? 2 : 1;
      if (wantHands !== lastNumHands) {
        lastNumHands = wantHands;
        try { handLandmarker.setOptions({ numHands: wantHands }); } catch {}
      }
      lastVideoTime = videoEl.currentTime;
      try {
        handCtx.drawImage(videoEl, 0, 0, handCanvas.width, handCanvas.height);
        const res = handLandmarker.detectForVideo(handCanvas, now);
        const activeMon = monitors[0]?.name || cfg.active_monitor || "";
        if (res.landmarks && res.landmarks.length > 0) {
          const maxHands = cfg.dual_hands ? 2 : 1;
          const handsPayload = res.landmarks.slice(0, maxHands).map((lm, i) => ({
            landmarks: lm.map(p => [Number(p.x.toFixed(4)), Number(p.y.toFixed(4)), Number(p.z.toFixed(4))]),
            handedness: res.handedness?.[i]?.[0]?.categoryName || (i === 0 ? "Right" : "Left"),
          }));
          localHand.detected = true;
          localHand.hands_count = handsPayload.length;
          localHand.landmarks = handsPayload[0].landmarks;
          localHand.secondary_landmarks = handsPayload[1]?.landmarks || [];
          sendMsg({ type: "hand", hands: handsPayload, monitor: activeMon });
          lastHandSentLost = false;
        } else if (!lastHandSentLost) {
          localHand.detected = false;
          localHand.hands_count = 0;
          localHand.landmarks = [];
          localHand.secondary_landmarks = [];
          sendMsg({ type: "hand_lost", monitor: activeMon });
          lastHandSentLost = true;
        }
      } catch {}
    }
    handTimerId = setTimeout(run, delay);
  };
  handTimerId = setTimeout(run, 150);
}

// ---------------- Quaternion Hardware Gyroscope (ST lsm6dso Game Rotation Vector) ----------------
const Q_WORLD_TO_WEBGL = [-Math.SQRT1_2, 0, 0, Math.SQRT1_2]; // rotX(-PI/2): Z-up ENU -> Y-up WebGL

function onDeviceOrientation(ev) {
  if (relSensor) return; // prefer hardware quaternion sensor when active!
  if (ev.alpha === null && ev.beta === null && ev.gamma === null) return;
  gyroActive = true;
  sensorMode = "deviceorientation";
  const deg = Math.PI / 180;
  const alpha = (ev.alpha || 0) * deg;
  const beta  = (ev.beta  || 0) * deg;
  const gamma = (ev.gamma || 0) * deg;
  const screenAngle = ((screen.orientation?.angle ?? window.orientation) || 0) * deg;
  const q1 = [-Math.SQRT1_2, 0, 0, Math.SQRT1_2];
  const q0 = quatFromAxisAngle(0, 0, 1, -screenAngle);
  rawQuat = quatMul(quatMul(quatFromEulerYXZ(beta, alpha, -gamma), q1), q0);
}

async function enableGyro() {
  try {
    // 1) Preferred: W3C RelativeOrientationSensor -> true 60Hz hardware quaternion, ZERO gimbal lock!
    if (typeof RelativeOrientationSensor !== "undefined" && !relSensor) {
      try {
        const s = new RelativeOrientationSensor({ frequency: 60, referenceFrame: "screen" });
        s.addEventListener("reading", () => {
          if (!s.quaternion) return;
          gyroActive = true;
          sensorMode = "RelOrient-60Hz";
          const [qx, qy, qz, qw] = s.quaternion;
          rawQuat = quatMul(Q_WORLD_TO_WEBGL, [qx, qy, qz, qw]);
        });
        s.addEventListener("error", () => {
          relSensor = null;
          window.addEventListener("deviceorientation", onDeviceOrientation, true);
        });
        s.start();
        relSensor = s;
        toast("Hardware 60Hz Quaternion Gyro ON");
        return;
      } catch {}
    }
    // 2) Fallback: DeviceOrientationEvent (iOS / older browsers)
    if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
      const res = await DeviceOrientationEvent.requestPermission();
      if (res !== "granted") { toast("Gyro permission denied"); return; }
    }
    window.addEventListener("deviceorientation", onDeviceOrientation, true);
    toast("Gyro head tracking enabled");
  } catch (e) {
    toast(`Gyro error: ${e.message}`);
  }
}

function recenter() {
  if (gyroActive) recenterYaw = yawOfQuat(rawQuat);
  dragYaw = 0; dragPitch = 0;
  toast("View recentered");
}

// Touch/mouse fallback look + tap click when in gaze mode
canvas.addEventListener("pointerdown", e => {
  dragging = true;
  lastTouchX = e.clientX;
  lastTouchY = e.clientY;
});
window.addEventListener("pointermove", e => {
  if (!dragging || gyroActive) return;
  dragYaw -= (e.clientX - lastTouchX) * 0.004;
  dragPitch = Math.max(-1.2, Math.min(1.2, dragPitch - (e.clientY - lastTouchY) * 0.004));
  lastTouchX = e.clientX;
  lastTouchY = e.clientY;
});
window.addEventListener("pointerup", () => { dragging = false; });

// ---------------- Fullscreen + Wake Lock ----------------
async function enterXR() {
  const needsCam = cfg.passthrough || cfg.hand_tracking || cfg.world_style === "room_3d" || cfg.world_style === "blocks_3d";
  if (!cameraStream && needsCam) {
    await startCamera(cfg.preferred_camera_id);
  }
  await enableGyro();
  try { await document.documentElement.requestFullscreen({ navigationUI: "hide" }); } catch {}
  try { await screen.orientation?.lock?.("landscape"); } catch {}
  try { if ("wakeLock" in navigator) wakeLock = await navigator.wakeLock.request("screen"); } catch {}
  inXR = true;
  document.body.classList.add("in-xr");
  setTimeout(() => { resizeCanvas(); recenter(); }, 250);
}

async function exitXR() {
  inXR = false;
  document.body.classList.remove("in-xr");
  try { if (document.fullscreenElement) await document.exitFullscreen(); } catch {}
  try { if (wakeLock) { await wakeLock.release(); wakeLock = null; } } catch {}
  setTimeout(resizeCanvas, 150);
}

// ---------------- WebSocket Connection ----------------
function connectWS() {
  const dot = document.getElementById("ws-dot");
  const txt = document.getElementById("hud-ws");
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/xr`);
  ws.binaryType = "arraybuffer";

  ws.onopen = () => {
    dot.className = "dot ok";
    txt.textContent = "Connected";
  };

  ws.onmessage = ev => {
    if (typeof ev.data !== "string") {
      handleVideoPacket(ev.data);
      return;
    }
    const msg = JSON.parse(ev.data);
    if (msg.type === "config") {
      cfg = Object.assign(cfg, msg.config);
      syncUI();
    } else if (msg.type === "monitors") {
      monitors = msg.monitors || [];
      document.getElementById("sub-status").textContent =
        `${monitors.length} monitor(s) • ${monitors.map(m => m.name).join(", ")}`;
    } else if (msg.type === "hand") {
      const h = msg.hand;
      localHand.gesture = h.gesture;
      localHand.cursor_x = h.cursor_x;
      localHand.cursor_y = h.cursor_y;
      localHand.pinching = h.pinching;
      localHand.pinch_ratio = h.pinch_ratio || 0;
      localHand.right_pinching = h.right_pinching;
      localHand.middle_pinching = h.middle_pinching;
      localHand.scrolling = h.scrolling;
      localHand.window_moving = h.window_moving;
      localHand.dual_transforming = h.dual_transforming;
      localHand.recenter_progress = h.recenter_progress || 0;
      if (h.click_event === "left" || h.click_event === "double") {
        clickFlashAt = performance.now();
        clickFlashColor = [0.20, 0.95, 0.58];
      } else if (h.click_event === "right") {
        clickFlashAt = performance.now();
        clickFlashColor = [0.92, 0.45, 0.98];
      } else if (h.click_event === "middle") {
        clickFlashAt = performance.now();
        clickFlashColor = [0.68, 0.52, 0.99];
      } else if (h.click_event === "toggle_float") {
        clickFlashAt = performance.now();
        clickFlashColor = [0.68, 0.52, 0.99];
        toast("Window Float / Tile toggled");
      } else if (h.click_event === "ws_next" || h.click_event === "ws_prev") {
        clickFlashAt = performance.now();
        clickFlashColor = [0.99, 0.57, 0.24];
        toast(h.click_event === "ws_next" ? "Workspace →" : "← Workspace");
      }
    } else if (msg.type === "recenter") {
      recenter();
    } else if (msg.type === "toast") {
      toast(msg.message);
    }
  };

  ws.onclose = () => {
    dot.className = "dot";
    txt.textContent = "Reconnecting...";
    setTimeout(connectWS, 1200);
  };
}

// ---------------- Wire Controls ----------------
document.getElementById("btn-enter-xr").onclick = enterXR;
document.getElementById("vr-exit-btn").onclick = exitXR;
document.getElementById("btn-recenter").onclick = recenter;
document.getElementById("btn-enable-sensors").onclick = async () => {
  await enableGyro();
  if (!cameraStream) await startCamera(cfg.preferred_camera_id);
};
document.getElementById("btn-add-monitor").onclick = () => {
  sendMsg({ type: "create_headless", width: 1920, height: 1080, fps: 60 });
};
document.getElementById("btn-toggle-panel-hide").onclick = () => {
  const card = document.querySelector(".setup-card");
  card.style.opacity = card.style.opacity === "0.18" ? "1" : "0.18";
};

document.getElementById("camera-select").onchange = e => {
  const id = e.target.value;
  sendPatch({ preferred_camera_id: id }, true);
  startCamera(id);
};

document.querySelectorAll("[data-cfg]").forEach(el => {
  el.addEventListener("input", () => {
    const k = el.dataset.cfg;
    const v = Number(el.value);
    const lbl = document.getElementById(`val-${k}`);
    if (lbl && FMT[k]) lbl.textContent = FMT[k](v);
    sendPatch({ [k]: v });
  });
});

document.querySelectorAll("[data-preset]").forEach(b => {
  b.onclick = () => {
    sendPatch(PRESETS[b.dataset.preset], true);
    toast(`Preset: ${b.textContent}`);
  };
});

document.getElementById("tog-stereo").onclick = () => sendPatch({ stereo_enabled: !cfg.stereo_enabled }, true);
document.getElementById("tog-passthrough").onclick = () => {
  const next = !cfg.passthrough;
  sendPatch({ passthrough: next }, true);
  if (next && !cameraStream) startCamera(cfg.preferred_camera_id);
};
document.getElementById("tog-hands").onclick = () => {
  const next = !cfg.hand_tracking;
  sendPatch({ hand_tracking: next }, true);
  if (next && !cameraStream) startCamera(cfg.preferred_camera_id);
};
const dualBtn = document.getElementById("tog-dual");
if (dualBtn) dualBtn.onclick = () => sendPatch({ dual_hands: !cfg.dual_hands }, true);
const worldSel = document.getElementById("world-style-select");
if (worldSel) worldSel.onchange = e => {
  const style = e.target.value;
  sendPatch({ world_style: style }, true);
  if ((style === "room_3d" || style === "blocks_3d") && !cameraStream) startCamera(cfg.preferred_camera_id);
  else if (style === "room_3d" || style === "blocks_3d") scheduleWorldUploadLoop();
};
const scanBtn = document.getElementById("tog-scan");
if (scanBtn) scanBtn.onclick = () => sendPatch({ world_scanning: !cfg.world_scanning }, true);
const clearBtn = document.getElementById("btn-clear-world");
if (clearBtn) clearBtn.onclick = () => sendMsg({ type: "clear_world" });
document.getElementById("tog-mode").onclick = () => {
  const modes = ["hands", "gaze", "off"];
  const next = modes[(modes.indexOf(cfg.input_mode) + 1) % modes.length];
  sendPatch({ input_mode: next }, true);
};
document.getElementById("tog-dwell").onclick = () => sendPatch({ dwell_click: !cfg.dwell_click }, true);
document.getElementById("tog-ca").onclick = () => sendPatch({ chromatic_aberration: !cfg.chromatic_aberration }, true);
document.getElementById("tog-grid").onclick = () => sendPatch({ show_grid: !cfg.show_grid }, true);
const fusionBtn = document.getElementById("tog-fusion");
if (fusionBtn) fusionBtn.onclick = () => sendPatch({ fusion_test: !cfg.fusion_test }, true);
document.getElementById("tog-codec").onclick = () => {
  const next = cfg.stream_codec === "h264" ? "mjpeg" : "h264";
  sendPatch({ stream_codec: next }, true);
};

// Boot
syncUI();
connectWS();
requestAnimationFrame(renderFrame);
