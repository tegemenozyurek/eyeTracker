// eyeTracker: camera -> MediaPipe Face Landmarker -> per-frame signals -> driver state -> alarm.
// Everything runs in the browser; no frame ever leaves the device.
import { DriverRules, RULES } from "./rules.js";
import { ALARM, AlarmPolicy } from "./alarm.js";
import { Siren, VOICE } from "./sound.js";
import { Session } from "./session.js";
import { Eye } from "./eye.js";
import { clock, exampleDrive, renderReport } from "./report.js";
import { download } from "./assets.js";
import { CORNERS, cropBox, eyeCrop, toGray } from "./eyecrop.js";
import { FEATURES, blinkChannels, frameFeatures } from "./features.js";

const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.0";
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/";
const LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const SAMPLE = "sample/drive.mp4";
let ort;   // onnxruntime-web; loaded in init(), so the page is there before the libraries are

// MediaPipe face-mesh indices. "Right" / "left" are the person's own eyes.
const EYE_R = [33, 160, 158, 133, 153, 144];   // corner, top, top, corner, bottom, bottom (for EAR)
const EYE_L = [362, 385, 387, 263, 373, 380];
const EYE_R_RING = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7];
const EYE_L_RING = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382];
const LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146];

// rules first, then the models from web/models/manifest.json (scripts/export_web.py).
const RULES_MODEL = { version: "rules", tagline: "No learned eye model: MediaPipe's blink score decides" };

const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map((el) => [el.id, el]));
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;

// Settings survive a reload; besides them the page only keeps the downloaded model files (assets.js).
const saved = (() => { try { return JSON.parse(localStorage.getItem("eyeTracker")) ?? {}; } catch { return {}; } })();
function save(patch) {
  Object.assign(saved, patch);
  try { localStorage.setItem("eyeTracker", JSON.stringify(saved)); } catch { /* private mode: settings last until reload */ }
}

const state = { landmarker: null, rules: new DriverRules(), alarm: new AlarmPolicy(), session: new Session(), source: null,
  stream: null, loopId: 0, mirrored: true, fps: 0, lastFrame: 0, detectMs: 0, history: [], model: "rules", eyeModel: null,
  inferMs: 0, models: [], temporal: null, order: null, wakeLock: null, url: null };
const siren = new Siren({ volume: saved.volume ?? 0.9, on: saved.sound ?? true, voice: saved.voice ?? true,
  language: VOICE[saved.language] ? saved.language : VOICE[navigator.language.slice(0, 2)] ? navigator.language.slice(0, 2) : "en" });

// ---------------------------------------------------------------- per-frame signals

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// Eye aspect ratio (Soukupová & Čech 2016): eye height over eye width; drops towards 0 as the eye closes.
function ear(pts, idx) {
  const [p1, p2, p3, p4, p5, p6] = idx.map((i) => pts[i]);
  return (dist(p2, p6) + dist(p3, p5)) / (2 * dist(p1, p4));
}

// Head rotation in degrees from MediaPipe's 4x4 facial transformation matrix (column-major).
function headPose(m) {
  const r00 = m[0], r10 = m[1], r20 = m[2], r21 = m[6], r22 = m[10];
  const deg = 180 / Math.PI;
  return {
    pitch: Math.atan2(r21, r22) * deg,                       // + chin up, - chin down
    yaw: Math.atan2(-r20, Math.hypot(r21, r22)) * deg,       // left / right
    roll: Math.atan2(r10, r00) * deg,                        // head tilt
  };
}

function signals(result, width, height, t) {
  const lm = result.faceLandmarks?.[0];
  if (!lm) return { t, face: false };
  const pts = lm.map((p) => [p.x * width, p.y * height]);
  const bs = Object.fromEntries(result.faceBlendshapes[0].categories.map((c) => [c.categoryName, c.score]));
  const pose = result.facialTransformationMatrixes?.[0] ? headPose(result.facialTransformationMatrixes[0].data) : { pitch: 0, yaw: 0, roll: 0 };
  // blinkL / blinkR are the eye-closure scores the rules use: MediaPipe's blendshapes, or an eye model's
  // probability of "closed" when one is selected (see classifyEyes).
  const matrix = result.facialTransformationMatrixes?.[0]?.data;
  return { t, face: true, pts, blinkL: bs.eyeBlinkLeft, blinkR: bs.eyeBlinkRight, jawOpen: bs.jawOpen,
    bsBlinkL: bs.eyeBlinkLeft, bsBlinkR: bs.eyeBlinkRight, earL: ear(pts, EYE_L), earR: ear(pts, EYE_R), ...pose,
    feat: matrix ? frameFeatures(lm, bs, matrix) : null };
}

// Both eyes through the selected eye CNN in one call; returns P(closed) for [right, left].
async function classifyEyes(crops) {
  const m = state.eyeModel, n = 32 * 32;
  const data = new Float32Array(2 * n);
  crops.forEach((c, k) => { for (let i = 0; i < n; i++) data[k * n + i] = (c[i] / 255 - m.mean) / m.std; });
  const t0 = performance.now();
  const out = await m.session.run({ input: new ort.Tensor("float32", data, [2, 1, 32, 32]) });
  state.inferMs = 0.9 * state.inferMs + 0.1 * (performance.now() - t0);
  const z = out.logits.data;
  return [0, 1].map((k) => 1 / (1 + Math.exp(z[2 * k + 1] - z[2 * k])));  // softmax over 2 classes, class 0 = closed
}

// ---------------------------------------------------------------- eyeTrack1 (drowsiness over 60 s)

// Frames are sampled 5 times per second into a 60 s buffer (300 frames, as in training: Step 12). Every 2 s,
// once the buffer is full and a face was found in at least 70% of it, the GRU judges the last minute.
// Its answer replaces the PERCLOS and yawn rules; the microsleep and eyes-off-the-road rules stay as safety nets.
const LEVEL_OF_CLASS = [0, 1, 2];  // alert -> OK, low vigilant -> Attention, drowsy -> Take a break

async function temporalStep(f, s) {
  const T = state.temporal;
  if (T.lastSample == null || f.t - T.lastSample >= 1 / T.fps - 0.01) {
    T.lastSample = f.t;
    const ok = f.face && f.feat;
    T.buffer.push({ x: ok ? f.feat : null, face: ok });
    if (T.buffer.length > T.window) T.buffer.shift();
  }
  const faceShare = T.buffer.filter((b) => b.face).length / T.window;
  T.ready = T.buffer.length === T.window && faceShare >= 0.7;
  if (T.ready && f.t - (T.lastRun ?? -1e9) >= 2) {
    T.lastRun = f.t;
    // 13 raw features per frame, plus the 3 blink channels computed over this window when the model uses them
    const channels = T.features > FEATURES.length ? blinkChannels(T.buffer.map((b) => (b.face ? b.x : null)), T.fps) : null;
    const n = T.features + 1, data = new Float32Array(T.window * n);
    T.buffer.forEach((b, i) => {
      if (!b.face) return;  // missing face: zeros and flag 0, as in training
      const row = channels ? [...b.x, ...channels[i]] : b.x;
      for (let k = 0; k < T.features; k++) data[i * n + k] = (row[k] - T.mean[k]) / T.std[k];
      data[i * n + T.features] = 1;
    });
    const out = await T.session.run({ input: new ort.Tensor("float32", data, [1, T.window, n]) });
    const z = Array.from(out.logits.data), m = Math.max(...z), e = z.map((v) => Math.exp(v - m));
    const probs = e.map((v) => v / e.reduce((a, b) => a + b, 0));
    T.probs = T.probs ? T.probs.map((p, k) => 0.5 * p + 0.5 * probs[k]) : probs;  // a little smoothing between runs
  }
  if (T.probs) {
    const top = T.probs.indexOf(Math.max(...T.probs));
    const level = LEVEL_OF_CLASS[top];
    if (level > s.level) { s.level = level; s.levelName = ["OK", "Attention", "Take a break"][level]; }
    if (level > 0) s.reasons.push(`eyeTrack1: ${T.classes[top]} ${(T.probs[top] * 100).toFixed(0)}%`);
  }
  s.temporal = { ready: T.ready, filled: T.buffer.length / T.fps, probs: T.probs, classes: T.classes, faceShare };
}

// ---------------------------------------------------------------- loop

// One video frame at time `now` (ms): measure, judge, sound, show.
async function step(v, now) {
  const t0 = performance.now();
  const result = state.landmarker.detectForVideo(v, now);
  state.detectMs = 0.9 * state.detectMs + 0.1 * (performance.now() - t0);
  const f = signals(result, v.videoWidth, v.videoHeight, now / 1000);
  const showCrops = ui.diagnostics.open && !ui.settings.hidden;
  let crops = null;
  if (f.face && (state.eyeModel || showCrops)) crops = ["right", "left"].map((eye) => extractEye(v, f.pts, eye));
  if (f.face && state.eyeModel) {
    const model = state.eyeModel;
    const [pR, pL] = await classifyEyes(crops);
    if (model !== state.eyeModel) return;  // the model was switched meanwhile
    Object.assign(f, { blinkR: pR, blinkL: pL });
  }
  const s = state.rules.update(f);
  if (state.temporal) await temporalStep(f, s);
  if (!state.source) return;               // the drive ended while a model was running
  const order = state.order = state.alarm.update(s, f.t);
  siren.play(order);
  if (order.say === "microsleep") navigator.vibrate?.([400, 100, 400, 100, 400]);
  state.session.add(s, order, f.t);
  state.history.push({ t: f.t, closure: f.face ? (f.blinkL + f.blinkR) / 2 : null, level: s.level });
  while (state.history.length && state.history[0].t < f.t - 60) state.history.shift();
  draw(f, v.videoWidth, v.videoHeight);
  render(f, s, order);
  if (showCrops && crops) renderCrops(crops);
}

async function loop(id) {
  if (id !== state.loopId || !state.source) return;
  const v = state.source;
  if (v.readyState >= 2 && !v.paused) {
    const now = performance.now();
    await step(v, now);
    if (state.lastFrame) state.fps = 0.9 * state.fps + 0.1 * (1000 / Math.max(1, now - state.lastFrame));
    state.lastFrame = now;
  }
  if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(() => loop(id));
  else requestAnimationFrame(() => loop(id));
}

// ---------------------------------------------------------------- drive view

const dial = new Eye(ui.dial);
for (const host of [ui.logoMark, ui.driveMark]) new Eye(host);

function fitCanvas(c) {
  const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// The video fills the screen, so a tall phone shows only a part of its width: keep the driver's face in that part.
let focus = 0.5;
function frameFace(f, width, scale, w) {
  if (f.face) {
    const x = (f.pts[EYE_R[0]][0] + f.pts[EYE_L[3]][0]) / 2 / width;
    focus += ((state.mirrored ? 1 - x : x) - focus) * 0.06;
  }
  const over = w - width * scale;           // <= 0: how much of the video is cut off
  const ox = Math.min(0, Math.max(over, w / 2 - focus * width * scale)), share = over ? (ox / over) * 100 : 50;
  ui.video.style.objectPosition = `${(state.mirrored ? 100 - share : share).toFixed(2)}% 50%`;   // a mirrored element counts from the right
  return ox;
}

// Outlines of both eyes and the mouth on top of it.
function draw(f, width, height) {
  const { ctx, w, h } = fitCanvas(ui.overlay);
  const scale = Math.max(w / width, h / height), ox = frameFace(f, width, scale, w);
  if (!f.face || !ui.mesh.checked) return;
  const oy = (h - height * scale) / 2;
  const ring = (idx, color) => {
    ctx.beginPath();
    for (const i of idx) { const [x, y] = f.pts[i]; ctx.lineTo(ox + (state.mirrored ? width - x : x) * scale, oy + y * scale); }
    ctx.closePath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.stroke();
  };
  const eye = (b) => (b >= RULES.closedBlink ? "#ff5a4d" : "#5fe0b0");
  ring(EYE_R_RING, eye(f.blinkR));
  ring(EYE_L_RING, eye(f.blinkL));
  ring(LIPS, f.jawOpen > RULES.yawnJaw ? "#ffb547" : "rgb(255 255 255 / .4)");
}

// The eye model answers "closed?" with a probability, not a lid height. Below the 0.5 limit the drawn eye stays mostly
// open, above it the lid drops; a little inertia makes it move like a lid.
let lid = 0;
function lidPosition(closure) {
  const target = closure < RULES.closedBlink ? closure * 0.5 : 0.7 + (closure - 0.5) * 0.6;
  return lid += (target - lid) * 0.55;
}

const TITLES = { microsleep: "Wake up", offroad: "Eyes on the road", break: "Take a break", tired: "Getting tired" };

function why(s, kind) {
  if (!s.face) return "Your face is not in view";
  if (kind === "microsleep") return `Eyes closed for ${s.closureNow.toFixed(1)} s`;
  if (kind === "offroad") return `Looking away for ${s.offRoadS.toFixed(1)} s`;
  if (kind === "break" || kind === "tired") {
    if (s.yawns >= RULES.yawnsAttention) return `${s.yawns} yawns in 5 minutes`;
    return state.temporal ? "Signs of drowsiness over the last minute" : `Eyes closed for ${pct(s.perclos)} of the last minute`;
  }
  if (s.closed && s.closureNow > 0.4) return "Eyes closed";
  return s.level ? "Good, you are back" : "Eyes open, looking ahead";
}

function meter(bar, share, color) {
  bar.style.width = pct(clamp01(share), 1);
  bar.style.setProperty("--c", color);
}
const color = (v, a, b) => (v >= b ? "var(--break)" : v >= a ? "var(--attention)" : "#fff");

function render(f, s, order) {
  const { kind, stage } = order;
  ui.app.dataset.level = s.calibrated ? String(s.level) : "none";
  ui.app.dataset.alarm = s.calibrated ? String(Math.min(2, stage)) : "0";
  ui.app.dataset.held = String(!kind && s.level > 0);   // the rules hold a level for 4 s after the danger is over
  ui.clock.textContent = clock(f.t - state.session.t0);

  ui.calibrate.hidden = s.calibrated || !f.face;
  if (s.calibrated) {
    ui.stateLabel.textContent = kind ? TITLES[kind] : s.level ? "Welcome back" : "Awake";
    ui.stateSub.textContent = why(s, kind);
  } else {
    ui.stateLabel.textContent = f.face ? "Look at the road" : "Looking for you";
    ui.stateSub.textContent = f.face ? "Learning your normal position" : "Sit in view of the camera, with light on your face";
    ui.calibrateBar.style.width = pct(state.rules.calib.length ? clamp01((f.t - state.rules.calib[0].t) / RULES.calibrateS) : 0);
  }
  ui.awake.hidden = !(kind === "break" || kind === "tired");

  const road = s.road ?? { pitch: 0, yaw: 0 };
  if (f.face) dial.set(lidPosition((f.blinkL + f.blinkR) / 2), s.calibrated ? ((f.yaw - road.yaw) / 45) * (state.mirrored ? -1 : 1) : 0);

  ui.perclos.textContent = s.perclosReady ? pct(s.perclos, 1) : "…";
  meter(ui.perclosBar, s.perclosReady ? s.perclos / 0.2 : 0, color(s.perclos, RULES.perclosAttention, RULES.perclosBreak));
  const awayS = kind === "microsleep" ? 0 : s.offRoadS;   // a sleeping head tilts away: that is one problem, not two
  ui.offroad.textContent = `${awayS.toFixed(1)} s`;
  meter(ui.offroadBar, awayS / 6, color(awayS, RULES.offRoadAttentionS, RULES.offRoadBreakS));
  ui.blinks.textContent = f.t - state.session.t0 < 10 ? "…" : s.blinksPerMin.toFixed(0);
  ui.yawns.textContent = s.yawns;
  drawTrace();
  if (!ui.settings.hidden) renderRaw(f, s, road);
}

// Eye closure over the last 60 s; the colour is the driver state at that moment.
function drawTrace() {
  const { ctx, w, h } = fitCanvas(ui.spark), hist = state.history;
  if (hist.length < 2) return;
  const t1 = hist.at(-1).t, X = (t) => w - ((t1 - t) / 60) * w, Y = (v) => h - 3 - v * (h - 6);
  ctx.strokeStyle = "rgb(255 255 255 / .16)";
  ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(w, Y(0)); ctx.stroke();
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  const ink = { 1: "#1b1400", 2: "#fff" }[ui.app.dataset.alarm];   // on a coloured strip one plain line
  const colors = ink ? [ink, ink, ink] : ["#dfe5ee", "#ffb547", "#ff5a4d"];
  let level = null, last = null;
  for (const p of hist) {
    if (p.closure == null) { if (level != null) ctx.stroke(); level = last = null; continue; }
    if (p.level !== level) {
      if (level != null) ctx.stroke();
      ctx.beginPath();
      ctx.strokeStyle = colors[p.level];
      if (last) ctx.moveTo(X(last.t), Y(last.closure));
      level = p.level;
    }
    ctx.lineTo(X(p.t), Y(p.closure));
    last = p;
  }
  if (level != null) ctx.stroke();
}

function renderRaw(f, s, road) {
  ui.stats.textContent = `${state.fps.toFixed(0)} fps, face ${state.detectMs.toFixed(0)} ms` + (state.eyeModel ? `, eyes ${state.inferMs.toFixed(1)} ms` : "");
  const eye = (b, ear) => (f.face ? `${b >= RULES.closedBlink ? "closed" : "open"} (${pct(b)}), EAR ${ear.toFixed(2)}` : "–");
  ui.eyeR.textContent = eye(f.blinkR, f.earR);
  ui.eyeL.textContent = eye(f.blinkL, f.earL);
  ui.pose.textContent = f.face ? `${(f.pitch - road.pitch).toFixed(0)}° / ${(f.yaw - road.yaw).toFixed(0)}° / ${f.roll.toFixed(0)}°` : "–";
  ui.blinkInfo.textContent = s.lastBlinkS == null ? "–" : `${(s.lastBlinkS * 1000).toFixed(0)} ms`;
  ui.nods.textContent = s.nods;
  const t = s.temporal;
  ui.temporal.hidden = !t;
  if (!t) return;
  ui.temporalInfo.textContent = !t.probs ? `eyeTrack1 is collecting its first minute: ${t.filled.toFixed(0)} / 60 s`
    : t.ready ? "eyeTrack1 on the last 60 s" : `Face found in only ${pct(t.faceShare)} of the last minute`;
  ui.temporalBars.innerHTML = t.classes.map((c, k) => `<div class="tbar"><span>${c}</span><i><span style="width:${
    t.probs ? pct(t.probs[k], 1) : 0};background:${["var(--ok)", "var(--attention)", "var(--break)"][k]}"></span></i>` +
    `<b>${t.probs ? pct(t.probs[k]) : "–"}</b></div>`).join("");
}

// The aligned 32x32 eye crop shared with training (web/eyecrop.js = src/eyecrop.py, checked by
// web/eyecrop.test.mjs). Only the small box of pixels the crop needs is read from the frame, at 1:1, so the
// crop sees the camera's own pixels; corners are shifted into that box. Returns a Float64Array (0-255).
const work = document.createElement("canvas");
const workCtx = work.getContext("2d", { willReadFrequently: true });

export function extractEye(source, pts, eye) {
  const [i, j] = CORNERS[eye];
  const width = source.videoWidth || source.width, height = source.videoHeight || source.height;
  let [x0, y0, x1, y1] = cropBox(pts[i], pts[j], state.cropSpec);
  x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(width, x1); y1 = Math.min(height, y1);
  const w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0);
  work.width = w;
  work.height = h;
  workCtx.drawImage(source, x0, y0, w, h, 0, 0, w, h);
  const gray = toGray(workCtx.getImageData(0, 0, w, h).data, w, h);
  const shift = ([x, y]) => [x - x0, y - y0];
  return eyeCrop(gray, w, h, shift(pts[i]), shift(pts[j]), state.cropSpec);
}

// Debug view: exactly what a model receives.
function renderCrops(crops) {
  const s = state.cropSpec.size;
  for (const [crop, canvas] of [[crops[0], ui.cropR], [crops[1], ui.cropL]]) {
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(s, s);
    crop.forEach((v, k) => img.data.set([v, v, v, 255], 4 * k));
    ctx.putImageData(img, 0, 0);
  }
}

// ---------------------------------------------------------------- starting and ending a drive

function note(text, error = false) {
  ui.homeNote.textContent = text;
  ui.homeNote.classList.toggle("error", error);
}

function openSettings(open) {
  ui.settings.hidden = !open;
  ui.settingsBtn.setAttribute("aria-expanded", String(open));
}

// Keeps the phone's screen on: a dark screen stops the camera.
async function keepAwake() {
  try { state.wakeLock = await navigator.wakeLock?.request("screen"); } catch { /* low battery or not supported */ }
}

function resetJudgement() {
  state.rules.reset();
  state.alarm.reset();
  state.history = [];
  if (state.temporal) Object.assign(state.temporal, { buffer: [], probs: null, lastSample: null, lastRun: null });
}

function startSource({ mirrored, sample = false }) {
  state.mirrored = mirrored;
  ui.video.classList.toggle("mirrored", mirrored);
  ui.sampleTag.hidden = !sample;
  resetJudgement();
  state.session.reset();
  focus = 0.5;
  state.source = ui.video;
  document.body.dataset.view = "drive";
  for (const v of scenery) v.pause();
  keepAwake();
  loop(++state.loopId);
}

// Runs a start function with both start buttons locked; loading problems end up as a sentence on the page.
async function begin(start) {
  siren.unlock();                          // has to happen inside the click
  const buttons = [ui.camera, ui.sample, ui.cameraEnd];
  for (const b of buttons) b.disabled = true;
  if (ui.loader.dataset.state === "error") retry();
  if (ui.loader.dataset.state === "loading") {
    note("Your drive starts as soon as this is done.");
    ui.loader.scrollIntoView({ block: "center" });
  }
  try {
    await ready;
    await start();
    note(READY_NOTE);
  } catch (err) {
    console.error(err);
    if (ui.loader.dataset.state !== "error") note({ NotAllowedError: "Camera access is blocked. Allow it in the address bar, then start again.",
      NotFoundError: "No camera found. Connect one, or watch the sample drive.",
      NotReadableError: "Another app is using the camera. Close it, then start again." }[err.name]
      ?? "Could not start. Check your connection and reload the page.", true);
    stop();
  }
  for (const b of buttons) b.disabled = false;
}

async function startCamera() {
  note("Waiting for the camera…");
  stop();
  state.stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
  ui.video.removeAttribute("src");
  ui.video.srcObject = state.stream;
  await ui.video.play();
  startSource({ mirrored: true });
}

async function openVideo(url, options = {}) {
  stop();
  ui.video.srcObject = null;
  ui.video.src = url;
  await new Promise((resolve, reject) => {
    ui.video.onloadeddata = resolve;
    ui.video.onerror = () => reject(new Error("video cannot be played"));
  });
  // The browser refuses to play video in a background tab; it starts once the tab is visible again.
  await ui.video.play().catch(() => document.addEventListener("visibilitychange", () => ui.video.play().catch(() => {}), { once: true }));
  startSource({ mirrored: false, ...options });
}

function stop() {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = state.source = null;
  state.loopId++;
  siren.silence();
  ui.video.pause();
  ui.video.srcObject = null;
  state.wakeLock?.release();
  state.wakeLock = null;
  setFlash(false);
  openSettings(false);
  document.body.dataset.view = "home";
  playScenery();
}

function endDrive() {
  stop();
  const r = state.session.summary();
  if (!r.judged) return;                    // ended before the calibration was done
  const when = new Date().toLocaleString("en-GB", { day: "numeric", month: "long", year: "numeric", hour: "2-digit", minute: "2-digit" });
  renderReport(ui.summaryReport, r, { label: when });
  ui.summary.showModal();
  ui.summary.scrollTop = 0;
}

// ---------------------------------------------------------------- controls

const startDrive = () => begin(startCamera);
ui.camera.addEventListener("click", startDrive);
ui.cameraEnd.addEventListener("click", startDrive);
ui.loaderRetry.addEventListener("click", () => retry());
ui.sample.addEventListener("click", () => begin(() => openVideo(SAMPLE, { sample: true })));
ui.end.addEventListener("click", endDrive);
ui.video.addEventListener("ended", () => state.source && endDrive());
ui.summaryClose.addEventListener("click", () => ui.summary.close());
ui.summaryPrint.addEventListener("click", () => window.print());   // the print dialog can save a PDF; nothing is sent anywhere
ui.summaryAgain.addEventListener("click", () => { ui.summary.close(); startDrive(); });
ui.settingsBtn.addEventListener("click", () => openSettings(ui.settings.hidden));
ui.settingsClose.addEventListener("click", () => openSettings(false));
ui.recalibrate.addEventListener("click", () => { resetJudgement(); openSettings(false); });
ui.awake.addEventListener("click", () => state.alarm.snooze(state.rules.lastT));
ui.file.addEventListener("change", () => {
  if (!ui.file.files[0]) return;
  if (state.url) URL.revokeObjectURL(state.url);
  state.url = URL.createObjectURL(ui.file.files[0]);
  begin(() => openVideo(state.url));
});

function setSound(on) {
  siren.setOn(on);
  save({ sound: on });
  ui.soundBtn.textContent = on ? "Sound on" : "Sound off";
  ui.soundBtn.setAttribute("aria-pressed", String(on));
}
ui.soundBtn.addEventListener("click", () => setSound(!siren.on));
ui.volume.value = siren.volume;
ui.volume.addEventListener("input", () => { siren.setVolume(+ui.volume.value); save({ volume: siren.volume }); });
ui.voice.checked = siren.voice;
ui.voice.addEventListener("change", () => { siren.voice = ui.voice.checked; save({ voice: siren.voice }); });
ui.language.innerHTML = Object.entries(VOICE).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("");
ui.language.value = siren.language;
ui.language.addEventListener("change", () => { siren.language = ui.language.value; save({ language: siren.language }); });
ui.testAlarm.addEventListener("click", () => siren.preview(3, "microsleep"));
for (const b of document.querySelectorAll(".play")) b.addEventListener("click", () => siren.preview(+b.dataset.stage, b.dataset.say));

// Flash: a white frame around the picture lights the face in a dark car. F toggles it, Esc ends it.
function setFlash(on) {
  document.body.classList.toggle("flash", on);
  ui.flashFrame.hidden = !on;
  ui.flash.checked = on;
}
ui.flash.addEventListener("change", () => setFlash(ui.flash.checked));
document.addEventListener("keydown", (e) => {
  if (document.body.dataset.view !== "drive" || e.target.closest?.("input, select")) return;
  if (e.key === "f" || e.key === "F") setFlash(ui.flashFrame.hidden);
  if (e.key === "Escape") { setFlash(false); openSettings(false); }
});
document.addEventListener("visibilitychange", () => { if (!document.hidden && state.source) keepAwake(); });

// ---------------------------------------------------------------- models

function buildModels() {
  ui.models.replaceChildren();
  for (const m of state.models) {
    const b = document.createElement("button");
    b.className = "model";
    b.dataset.version = m.version;
    b.setAttribute("role", "radio");
    const result = m.kind === "temporal" ? `${pct(m.cv_acc, 1)} right on new drivers, 3 states` : m.cew_test ? `${pct(m.cew_test, 1)} right on normal-camera eyes` : "";
    b.innerHTML = `<b>${m.version}</b>${m.tagline}${result ? `. ${result}` : ""}`;
    b.addEventListener("click", () => selectModel(m.version));
    ui.models.append(b);
  }
}

// rules: MediaPipe's blink scores decide; an eye model: its P(closed) decides. Same rules either way.
async function selectModel(version) {
  const m = state.models.find((x) => x.version === version);
  const session = m.file ? await ort.InferenceSession.create(m.data ?? m.file, { executionProviders: ["wasm"] }) : null;
  const temporal = m.kind === "temporal";
  state.eyeModel = session && !temporal ? { ...m, session } : null;
  state.temporal = temporal ? { session, mean: m.mean, std: m.std, fps: m.fps, window: m.window, features: m.features.length,
    classes: m.classes, buffer: [], probs: null } : null;
  state.model = version;
  // eyeTrack1 takes over drowsiness: PERCLOS and yawn rules off, microsleep and eyes-off-the-road stay.
  // New rules either way: never mix closure signals from two models in one PERCLOS window.
  const rules = temporal ? { ...RULES, perclosAttention: Infinity, perclosBreak: Infinity, yawnsAttention: Infinity } : RULES;
  state.rules = new DriverRules(rules);
  state.alarm = new AlarmPolicy(rules);
  state.history = [];
  state.inferMs = 0;
  for (const b of ui.models.children) b.setAttribute("aria-checked", String(b.dataset.version === version));
}

// ---------------------------------------------------------------- the product page

const scenery = document.querySelectorAll(".home video"), calm = matchMedia("(prefers-reduced-motion: reduce)");
function playScenery() {
  for (const v of scenery) if (calm.matches) { v.removeAttribute("autoplay"); v.pause(); } else v.play().catch(() => {});
}
playScenery();

// A 10 s loop: a blink, then the eyes stay shut. The ruler runs from 0 to 6 s, with the limits of RULES and ALARM on it.
const METRES_PER_S = 100 / 3.6;
function heroLoop() {
  const eye = new Eye(ui.heroEye), blink = [1.0, 1.2], shut = [2.6, 8.6], still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const show = (t) => {
    const lid = ([a, b]) => clamp01(Math.min((t - a) / 0.12 + 0.5, (b - t) / 0.12 + 0.5));
    const closedS = t >= shut[0] && t < shut[1] ? t - shut[0] : t >= blink[0] && t < blink[1] ? t - blink[0] : 0;
    const over = closedS - RULES.longClosureS;
    eye.set(0.06 + 0.94 * Math.max(lid(blink), lid(shut)));
    ui.heroFigure.dataset.level = over >= 0 ? "2" : "0";
    ui.heroFill.style.width = pct(clamp01(closedS / 6), 1);
    ui.heroTime.textContent = `${closedS.toFixed(1)} s`;
    ui.heroMetres.textContent = `${Math.round(closedS * METRES_PER_S)} m`;
    ui.heroText.textContent = over >= ALARM.sirenAfterS ? "Siren" : over >= ALARM.loudAfterS ? "Louder" : over >= 0 ? "Alarm"
      : closedS > 0.4 ? "Eyes shut" : closedS > 0 ? "A normal blink" : "Eyes open";
  };
  if (still) show(shut[0] + 2);
  if (still) return show;
  const frame = (ms) => {
    if (state.manual) return;               // the video renderer moves the eye itself
    if (document.body.dataset.view === "home") show((ms / 1000) % 10);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  return show;
}

// ---------------------------------------------------------------- start

const READY_NOTE = "Runs on your device. No video is uploaded.";

// What the page is doing before a drive can start. share: 0-1 of the download.
function progress(stateName, text, share) {
  ui.loader.dataset.state = stateName;
  if (ui.loaderText.textContent !== text) ui.loaderText.textContent = text;
  ui.loaderPct.textContent = stateName === "loading" ? pct(share) : "";
  ui.loaderBar.style.width = pct(share, 1);
  ui.loaderTrack.setAttribute("aria-valuenow", Math.round(share * 100));
  ui.loaderRetry.hidden = stateName !== "error";
}

async function init() {
  const text = "Downloading the detection model";
  progress("loading", text, 0);
  const [manifest, spec, vision, runtime] = await Promise.all([fetch("models/manifest.json").then((r) => r.json()),
    fetch("eye_crop.json").then((r) => r.json()), import(`${MEDIAPIPE}/vision_bundle.mjs`), import(`${ORT}ort.wasm.min.mjs`)]);
  ort = runtime;
  state.cropSpec = spec;
  state.models = [RULES_MODEL, ...manifest.models];
  const eyeModel = state.models.find((m) => m.version === manifest.default);
  const fileset = await vision.FilesetResolver.forVisionTasks(`${MEDIAPIPE}/wasm`);
  // sizes are the unpacked ones; on the wire it is about a third
  const files = await download([
    { key: "tracker", url: String(fileset.wasmBinaryPath), bytes: 12997248, keep: true },
    { key: "face", url: LANDMARKER_MODEL, bytes: 3758596, keep: true },
    { key: "runtime", url: `${ORT}ort-wasm-simd-threaded.wasm`, bytes: 14239897, keep: true },
    { key: "eye", url: eyeModel.file, bytes: 1183922, keep: false },
  ], (share) => progress("loading", text, share * 0.96));

  progress("loading", "Starting the detection", 0.97);
  await new Promise((r) => setTimeout(r, 30));      // lets the page draw: what follows blocks it for a moment
  const bytes = async (blob) => new Uint8Array(await blob.arrayBuffer());
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.wasmBinary = await files.runtime.arrayBuffer();
  eyeModel.data = await bytes(files.eye);
  buildModels();
  const wasm = URL.createObjectURL(files.tracker);
  state.landmarker = await vision.FaceLandmarker.createFromOptions({ ...fileset, wasmBinaryPath: wasm }, {
    baseOptions: { modelAssetBuffer: await bytes(files.face), delegate: "GPU" },
    runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  URL.revokeObjectURL(wasm);
  await selectModel(manifest.default);
  // The first run compiles the GPU shaders and takes seconds: spend them here, not in the driver's first frames.
  const blank = Object.assign(document.createElement("canvas"), { width: 320, height: 240 });
  blank.getContext("2d").fillRect(0, 0, 320, 240);
  state.landmarker.detectForVideo(blank, performance.now());
  progress("ready", "Ready to drive", 1);
  note(READY_NOTE);
}

let ready;
function retry() {
  note("About 11 MB, on your first visit only. It then runs on your device.");
  ready = init();
  ready.catch((err) => {
    console.error(err);
    progress("error", "The download did not finish", 0);
    note("Check your connection and try again.", true);
  });
}

// threshold marks from the rules themselves (scales: 0-20% and 0-6 s)
ui.perclosA.style.left = pct(RULES.perclosAttention / 0.2, 1);
ui.perclosB.style.left = pct(RULES.perclosBreak / 0.2, 1);
ui.offroadA.style.left = pct(RULES.offRoadAttentionS / 6, 1);
ui.offroadB.style.left = pct(RULES.offRoadBreakS / 6, 1);
setSound(siren.on);
const hero = heroLoop();
renderReport(ui.exampleReport, exampleDrive(), { label: "Example" });
retry();

// For tests and for rendering the video (tools/video/): feed a video, step through it, read the latest state.
window.eyeTracker = { state, siren, hero, get ready() { return ready; }, progress, step, startSource, selectModel, classifyEyes, extractEye, temporalStep, endDrive,
  openVideoUrl: (url) => openVideo(url) };
