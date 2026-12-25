// Renders the films, without anyone from the project in the picture. The real app runs on the sample drive, one video
// frame at a time, so every alarm is a real detection and the report is the one the app wrote about this drive. The
// sound comes from web/sound.js, at the moments web/alarm.js asked for it.
//
//   npm install --no-save puppeteer-core          # uses the installed Google Chrome; ffmpeg must be installed, too
//   python3 -m http.server 8020                   # in the repo root, in another terminal
//   node tools/video/render.mjs phone             # web/media/phone.mp4, the app in the phone on the product page
//   node tools/video/render.mjs film out.mp4 [poster.jpg]      # the LinkedIn film, 1080x1350
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import puppeteer from "puppeteer-core";

const FPS = 25, [mode = "film", OUT = "eyetracker.mp4", POSTER] = process.argv.slice(2);
const CHROME = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const DRIVE_S = 35.8, HOST = "http://localhost:8020";
const run = (args, options) => new Promise((resolve, reject) => { const p = spawn("ffmpeg", ["-v", "error", "-y", ...args], { stdio: options ?? "inherit" });
  p.on("close", (c) => (c ? reject(new Error(`ffmpeg ${c}`)) : resolve())); run.last = p; });
const h264 = (size, crf) => ["-f", "image2pipe", "-c:v", "mjpeg", "-r", String(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", String(crf),
  "-vf", `scale=${size}:out_color_matrix=bt709:out_range=tv`, "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"];

const phone = mode === "phone";
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--mute-audio", "--use-angle=metal"],
  defaultViewport: phone ? { width: 390, height: 800, deviceScaleFactor: 1.5 } : { width: 720, height: 900, deviceScaleFactor: 1.5 } });
const page = await browser.newPage();
page.on("pageerror", (e) => console.error("page error:", e.message));
await page.goto(phone ? `${HOST}/web/index.html` : `${HOST}/tools/video/stage.html`);
await page.waitForFunction((phone) => (phone || window.stage) && (phone ? window : document.getElementById("app").contentWindow).eyeTracker, {}, phone);
await page.evaluate(async (phone) => {
  const win = phone ? window : document.getElementById("app").contentWindow, doc = window.D = win.document, E = window.E = win.eyeTracker;
  await E.ready;
  await Promise.all([document.fonts.ready, doc.fonts.ready]);
  E.state.manual = true;
  E.siren.setOn(false);
  const still = "<style>*{transition:none!important;scroll-behavior:auto!important} .hud-top .tools, .sheet-actions{display:none!important} dialog{outline:none!important} ::-webkit-scrollbar{display:none}</style>";
  doc.head.insertAdjacentHTML("beforeend", still);
  const v = window.V = doc.getElementById("video");
  window.drive = new win.File([await (await fetch("/web/sample/drive.mp4")).blob()], "drive.mp4", { type: "video/mp4" });   // in memory: exact seeking
  // Seeking needs the whole file: python's http.server cannot serve parts of one.
  await Promise.all([...document.querySelectorAll("#road"), ...doc.querySelectorAll(".home video")].map(async (m) => {
    m.src = URL.createObjectURL(await (await fetch(m.src)).blob());
    await new Promise((r) => { m.onloadeddata = r; });
    m.pause();
  }));
  window.begin = async () => {
    v.src = URL.createObjectURL(window.drive);
    await new Promise((r) => { v.onloadeddata = r; });
    E.state.session.reset(); E.state.rules.reset(); E.state.alarm.reset(); E.state.history = [];
    E.state.source = v; E.state.mirrored = false;
    doc.body.dataset.view = "drive";
    doc.getElementById("sampleTag").hidden = phone;
    window.T0 = performance.now() + 1000;
  };
  window.frame = async (t) => {
    await new Promise((r) => { v.onseeked = r; v.currentTime = t + 0.01; });
    await E.step(v, window.T0 + t * 1000);
    return { ...E.state.order, calibrated: !!E.state.rules.road };
  };
}, phone);

let sink, n = 0;
const write = async (jpg) => { if (!sink.write(jpg)) await new Promise((r) => sink.once("drain", r)); n++; return jpg; };

if (phone) {
  const done = run([...h264("468:960", 30), "web/media/phone.mp4"], ["pipe", "inherit", "inherit"]);
  sink = run.last.stdin;
  await page.evaluate(() => begin());
  for (let i = 0; i < 22 * FPS; i++) {
    const t = i / FPS;
    await page.evaluate(async (t) => { await frame(t); for (const a of document.getAnimations()) { a.pause(); a.currentTime = t * 1000; } }, t);
    if (t >= 11.4 && t < 21) await write(await page.screenshot({ type: "jpeg", quality: 95 }));
  }
  sink.end();
  await done;
  await browser.close();
  await run(["-ss", "6", "-i", "web/media/phone.mp4", "-frames:v", "1", "-q:v", "4", "web/media/phone.jpg"]);
  console.log(`web/media/phone.mp4: ${n / FPS} s`);
  process.exit();
}

// ---------------------------------------------------------------- the film

const dir = mkdtempSync(join(tmpdir(), "eyetracker-")), silent = join(dir, "silent.mp4"), wav = join(dir, "sound.wav");
const encoded = run([...h264("1080:1350", 17), silent], ["pipe", "inherit", "inherit"]);
sink = run.last.stdin;
let curveAt = 1e9;
const spans = [], chimes = [], log = [];
const now = () => n / FPS;
const shoot = async () => { await page.evaluate((t, c) => stage.clock(t, c), now(), curveAt); return write(await page.screenshot({ type: "jpeg", quality: 96 })); };
const ring = (stage) => {                       // the loop that is playing from frame n on
  const last = spans.at(-1);
  if (last && last.to == null && last.stage !== stage) last.to = now();
  if (stage >= 2 && (!last || last.to != null)) spans.push({ stage, from: now(), to: null });
};
const scene = async (name, seconds, draw) => { log.push(`${name}@${now().toFixed(1)}`); for (let i = 0; i < Math.round(seconds * FPS); i++) { await page.evaluate(draw, i / 25, seconds); await shoot(); } };

// 1. The road through tired eyes. Shut for 1.5 s at 100 km/h: 42 metres.
log.push("hook@0");
for (let i = 0; i < 6.2 * FPS; i++) {
  const t = i / FPS, shut = 2.5, closed = Math.max(0, t - shut), over = closed >= 1.5;
  const lid = t < 1.1 ? 0.12 : t < 1.7 ? 0.12 + 0.7 * Math.sin(((t - 1.1) / 0.6) * Math.PI) : t < 2.0 ? 0.25 : t < shut ? 0.25 + ((t - 2.0) / 0.5) * 0.75 : t < 5.2 ? 1 : 1 - (t - 5.2) / 0.35;
  ring(over && t < 5.2 ? 2 : 0);
  await page.evaluate((lid, t, closed, over) => {
    stage.window(0, 0);
    stage.lids(Math.max(0, Math.min(1, lid)));
    if (t < 2.5) stage.hook("100 km/h.\nYour eyes get heavy.");
    else if (t < 5.25) stage.hook(null, `${Math.round((Math.min(closed, 1.5) * 100) / 3.6)} m`, over ? "driven blind in 1.5 seconds." : "Eyes shut.", over);
    else stage.hook();
  }, lid, t, closed, over);
  await shoot();
}
ring(0);

// 2. The site: the model downloads, a look at the page, then the sample drive.
await scene("site", 3.6, (t) => {
  stage.lids(0);
  stage.hook();
  stage.window(0, t / 0.9);
  stage.caption("eyeTracker wakes you up.\nNo install, just a website.");
  const share = Math.max(0, Math.min(1, (t - 0.7) / 1.9));
  if (share < 1) E.progress("loading", "Downloading the detection model", share); else E.progress("ready", "Ready to drive", 1);
  D.getElementById("homeNote").textContent = share < 1 ? "About 11 MB, on your first visit only." : "Runs on your device. No video is uploaded.";
});
await scene("tour", 6.2, (t) => {
  const top = (id) => D.getElementById(id).getBoundingClientRect().top + D.defaultView.scrollY, a = top("drive") + 44, b = top("exampleReport") - 14;
  D.defaultView.scrollTo(0, t < 4 ? a * stage.ease(t / 1.1) : a + (b - a) * stage.ease((t - 3.7) / 1.1));
  if (t >= 3.7) D.defaultView.scrollTo(0, a + (b - a) * stage.ease((t - 3.7) / 1.1));
  E.hero(2.3 + t);
  stage.caption(t < 3.9 ? "It watches your eyes and sounds the alarm after 1.5 seconds." : "After the drive, it writes a fatigue report.");
});
await scene("start", 2, (t) => {
  const from = D.getElementById("exampleReport").getBoundingClientRect().top + D.defaultView.scrollY - 14;
  D.defaultView.scrollTo(0, from * (1 - stage.ease(t / 0.8)));
  stage.caption("Let's drive.");
  stage.tap("sample", (t - 0.95) / 0.9);
});

// 3. The whole sample drive is judged frame by frame; these parts of it are shown.
const PARTS = [[0.2, 4.6], [12.4, 22.9], [26.2, 31.4]];
await page.evaluate(() => { stage.tap("sample", 0); return begin(); });
let zoom = 0, alarms = 0, ringing = false, shownBefore = false;
log.push(`drive@${now().toFixed(1)}`);
for (let k = 0; k < DRIVE_S * FPS; k++) {
  const t = k / FPS, o = await page.evaluate((t) => frame(t), t), shown = PARTS.some(([a, b]) => t >= a && t < b);
  if (o.stage >= 2 && !ringing) alarms++;
  ringing = o.stage >= 2;
  if (!shown) { shownBefore = false; continue; }
  if (!shownBefore && ringing) zoom = 1;        // a cut into a running alarm: no camera move
  shownBefore = true;
  ring(o.stage);
  if (o.chime) chimes.push(now());
  zoom = Math.max(0, Math.min(1, zoom + (ringing ? 1 : -1) / (0.5 * FPS)));
  const text = !o.calibrated ? "First it learns how you look at the road." : alarms === 0 ? "Then it reads both eyes, 25 times a second."
    : ringing ? "" : o.kind === "break" ? "It also notices how tired you are." : "Eyes open: silence.";
  await page.evaluate((zoom, text) => { stage.window(zoom); stage.caption(text); }, zoom, text);
  const jpg = await shoot();
  if (POSTER && !log.poster && alarms === 1 && ringing && zoom === 1 && o.stage === 3) { log.poster = true; writeFileSync(POSTER, jpg); }
}
ring(0);

// 4. The report about exactly this drive.
await page.evaluate(() => { E.endDrive(); const s = D.getElementById("summary"); Object.assign(s.style, { width: "520px", maxWidth: "none", height: "650px", maxHeight: "none", borderRadius: "0" }); });
curveAt = now() + 3.7;
await scene("report", 10, (t) => {
  const s = D.getElementById("summary"), at = (q) => s.querySelector(q).offsetTop, max = s.scrollHeight - 650;
  const curve = Math.min(max, at(".report-curve") - 40), end = max;
  s.scrollTop = curve * stage.ease((t - 2.8) / 1.1) + (end - curve) * stage.ease((t - 7) / 1);
  stage.window(0);
  stage.caption(t < 3.2 ? "Then you get your fatigue report." : t < 7.2 ? "See when you got tired …" : "… and every alarm, to the second.");
});

// 5. Morning.
await scene("outro", 4.4, (t) => stage.outro(t));
sink.end();
await encoded;

const seconds = now(), hush = +log.find((l) => l.startsWith("site")).split("@")[1];
writeFileSync(wav, Buffer.from(await page.evaluate((a, b, c, h) => stage.sound(a, b, c, 0.7, h), spans, chimes, seconds, hush), "base64"));
await browser.close();
await run(["-i", silent, "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", OUT]);
console.log(`${OUT}: ${seconds.toFixed(1)} s, ${n} frames`, log.join(" "));
console.log("alarm", spans.map((s) => `${s.stage}:${s.from.toFixed(2)}-${s.to.toFixed(2)}`).join(" "), "chimes", chimes.map((c) => c.toFixed(2)).join(" "));
