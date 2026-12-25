// The fatigue report: what the drive looked like, in plain words, with the curve behind it.
// The app, the product page (example data) and the video all use this one.
import { RULES } from "./rules.js";
import { Eye } from "./eye.js";

const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const clock = (s) => {
  const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, ss = String(Math.floor(s % 60)).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
};
const span = (s) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor(s / 60) % 60} min` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);
const times = (n) => (n === 1 ? "once" : n === 2 ? "twice" : `${n} times`);

// The strongest finding decides. level: 0 awake, 1 tired, 2 dangerous.
export function verdict(r) {
  const kinds = new Set(r.events.map((e) => e.kind));
  if (r.microsleeps) return { level: 2, title: "Your eyes closed at the wheel.",
    text: `They stayed shut for more than ${RULES.longClosureS} seconds ${times(r.microsleeps)}. The longest time was ${r.longestClosure.toFixed(1)} seconds.`,
    advice: "Do not drive on now. Stop somewhere safe and sleep. Coffee, music and fresh air do not replace it." };
  if (kinds.has("break")) return { level: 2, title: "You were too tired to drive.",
    text: r.peak == null ? "Your last minutes looked drowsy." : `At the worst point your eyes were closed ${pct(r.peak)} of the time.`,
    advice: "Take a real break before you drive on: at least 20 minutes, with a nap if you can." };
  if (kinds.has("tired")) return { level: 1, title: "You were getting tired.",
    text: r.yawns >= RULES.yawnsAttention ? `You yawned ${times(r.yawns)}, and your eyes began to close for longer.` : "Your eyes began to stay closed for longer than when you are fresh.",
    advice: "Plan a break before the next stretch." };
  if (r.lookedAway) return { level: 1, title: "Awake, but not always on the road.",
    text: `You looked away for too long ${times(r.lookedAway)}.`, advice: "Put the phone out of reach and set the navigation before you start." };
  if (r.peak == null) return { level: 0, title: "Too short to judge.",
    text: `No warnings. Judging tiredness takes at least ${RULES.perclosMinS} seconds of driving.`, advice: "Leave it running for the whole drive." };
  return { level: 0, title: "You stayed awake.", text: "No signs of tiredness, and your eyes stayed on the road.", advice: "On long drives, still stop every two hours." };
}

const EVENTS = { microsleep: ["Eyes shut", 2], offroad: ["Looked away", 1], break: ["Drowsy", 2], tired: ["Getting tired", 1] };

// ---------------------------------------------------------------- the curve

const W = 720, H = 250, L = 46, R = 12, T = 14, B = 52;

function geometry(r) {
  const max = Math.max(0.2, Math.ceil(((r.peak ?? 0) * 1.12) / 0.1) * 0.1), n = Math.max(r.perclos.length - 1, 1);
  return { max, n, X: (s) => L + (s / n) * (W - L - R), Y: (v) => T + (1 - v / max) * (H - T - B) };
}

let charts = 0;
function chart(r) {
  const id = `reveal${charts++}`;
  const { max, n, X, Y } = geometry(r), base = Y(0);
  const runs = [];                                       // stretches without a gap
  r.perclos.forEach((v, s) => { if (v == null) return; if (r.perclos[s - 1] == null) runs.push([]); runs.at(-1).push([X(s), Y(v)]); });
  const line = runs.map((p) => "M" + p.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")).join("");
  const area = runs.map((p) => `M${p[0][0].toFixed(1)} ${base}L` + p.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L") + `L${p.at(-1)[0].toFixed(1)} ${base}Z`).join("");
  const ticks = max <= 0.31 ? [0, 0.1, 0.2, 0.3] : [0, 0.2, 0.4, 0.6, 0.8, 1], step = [5, 10, 15, 30, 60, 300, 600, 900, 1800, 3600].find((s) => n / s <= 7) ?? 7200;
  const limit = (v, name) => `<line class="limit" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/>` +
    `<text class="limit-name" x="${L + 6}" y="${Y(v) - 6}">${name}</text>`;
  const marks = r.events.filter((e) => e.kind === "microsleep" || e.kind === "offroad").map((e) => {
    const x = X(Math.min(e.at, n)), w = Math.max(5, X(Math.min(e.at + e.seconds, n)) - x);
    return `<rect class="alarm-bar" data-level="${EVENTS[e.kind][1]}" x="${x.toFixed(1)}" y="${base + 6}" width="${w.toFixed(1)}" height="9" rx="3"/>`;
  }).join("");
  let xs = "";
  for (let s = 0; s <= n; s += step) xs += `<text class="tick" x="${X(s)}" y="${H - 14}" text-anchor="${s ? "middle" : "start"}">${clock(s)}</text>`;
  return `<svg class="curve" viewBox="0 0 ${W} ${H}" role="img" aria-label="Share of time with closed eyes during the drive">
    ${ticks.filter((v) => v <= max + 1e-9).map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text class="tick" x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${pct(v)}</text>`).join("")}
    <clipPath id="${id}"><rect class="reveal" x="0" y="0" width="${W}" height="${H}"/></clipPath>
    <g clip-path="url(#${id})"><path class="area" d="${area}"/><path class="line" d="${line}"/>${marks}</g>
    ${limit(RULES.perclosBreak, "drowsy")}${max <= 0.31 ? limit(RULES.perclosAttention, "tired") : ""}${xs}
    <g class="cross" hidden><line y1="${T}" y2="${base}"/><circle r="5"/></g></svg>`;
}

function hover(host, r) {
  const svg = host.querySelector(".curve"), tip = host.querySelector(".tip"), cross = svg.querySelector(".cross"), { n, X, Y } = geometry(r);
  const hide = () => { tip.hidden = true; cross.setAttribute("hidden", ""); };
  svg.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect(), s = Math.round((((e.clientX - box.left) / box.width) * W - L) / (W - L - R) * n), v = r.perclos[s];
    if (v == null) return hide();
    tip.hidden = false;
    cross.removeAttribute("hidden");
    cross.firstElementChild.setAttribute("x1", X(s));
    cross.firstElementChild.setAttribute("x2", X(s));
    cross.lastElementChild.setAttribute("cx", X(s));
    cross.lastElementChild.setAttribute("cy", Y(v));
    tip.innerHTML = `<b>${pct(v)}</b> closed at ${clock(s)}`;
    tip.style.left = `${Math.max(12, Math.min(88, (X(s) / W) * 100))}%`;
  });
  svg.addEventListener("pointerleave", hide);
}

// ---------------------------------------------------------------- the sheet

export function renderReport(host, r, { label = "" } = {}) {
  const v = verdict(r), curve = r.perclos.filter((x) => x != null).length > 2;
  const numbers = [["Alarms", r.microsleeps + r.lookedAway], ["Longest eye closure", `${r.longestClosure.toFixed(1)} s`],
    ["Eyes closed overall", pct(r.closedShare)], ["Looking away", `${r.awayS.toFixed(0)} s`],
    ["Blinks per minute", r.blinksPerMin == null ? "–" : r.blinksPerMin.toFixed(0)], ["Yawns", r.yawns]];
  host.className = "report";
  host.dataset.level = v.level;
  host.innerHTML = `
    <header><div><p class="report-kind">Fatigue report</p><p class="report-when">${label ? `${label}, ` : ""}${span(r.seconds)} drive</p></div><div class="report-eye"></div></header>
    <h2 class="report-title">${v.title}</h2>
    <p class="report-text">${v.text}</p>
    <p class="report-advice">${v.advice}</p>
    <dl class="numbers">${numbers.map(([k, x]) => `<div><dt>${k}</dt><dd>${x}</dd></div>`).join("")}</dl>
    ${curve ? `<section class="report-curve"><h3>How your eyes closed over the drive</h3><p class="small">Share of time with closed eyes, last 60 seconds. Bars below the curve: alarms.</p>
      <div class="plot">${chart(r)}<output class="tip" hidden></output></div></section>` : ""}
    ${r.events.length ? `<section><h3>What happened</h3><ol class="events">${r.events.map((e) => `<li data-level="${EVENTS[e.kind][1]}"><time>${clock(e.at)}</time><i></i><span>${EVENTS[e.kind][0]}</span><b>${
      e.seconds >= 90 ? `${Math.round(e.seconds / 60)} min` : `${e.seconds.toFixed(1)} s`}</b></li>`).join("")}</ol></section>` : ""}`;
  new Eye(host.querySelector(".report-eye")).set([0.05, 0.5, 1][v.level]);
  if (curve) hover(host, r);
}

// ---------------------------------------------------------------- example data for the product page

// An invented 84-minute night drive; the page labels it as an example.
export function exampleDrive() {
  const n = 84 * 60, events = [{ at: 3130, kind: "tired", seconds: 640 }, { at: 3410, kind: "offroad", seconds: 4.6 }, { at: 4020, kind: "break", seconds: 380 },
    { at: 4418, kind: "microsleep", seconds: 2.3 }, { at: 4702, kind: "microsleep", seconds: 3.1 }];
  let seed = 7, slow = 0, fast = 0;                      // a repeatable random walk around a slow rise
  const noise = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
  const perclos = Array.from({ length: n }, (_, s) => {
    slow = slow * 0.995 + noise() * 0.045;
    fast = fast * 0.93 + noise() * 0.05;
    const m = s / 60, rise = 0.011 + 0.036 / (1 + Math.exp(-(m - 48) / 4)) + 0.105 / (1 + Math.exp(-(m - 70) / 2.6));
    const asleep = events.filter((e) => e.kind === "microsleep" && s >= e.at && s < e.at + 60).length * 0.04;
    return s < 23 ? null : Math.max(0.004, rise * (1 + slow + fast) + asleep);
  });
  return { seconds: n, judged: true, closedShare: perclos.reduce((a, v) => a + (v ?? 0), 0) / n, peak: Math.max(...perclos.filter((v) => v != null)),
    microsleeps: 2, lookedAway: 1, awayS: 38, longestClosure: 3.1, yawns: 7, blinksPerMin: 19, blinkMs: 240, events, perclos };
}
