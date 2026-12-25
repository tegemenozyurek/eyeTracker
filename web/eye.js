// The eye pictogram: logo, hero and main instrument. set() opens and closes its lid like the driver's own.
const NS = "http://www.w3.org/2000/svg";
let count = 0;

// closure 0 = wide open, 1 = shut. Both lids are one quadratic curve each from corner to corner.
export function lids(closure) {
  const c = Math.max(0, Math.min(1, closure)), mix = (a, b) => (a + (b - a) * c).toFixed(1);
  const upper = `M8 70Q120 ${mix(-52, 126)} 232 70`, lower = `Q120 ${mix(180, 127)} 8 70Z`;
  return { upper, shape: upper + lower };
}

// Lashes, only visible on a shut eye: without them the closed lid reads as a smile. Each stands on the lid curve.
const LASHES = [0.2, 0.35, 0.5, 0.65, 0.8].map((u) => {
  const x = 8 + 224 * u, y = 70 + 112 * u * (1 - u), nx = -112 * (1 - 2 * u) / 224, len = 24 / Math.hypot(nx, 1);
  return `M${x.toFixed(1)} ${y.toFixed(1)}l${(nx * len).toFixed(1)} ${len.toFixed(1)}`;
}).join("");

export class Eye {
  constructor(host) {
    const id = `lid${count++}`;
    host.innerHTML = `<svg viewBox="0 0 240 140" xmlns="${NS}" aria-hidden="true"><clipPath id="${id}"><path/></clipPath>` +
      `<g clip-path="url(#${id})"><circle class="iris" cx="120" cy="68" r="35"/><circle class="pupil" cx="120" cy="68" r="14"/></g>` +
      `<path class="lid lashes" d="${LASHES}"/><path class="lid shape"/></svg>`;
    this.clip = host.querySelector("clipPath path");
    this.lid = host.querySelector(".shape");
    this.lashes = host.querySelector(".lashes");
    this.balls = host.querySelectorAll("circle");
    this.set(0);
  }

  // gaze: -1 (left) to 1 (right)
  set(closure, gaze = 0) {
    const { shape } = lids(closure);
    this.clip.setAttribute("d", shape);
    this.lid.setAttribute("d", shape);
    this.lashes.style.opacity = Math.max(0, closure * 8 - 7);
    for (const c of this.balls) c.setAttribute("cx", 120 + 44 * Math.max(-1, Math.min(1, gaze)));
  }
}
