// The log of one drive, and the numbers for the fatigue report at the end (report.js draws it).
// Pure logic (no DOM). Nothing is stored: the log lives in memory until the next drive starts.

export class Session {
  constructor() { this.reset(); }

  reset() {
    this.t0 = null;
    this.t = null;
    this.levelS = [0, 0, 0];     // seconds spent on each level
    this.perclos = [];           // PERCLOS once per second (null until it can be judged), for the curve in the report
    this.events = [];            // {at, kind, seconds}: one entry per warning, seconds = how long it lasted
    this.longestClosure = 0;
    this.closedS = 0;
    this.watchedS = 0;           // time with a face in view, after the calibration
    this.awayS = 0;              // eyes open, but not on the road
    this.blinks = 0;
    this.blinkS = 0;
    this.yawns = 0;
    this.prev = null;
  }

  add(s, order, t) {
    this.t0 ??= t;
    const dt = this.t == null ? 0 : Math.min(t - this.t, 0.5), prev = this.prev;
    this.t = t;
    this.prev = s;
    if (!s.calibrated) return;
    const at = t - this.t0;
    this.levelS[s.level] += dt;
    this.perclos[Math.floor(at)] = s.perclosReady ? s.perclos : null;
    if (s.face) {
      this.watchedS += dt;
      if (s.closed) this.closedS += dt;
      this.longestClosure = Math.max(this.longestClosure, s.closureNow);
    }
    if (s.offRoad && !s.closed) this.awayS += dt;
    // The rules count yawns over 5 minutes only; the report wants the whole drive, so count the steps up.
    if (s.yawns > (prev?.yawns ?? 0)) this.yawns++;
    if (s.blinks > (prev?.blinks ?? 0) && s.lastBlinkS < 1) { this.blinks++; this.blinkS += s.lastBlinkS; }
    const current = this.events.at(-1);
    if (order.kind && (!current || current.kind !== order.kind || current.over)) {
      this.events.push({ at, kind: order.kind, seconds: 0 });
    } else if (current && !order.kind) current.over = true;
    if (order.kind) this.events.at(-1).seconds = order.kind === "microsleep" ? s.closureNow
      : order.kind === "offroad" ? s.offRoadS : at - this.events.at(-1).at;
  }

  summary() {
    const judged = this.levelS.reduce((a, b) => a + b, 0), count = (kind) => this.events.filter((e) => e.kind === kind).length;
    const curve = Array.from(this.perclos, (v) => v ?? null), known = curve.filter((v) => v != null);
    return {
      seconds: this.t == null ? 0 : this.t - this.t0,
      judged: judged > 0,
      closedShare: this.watchedS ? this.closedS / this.watchedS : 0,
      peak: known.length ? Math.max(...known) : null,
      microsleeps: count("microsleep"), lookedAway: count("offroad"), awayS: this.awayS,
      longestClosure: this.longestClosure, yawns: this.yawns,
      blinksPerMin: this.watchedS >= 10 ? (this.blinks * 60) / this.watchedS : null,
      blinkMs: this.blinks ? (this.blinkS / this.blinks) * 1000 : null,
      events: this.events, perclos: curve,
    };
  }
}
