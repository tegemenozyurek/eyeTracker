// The alarm's voice: synthesized tones (Web Audio) and spoken prompts (the device's own speech voices).
// alarm.js decides what to play; this file only plays it. The tones are plain functions of an AudioContext, so the
// same code also renders them offline (tools/video/).

// ---------------------------------------------------------------- tones

// One tone: a fundamental plus a brighter copy an octave up, so it also cuts through on small laptop and phone speakers.
function tone(ctx, out, { at, len, from, to = from, type = "square", gain = 0.5 }) {
  for (const [mult, share] of [[1, 1], [2, 0.35]]) {
    const osc = ctx.createOscillator(), g = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(from * mult, at);
    if (to !== from) osc.frequency.linearRampToValueAtTime(to * mult, at + len);
    g.gain.setValueAtTime(0, at);
    g.gain.linearRampToValueAtTime(gain * share, at + 0.008);
    g.gain.setValueAtTime(gain * share, at + Math.max(0.01, len - 0.03));
    g.gain.linearRampToValueAtTime(0, at + len);
    osc.connect(g).connect(out);
    osc.start(at);
    osc.stop(at + len + 0.02);
  }
}

// Each loop stage plays one cycle starting at `at` and returns its length in seconds.
export const CYCLES = {
  2: (ctx, out, at) => {                      // alarm: two beeps
    for (const k of [0, 0.16]) tone(ctx, out, { at: at + k, len: 0.1, from: 1480, gain: 0.3 });
    return 0.6;
  },
  3: (ctx, out, at) => {                      // loud: fast high-low beeps
    [1760, 1320, 1760, 1320].forEach((f, k) => tone(ctx, out, { at: at + k * 0.12, len: 0.1, from: f, gain: 0.45 }));
    return 0.48;
  },
  4: (ctx, out, at) => {                      // siren: a sweep without a gap
    tone(ctx, out, { at, len: 0.35, from: 850, to: 1900, type: "sawtooth", gain: 0.6 });
    tone(ctx, out, { at: at + 0.35, len: 0.35, from: 1900, to: 850, type: "sawtooth", gain: 0.6 });
    return 0.7;
  },
};

export function chime(ctx, out, at) {         // a soft rising third
  tone(ctx, out, { at, len: 0.16, from: 784, type: "triangle", gain: 0.5 });
  tone(ctx, out, { at: at + 0.15, len: 0.3, from: 988, type: "triangle", gain: 0.5 });
}

// Everything goes through a compressor: loud without clipping.
export function output(ctx, volume) {
  const master = ctx.createGain(), comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -14;
  comp.ratio.value = 8;
  comp.attack.value = 0.002;
  comp.release.value = 0.12;
  master.gain.value = volume;
  comp.connect(master).connect(ctx.destination);
  return { input: comp, master };
}

// ---------------------------------------------------------------- spoken prompts

export const VOICE = {
  en: { label: "English", lang: "en-US", microsleep: "Wake up! Open your eyes!", offroad: "Eyes on the road!",
    break: "You are drowsy. Stop and take a break.", tired: "You seem tired. Plan a break soon." },
  tr: { label: "Türkçe", lang: "tr-TR", microsleep: "Uyan! Gözlerini aç!", offroad: "Yola bak!",
    break: "Uykun var. Dur ve mola ver.", tired: "Yorgun görünüyorsun. Yakında mola ver." },
  de: { label: "Deutsch", lang: "de-DE", microsleep: "Aufwachen! Augen auf!", offroad: "Augen auf die Straße!",
    break: "Du bist müde. Halte an und mach eine Pause.", tired: "Du wirkst müde. Plane bald eine Pause ein." },
};

// Only voices installed on the device: some browsers also list online voices that send the text to a server.
function pickVoice(lang) {
  const voices = speechSynthesis.getVoices().filter((v) => v.localService && v.lang.replace("_", "-").startsWith(lang.slice(0, 2)));
  return voices.find((v) => v.lang.replace("_", "-") === lang) ?? voices[0] ?? null;
}

// ---------------------------------------------------------------- the player

export class Siren {
  constructor({ volume = 0.9, on = true, voice = true, language = "en" } = {}) {
    Object.assign(this, { volume, on, voice, language });
    this.ctx = null;
    this.stage = 0;
    this.lastOrder = 0;
    // An alarm must never hang: without a fresh order for 1.5 s (video stopped, tab hidden) it goes quiet.
    setInterval(() => { if (this.stage && performance.now() - this.lastOrder > 1500) this.loop(0); }, 500);
  }

  // Browsers only allow sound after a click: call this from the click that starts the drive.
  unlock() {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      Object.assign(this, output(this.ctx, this.volume));
    }
    if (this.ctx.state !== "running") this.ctx.resume();
    if ("speechSynthesis" in window) speechSynthesis.getVoices();  // starts loading the voice list
  }

  setVolume(v) {
    this.volume = v;
    if (this.ctx) this.master.gain.setTargetAtTime(v, this.ctx.currentTime, 0.02);
  }

  setOn(on) {
    this.on = on;
    if (!on) this.silence();
  }

  // order: the result of AlarmPolicy.update
  play(order) {
    this.lastOrder = performance.now();
    if (!this.on || !this.ctx) return;
    this.loop(order.stage >= 2 ? order.stage : 0);
    if (order.chime) chime(this.ctx, this.input, this.ctx.currentTime + 0.01);
    if (order.say) setTimeout(() => this.on && this.say(order.say), order.chime ? 450 : 0);  // after the chime, not over it
    // The danger is over: do not finish shouting about it.
    if (!order.kind && this.saying && ["microsleep", "offroad"].includes(this.saying)) speechSynthesis.cancel();
  }

  loop(stage) {
    if (stage === this.stage) return;
    this.stage = stage;
    clearTimeout(this.timer);
    if (this.bus) {                            // fade the running loop out at once, including what is already scheduled
      const old = this.bus;
      old.gain.setTargetAtTime(0, this.ctx.currentTime, 0.012);
      setTimeout(() => old.disconnect(), 120);
      this.bus = null;
    }
    if (!stage) return;
    const bus = this.bus = this.ctx.createGain();
    bus.gain.value = this.saying ? 0.35 : 1;
    bus.connect(this.input);
    let next = this.ctx.currentTime + 0.02;
    const schedule = () => {
      while (next < this.ctx.currentTime + 0.25) next += CYCLES[stage](this.ctx, bus, next);
      this.timer = setTimeout(schedule, 80);
    };
    schedule();
  }

  duck(on) { this.bus?.gain.setTargetAtTime(on ? 0.35 : 1, this.ctx.currentTime, 0.03); }

  say(key) {
    if (!this.voice || !("speechSynthesis" in window)) return;
    const words = VOICE[this.language], voice = pickVoice(words.lang);
    if (!voice) return;                        // no voice for this language on the device: the tones still play
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(words[key]);
    Object.assign(u, { voice, lang: voice.lang, volume: Math.min(1, this.volume * 1.2), rate: key === "microsleep" ? 1.1 : 1, pitch: 1 });
    u.onstart = () => { this.saying = key; this.duck(true); };
    u.onend = u.onerror = () => { if (this.current === u) { this.saying = null; this.duck(false); } };
    this.current = u;                          // also keeps the utterance alive (Chrome drops collected ones)
    speechSynthesis.speak(u);
  }

  silence() {
    this.loop(0);
    this.saying = null;
    if ("speechSynthesis" in window) speechSynthesis.cancel();
  }

  // Settings and landing page: play one stage for a moment. Works while the sound is switched off, too.
  preview(stage, say = null) {
    this.unlock();
    this.loop(0);
    clearTimeout(this.previewTimer);
    clearInterval(this.previewKeep);
    if (stage === 1) chime(this.ctx, this.input, this.ctx.currentTime + 0.03);
    else if (stage >= 2) {
      this.previewKeep = setInterval(() => { this.lastOrder = performance.now(); }, 300);
      this.lastOrder = performance.now();
      this.loop(stage);
      this.previewTimer = setTimeout(() => { clearInterval(this.previewKeep); this.loop(0); }, 2200);
    }
    if (say) this.say(say);
  }
}
