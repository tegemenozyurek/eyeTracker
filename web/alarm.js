// When to make a noise, and how hard. Turns the driver state of rules.js into alarm orders for sound.js.
// Pure logic (no DOM, no audio), tested in Node: web/alarm.test.mjs.
//
// Two kinds of danger are treated differently:
//   acute    eyes closed or eyes off the road RIGHT NOW: a looping alarm that gets harder every few seconds and
//            only stops when the driver is back.
//   fatigue  PERCLOS, yawns or eyeTrack1 say the driver is tired: a spoken prompt that keeps coming back.

import { RULES } from "./rules.js";

export const ALARM = {
  loudAfterS: 1.5,        // seconds after the alarm starts until it gets louder ...
  sirenAfterS: 4,         // ... and until it turns into a siren
  wakeEveryS: 4,          // "Wake up!" is repeated this often while the eyes stay closed
  roadEveryS: 5,          // "Eyes on the road!" likewise
  noticeEveryS: 1,        // chime while the eyes are off the road, before the alarm
  breakEveryS: 20,        // reminder while the state is "Take a break"
  tiredEveryS: 45,        // reminder while the state is "Attention"
  emptySeatS: 20,         // no face for this long: probably nobody there, go down to a chime ...
  emptySeatEveryS: 5,     // ... this often
  settleS: 1.5,           // quiet after an acute alarm before a fatigue prompt may speak
  snoozeS: 300,           // "I'm awake" silences fatigue reminders for this long, never the acute alarm
};

export const STAGES = ["silent", "chime", "alarm", "loud", "siren"];

export class AlarmPolicy {
  constructor(rules = RULES, alarm = ALARM) {
    this.r = rules;
    this.a = alarm;
    this.reset();
  }

  reset() {
    this.kind = null;            // what is ringing: "microsleep", "offroad", "break", "tired" or null
    this.lastSay = {};           // time of the last spoken prompt, per kind
    this.lastChime = -Infinity;
    this.missingSince = null;    // start of the current stretch without a face
    this.snoozedUntil = -Infinity;
    this.lastAcute = -Infinity;  // last time an acute alarm was ringing
  }

  snooze(t) { this.snoozedUntil = t + this.a.snoozeS; }

  // s: result of DriverRules.update (plus eyeTrack1's level), t: seconds.
  // Returns { kind, stage, chime, say }: stage 2-4 is a loop that runs until the next order, chime plays once,
  // say is the key of a spoken prompt (see VOICE in sound.js) or null.
  update(s, t) {
    const { r, a } = this;
    this.missingSince = s.face ? null : this.missingSince ?? t;
    const missingS = this.missingSince == null ? 0 : t - this.missingSince;

    let kind = null, stage = 0, over = 0;
    if (s.closureNow >= r.longClosureS) { kind = "microsleep"; over = s.closureNow - r.longClosureS; stage = 2; }
    else if (s.offRoadS >= r.offRoadBreakS) { kind = "offroad"; over = s.offRoadS - r.offRoadBreakS; stage = 2; }
    else if (s.offRoadS >= r.offRoadAttentionS) { kind = "offroad"; stage = 1; }
    if (stage === 2) stage = over >= a.sirenAfterS ? 4 : over >= a.loudAfterS ? 3 : 2;
    const empty = kind && missingS >= a.emptySeatS;
    if (empty) stage = 1;

    if (kind) this.lastAcute = t;
    else if (t - this.lastAcute >= a.settleS) {
      const temporal = s.temporal?.probs ? s.temporal.probs.indexOf(Math.max(...s.temporal.probs)) : 0;
      if ((s.perclosReady && s.perclos >= r.perclosBreak) || temporal === 2) kind = "break";
      else if ((s.perclosReady && s.perclos >= r.perclosAttention) || s.yawns >= r.yawnsAttention || temporal === 1) kind = "tired";
      if (kind && t < this.snoozedUntil) kind = null;
    }

    const every = empty ? Infinity : { microsleep: a.wakeEveryS, offroad: a.roadEveryS, break: a.breakEveryS, tired: a.tiredEveryS }[kind];
    let say = null, chime = false;
    // "tired" right after "take a break" would only repeat it: the two share one clock.
    const last = Math.max(this.lastSay[kind] ?? -Infinity, kind === "tired" ? this.lastSay.break ?? -Infinity : -Infinity);
    if (kind && t - last >= every) {
      say = kind;
      this.lastSay[kind] = t;
      if (stage === 0) chime = true;   // fatigue prompts are announced by a chime
    }
    if (stage === 1 && t - this.lastChime >= (empty ? a.emptySeatEveryS : a.noticeEveryS)) chime = true;
    if (chime) this.lastChime = t;
    // Back to normal: an acute alarm may speak again at once the next time. A pause of 1 s keeps a flickering
    // signal from restarting the sentence.
    for (const k of ["microsleep", "offroad"]) if (kind !== k && t - (this.lastSay[k] ?? -Infinity) > 1) delete this.lastSay[k];
    this.kind = kind;
    return { kind, stage, chime, say };
  }
}
