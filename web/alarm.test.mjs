// Tests for the alarm policy, driven by the real rules on synthetic 30 fps frames. Run: node web/alarm.test.mjs
import assert from "node:assert/strict";
import { DriverRules } from "./rules.js";
import { ALARM, AlarmPolicy } from "./alarm.js";

const FPS = 30;
const closed = () => ({ blinkL: 0.9, blinkR: 0.9 });
const away = () => ({ yaw: 40 });
const noFace = () => ({ face: false });

// Runs the rules and the policy together and collects every order with its time since the start of this stretch.
function rig() {
  const rules = new DriverRules(), policy = new AlarmPolicy();
  let t = 0;
  return { rules, policy, now: () => t, run(seconds, frame = () => ({})) {
    const log = [], t0 = t;
    for (let i = 0; i < seconds * FPS; i++) {
      t += 1 / FPS;
      const s = rules.update({ t, face: true, blinkL: 0.05, blinkR: 0.05, jawOpen: 0.02, yaw: 0, pitch: 0, roll: 0, ...frame(t) });
      log.push({ at: t - t0, ...policy.update(s, t) });
    }
    return log;
  } };
}
const says = (log, key) => log.filter((o) => o.say === key).map((o) => o.at);
const firstAt = (log, stage) => log.find((o) => o.stage === stage)?.at;
const near = (a, b, tol = 0.1) => assert.ok(Math.abs(a - b) <= tol, `${a} is not about ${b}`);

let n = 0;
const test = (name, fn) => { fn(); n++; console.log(`  ok  ${name}`); };

test("an alert driver hears nothing", () => {
  const log = rig().run(60, (t) => (t % 4 < 0.1 ? closed() : {}));
  assert.ok(log.every((o) => o.stage === 0 && !o.chime && !o.say));
});

test("closed eyes: the alarm starts at 1.5 s, escalates, and never pauses while they stay closed", () => {
  const g = rig();
  g.run(30);
  const log = g.run(15, closed);
  near(firstAt(log, 2), 1.5);
  near(firstAt(log, 3), 1.5 + ALARM.loudAfterS);
  near(firstAt(log, 4), 1.5 + ALARM.sirenAfterS);
  assert.ok(log.filter((o) => o.at > 1.6).every((o) => o.stage >= 2), "no silent frame");
  const spoken = says(log, "microsleep");
  assert.equal(spoken.length, 4);  // 1.5, 5.5, 9.5, 13.5 s
  near(spoken[1] - spoken[0], ALARM.wakeEveryS);
});

test("the alarm stops as soon as the eyes open, then fatigue reminders keep coming", () => {
  const g = rig();
  g.run(30);
  g.run(8, closed);
  const log = g.run(45);
  assert.ok(log.slice(2).every((o) => o.stage === 0));
  const spoken = says(log, "break");
  near(spoken[0], ALARM.settleS);
  assert.ok(spoken.length >= 2, "PERCLOS stays above 11.5% after an 8 s closure");
});

test("eyes off the road: chimes from 2 s, alarm from 4 s", () => {
  const g = rig();
  g.run(10);
  const log = g.run(6, away);
  near(log.find((o) => o.chime).at, 2);
  assert.ok(log.filter((o) => o.chime && o.stage === 1).length >= 2);
  near(firstAt(log, 2), 4);
  assert.ok(says(log, "offroad").length >= 1);
});

test("falling asleep with the head out of view still rings, an empty seat calms down to a chime", () => {
  const g = rig();
  g.run(10);
  const log = g.run(40, noFace);
  assert.equal(log.find((o) => o.at > 10).stage, 4);
  const late = log.filter((o) => o.at > ALARM.emptySeatS + 0.1);
  assert.ok(late.every((o) => o.stage === 1 && !o.say));
  assert.ok(late.some((o) => o.chime));
});

test("\"I'm awake\" silences fatigue reminders but not closed eyes", () => {
  const g = rig();
  g.run(30);
  g.run(6, closed);
  g.policy.snooze(g.now());
  assert.ok(g.run(30).every((o) => !o.say && !o.chime));
  assert.ok(g.run(3, closed).some((o) => o.stage >= 2 && o.say === "microsleep"));
});

console.log(`\n${n} tests passed`);
