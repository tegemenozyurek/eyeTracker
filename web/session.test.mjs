// The drive log and the report's verdict, driven by the real rules and alarm on synthetic frames: node web/session.test.mjs
import assert from "node:assert/strict";
import { DriverRules } from "./rules.js";
import { AlarmPolicy } from "./alarm.js";
import { Session } from "./session.js";
import { clock, exampleDrive, verdict } from "./report.js";

const frame = (t, x = {}) => ({ t, face: true, blinkL: 0.05, blinkR: 0.05, jawOpen: 0.05, yaw: 0, pitch: 0, roll: 0, ...x });
function drive(seconds, at) {
  const rules = new DriverRules(), alarm = new AlarmPolicy(), log = new Session();
  for (let i = 0; i <= seconds * 25; i++) {
    const t = 100 + i / 25, s = rules.update(frame(t, at(i / 25)));
    log.add(s, alarm.update(s, t), t);
  }
  return log.summary();
}
const shut = { blinkL: 0.95, blinkR: 0.95 };
let n = 0;
const test = (name, f) => { f(); n++; };

test("awake", () => {
  const r = drive(120, (t) => (t % 4 < 0.2 ? shut : {}));          // 15 blinks a minute, 0.2 s each
  assert.equal(verdict(r).level, 1);                                // 5% closed: just above the "tired" limit
  const calm = drive(120, (t) => (t % 6 < 0.15 ? shut : {}));
  assert.equal(verdict(calm).title, "You stayed awake.");
  assert.ok(Math.abs(calm.blinksPerMin - 10) < 1, `${calm.blinksPerMin}`);
  assert.equal(calm.events.length, 0);
});
test("microsleep", () => {
  const r = drive(60, (t) => (t >= 30 && t < 33 ? shut : {}));
  assert.equal(r.microsleeps, 1);
  assert.ok(Math.abs(r.longestClosure - 3) < 0.1);
  assert.equal(verdict(r).level, 2);
  assert.match(verdict(r).text, /once.*3\.0 seconds/);
});
test("yawns are counted over the whole drive, not the last 5 minutes", () => {
  const r = drive(900, (t) => (t % 200 >= 50 && t % 200 < 53 ? { jawOpen: 0.9 } : {}));
  assert.equal(r.yawns, 5);
});
test("looking away is not mixed up with sleeping", () => {
  const r = drive(60, (t) => (t >= 30 && t < 35 ? { yaw: 40 } : t >= 40 && t < 45 ? { ...shut, yaw: 40 } : {}));
  assert.ok(Math.abs(r.awayS - 5) < 0.2, `${r.awayS}`);
  assert.equal(verdict(drive(60, (t) => (t >= 30 && t < 35 ? { yaw: 40 } : {}))).title, "Awake, but not always on the road.");
});
test("too short", () => assert.equal(verdict(drive(10, () => ({}))).title, "Too short to judge."));
test("example and clock", () => {
  const r = exampleDrive();
  assert.equal(verdict(r).level, 2);
  assert.equal(clock(r.seconds), "1:24:00");
  assert.equal(clock(65), "1:05");
});
console.log(`${n} tests passed`);
