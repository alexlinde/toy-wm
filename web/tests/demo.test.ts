import { readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SETTLE_QUIET, Settle } from "../lib/drag";
import {
  CHECKPOINT_EVERY, DEMO_CAP, DEMO_FORMAT, Demo, DemoFile, DemoFinish,
  DemoInput, DemoMeta, DemoRecorder, DemoStore, KEY_SLOW, KV, POINTER_DEAD,
  StepGate, buildDemo, captureState, demoAction, demoFile, demoFileName,
  demoInputStep, keyAction, noKeys, pointerAction, reachable, restoreState,
  sceneLabDict, serializeDemoFile, wantsStep,
} from "../lib/demo";
import { E, Engine, placeBody } from "../lib/engine";
import { World } from "../lib/episode";
import { trackerForPairs } from "../lib/loop";
import { generateScene4 } from "../lib/scenes4";
import { demoVerdict } from "../app/chat";
import { seedPathFor } from "../app/tasks";

// Demonstrations are a page feature outside the lab contract (lib/demo.ts).
// The export is a contract with the lab's importer: fixtures/demo_export.json
// is regenerated here through the page's own code path and must match the
// stored file byte for byte (DEMO_WRITE=1 rewrites it).

const FX = "fixtures/demo_export.json";

/** a hand-built engine: block at x = 15, ball at x = 45, pedestal at 30,
 * gripper at (40, 30) */
function eng(): Engine {
  return new Engine([["block", 4, 1.4, 15, E.groundZ + 4],
                     ["ball", 4, 1, 45, E.groundZ + 4]], 40, 30, 30);
}

const input = (o: Partial<DemoInput> = {}): DemoInput =>
  ({ target: null, keys: noKeys(), slow: false, grip: false, ...o });

describe("pointer and keys -> action", () => {
  it("toward the pointer: (target - gripper) / maxStep, clamped", () => {
    const e = eng();
    expect(pointerAction(e, { x: 41, z: 30 })).toEqual([1 / E.maxStep, 0]);
    expect(pointerAction(e, { x: 50, z: 20 })).toEqual([1, -1]);
    expect(pointerAction(e, { x: 39.5, z: 31.25 }))
      .toEqual([-0.5 / E.maxStep, 1.25 / E.maxStep]);
  });

  it("an axis already there is 0 (a still pointer records nothing)", () => {
    const e = eng();
    expect(pointerAction(e, { x: 40 + POINTER_DEAD / 2, z: 30 }))
      .toEqual([0, 0]);
    expect(pointerAction(e, { x: 40, z: 29.75 })[1]).toBe(-0.25 / E.maxStep);
  });

  it("the target is made reachable: inside the gripper's range, out of "
     + "the pedestal", () => {
    const e = eng();
    expect(reachable(e, { x: 0, z: 0 })).toEqual({ x: E.effXLo, z: E.effZLo });
    expect(reachable(e, { x: 64, z: 64 })).toEqual({ x: E.effXHi,
                                                     z: E.effZHi });
    const top = E.groundZ + E.pedHeight + E.effectorRadius;
    // just inside the top: onto the top; deep inside near a side: out
    expect(reachable(e, { x: 31, z: top - 0.5 })).toEqual({ x: 31, z: top });
    expect(reachable(e, { x: 21.5, z: 10 }))
      .toEqual({ x: 30 - E.pedHalfW - E.effectorRadius, z: 10 });
    // a gripper resting on the pedestal top under a pointer inside it: 0
    e.effX = 31;
    e.effZ = top;
    expect(pointerAction(e, { x: 31, z: 8 })).toEqual([0, 0]);
  });

  it("arrow keys: full speed, Shift slow, opposite keys cancel", () => {
    expect(keyAction({ ...noKeys(), right: true }, false)).toEqual([1, 0]);
    expect(keyAction({ ...noKeys(), left: true, up: true }, true))
      .toEqual([-KEY_SLOW, KEY_SLOW]);
    expect(keyAction({ ...noKeys(), left: true, right: true }, false))
      .toEqual([0, 0]);
    expect(keyAction(noKeys(), false)).toEqual([0, 0]);
  });

  it("a held pointer wins over the keys; the grip is 0 or 1", () => {
    const e = eng();
    const keys = { ...noKeys(), left: true };
    expect(demoAction(e, input({ keys, grip: true }))).toEqual([-1, 0, 1]);
    expect(demoAction(e, input({ keys, target: { x: 42.5, z: 30 } })))
      .toEqual([1, 0, 0]);
  });
});

describe("take a step only for input or while something moves", () => {
  it("the rule", () => {
    const q = SETTLE_QUIET;
    expect(wantsStep([0, 0, 0], false, q)).toBe(false);
    expect(wantsStep([0, 0, 1], true, q)).toBe(false);
    expect(wantsStep([0.1, 0, 0], false, q)).toBe(true);
    expect(wantsStep([0, -1, 0], false, q)).toBe(true);
    expect(wantsStep([0, 0, 1], false, q)).toBe(true);   // grip change
    expect(wantsStep([0, 0, 0], true, q)).toBe(true);
    expect(wantsStep([0, 0, 0], false, q - 1)).toBe(true); // still moving
  });

  it("a dropped object is stepped until at rest, then nothing", async () => {
    const w = new World(await generateScene4(seedPathFor("35")));
    placeBody(w.engine, 0, w.engine.bodies[0].x, 40);   // in the air
    const gate = new StepGate(w);
    const rec = new DemoRecorder(w);
    const idle = input();
    let n = 0;
    while (demoInputStep(w, rec, gate, idle)) n += 1;
    expect(n).toBeGreaterThan(5);
    expect(w.engine.bodies[0].z).toBe(E.groundZ + w.engine.bodies[0].half);
    for (let k = 0; k < 20; k++) {
      expect(demoInputStep(w, rec, gate, idle)).toBe(false);
    }
    expect(rec.steps).toBe(n);
    // a world at rest takes no step at all without input
    const gate2 = new StepGate(w);
    expect(demoInputStep(w, rec, gate2, idle)).toBe(false);
  });
});

describe("the recorder", () => {
  it("records each action as the float32 it steps with, checkpoints "
     + "every 8 and the last", async () => {
    const f = Math.fround;
    const w = new World(await generateScene4(seedPathFor("35")));
    const twin = new World(w.scene);
    const rec = new DemoRecorder(w);
    expect(rec.start).toEqual(captureState(twin));
    for (let t = 0; t < 19; t++) rec.step(w, [0.3, -0.2, t > 10 ? 1 : 0]);
    for (let t = 0; t < 19; t++) twin.step([f(0.3), f(-0.2), t > 10 ? 1 : 0]);
    const end = rec.close(w);
    expect(rec.close(w)).toBe(end);
    expect(end).toEqual(captureState(twin));
    expect(rec.checkpoints.map((c) => c.t)).toEqual([8, 16, 19]);
    expect(rec.checkpoints[2].eff).toEqual([twin.engine.effX,
                                            twin.engine.effZ]);
    expect(rec.actions[11]).toEqual([f(0.3), f(-0.2), 1]);
    expect(rec.actions[11][0]).not.toBe(0.3);
    expect(() => rec.step(w, [0, 0, 0])).toThrow();
  });

  it("a multiple of 8 gets no duplicate last checkpoint; the cap", async () => {
    const w = new World(await generateScene4(seedPathFor("35")));
    const rec = new DemoRecorder(w);
    for (let t = 0; t < 2 * CHECKPOINT_EVERY; t++) rec.step(w, [0, 0, 0]);
    rec.close(w);
    expect(rec.checkpoints.map((c) => c.t)).toEqual([8, 16]);
    const full = new DemoRecorder(w);
    for (let t = 0; t < DEMO_CAP; t++) full.step(w, [0, 0, 0]);
    expect(full.full).toBe(true);
    expect(() => full.step(w, [0, 0, 0])).toThrow();
  });
});

describe("the scene in the lab's dict format", () => {
  it("is scene4_to_dict of the base scene, field for field and in order",
     async () => {
    const fx = JSON.parse(readFileSync("fixtures/scenes4.json", "utf8"));
    for (const row of fx.rows) {
      const lab = { ...row.scene };
      for (const k of ["obj_slot", "goal_slot", "band", "heldout"]) {
        delete lab[k];
      }
      lab.scene_id = row.seed_path.replace(/\//g, "_");
      const d = sceneLabDict(await generateScene4(row.seed_path));
      expect(JSON.stringify(d)).toBe(JSON.stringify(lab));
    }
  });
});

/** localStorage stand-ins */
class MemKV implements KV {
  m = new Map<string, string>();
  getItem(k: string) { return this.m.get(k) ?? null; }
  setItem(k: string, v: string) { this.m.set(k, v); }
  removeItem(k: string) { this.m.delete(k); }
}
class FullKV extends MemKV {
  setItem(): void { throw new Error("QuotaExceededError"); }
}

const fakeDemo = (id: string) => ({ id }) as unknown as Demo;

describe("the browser store", () => {
  it("keeps demonstrations in storage, across stores", () => {
    const kv = new MemKV();
    const a = new DemoStore(() => kv);
    expect(a.add(fakeDemo("1"))).toEqual({ count: 1, persisted: true });
    expect(a.add(fakeDemo("2"))).toEqual({ count: 2, persisted: true });
    const b = new DemoStore(() => kv);
    expect(b.list().map((d) => d.id)).toEqual(["1", "2"]);
    b.clear();
    expect(a.count).toBe(0);
  });

  it("works without storage: in memory for the visit", () => {
    const s = new DemoStore(() => { throw new Error("SecurityError"); });
    expect(s.count).toBe(0);
    expect(s.add(fakeDemo("1"))).toEqual({ count: 1, persisted: false });
    expect(s.add(fakeDemo("2"))).toEqual({ count: 2, persisted: false });
    expect(s.list().map((d) => d.id)).toEqual(["1", "2"]);
    s.clear();
    expect(s.count).toBe(0);
    expect(new DemoStore(() => null).add(fakeDemo("x")).persisted)
      .toBe(false);
  });

  it("a full storage keeps the new ones in memory", () => {
    const kv = new FullKV();
    kv.m.set("toy-wm-demos", JSON.stringify([fakeDemo("old")]));
    const s = new DemoStore(() => kv);
    expect(s.add(fakeDemo("new"))).toEqual({ count: 2, persisted: false });
    expect(s.list().map((d) => d.id)).toEqual(["old", "new"]);
  });

  it("unreadable contents are ignored", () => {
    const kv = new MemKV();
    kv.m.set("toy-wm-demos", "{not json");
    expect(new DemoStore(() => kv).count).toBe(0);
  });
});

describe("the export file", () => {
  it("name: a UTC timestamp", () => {
    expect(demoFileName(new Date(Date.UTC(2026, 10, 19, 4, 17, 0, 123))))
      .toBe("toy-wm-demos-20261119T041700Z.json");
  });

  it("verdict words of a saved demonstration", () => {
    expect(demoVerdict(true)).toBe("verified");
    expect(demoVerdict(false)).toBe("notDelivered");
    expect(demoVerdict(null)).toBe("uncheckable");
  });
});

// ---- the cross-language fixture ------------------------------------------------

/** A scripted demonstration on seed 35 (pink ball, green block; cyan and
 * yellow tiles), through the page's own path: the ball set on top of the
 * block by the web-only edit and settled, then: to the ball, grip, lift,
 * carry over the cyan tile, lower, a few slow key moves, release, let it
 * fall; then Finish (settle + the lab rule), save, export. */
async function scriptedExport(): Promise<{ text: string; file: DemoFile }> {
  const seed = "35";
  const scene = await generateScene4(seedPathFor(seed));
  const w = new World(scene);
  const e = w.engine;
  const ball = scene.objects.findIndex((o) => o.shape === "ball");
  const block = 1 - ball;
  expect(scene.objects[ball].colorIdx).toBe(3);   // pink
  const bt = e.bodies[block];
  placeBody(e, ball, bt.x, bt.z + bt.half + e.bodies[ball].half);
  const settle = new Settle();
  while (!settle.stepped(e)) w.step([0, 0, 0]);

  const cyanX = scene.tileColors[0] === 2 ? scene.tileXa : scene.tileXb;
  const meta: DemoMeta = {
    id: "fixture-0", recorded_at: "2026-11-19T00:00:00.000Z", seed,
    seed_path: scene.seedPath, scene: sceneLabDict(scene),
    words: "put the pink ball on the cyan tile".split(" "),
    meant: [["pink", "cyan"]], grounded: [["pink", "cyan"]],
    pair: ["pink", "cyan"], policy_steps_before: 37, edited: true,
  };
  const rec = new DemoRecorder(w);
  const gate = new StepGate(w);
  const inp = input();
  const tick = () => demoInputStep(w, rec, gate, inp);
  const goTo = (x: number, z: number) => {
    inp.target = { x, z };
    for (let k = 0; k < 60 && tick(); k++) { /* until there */ }
    inp.target = null;
  };
  const b = () => e.bodies[ball];
  goTo(b().x, b().z + b().half + E.effectorRadius + 0.25);
  inp.grip = true;
  expect(tick()).toBe(true);
  expect(e.latchedIdx).toBe(ball);
  goTo(b().x - 2, 40);
  goTo(cyanX - 1, 40);
  goTo(cyanX - 1, 24);
  inp.slow = true;
  for (const [k, n] of [["right", 3], ["up", 2], ["left", 4], ["down", 3],
                        ["right", 4]] as const) {
    inp.keys[k] = true;
    for (let i = 0; i < n; i++) expect(tick()).toBe(true);
    inp.keys[k] = false;
  }
  inp.slow = false;
  inp.grip = false;
  expect(tick()).toBe(true);
  expect(e.latchedIdx).toBeNull();
  while (tick()) { /* it falls */ }
  inp.target = { x: e.effX + 6, z: e.effZ + 8 };   // out of the way
  for (let k = 0; k < 60 && tick(); k++) { /* move away */ }
  inp.target = null;
  for (let k = 0; k < 10; k++) expect(tick()).toBe(false);   // idle

  const end = rec.close(w);
  const fin = new DemoFinish(w, meta.pair);
  while (!fin.step(w)) { /* settle, then the lab rule */ }
  const kv = new MemKV();
  const store = new DemoStore(() => kv);
  store.add(buildDemo(meta, rec, end, fin));
  const file = demoFile(store.list(), {
    policy: "p4_take_s0", policy_sha256: "0".repeat(64), lang: "p4_lang_s0",
  }, new Date("2026-11-19T00:00:01.000Z"));
  return { text: serializeDemoFile(file), file };
}

/** As the file carries it: JSON has no -0 (a zero speed's sign never
 * changes a non-zero result in the engine: it has no division by, sign
 * of or angle from a speed). */
const asJson = (v: unknown) => JSON.parse(JSON.stringify(v));

describe("the export fixture (fixtures/demo_export.json)", () => {
  it("the page's export path reproduces the stored file exactly",
     async () => {
    const { text, file } = await scriptedExport();
    const d = file.demos[0];
    expect(d.actions.length).toBeGreaterThanOrEqual(40);
    expect(d.actions.length).toBeLessThanOrEqual(90);
    expect(d.verified).toBe(true);
    if (process.env.DEMO_WRITE) writeFileSync(FX, text);
    expect(readFileSync(FX, "utf8")).toBe(text);
  });

  it("has exactly the format's fields, in order", () => {
    const f = JSON.parse(readFileSync(FX, "utf8"));
    expect(Object.keys(f)).toEqual(["format", "saved_at", "page", "demos"]);
    expect(f.format).toBe(DEMO_FORMAT);
    expect(Object.keys(f.page)).toEqual(["policy", "policy_sha256", "lang"]);
    const d = f.demos[0];
    expect(Object.keys(d)).toEqual([
      "id", "recorded_at", "seed", "seed_path", "scene", "words", "meant",
      "grounded", "pair", "policy_steps_before", "edited", "start",
      "actions", "checkpoints", "end", "settle_steps", "verified"]);
    const stateKeys = ["eff_x", "eff_z", "grip_cmd_prev", "latched_idx",
                       "latch_dx", "latch_dz", "bodies"];
    expect(Object.keys(d.start)).toEqual(stateKeys);
    expect(Object.keys(d.end)).toEqual(stateKeys);
    expect(Object.keys(d.start.bodies[0])).toEqual(["x", "z", "vx", "vz"]);
    expect(Object.keys(d.checkpoints[0])).toEqual(["t", "eff", "bodies"]);
    expect(d.actions.every((a: number[]) => a.length === 3
      && (a[2] === 0 || a[2] === 1))).toBe(true);
    // the start is the edited, settled state: the ball on the block
    const [b0, b1] = d.start.bodies;
    expect(Math.max(b0.z, b1.z)).toBeGreaterThan(17);
  });

  it("replaying its actions from its start reproduces every checkpoint "
     + "and the end bit for bit, then the verdict", async () => {
    const f: DemoFile = JSON.parse(readFileSync(FX, "utf8"));
    for (const d of f.demos) {
      const scene = await generateScene4(d.seed_path);
      expect(sceneLabDict(scene)).toEqual(d.scene);
      const w = new World(scene);
      restoreState(w, d.start);
      expect(asJson(captureState(w))).toEqual(d.start);
      const cps = new Map(d.checkpoints.map((c) => [c.t, c]));
      d.actions.forEach((a, i) => {
        w.step(a);
        const c = cps.get(i + 1);
        if (c) {
          expect(asJson([w.engine.effX, w.engine.effZ])).toEqual(c.eff);
          expect(asJson(w.engine.bodies.map((b) => [b.x, b.z])))
            .toEqual(c.bodies);
        }
      });
      expect(asJson(captureState(w))).toEqual(d.end);
      const tr = trackerForPairs(scene, [d.pair]);
      let fired = false;
      for (let k = 0; k < d.settle_steps; k++) {
        w.step([0, 0, d.end.grip_cmd_prev]);
        fired = (tr?.update(w.engine) ?? false) || fired;
      }
      expect(fired).toBe(d.verified === true);
    }
  });
});
