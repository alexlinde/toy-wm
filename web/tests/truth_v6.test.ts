import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Engine, setEngineState } from "../lib/engine";
import { PairsTracker } from "../lib/episode";
import { C, objectHalfWidth } from "../lib/scenes";
import { Goal4, Scene4Spec, bindInstruction } from "../lib/scenes4";

// The stack rule and the loaded-block settle rule (R9 design #44 / #45)
// against the lab's trackers: web/scripts/export_truth_v6_goldens.py runs
// eval/truth.py make_tracker on each case's engine states; the TS twin
// (CommandTracker / PairsTracker) must give the same per-step condition
// and fire on the same step.

interface Case {
  name: string; note: string;
  scene: { scene_id: string; seed_path: string;
           objects: { shape: "ball" | "block"; color_idx: number; x0: number }[];
           tile_xa: number; tile_xb: number; tile_colors: [number, number];
           ped_x: number; eff_x0: number; eff_z0: number };
  bound: [number, Goal4][];
  states: number[][];
  ok: boolean[];
  fired: number;
  fired_pre45_rule: number | null;
}
const fx: { cases: Case[] } = JSON.parse(
  readFileSync("fixtures/truth_v6_goldens.json", "utf8"));

function sceneOf(c: Case): Scene4Spec {
  const s = c.scene;
  return { sceneId: s.scene_id, seedPath: s.seed_path,
           objects: s.objects.map((o) => ({ shape: o.shape,
             colorIdx: o.color_idx, x0: o.x0 })),
           tileXa: s.tile_xa, tileXb: s.tile_xb, tileColors: s.tile_colors,
           pedX: s.ped_x, effX0: s.eff_x0, effZ0: s.eff_z0 };
}

function setState(e: Engine, st: number[]): void {
  setEngineState(e, {
    effX: st[0], effZ: st[1], latchedIdx: null, latchDx: 0, latchDz: 0,
    bodies: e.bodies.map((_, i) => ({ x: st[2 + 4 * i], z: st[3 + 4 * i],
                                      vx: st[4 + 4 * i], vz: st[5 + 4 * i] })),
  });
}

describe("truth twin: stack rule and loaded-block settle (truth.py)", () => {
  it("covers the required cases", () => {
    const by = Object.fromEntries(fx.cases.map((c) => [c.name, c]));
    expect(by.stack_success.fired).toBeGreaterThanOrEqual(0);
    expect(by.almost_x.fired).toBe(-1);
    expect(by.almost_z.fired).toBe(-1);
    // the loaded block counts only under #45's rule
    expect(by.loaded_block_on_tile.fired).toBeGreaterThanOrEqual(0);
    expect(by.loaded_block_on_tile.fired_pre45_rule).toBe(-1);
    expect(by.ball_on_block_on_tile.fired).toBe(-1);
  });

  for (const c of fx.cases) {
    it(`${c.name}: ${c.note}`, () => {
      const sc = sceneOf(c);
      const e = new Engine(sc.objects.map((o) => [
        o.shape, objectHalfWidth(o.shape),
        o.shape === "ball" ? C.ballMass : C.blockMass, o.x0, 0,
      ] as [string, number, number, number, number]), sc.effX0, sc.effZ0,
      sc.pedX);
      const tr = new PairsTracker(c.bound.map(([o, g]) =>
        bindInstruction(sc, o, g)));
      let fired = -1;
      c.states.forEach((st, k) => {
        setState(e, st);
        expect(tr.ok(e), `${c.name} step ${k}`).toBe(c.ok[k]);
        if (tr.update(e) && fired < 0) fired = k;
      });
      expect(fired).toBe(c.fired);
    });
  }

  it("a stack on a ball cannot be bound", () => {
    const c = fx.cases.find((x) => x.name === "loaded_block_on_tile") as Case;
    const sc = sceneOf(c);      // slot 0 block, slot 1 ball
    expect(() => bindInstruction(sc, 0, "obj")).toThrow(/not a block/);
    expect(bindInstruction(sc, 1, "obj").pair).toEqual([0, 5]);
  });
});
