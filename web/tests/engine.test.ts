import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Engine } from "../lib/engine";

const fx = {
  ...JSON.parse(readFileSync("fixtures/engine_goldens.json", "utf8")),
  // world v6: a ball over a block's top face (drops at offsets 0, 2, 3.9, 5
  // and the mirrored ones, both body orders; a ball carried and released)
  ...JSON.parse(readFileSync("fixtures/engine_v6_goldens.json", "utf8")),
};

/** BIT-EXACT engine parity: JSON round-trips doubles exactly in both
 * languages, so strict === on every state component is the assertion
 * (no tolerances — this is the world-v2 cross-language contract). */
describe("engine bit-exact parity vs Python reference", () => {
  for (const name of Object.keys(fx)) {
    it(`${name}: every checkpoint identical`, () => {
      const g = fx[name];
      const eng = new Engine(g.spec.objects, g.spec.eff_x0, g.spec.eff_z0,
                             g.spec.ped_x);
      const state = () => {
        const out = [eng.effX, eng.effZ];
        for (const b of eng.bodies) out.push(b.x, b.z, b.vx, b.vz);
        return out;
      };
      const check = (t: string) => {
        const got = state();
        const want = g.checks[t] as number[];
        for (let i = 0; i < want.length; i++) {
          if (got[i] !== want[i]) {
            throw new Error(
              `${name} t=${t} idx=${i}: got ${got[i]} want ${want[i]}`);
          }
        }
      };
      check("0");
      for (let t = 0; t < g.inputs.length; t++) {
        const [dxU, dzU, grip] = g.inputs[t];
        eng.controlStep(dxU, dzU, grip === 1);
        const key = String(t + 1);
        if (g.checks[key]) check(key);
      }
      expect(true).toBe(true);
    });
  }
});

describe("world v6 fixture covers the ball-over-block branch", () => {
  it("has drops at 0, 2, 3.9 and 5 u in both body orders, and carries", () => {
    const names = Object.keys(fx);
    for (const o of ["0.0", "2.0", "3.9", "5.0"]) {
      expect(names).toContain(`v6_drop_${o}`);
      expect(names).toContain(`v6_drop_blockfirst_${o}`);
    }
    expect(names).toContain("v6_carry_release");
    expect(fx["v6_drop_0.0"].inputs).toHaveLength(150);
  });

  it("a ball dropped on a block rests on its top face", () => {
    const g = fx["v6_drop_2.0"];
    const eng = new Engine(g.spec.objects, g.spec.eff_x0, g.spec.eff_z0,
                           g.spec.ped_x);
    for (const [dx, dz, grip] of g.inputs) eng.controlStep(dx, dz, grip === 1);
    const [ball, blk] = eng.bodies;
    expect(ball.z).toBeGreaterThan(blk.z + blk.half);
    expect(ball.x).toBeCloseTo(22, 3);
  });
});
