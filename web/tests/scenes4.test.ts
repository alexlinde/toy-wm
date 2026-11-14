import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  GOALS4, Goal4, HELDOUT_COMBO, INSTRUCTIONS4, INSTRUCTIONS4X2, Pair,
  bindInstruction, bindInstructions2, generateScene4, instrIds,
} from "../lib/scenes4";

const fx = JSON.parse(readFileSync("fixtures/scenes4.json", "utf8"));

describe("scene4 generation + instruction binding contract (exact)", () => {
  it("covers every single instruction and every ordered two-instruction cell",
     () => {
    const key = (r: { pairs: Pair[] }) => JSON.stringify(r.pairs);
    const singles = new Set(fx.rows.filter(
      (r: { pairs: Pair[] }) => r.pairs.length === 1).map(key));
    const doubles = new Set(fx.rows.filter(
      (r: { pairs: Pair[] }) => r.pairs.length === 2).map(key));
    expect(singles.size).toBe(6);
    expect(doubles.size).toBe(12);
  });

  it("reproduces every golden scene, id and instruction ids", async () => {
    for (const row of fx.rows) {
      const base = await generateScene4(row.seed_path);
      const s = row.pairs.length === 1
        ? bindInstruction(base, row.pairs[0][0], row.pairs[0][1])
        : bindInstructions2(base, row.pairs);
      const g = row.scene;
      expect(s.sceneId).toBe(g.scene_id);
      expect(s.effX0).toBe(g.eff_x0);
      expect(s.effZ0).toBe(g.eff_z0);
      expect(s.tileXa).toBe(g.tile_xa);
      expect(s.tileXb).toBe(g.tile_xb);
      expect(s.pedX).toBe(g.ped_x);
      for (let i = 0; i < 2; i++) {
        expect(s.objects[i].shape).toBe(g.objects[i].shape);
        expect(s.objects[i].x0).toBe(g.objects[i].x0);
      }
      expect(s.pairs).toEqual(row.pairs);
      expect(instrIds(s)).toEqual(row.instr_ids);
    }
  });

  it("vocabulary and held-out pairing match the lab", () => {
    expect([...GOALS4]).toEqual(fx.goals);
    expect(HELDOUT_COMBO).toEqual(fx.heldout_combo);
    expect(INSTRUCTIONS4.length).toBe(6);
    expect(INSTRUCTIONS4X2).toEqual(fx.cells2);
  });

  it("bindInstructions2 accepts exactly the lab's ordered cells", async () => {
    const base = await generateScene4("webfix4x2/0");
    const legal = new Set(fx.cells2.map((c: Pair[]) => JSON.stringify(c)));
    let accepted = 0;
    for (const o1 of [0, 1]) for (const g1 of GOALS4) {
      for (const o2 of [0, 1]) for (const g2 of GOALS4) {
        const pairs: Pair[] = [[o1, g1 as Goal4], [o2, g2 as Goal4]];
        const ok = legal.has(JSON.stringify(pairs));
        if (ok) {
          bindInstructions2(base, pairs);
          accepted += 1;
        } else {
          expect(() => bindInstructions2(base, pairs)).toThrow();
        }
      }
    }
    expect(accepted).toBe(12);
    expect(() => bindInstruction(base, 2, "ped")).toThrow();
  });
});
