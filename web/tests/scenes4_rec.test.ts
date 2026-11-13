import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  Goal4, RecoveryInfeasible, generateScene4, recoveryScene4,
} from "../lib/scenes4";

const fx = JSON.parse(readFileSync("fixtures/scenes4_rec.json", "utf8"));

describe("recoveryScene4 (near-miss start) contract (exact)", () => {
  it("fixture covers tile, pedestal-on, pedestal-beside and infeasible", () => {
    const cats = new Set(fx.map((r: { goal_slot: string; ped_mode: string;
                                      feasible: boolean }) =>
      !r.feasible ? "infeasible"
        : r.goal_slot === "ped" ? `ped_${r.ped_mode}` : "tile"));
    expect([...cats].sort()).toEqual(
      ["infeasible", "ped_beside", "ped_on", "tile"]);
    expect(fx.length).toBeGreaterThanOrEqual(12);
  });

  it("reproduces every golden recovery scene, draw for draw", async () => {
    for (const row of fx) {
      const goal = row.goal_slot as Goal4;
      if (!row.feasible) {
        await expect(recoveryScene4(row.seed_path, row.obj_slot, goal))
          .rejects.toBeInstanceOf(RecoveryInfeasible);
        continue;
      }
      const s = await recoveryScene4(row.seed_path, row.obj_slot, goal);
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
    }
  });

  it("moves only the target object, to 3.25-8 u from tile goals", async () => {
    for (const row of fx) {
      if (!row.feasible || row.goal_slot === "ped") continue;
      const base = await generateScene4(row.seed_path);
      const s = await recoveryScene4(row.seed_path, row.obj_slot, row.goal_slot);
      const other = 1 - row.obj_slot;
      expect(s.objects[other].x0).toBe(base.objects[other].x0);
      const gx = row.goal_slot === "tile_a" ? s.tileXa : s.tileXb;
      const d = Math.abs(s.objects[row.obj_slot].x0 - gx);
      expect(d).toBeGreaterThanOrEqual(3.25);
      expect(d).toBeLessThanOrEqual(8.0);
    }
  });
});
