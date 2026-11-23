import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { C, objectHalfWidth } from "../lib/scenes";
import {
  Goal4, REC4_OFFSET, RecoveryInfeasible, generateScene4, goalX,
  recoveryScene4,
} from "../lib/scenes4";

const fx = JSON.parse(readFileSync("fixtures/scenes4_rec.json", "utf8"));

interface Row { seed_path: string; obj_slot: number; goal_slot: Goal4;
                feasible: boolean;
                scene: { scene_id: string; tile_xa: number; tile_xb: number;
                         tile_colors: number[]; ped_x: number;
                         eff_x0: number; eff_z0: number;
                         objects: { shape: string; color_idx: number;
                                    x0: number }[] } | null }

describe("recoveryScene4 (near-miss start) contract (exact)", () => {
  const rows: Row[] = fx;

  it("fixture covers tile goals, pedestal goals and infeasible pairs", () => {
    const cats = new Set(rows.map((r) => !r.feasible
      ? `infeasible_${r.goal_slot === "ped" ? "ped" : "tile"}`
      : r.goal_slot === "ped" ? "ped" : "tile"));
    expect([...cats].sort()).toEqual(
      ["infeasible_ped", "infeasible_tile", "ped", "tile"]);
    expect(rows.length).toBeGreaterThanOrEqual(12);
  });

  it("reproduces every golden recovery scene, draw for draw", async () => {
    for (const row of rows) {
      if (!row.feasible) {
        await expect(recoveryScene4(row.seed_path, row.obj_slot,
                                    row.goal_slot))
          .rejects.toBeInstanceOf(RecoveryInfeasible);
        continue;
      }
      const s = await recoveryScene4(row.seed_path, row.obj_slot,
                                     row.goal_slot);
      const g = row.scene as NonNullable<Row["scene"]>;
      expect(s.sceneId).toBe(g.scene_id);
      expect(s.effX0).toBe(g.eff_x0);
      expect(s.effZ0).toBe(g.eff_z0);
      expect(s.tileXa).toBe(g.tile_xa);
      expect(s.tileXb).toBe(g.tile_xb);
      expect(s.tileColors).toEqual(g.tile_colors);
      expect(s.pedX).toBe(g.ped_x);
      for (let i = 0; i < 2; i++) {
        expect(s.objects[i].shape).toBe(g.objects[i].shape);
        expect(s.objects[i].colorIdx).toBe(g.objects[i].color_idx);
        expect(s.objects[i].x0).toBe(g.objects[i].x0);
      }
    }
  });

  it("moves only the target: 7-12 u from a tile goal, beside (never on) "
     + "the pedestal", async () => {
    for (const row of rows) {
      if (!row.feasible) continue;
      const base = await generateScene4(row.seed_path);
      const s = await recoveryScene4(row.seed_path, row.obj_slot,
                                     row.goal_slot);
      const other = 1 - row.obj_slot;
      expect(s.objects[other]).toEqual(base.objects[other]);
      const tgt = s.objects[row.obj_slot];
      const d = Math.abs(tgt.x0 - goalX(s, row.goal_slot, row.obj_slot));
      expect(d).toBeGreaterThanOrEqual(REC4_OFFSET[0]);
      expect(d).toBeGreaterThan(C.tolSuccess);
      expect(Math.abs(tgt.x0 - s.pedX))
        .toBeGreaterThanOrEqual(C.pedHalfW + objectHalfWidth(tgt.shape));
      if (row.goal_slot !== "ped") {
        expect(d).toBeLessThanOrEqual(REC4_OFFSET[1]);
      } else {
        expect((tgt.x0 - s.pedX) * (32 - s.pedX)).toBeGreaterThan(0);
      }
    }
  });
});
