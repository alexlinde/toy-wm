import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { bindInstruction, generateScene4 } from "../lib/scenes4";

const fx = JSON.parse(readFileSync("fixtures/scenes4.json", "utf8"));

describe("scene4 generation contract (exact)", () => {
  it("covers every bound instruction", () => {
    const instrs = new Set(fx.map((r: { instr: [number, string] }) =>
      `${r.instr[0]}/${r.instr[1]}`));
    expect(instrs.size).toBe(6);
  });

  it("reproduces every golden commanded scene", async () => {
    for (const row of fx) {
      const base = await generateScene4(row.seed_path);
      const s = bindInstruction(base, row.instr[0], row.instr[1], true);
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
      expect(s.goals[0][0]).toBe(g.obj_slot);
      expect(s.goalSlot).toBe(g.goal_slot);
      expect(s.marker).toBe(g.marker);
    }
  });
});
