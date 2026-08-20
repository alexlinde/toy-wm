import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { generateScene } from "../lib/scenes";

const fx = JSON.parse(readFileSync("fixtures/scenes.json", "utf8"));

describe("scene generation contract (exact, incl. float equality)", () => {
  it("reproduces every golden scene", async () => {
    for (const row of fx) {
      const s = await generateScene(row.seed_path, row.band);
      const g = row.scene;
      expect(s.targetIdx).toBe(g.target_idx);
      expect(s.goalX).toBe(g.goal_x);
      expect(s.effX0).toBe(g.eff_x0);
      expect(s.effZ0).toBe(g.eff_z0);
      expect(s.objects.length).toBe(g.objects.length);
      for (let i = 0; i < s.objects.length; i++) {
        expect(s.objects[i].shape).toBe(g.objects[i].shape);
        expect(s.objects[i].colorIdx).toBe(g.objects[i].color_idx);
        expect(s.objects[i].x0).toBe(g.objects[i].x0);
      }
    }
  });
});
