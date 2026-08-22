import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { generateScene3 } from "../lib/scenes3";

const fx = JSON.parse(readFileSync("fixtures/scenes3.json", "utf8"));

describe("scene3 generation contract (exact)", () => {
  it("reproduces every golden pick-place scene", async () => {
    for (const row of fx) {
      const s = await generateScene3(row.seed_path, row.band);
      const g = row.scene;
      expect(s.effX0).toBe(g.eff_x0);
      expect(s.effZ0).toBe(g.eff_z0);
      expect(s.pedX).toBe(g.ped_x);
      expect(s.targetIdx).toBe(g.target_idx);
      expect(s.objects.length).toBe(g.objects.length);
      for (let i = 0; i < g.objects.length; i++) {
        expect(s.objects[i].shape).toBe(g.objects[i].shape);
        expect(s.objects[i].x0).toBe(g.objects[i].x0);
      }
    }
  });
});
