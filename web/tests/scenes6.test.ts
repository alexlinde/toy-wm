import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { generateScene6 } from "../lib/scenes6";

const fx = JSON.parse(readFileSync("fixtures/scenes6.json", "utf8"));

describe("scene6 (R6 teacher-free TF1/TF2) generation contract (exact)", () => {
  it("reproduces every golden TF1/TF2 scene", async () => {
    expect(fx.length).toBeGreaterThan(0);
    for (const row of fx) {
      const s = await generateScene6(row.kind, row.seed_path);
      const g = row.scene;
      expect(s.tfKind).toBe(g.kind);
      expect(s.sceneId).toBe(g.scene_id);
      expect(s.band).toBe(g.band);
      expect(s.effX0).toBe(g.eff_x0);
      expect(s.effZ0).toBe(g.eff_z0);
      for (let i = 0; i < 2; i++) {
        expect(s.objects[i].shape).toBe(g.objects[i].shape);
        expect(s.objects[i].colorIdx).toBe(g.objects[i].color_idx);
        expect(s.objects[i].x0).toBe(g.objects[i].x0);
      }
      if (s.tfKind === "tf1") {
        expect(s.pedObj).toBe(g.ped_obj);
        expect(s.pedX).toBe(g.ped_x);
        expect(s.markerX).toBe(g.marker_x);
      }
    }
  });
});
