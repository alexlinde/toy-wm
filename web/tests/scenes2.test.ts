import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { generateScene2 } from "../lib/scenes2";

const fx = JSON.parse(readFileSync("fixtures/scenes2.json", "utf8"));

describe("scene2 generation contract (exact)", () => {
  it("reproduces every golden two-stage scene", async () => {
    for (const row of fx) {
      const s = await generateScene2(row.seed_path, row.band);
      const g = row.scene;
      expect(s.effX0).toBe(g.eff_x0);
      expect(s.effZ0).toBe(g.eff_z0);
      for (let i = 0; i < 2; i++) {
        expect(s.objects[i].shape).toBe(g.objects[i].shape);
        expect(s.objects[i].x0).toBe(g.objects[i].x0);
        expect(s.goals[i][0]).toBe(g.goals[i][0]);
        expect(s.goals[i][1]).toBe(g.goals[i][1]);
      }
    }
  });
});
