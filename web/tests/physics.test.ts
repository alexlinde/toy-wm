import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SuccessTracker, initWorld, step } from "../lib/physics";
import { SceneSpec } from "../lib/scenes";

const fx = JSON.parse(readFileSync("fixtures/trajectories.json", "utf8"));

/** TOLERANCE gate, not exactness: browser physics is approximate by
 * declaration (design note). Replaying the teacher's recorded actions
 * must land the target object near pymunk's endpoint and agree on
 * success for most fixtures. */
describe("physics tolerance vs golden pymunk trajectories", () => {
  it("endpoint within tolerance; success agreement on >= 5/6", () => {
    let agree = 0;
    const endErrs: number[] = [];
    for (const row of fx) {
      const g = row.scene;
      const scene: SceneSpec = {
        sceneId: g.scene_id, seedPath: g.seed_path,
        objects: g.objects.map((o: { shape: "ball" | "block"; color_idx: number; x0: number }) => ({
          shape: o.shape, colorIdx: o.color_idx, x0: o.x0 })),
        targetIdx: g.target_idx, goalX: g.goal_x, band: g.band,
        effX0: g.eff_x0, effZ0: g.eff_z0,
      };
      const w = initWorld(scene);
      const tracker = new SuccessTracker(scene.targetIdx, scene.goalX);
      let success = false;
      for (const a of row.actions) {
        step(w, [a[0], a[1], a[2]]);
        if (tracker.update(w)) { success = true; break; }
      }
      const goldenFinal = row.obj_xz[row.obj_xz.length - 1][g.target_idx][0];
      const err = Math.abs(w.objects[scene.targetIdx].x - goldenFinal);
      endErrs.push(err);
      if (success === row.success) agree++;
    }
    const maxErr = Math.max(...endErrs);
    expect(agree, `success agreement ${agree}/${fx.length}`)
      .toBeGreaterThanOrEqual(5);
    expect(maxErr, `max endpoint error ${maxErr.toFixed(2)}u`)
      .toBeLessThan(6.0);
  });
});
