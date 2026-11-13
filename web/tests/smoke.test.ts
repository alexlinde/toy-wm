// Headless end-to-end smoke (opt-in: R6_SMOKE=1 npx vitest run
// tests/smoke.test.ts). Drives the REAL browser PolicyRunner + Episode
// with onnxruntime-node sessions on the exported graphs: base and RL arms
// on one F2 scene and one TF2 scene, to completion. Outcomes are
// informational (non-contract noise stream); the assertion is that the
// whole replan path runs without error.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ortNode from "onnxruntime-node";
import { Episode } from "../lib/episode";
import { Manifest, PolicyRunner } from "../lib/policy";
import { AnyScene, generateScene2 } from "../lib/scenes2";
import { bindInstruction, generateScene4 } from "../lib/scenes4";

const SMOKE = !!process.env.R6_SMOKE;

async function drive(arm: string, scene: AnyScene) {
  const m: Manifest = JSON.parse(readFileSync("public/model/manifest.json", "utf8"));
  const runner = new PolicyRunner();
  runner.createSession = (url) => ortNode.InferenceSession.create(url) as never;
  runner.useManifest(m, "public/model");
  await runner.loadArm(arm);
  runner.setArm(arm);
  const ep = new Episode(scene);
  const t0 = performance.now();
  let st = ep.status;
  let edits = 0, replans = 0, lastReplan = -1;
  const replanMs: number[] = [];
  while (!st.done) {
    st = await ep.tick(runner);
    const d = runner.lastDecision;
    if (d && d.replan !== lastReplan) {
      lastReplan = d.replan; replans += 1; replanMs.push(d.ms);
      if (d.fromEdit) edits += 1;
    }
  }
  const out = { arm, scene: scene.seedPath, t: st.t, success: st.success,
                dist: +st.dist.toFixed(2), replans, editedPicks: edits,
                meanReplanMs: replanMs.length
                  ? +(replanMs.reduce((a, b) => a + b, 0) / replanMs.length).toFixed(0)
                  : null,
                wallS: +((performance.now() - t0) / 1000).toFixed(1) };
  console.log("R6_SMOKE", JSON.stringify(out));
  return out;
}

describe.skipIf(!SMOKE)("headless smoke (onnxruntime-node)", () => {
  it("F2 scene: both arms run to completion", async () => {
    const s = await generateScene2("web/1234/B/0", "B");
    for (const arm of ["r7b_before", "r7b_after"]) {
      const o = await drive(arm, s);
      expect(o.t).toBeGreaterThan(0);
    }
  }, 600000);

  it("F4 scene (held-out instruction): both arms run to completion", async () => {
    const base = await generateScene4("web/1234/B/0");
    const s = bindInstruction(base, 1, "tile_b", true);
    for (const arm of ["r7b_before", "r7b_after"]) {
      const o = await drive(arm, s);
      expect(o.t).toBeGreaterThan(0);
    }
  }, 600000);
});
