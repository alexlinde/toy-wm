// Headless browser-build episodes (opt-in; not part of `npm test`).
//
//   EPISODES_SUITE=../suites/suite_f5_heldout_v1.json [EPISODES_FROM=0]
//   [EPISODES_TO=n] [EPISODES_OUT=results.json] npx vitest run tests/episodes.test.ts
//
// or EPISODES_SPEC=<path to a JSON list> instead of a suite. Spec format
// (world v5, one instruction per episode, slot-based like the suites):
//
//   [{"seed_path": "web/35/F4/0", "obj_slot": 0, "goal_slot": "ped",
//     "near_miss": false}, ...]
//
//   seed_path  the base scene's seed path (the viewer uses web/<seed>/F4/0)
//   obj_slot   0 | 1 — which of the scene's two objects (its colour is
//              scene content: objects[obj_slot].colorIdx)
//   goal_slot  "tile_a" | "tile_b" | "ped"
//   near_miss  true = the recovery_scene4 start (infeasible pairs throw)
//
// A suite row is read the same way (scene.obj_slot / scene.goal_slot;
// near_miss = the suite's `recovery` flag); two-instruction suites
// (suite_f5x2_*) are refused — the policy takes one instruction.
// EPISODES_NOISE=<comma list> also reruns each scene under other noise
// seeds (default: the page's own seed only). Drives the REAL PolicyRunner
// + Episode with onnxruntime-node sessions on the exported graphs
// (public/model), each episode from a fresh runner reset (the page's
// fixed noise seed, as in the viewer). Suite rows are rebuilt with the TS
// twins and checked against the stored scene id, pairing label and
// held-out flag. Outcomes are informational: the noise stream is the
// browser's own.
import { readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ortNode from "onnxruntime-node";
import { Episode } from "../lib/episode";
import { Manifest, PolicyRunner } from "../lib/policy";
import { Goal4 } from "../lib/scenes4";
import { SceneRef, sceneOf } from "./helpers";

const SUITE = process.env.EPISODES_SUITE;
const SPEC = process.env.EPISODES_SPEC;

interface Ref extends SceneRef { scene_id?: string; band?: string;
                                 heldout?: boolean }

function refs(): Ref[] {
  if (SPEC) return JSON.parse(readFileSync(SPEC, "utf8"));
  const suite = JSON.parse(readFileSync(SUITE as string, "utf8"));
  return suite.scenes.map((r: { scene: Record<string, unknown> }) => {
    const s = r.scene;
    if (s.pairs !== undefined || s.obj_slot === undefined) {
      throw new Error(`${s.scene_id}: not a single-instruction row`);
    }
    return { seed_path: s.seed_path as string,
             obj_slot: s.obj_slot as number, goal_slot: s.goal_slot as Goal4,
             near_miss: !!suite.recovery, scene_id: s.scene_id as string,
             band: s.band as string, heldout: s.heldout as boolean };
  });
}

describe.skipIf(!SUITE && !SPEC)("browser-build episodes (onnxruntime-node)", () => {
  it("runs every episode to completion", async () => {
    const all = refs();
    const from = Number(process.env.EPISODES_FROM ?? 0);
    const to = Number(process.env.EPISODES_TO ?? all.length);
    const m: Manifest = JSON.parse(readFileSync("public/model/manifest.json", "utf8"));
    const runner = new PolicyRunner();
    runner.createSession = (url) => ortNode.InferenceSession.create(url) as never;
    runner.useManifest(m, "public/model");
    await runner.load();
    const noise = (process.env.EPISODES_NOISE ?? "").split(",")
      .filter((v) => v !== "").map((v) => BigInt(v));
    const out = [];
    for (const ref of all.slice(from, to)) {
      const scene = await sceneOf(ref);
      if (ref.scene_id) expect(scene.sceneId).toBe(ref.scene_id);
      if (ref.band) expect(scene.band).toBe(ref.band);
      if (ref.heldout !== undefined) expect(scene.heldout).toBe(ref.heldout);
      const extra = [];
      for (const seed of [null, ...noise]) {
        const ep = new Episode(scene);
        runner.reset(null);
        if (seed !== null) runner.seedNoise(seed);
        let st = ep.status;
        while (!st.done) st = await ep.tick(runner);
        extra.push({ success: st.success, t: st.t, dist: st.dist });
      }
      const st = extra[0];
      out.push({ scene_id: scene.sceneId, seed_path: ref.seed_path,
                 obj_slot: ref.obj_slot, goal_slot: ref.goal_slot,
                 near_miss: ref.near_miss, band: scene.band,
                 heldout: scene.heldout, success: st.success, t: st.t,
                 final_dist: st.dist,
                 ...(noise.length ? { other_noise: extra.slice(1) } : {}) });
    }
    const tr = out.filter((r) => !r.heldout);
    const ho = out.filter((r) => r.heldout);
    console.log("EPISODES", JSON.stringify({
      n: out.length,
      trained: `${tr.filter((r) => r.success).length}/${tr.length}`,
      heldout: `${ho.filter((r) => r.success).length}/${ho.length}` }));
    if (process.env.EPISODES_OUT) {
      writeFileSync(process.env.EPISODES_OUT, JSON.stringify(out, null, 1));
    }
    expect(out.length).toBe(to - from);
  }, 3600000);
});
