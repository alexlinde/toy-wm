// Headless browser-build episodes (opt-in; not part of `npm test`):
//   EPISODES_SUITE=../suites/suite_f4_heldout_v1.json [EPISODES_FROM=0]
//   [EPISODES_TO=n] [EPISODES_OUT=results.json] npx vitest run tests/episodes.test.ts
// or EPISODES_SPEC=<json list of {seed_path, pairs, near_miss}> instead of
// a suite. EPISODES_NOISE=<comma list> also reruns each scene under other
// noise seeds (default: the page's own seed only). Drives the REAL PolicyRunner + Episode with onnxruntime-node
// sessions on the exported graphs, each episode from a fresh runner reset
// (the page's fixed noise seed, as in the viewer). Suite rows are rebuilt
// with the TS twins and checked against the stored scene id. Outcomes
// are informational: the noise stream is the browser's own.
import { readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ortNode from "onnxruntime-node";
import { Episode } from "../lib/episode";
import { Manifest, PolicyRunner } from "../lib/policy";
import { Goal4, Pair, isHeldoutPair } from "../lib/scenes4";
import { sceneOf } from "./helpers";

const SUITE = process.env.EPISODES_SUITE;
const SPEC = process.env.EPISODES_SPEC;

interface Ref { seed_path: string; pairs: Pair[]; near_miss: boolean;
                scene_id?: string; band?: string }

function refs(): Ref[] {
  if (SPEC) return JSON.parse(readFileSync(SPEC, "utf8"));
  const suite = JSON.parse(readFileSync(SUITE as string, "utf8"));
  return suite.scenes.map((r: { scene: Record<string, unknown> }) => {
    const s = r.scene;
    const pairs: Pair[] = s.pairs ? (s.pairs as Pair[])
      : [[s.obj_slot as number, s.goal_slot as Goal4]];
    return { seed_path: s.seed_path as string, pairs,
             near_miss: !!suite.recovery, scene_id: s.scene_id as string,
             band: s.band as string };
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
      const extra = [];
      for (const seed of [null, ...noise]) {
        const ep = new Episode(scene);
        runner.reset();
        if (seed !== null) runner.seedNoise(seed);
        let st = ep.status;
        while (!st.done) st = await ep.tick(runner);
        extra.push({ success: st.success, t: st.t });
      }
      const st = extra[0];
      out.push({ scene_id: scene.sceneId, seed_path: ref.seed_path,
                 pairs: ref.pairs, near_miss: ref.near_miss,
                 heldout: ref.pairs.some(isHeldoutPair),
                 success: st.success, t: st.t,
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
