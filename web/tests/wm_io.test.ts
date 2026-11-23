import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-node";
import {
  Manifest, NOISE_SEED, PlanContext, PlanHook, PolicyRunner, candidateSeed,
} from "../lib/policy";
import { SceneRandom } from "../lib/rng";
import { Shape } from "../lib/scenes";
import {
  CAND_SIZE, CHOOSER_POSITIONS, ChooserPos, ForecastHook, ForecastView,
  GoalScene, WMManifest, WorldModelRunner, binarisedSteps, chooseBest, chooserPositions, goalOf,
  planScorer, readingOf, roundHalfEven, scoreOf,
} from "../lib/wm";
import { DEST_OBJ, DEST_PED } from "../lib/scenes4";
import { DETAILS, UI } from "../app/content";

// The exported world model (scripts/export_wm_web.py) against the lab:
// web/fixtures/wm_io.json is written by the lab code on recorded episodes
// (research/artifacts/r9h_chooser.py's wm: path is the reference).
// Tolerances: latent and read-out (normalised units) 1e-4; positions in
// world units 1e-3 u (the export gate measured ~3e-5 u ORT vs torch);
// the chooser's scores on the lab's positions to 1e-9, its choice exact.
const fx = JSON.parse(readFileSync("fixtures/wm_io.json", "utf8"));
const wmManifest: WMManifest = JSON.parse(
  readFileSync("public/model/wm/manifest.json", "utf8"));
const polManifest: Manifest = JSON.parse(
  readFileSync("public/model/manifest.json", "utf8"));

const LAT_TOL = 1e-4;
const POS_TOL_U = 1e-3;

const u8 = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));
const f32b = (b64: string) => {
  const b = Buffer.from(b64, "base64");
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const maxAbs = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  expect(a.length).toBe(b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

interface Row {
  set: string; arrange: string | null; t: number;
  frame: number; prev: number; proprio: number[]; instr: number[];
  scene: { objects: { shape: Shape; color_idx: number }[]; tile_xa: number;
           tile_xb: number; tile_colors: [number, number]; ped_x: number };
  target_color: number; colors_in_scene: number[];
  /** the fixed goal of a tile / pedestal row (null for a stack row) */
  goal: [number, number] | null;
  /** the other object's colour (a stack row's base), the goal kind and
   * the point each candidate's score measured to (r9t_wm_stack.md) */
  base_color: number; goal_kind: "tile" | "ped" | "obj";
  goals: [number, number][];
  z_b64: string; read: number[]; k: number; x_t_b64: string;
  chunks_b64: string; z8_b64: string; read8_b64: string;
  /** [K, 6]: obj_x, obj_z, eff_x, eff_z, base_x, base_z */
  pos_lab: number[][];
  scores: [number, number][]; chosen: number;
  rec_actions: number[][]; rec_read8: number[]; rec_z8_b64: string;
}
const rows: Row[] = fx.rows;
const frameOf = (i: number) => u8(fx.frames_b64[i]);
const chunksOf = (r: Row) => {
  const all = f32b(r.chunks_b64);
  const n = all.length / r.k;
  return Array.from({ length: r.k }, (_, j) => all.slice(j * n, (j + 1) * n));
};
const baseOf = (r: Row): number => r.base_color;
/** a row's lab positions as the chooser's six numbers */
const pos6 = (p: number[]): ChooserPos => {
  expect(p).toHaveLength(6);
  return [p[0], p[1], p[2], p[3], p[4], p[5]];
};
const goalScene = (r: Row): GoalScene => ({
  objects: r.scene.objects.map((o) => ({ shape: o.shape, colorIdx: o.color_idx })),
  tileXa: r.scene.tile_xa, tileXb: r.scene.tile_xb,
  tileColors: r.scene.tile_colors, pedX: r.scene.ped_x,
});

function wmRunner(): WorldModelRunner {
  const w = new WorldModelRunner();
  w.createSession = (url) => ort.InferenceSession.create(url) as never;
  w.useManifest(wmManifest, "public/model/wm");
  return w;
}
function polRunner(): PolicyRunner {
  const r = new PolicyRunner();
  r.createSession = (url) => ort.InferenceSession.create(url) as never;
  r.useManifest(polManifest, "public/model");
  return r;
}

describe("world-model manifest and fixture", () => {
  it("slots, 391-number latent, 8-step roll, K = 8, the page's policy", () => {
    expect(wmManifest.variant).toBe("slots");
    expect(wmManifest.latent).toBe(391);
    expect(wmManifest.roll_steps).toBe(8);
    expect(wmManifest.chooser).toMatchObject({
      k: 8, cand_size: CAND_SIZE, horizon: 8,
      positions: [...CHOOSER_POSITIONS], dest_obj: DEST_OBJ });
    expect(wmManifest.chooser.stack_goal).toContain("forecast base");
    expect(wmManifest.layout.colour_presence).toEqual([385, 386, 387, 388]);
    expect(wmManifest.layout.ped_x).toBe(390);
    expect(wmManifest.ckpt.sha256).toMatch(/^[0-9a-f]{64}$/);
    // the chooser fixture's candidates were drawn by the policy the page runs
    expect(wmManifest.policy_ckpt.sha256).toBe(polManifest.ckpt.sha256);
    expect(fx.k).toBe(8);
    // ordinary and every arranged start are covered, and stacks
    expect(new Set(rows.map((r) => r.arrange))).toEqual(
      new Set([null, "wall", "top", "under", "occupied"]));
    expect(new Set(rows.map((r) => r.goal_kind))).toEqual(
      new Set(["tile", "ped", "obj"]));
  });
});

describe("browser forecast vs the lab (onnxruntime-node)", () => {
  it("encode: latent and current read-out", async () => {
    const w = wmRunner();
    await w.load();
    let dz = 0, dr = 0;
    for (const r of rows) {
      const { z, read } = await w.encode(frameOf(r.frame), frameOf(r.prev),
                                         Float32Array.from(r.proprio));
      dz = Math.max(dz, maxAbs(z, f32b(r.z_b64)));
      dr = Math.max(dr, maxAbs(read, r.read));
    }
    console.log(`encode vs lab: z ${dz.toExponential(2)}, read ${dr.toExponential(2)}`);
    expect(dz).toBeLessThan(LAT_TOL);
    expect(dr).toBeLessThan(LAT_TOL);
  });

  it("8-step forecast of K candidates (batched) and of the recorded actions",
     async () => {
    const w = wmRunner();
    await w.load();
    let dz8 = 0, dr8 = 0, dpos = 0, drec = 0;
    for (const r of rows) {
      const frame = frameOf(r.frame), prev = frameOf(r.prev);
      const prop = Float32Array.from(r.proprio);
      const f = await w.forecast(frame, prev, prop, chunksOf(r));
      dz8 = Math.max(dz8, maxAbs(f.z8, f32b(r.z8_b64)));
      dr8 = Math.max(dr8, maxAbs(f.read8, f32b(r.read8_b64)));
      const pos = chooserPositions(f, r.target_color, baseOf(r));
      for (let j = 0; j < r.k; j++) {
        dpos = Math.max(dpos, maxAbs(pos[j].slice(0, r.pos_lab[j].length),
                                     r.pos_lab[j]));
      }
      // the recorded executed actions (grip already 0/1)
      const rec = Float32Array.from(r.rec_actions.flat());
      const g = await w.forecast(frame, prev, prop, [rec]);
      drec = Math.max(drec, maxAbs(g.read8, r.rec_read8),
                      maxAbs(g.z8, f32b(r.rec_z8_b64)));
    }
    console.log(`roll vs lab: z8 ${dz8.toExponential(2)}, read8 ${dr8.toExponential(2)}, `
                + `positions ${dpos.toExponential(2)} u, recorded plan ${drec.toExponential(2)}`);
    expect(dz8).toBeLessThan(LAT_TOL);
    expect(dr8).toBeLessThan(LAT_TOL);
    expect(dpos).toBeLessThan(POS_TOL_U);
    expect(drec).toBeLessThan(LAT_TOL);
  });

  it("presence and pedestal x read from the frame", async () => {
    const w = wmRunner();
    await w.load();
    for (const r of rows) {
      const f = await w.forecast(frameOf(r.frame), frameOf(r.prev),
                                 Float32Array.from(r.proprio), chunksOf(r));
      const seen = f.presence.map((p, c) => p > 0.5 ? c : -1).filter((c) => c >= 0);
      expect(seen).toEqual(r.colors_in_scene);
      expect(Math.abs(f.pedX - r.scene.ped_x)).toBeLessThan(1.0);
    }
  });
});

describe("chooser vs the lab", () => {
  it("goal point as r9h_chooser.goal_of (a stack's per plan)", () => {
    for (const r of rows) {
      if (r.instr[1] === DEST_OBJ) {
        expect(() => goalOf(goalScene(r), r.instr)).toThrow();
        const sc = planScorer(goalScene(r), r.instr);
        expect(sc).not.toBeNull();
        r.pos_lab.forEach((p, j) => {
          expect(sc?.(pos6(p)).goal).toEqual(r.goals[j]);
        });
        continue;
      }
      const g = goalOf(goalScene(r), r.instr) as [number, number];
      expect(g).not.toBeNull();
      expect(g[0]).toBe((r.goal as [number, number])[0]);
      expect(g[1]).toBe((r.goal as [number, number])[1]);
    }
  });

  it("scores and choice on the lab's positions", () => {
    for (const r of rows) {
      const sc = planScorer(goalScene(r), r.instr);
      expect(sc).not.toBeNull();
      const s = r.pos_lab.map((p) => (sc as (q: ChooserPos) =>
        { score: [number, number] })(pos6(p)).score);
      for (let j = 0; j < r.k; j++) {
        expect(s[j][0]).toBe(r.scores[j][0]);
        expect(Math.abs(s[j][1] - r.scores[j][1])).toBeLessThan(1e-9);
      }
      expect(chooseBest(s)).toBe(r.chosen);
    }
  });

  it("the browser forecast picks the lab's candidate on every row", async () => {
    const w = wmRunner();
    await w.load();
    const views: ForecastView[] = [];
    for (const r of rows) {
      const hook = new ForecastHook(w, () => goalScene(r), r.k,
                                    (v) => views.push(v));
      const chosen = await hook.plan({
        frame: frameOf(r.frame), prev: frameOf(r.prev),
        proprio: Float32Array.from(r.proprio), instr: r.instr,
        chunks: chunksOf(r) });
      expect(chosen).toBe(r.chosen);
      const v = views[views.length - 1];
      expect(v.chosen).toBe(r.chosen);
      expect(v.k).toBe(r.k);
      for (let j = 0; j < r.k; j++) expect(v.scores?.[j][0]).toBe(r.scores[j][0]);
    }
    // the chooser does not always keep candidate 0
    expect(rows.some((r) => r.chosen !== 0)).toBe(true);
  });

  it("k = 8: the view carries the instructed object under every plan "
     + "(the page's faint outlines)", async () => {
    const w = wmRunner();
    await w.load();
    let moved = 0;
    for (const r of rows) {
      const views: ForecastView[] = [];
      const hook = new ForecastHook(w, () => goalScene(r), r.k,
                                    (v) => views.push(v));
      const ctx = { frame: frameOf(r.frame), prev: frameOf(r.prev),
                    proprio: Float32Array.from(r.proprio), instr: r.instr,
                    chunks: chunksOf(r) };
      const chosen = await hook.plan(ctx);
      expect(views.length).toBe(1);
      const v = views[0];
      const f = await w.forecast(ctx.frame, ctx.prev, ctx.proprio, ctx.chunks);
      const pos = chooserPositions(f, r.instr[0], baseOf(r));
      const sc = planScorer(goalScene(r), r.instr);
      const ps = pos.map((p) => (sc as NonNullable<typeof sc>)(p));
      expect(chosen).toBe(chooseBest(ps.map((p) => p.score)));
      const goal = ps[chosen].goal;
      expect(v.chosen).toBe(chosen);
      expect(v.instructed).toBe(r.instr[0]);
      expect(v.instructed).toBe(r.target_color);
      // the live line's fields: the chosen plan's predicted x-distance to
      // the destination, and the destination id
      expect(v.chosen).toBeGreaterThanOrEqual(0);
      expect(v.chosen).toBeLessThan(r.k);
      expect(v.dest).toBe(r.instr[1]);
      expect(v.distance).toBeCloseTo(Math.abs(pos[chosen][0] - goal[0]), 9);
      expect(v.distance as number).toBeGreaterThanOrEqual(0);
      const cands = v.candidates as [number, number][];
      expect(cands).toHaveLength(r.k);
      for (let j = 0; j < r.k; j++) {
        expect(cands[j]).toHaveLength(2);
        expect(maxAbs(cands[j], pos[j].slice(0, 2))).toBeLessThan(1e-6);
      }
      // the chosen candidate is the bold outline the page draws for it
      expect(cands[chosen]).toEqual(v.after.slots[r.instr[0]]);
      if (cands.some(([x, z]) => x !== cands[0][0] || z !== cands[0][1])) moved++;
    }
    // the candidates are not all drawn on top of each other
    expect(moved).toBeGreaterThan(0);
  });

  it("k = 1: no candidates to draw, candidate 0 executed", async () => {
    const w = wmRunner();
    await w.load();
    for (const r of rows.slice(0, 4)) {
      const views: ForecastView[] = [];
      const hook = new ForecastHook(w, () => goalScene(r), 1,
                                    (v) => views.push(v));
      const chosen = await hook.plan({
        frame: frameOf(r.frame), prev: frameOf(r.prev),
        proprio: Float32Array.from(r.proprio), instr: r.instr,
        chunks: chunksOf(r).slice(0, 1) });
      expect(chosen).toBe(0);
      const v = views[0];
      expect(v.chosen).toBe(0);
      expect(v.k).toBe(1);
      expect(v.scores).toBeNull();
      expect(v.instructed).toBeNull();
      expect(v.candidates).toBeNull();
      expect(v.distance).toBeNull();
      expect(v.dest).toBeNull();
    }
  });

  it("k = 8 without a goal: candidate 0, nothing to draw", async () => {
    const w = wmRunner();
    await w.load();
    const r = rows[0];
    const views: ForecastView[] = [];
    const hook = new ForecastHook(w, () => null, r.k, (v) => views.push(v));
    const chosen = await hook.plan({
      frame: frameOf(r.frame), prev: frameOf(r.prev),
      proprio: Float32Array.from(r.proprio), instr: r.instr,
      chunks: chunksOf(r) });
    expect(chosen).toBe(0);
    expect(views[0].k).toBe(r.k);
    expect(views[0].instructed).toBeNull();
    expect(views[0].candidates).toBeNull();
    expect(views[0].distance).toBeNull();
    expect(views[0].dest).toBeNull();
  });

  it("the page's plan count and live line follow the manifest", () => {
    expect(DETAILS.worldModelConfig(wmManifest.chooser.k,
                                    wmManifest.chooser.horizon)).toBe(
      "8 plans per re-plan, scored 8 steps ahead");
    expect(UI.worldModelLive(8, 2, 2.14, 2, null)).toBe(
      "8 plans · chose plan 3 · predicted 2.1 units from the cyan tile");
    expect(UI.worldModelLive(8, 0, 0.04, DEST_PED, null)).toBe(
      "8 plans · chose plan 1 · predicted 0.0 units from the pedestal");
    expect(UI.worldModelLive(8, 4, 1.26, DEST_OBJ, "green block")).toBe(
      "8 plans · chose plan 5 · predicted 1.3 units from the green block");
    // the line is labelled as the world model's
    expect(UI.worldModelTag).toBe("World model");
  });

  it("a stack scores against the plan's forecast base "
     + "(r9t_wm_stack.md's examples)", () => {
    // red ball (target) and green block (base); the base grounded at 30
    const s: GoalScene = {
      objects: [{ shape: "ball", colorIdx: 0 }, { shape: "block", colorIdx: 1 }],
      tileXa: 20, tileXb: 45, tileColors: [0, 1], pedX: 14 };
    const sc = planScorer(s, [0, DEST_OBJ]) as NonNullable<
      ReturnType<typeof planScorer>>;
    const base = 6 + 4;            // a grounded block's centre z
    const top = base + 4 + 4;      // the ball resting on it
    // 3 u above the resting point: 3.0
    expect(sc([30, top + 3, 30, top + 10, 30, base]).score[0]).toBe(3.0);
    // on the ground beside the grounded base, 8 u away: hypot(8, 8) -> 11.25
    expect(sc([38, base, 38, 30, 30, base]).score[0]).toBe(11.25);
    // resting on top: 0; the goal follows the forecast base, not the scene
    const p = sc([41.5, top, 41.5, 30, 41, base]);
    expect(p.score[0]).toBe(0.5);
    expect(p.goal).toEqual([41, top]);
    expect(p.distance).toBeCloseTo(0.5, 12);
    expect(sc([41, top, 41, 30, 41, base]).score[0]).toBe(0);
    // gripper distance breaks ties, as for a tile
    expect(sc([30, top, 30, top + 7, 30, base]).score[1]).toBeCloseTo(7, 12);
    // a block target rests 8 u above the base's centre
    const s2: GoalScene = { ...s, objects: [{ shape: "block", colorIdx: 2 },
                                            { shape: "block", colorIdx: 3 }] };
    const sc2 = planScorer(s2, [3, DEST_OBJ]) as NonNullable<
      ReturnType<typeof planScorer>>;
    expect(sc2([25, 30, 25, 40, 25, 22]).goal).toEqual([25, 30]);
    // a stack has no fixed goal; an absent object has no scorer
    expect(() => goalOf(s, [0, DEST_OBJ])).toThrow();
    expect(planScorer(s, [3, DEST_OBJ])).toBeNull();
  });

  it("round half to even, binarised grip, ties to the lower index", () => {
    expect([0.5, 1.5, 2.5, -0.5, 2.4999, 2.5001].map(roundHalfEven))
      .toEqual([0, 2, 2, 0, 2, 3]);
    expect(Array.from(binarisedSteps([0.3, -0.2, 0.5, 1, 1, 0.51], 2)))
      .toEqual([0.30000001192092896, -0.20000000298023224, 0, 1, 1, 1]);
    expect(chooseBest([[1, 2], [0.5, 3], [0.5, 3], [0.5, 2.5]])).toBe(3);
    expect(chooseBest([[1, 2], [1, 2]])).toBe(0);
    const at = readingOf(new Float32Array(11).fill(0), 0);
    expect(at.eff).toEqual([32, 32]);
  });
});

describe("a failed load can be retried", () => {
  it("a graph that fails to load leaves the runner unloaded; a retry loads",
     async () => {
    const w = wmRunner();
    const real = w.createSession;
    let calls = 0;
    w.createSession = (url) => {
      calls++;
      return calls === 2 ? Promise.reject(new Error("Failed to fetch"))
        : real(url);
    };
    await expect(w.load()).rejects.toThrow("Failed to fetch");
    expect(w.isLoaded()).toBe(false);
    await expect(w.encode(frameOf(rows[0].frame), frameOf(rows[0].prev),
                          Float32Array.from(rows[0].proprio))).resolves.toBeDefined();
    await expect(w.rollFrom(new Float32Array(391), new Float32Array(24), 1))
      .rejects.toThrow("not loaded");
    await w.load();
    expect(w.isLoaded()).toBe(true);
    expect(calls).toBe(3);
  });

  it("a manifest that fails to fetch leaves no manifest behind", async () => {
    const w = new WorldModelRunner();
    const orig = globalThis.fetch;
    globalThis.fetch = (() => Promise.reject(new TypeError("Failed to fetch"))) as never;
    try {
      await expect(w.loadManifest("/model/wm")).rejects.toThrow("Failed to fetch");
    } finally {
      globalThis.fetch = orig;
    }
    expect(w.loadedManifest).toBeNull();
    expect(w.isLoaded()).toBe(false);
    await expect(w.load()).rejects.toThrow("manifest not loaded");
  });
});

describe("the policy with a plan hook", () => {
  it("batched DDIM-10 over the lab's K x_T matches the lab's candidates", async () => {
    const p = polRunner();
    await p.load();
    let worst = 0;
    for (const r of rows.slice(0, 4)) {
      const cond = await p.condition(p.feeds(frameOf(r.frame), frameOf(r.prev),
        Float32Array.from(r.proprio), r.instr));
      const got = await p.sampleChunks(cond, f32b(r.x_t_b64), r.k);
      const want = chunksOf(r);
      for (let j = 0; j < r.k; j++) worst = Math.max(worst, maxAbs(got[j], want[j]));
    }
    console.log(`batched DDIM-10 vs lab candidates: ${worst.toExponential(2)}`);
    expect(worst).toBeLessThan(1e-3);
  });

  /** Two re-plans' worth of actions (16 steps) on a fixture frame. */
  async function actions(p: PolicyRunner, r: Row): Promise<number[][]> {
    p.reset(null);
    const out: number[][] = [];
    for (let i = 0; i < 16; i++) {
      out.push(await p.act(frameOf(r.frame), Float32Array.from(r.proprio), r.instr));
    }
    return out;
  }

  it("a k = 1 hook (the plain draw) leaves the actions unchanged", async () => {
    const r = rows[1];
    const plain = polRunner();
    await plain.load();
    const want = await actions(plain, r);
    const p = polRunner();
    await p.load();
    const w = wmRunner();
    await w.load();
    const seen: ForecastView[] = [];
    p.planHook = new ForecastHook(w, () => goalScene(r), 1, (v) => seen.push(v));
    expect(await actions(p, r)).toEqual(want);
    expect(seen.length).toBe(2);
    expect(seen.every((v) => v.chosen === 0 && v.k === 1 && v.scores === null)).toBe(true);
  });

  it("k = 8: candidate 0 is the draw of record, the hook's pick is executed", async () => {
    const r = rows[9];
    const plain = polRunner();
    await plain.load();
    plain.reset(null);
    const cond = await plain.condition(plain.feeds(frameOf(r.frame), frameOf(r.frame),
      Float32Array.from(r.proprio), r.instr));
    const record = await plain.sampleChunk(cond, null);
    // the candidate streams are the documented ones
    const xT = new Float32Array(8 * 48);
    const gauss = (g: SceneRandom) => {
      const u1 = g.uniform01(), u2 = g.uniform01();
      return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
    };
    const g0 = new SceneRandom(NOISE_SEED);
    for (let i = 0; i < 48; i++) xT[i] = gauss(g0);
    for (let j = 1; j < 8; j++) {
      const g = new SceneRandom(candidateSeed(NOISE_SEED, j));
      for (let i = 0; i < 48; i++) xT[j * 48 + i] = gauss(g);
    }
    const expected = await plain.sampleChunks(cond, xT, 8);

    const p = polRunner();
    await p.load();
    let ctxSeen: PlanContext | null = null;
    const pick: PlanHook = { k: 8, plan: async (ctx) => { ctxSeen = ctx; return 5; } };
    p.planHook = pick;
    p.reset(null);
    const acts: number[][] = [];
    for (let i = 0; i < 8; i++) {
      acts.push(await p.act(frameOf(r.frame), Float32Array.from(r.proprio), r.instr));
    }
    const ctx = ctxSeen as unknown as PlanContext;
    expect(ctx.chunks.length).toBe(8);
    expect(maxAbs(ctx.chunks[0], record)).toBeLessThan(1e-5);
    for (let j = 0; j < 8; j++) expect(maxAbs(ctx.chunks[j], expected[j])).toBe(0);
    const c5 = ctx.chunks[5];
    for (let i = 0; i < 8; i++) {
      expect(acts[i][0]).toBeCloseTo(Math.max(-1, Math.min(1, c5[i * 3])), 6);
      expect(acts[i][1]).toBeCloseTo(Math.max(-1, Math.min(1, c5[i * 3 + 1])), 6);
      expect(acts[i][2]).toBe(c5[i * 3 + 2] > 0.5 ? 1 : 0);
    }
  });

  it("forecast (+ choice) latency per re-plan, K = 1 and 8 (onnxruntime-node)", async () => {
    const w = wmRunner();
    await w.load();
    const r = rows[0];
    const hook = new ForecastHook(w, () => goalScene(r), 8, () => {});
    const ctx = { frame: frameOf(r.frame), prev: frameOf(r.prev),
                  proprio: Float32Array.from(r.proprio), instr: r.instr,
                  chunks: chunksOf(r) };
    await hook.plan(ctx);
    const t0 = performance.now();
    for (let i = 0; i < 5; i++) await hook.plan(ctx);
    const ms = (performance.now() - t0) / 5;
    const one = new ForecastHook(w, () => goalScene(r), 1, () => {});
    const ctx1 = { ...ctx, chunks: ctx.chunks.slice(0, 1) };
    await one.plan(ctx1);
    const t1 = performance.now();
    for (let i = 0; i < 5; i++) await one.plan(ctx1);
    const ms1 = (performance.now() - t1) / 5;
    console.log(`world-model forecast per re-plan (node): K=1 ${ms1.toFixed(1)} ms, `
                + `K=8 ${ms.toFixed(1)} ms`);
    expect(ms).toBeGreaterThan(0);
  });
});
