import { appendFileSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ortNode from "onnxruntime-node";
import { World } from "../lib/episode";
import { LangManifest, Pair, System2Runner } from "../lib/lang";
import {
  Answer, CallKind, LowLevel, PolicyLow, RunnerSystem2, STILL_CAP_FACTOR,
  SystemLoop, System2Like, tMaxForPairs, trackerForPairs,
} from "../lib/loop";
import { truthPairs, factsOf } from "../lib/phrases";
import { Manifest, PolicyRunner } from "../lib/policy";
import { C } from "../lib/scenes";
import { Goal4, Scene4Spec, bindInstruction, generateScene4 } from "../lib/scenes4";
import { PairsTracker } from "../lib/episode";
import { POLICY_GATE, gated } from "./helpers";

// The loop twin, exactly: real Python loop runs (loop.run_episode with the
// torch System 2 and the auto4_v2 teacher; scripts/export_lang_web.py)
// replayed through the TS loop + TS engine with a stub System 2 that
// returns the recorded answers and a stub low level that replays the
// recorded actions. The TS loop must ask the same prompts at the same
// steps, issue the same pairs, end the same way with the same tracker
// verdict. Float-level policy parity is not involved.
// measurements, not assertions: printed, and appended to $LANG_REPORT
// when set (vitest hides console output of passing tests)
function report(tag: string, v: unknown): void {
  const line = `${tag} ${JSON.stringify(v)}`;
  console.log(line);
  if (process.env.LANG_REPORT) appendFileSync(process.env.LANG_REPORT, line + "\n");
}
const fx = JSON.parse(readFileSync("fixtures/lang_loop.json", "utf8"));

interface Rec {
  name: string;
  scene: { scene_id: string; seed_path: string;
           objects: { shape: "ball" | "block"; color_idx: number; x0: number }[];
           tile_xa: number; tile_xb: number; tile_colors: [number, number];
           ped_x: number; eff_x0: number; eff_z0: number };
  true_slots: [number, Goal4][];
  true_pairs: Pair[];
  words: string[];
  k_done: number; cadence: number; t_max: number;
  calls: { t: number; kind: CallKind; prompt: string[]; trace: string[];
           answer: string[] }[];
  issues: { t: number; pair: Pair; fresh_plan: boolean }[];
  actions_b64: string; n_actions: number;
  termination: string; refusal_reason: string | null; success: boolean;
  steps: number; still_steps: number; T: number; tracker_fired_t: number;
  canonical: string[] | null; grounded_pairs: Pair[] | null;
}

function sceneOf(r: Rec): Scene4Spec {
  const s = r.scene;
  return { sceneId: s.scene_id, seedPath: s.seed_path,
           objects: s.objects.map((o) => ({ shape: o.shape,
             colorIdx: o.color_idx, x0: o.x0 })),
           tileXa: s.tile_xa, tileXb: s.tile_xb, tileColors: s.tile_colors,
           pedX: s.ped_x, effX0: s.eff_x0, effZ0: s.eff_z0 };
}

function actionsOf(r: Rec): Float32Array {
  const b = Buffer.from(r.actions_b64, "base64");
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

describe("a loop that starts where another left the world", () => {
  it("carries the previous observation; its own clock, budget and "
     + "policy reset", async () => {
    const r = (fx.episodes as Rec[]).find((e) => e.termination === "done"
      && e.true_slots.length === 1) as Rec;
    const scene = sceneOf(r);
    const world = new World(scene);
    const acts = actionsOf(r);
    let ci = 0, ai = 0;
    const s2: System2Like = {
      async ask(): Promise<Answer> {
        const c = r.calls[ci++];
        return { trace: c.trace, answer: c.answer };
      },
    };
    const low: LowLevel = {
      setPair() {},
      async act() {
        const a = [acts[3 * ai], acts[3 * ai + 1], acts[3 * ai + 2]];
        ai++;
        return a;
      },
    };
    const opts = {
      kDone: r.k_done, cadence: r.cadence, tMaxFor: tMaxForPairs,
      makeTracker: (g: Pair[] | null) => g ? trackerForPairs(scene, g) : null,
    };
    const first = new SystemLoop(world, s2, low, r.words, null,
                                 { ...opts, prevObs: null });
    await first.step(); // the t = 0 calls: no world step
    expect(first.prevObs).toBeNull();
    let before: Uint8Array | null = null;
    while (first.state.t < 5) {
      before = world.renderObs();
      await first.step();
    }
    expect(first.prevObs).toEqual(before);
    // interrupted at t = 5: a resumed instruction on the same world
    const grounded = first.state.grounded as Pair[];
    const resets: (Uint8Array | null)[] = [];
    const fakeRunner = {
      reset(p: Uint8Array | null) { resets.push(p); },
      dropPlan() {},
      async act() { return [0, 0, 0]; },
    } as unknown as PolicyRunner;
    const ask2: System2Like = {
      async ask() { return { trace: [], answer: [...grounded[0]] }; },
    };
    const second = new SystemLoop(world, ask2,
      new PolicyLow(fakeRunner, first.prevObs), null, grounded,
      { ...opts, prevObs: first.prevObs });
    expect(second.state.t).toBe(0);
    expect(second.state.tMax).toBe(tMaxForPairs(grounded));
    expect(second.prevObs).toBe(first.prevObs);
    await second.step();
    expect(second.state.pair).toEqual(grounded[0]);
    expect(resets).toEqual([first.prevObs]);
    expect(second.prevObs).toBe(first.prevObs); // no world step yet
  });
});

describe("loop twin vs Python transcripts (stub System 2 + stub low level)", () => {
  const eps: Rec[] = fx.episodes;

  it("covers single and two-clause success, refusal, false done, timeout", () => {
    expect(eps.length).toBeGreaterThanOrEqual(6);
    expect(eps.some((e) => e.success && e.true_slots.length === 1)).toBe(true);
    expect(eps.some((e) => e.success && e.true_slots.length === 2)).toBe(true);
    expect(eps.some((e) => e.termination === "refused")).toBe(true);
    expect(eps.some((e) => e.termination === "timeout")).toBe(true);
    expect(eps.some((e) => e.termination === "done" && !e.success)).toBe(true);
  });

  for (const r of eps) {
    it(r.name, async () => {
      const scene = sceneOf(r);
      const world = new World(scene);
      const acts = actionsOf(r);
      expect(acts.length).toBe(3 * r.n_actions);
      let ci = 0, ai = 0;
      const loopRef: { l: SystemLoop | null } = { l: null };
      const s2: System2Like = {
        async ask(kind, prompt): Promise<Answer> {
          const c = r.calls[ci++];
          expect(c, `call ${ci} beyond the transcript`).toBeDefined();
          expect(kind).toBe(c.kind);
          expect(prompt).toEqual(c.prompt);
          expect(loopRef.l?.state.t).toBe(c.t);
          return { trace: c.trace, answer: c.answer };
        },
      };
      const issued: Pair[] = [];
      const low: LowLevel = {
        setPair(p) { issued.push(p); },
        async act() {
          const a = [acts[3 * ai], acts[3 * ai + 1], acts[3 * ai + 2]];
          ai++;
          return a;
        },
      };
      const truth = r.true_slots.map(([o, g]) => bindInstruction(scene, o, g));
      const loop = new SystemLoop(world, s2, low, r.words, null, {
        kDone: r.k_done, cadence: r.cadence,
        tMaxFor: () => tMaxForPairs(r.true_pairs),
        makeTracker: () => new PairsTracker(truth), prevObs: null,
      });
      loopRef.l = loop;
      const st = await loop.run();
      expect(ci).toBe(r.calls.length);
      expect(ai).toBe(r.steps);
      expect(st.termination).toBe(r.termination);
      expect(st.reason).toBe(r.refusal_reason);
      expect(st.success).toBe(r.success);
      expect(st.trackerFiredT).toBe(r.tracker_fired_t);
      expect(st.stillSteps).toBe(r.still_steps);
      expect(st.t).toBe(r.T);
      expect(st.canonical).toEqual(r.canonical);
      expect(st.grounded).toEqual(r.grounded_pairs);
      if (r.grounded_pairs) expect(st.tMax).toBe(r.t_max);
      expect(st.issues.map((i) => [i.t, i.pair, i.freshPlan]))
        .toEqual(r.issues.map((i) => [i.t, i.pair, i.fresh_plan]));
      expect(issued).toEqual(r.issues.filter((i) => i.fresh_plan)
        .map((i) => i.pair));
      // the still period's actions are the loop's own: zero motion, grip held
      expect(st.actions.length).toBe(r.n_actions);
      for (let k = 0; k < r.n_actions; k++) {
        for (let d = 0; d < 3; d++) {
          expect(Math.fround(st.actions[k][d])).toBe(acts[3 * k + d]);
        }
      }
      // what the words really mean (the page's honest check) = the row's pairs
      const tp = truthPairs(factsOf(scene, null), r.words);
      if (r.termination === "refused" && r.refusal_reason === "grounding_none") {
        expect(tp).toBeNull();
      } else {
        expect(tp).toEqual(r.true_pairs);
        const tr = trackerForPairs(scene, tp as Pair[]);
        expect(tr).not.toBeNull();
      }
      expect(STILL_CAP_FACTOR * C.holdSteps).toBeGreaterThanOrEqual(r.still_steps);
    });
  }
});

describe.skipIf(POLICY_GATE !== null)(gated(
    "end to end: real ONNX System 2 + the exported policy", POLICY_GATE), () => {
  it("runs a typed instruction to a valid end state", async () => {
    const lm: LangManifest = JSON.parse(
      readFileSync("public/model/lang/manifest.json", "utf8"));
    const pm: Manifest = JSON.parse(
      readFileSync("public/model/manifest.json", "utf8"));
    const s2r = new System2Runner();
    s2r.createSession = (url) => ortNode.InferenceSession.create(url) as never;
    s2r.yieldBetweenPasses = false;
    s2r.useManifest(lm, "public/model/lang");
    await s2r.load();
    const pr = new PolicyRunner();
    pr.createSession = (url) => ortNode.InferenceSession.create(url) as never;
    pr.useManifest(pm, "public/model");
    await pr.load();
    // the page's example: seed 35, pink ball -> cyan tile
    const scene = await generateScene4("web/35/F4/0");
    const words = "put the pink ball on the cyan tile".split(" ");
    const truth = truthPairs(factsOf(scene, null), words);
    expect(truth).toEqual([["pink", "cyan"]]);
    const s2 = new RunnerSystem2(s2r);
    const ms: Record<string, number[]> = {};
    const timed: System2Like = {
      async ask(kind, prompt, frame) {
        const a = await s2.ask(kind, prompt, frame);
        (ms[kind] ??= []).push(s2.lastMs);
        return a;
      },
    };
    const loop = new SystemLoop(new World(scene), timed, new PolicyLow(pr, null),
      words, null, {
        kDone: lm.k_done, cadence: lm.cadence, tMaxFor: tMaxForPairs,
        makeTracker: (g) => trackerForPairs(scene, truth ?? g ?? []),
        prevObs: null,
      });
    const st = await loop.run();
    expect(["done", "refused", "timeout"]).toContain(st.termination);
    expect(st.grounded).toEqual([["pink", "cyan"]]);
    expect(st.t).toBeLessThanOrEqual(C.tMax + STILL_CAP_FACTOR * C.holdSteps);
    if (st.termination === "timeout") expect(st.t).toBe(C.tMax);
    if (st.termination !== "done") expect(st.stillSteps).toBe(0);
    const med = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1];
    report("LANG_E2E", ({
      termination: st.termination, success: st.success, t: st.t,
      calls: st.calls.length, issues: st.issues.length,
      ms: Object.fromEntries(Object.entries(ms).map(([k, v]) =>
        [k, { n: v.length, median: Math.round(med(v)) }])) }));
  }, 600000);
});
