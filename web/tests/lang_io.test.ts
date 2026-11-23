import { createHash } from "node:crypto";
import { appendFileSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ortNode from "onnxruntime-node";
import {
  LangManifest, System2Runner, Tokenizer, classifyGrounding, classifyWhatnow,
  preprocessText, routeOf,
} from "../lib/lang";
import {
  CANON_SHAPE, DEST_REF_KINDS, HELDOUT_COMBOS, MAX_CLAUSES, MAX_UX,
  OBJ_COLOURS, OBJ_REF_KINDS, PREPS, SHAPE_PLURALS, SHAPE_WORDS,
  TILE_COLOURS, VERBS, destPhrasings, objPhrasings, truthGrounding,
} from "../lib/phrases";
import { downsampleToObs, drawSceneHi, sceneTiles } from "../lib/raster";
import { C } from "../lib/scenes";

// System 2 in TS vs Python (scripts/export_lang_web.py): the tokenizer
// twin, the generator grammar, and on every fixture sample the TS greedy
// decode over the exported ONNX graphs (onnxruntime-node) gives exactly
// Python's token ids and parsed answer.
// measurements, not assertions: printed, and appended to $LANG_REPORT
// when set (vitest hides console output of passing tests)
function report(tag: string, v: unknown): void {
  const line = `${tag} ${JSON.stringify(v)}`;
  console.log(line);
  if (process.env.LANG_REPORT) appendFileSync(process.env.LANG_REPORT, line + "\n");
}
const fx = JSON.parse(readFileSync("fixtures/lang_io.json", "utf8"));
const MODEL_DIR = "public/model/lang";
const manifest: LangManifest = JSON.parse(
  readFileSync(`${MODEL_DIR}/manifest.json`, "utf8"));

interface Sample {
  kind: string; split: string; category: string;
  scene: { objects: { shape: "ball" | "block"; color_idx: number }[];
           tile_xa: number; tile_xb: number; tile_colors: number[];
           ped_x: number };
  state: { eff_x: number; eff_z: number; grip: boolean;
           bodies: number[][] };
  frame_sha256: string; prompt: string[]; prompt_ids: number[];
  trace_ids: number[]; answer_ids: number[]; trace: string[];
  answer: string[]; parsed: Record<string, unknown>;
  gold_answer: string[]; meta: Record<string, unknown>;
}
const samples: Sample[] = fx.samples;

function frameOf(s: Sample): Uint8Array {
  const sc = s.scene, st = s.state;
  return downsampleToObs(drawSceneHi(st.eff_x, st.eff_z, st.grip,
    sc.objects.map((o, i) => ({ shape: o.shape, colorIdx: o.color_idx,
      x: st.bodies[i][0], z: st.bodies[i][1], angle: 0 })),
    sc.ped_x, sceneTiles({ tileXa: sc.tile_xa, tileXb: sc.tile_xb,
                           tileColors: sc.tile_colors })));
}

function runner(): System2Runner {
  const r = new System2Runner();
  r.createSession = (url) => ortNode.InferenceSession.create(url) as never;
  r.yieldBetweenPasses = false;
  r.useManifest(manifest, MODEL_DIR);
  return r;
}

describe("tokenizer twin (vocab.py)", () => {
  const tok = new Tokenizer(fx.vocab);
  it("the manifest carries the fixture's vocabulary", () => {
    expect(manifest.vocab).toEqual(fx.vocab);
    expect(tok.size).toBe(Object.keys(fx.vocab).length);
  });
  it("preprocess_text, ids and unknown words", () => {
    for (const c of fx.tokenizer) {
      expect(preprocessText(c.text)).toBe(c.preprocessed);
      const t = tok.tokenize(c.text);
      expect(t.ids).toEqual(c.ids);
      expect(t.unknown.length).toBe(c.n_unk);
      expect(t.unknown).toEqual(c.unknown);
    }
  });
  it("every declared word is in the vocabulary", () => {
    for (const w of fx.grammar.declared_words) {
      expect(fx.vocab[w]).toBeGreaterThanOrEqual(13);
    }
  });
});

describe("grammar twin (tasks.py)", () => {
  const g = fx.grammar;
  it("word sets and phrasings", () => {
    expect([...OBJ_COLOURS]).toEqual(g.obj_colours);
    expect([...TILE_COLOURS]).toEqual(g.tile_colours);
    expect([...SHAPE_WORDS]).toEqual(g.shape_words);
    expect(SHAPE_PLURALS).toEqual(g.shape_plurals);
    expect(CANON_SHAPE).toEqual(g.canon_shape);
    expect([...VERBS]).toEqual(g.verbs);
    expect([...PREPS]).toEqual(g.preps);
    expect([...OBJ_REF_KINDS]).toEqual(g.obj_ref_kinds);
    expect([...DEST_REF_KINDS]).toEqual(g.dest_ref_kinds);
    for (const k of OBJ_REF_KINDS) expect(objPhrasings(k)).toEqual(g.obj_phrasings[k]);
    for (const k of DEST_REF_KINDS) expect(destPhrasings(k)).toEqual(g.dest_phrasings[k]);
    expect(HELDOUT_COMBOS).toEqual(g.heldout_combos);
    expect(MAX_UX).toBe(g.max_ux);
    expect(MAX_CLAUSES).toBe(g.max_clauses);
    expect(C.tMax).toBe(g.t_max);
    expect(C.tMaxTwoStage).toBe(g.t_max_two_stage);
    expect(manifest.max_answer).toBe(g.max_answer);
  });

  it("the honest-truth parser resolves every grounding sample as the "
     + "generator did", () => {
    const gs = samples.filter((s) => s.kind === "grounding");
    expect(gs.length).toBeGreaterThanOrEqual(24);
    for (const s of gs) {
      const facts = {
        objects: s.scene.objects.map((o, i) => ({
          slot: i, colour: OBJ_COLOURS[o.color_idx], shape: o.shape,
          x: s.state.bodies[i][0] })),
        tiles: [{ colour: TILE_COLOURS[s.scene.tile_colors[0]], x: s.scene.tile_xa },
                { colour: TILE_COLOURS[s.scene.tile_colors[1]], x: s.scene.tile_xb }],
        pedX: s.scene.ped_x,
      };
      const t = truthGrounding(facts, s.prompt);
      if (s.gold_answer[0] === "none") expect(t.kind).toBe("none");
      else if (s.gold_answer[0] === "cannot") expect(t.kind).toBe("cannot");
      else {
        expect(t.kind === "pairs" ? t.pairs.flatMap((p, k) => k
          ? ["then", ...p] : p) : null).toEqual(s.gold_answer);
      }
    }
  });

  it("routing: instructions start with a verb, questions with a "
     + "question word", () => {
    for (const s of samples) {
      const r = routeOf(s.prompt);
      if (s.kind === "grounding") expect(r).toBe("instruction");
      else if (s.kind === "question" || s.kind === "done") expect(r).toBe("question");
      else expect(r).toBe("unrouted");     // canonical what-now prompts
    }
  });
});

describe("System 2 over ONNX (onnxruntime-node) vs Python greedy decode", () => {
  it("covers all four call kinds, >= 12 each, with refusals and two clauses", () => {
    for (const k of ["grounding", "done", "question", "whatnow"]) {
      expect(samples.filter((s) => s.kind === k).length).toBeGreaterThanOrEqual(12);
    }
    expect(samples.some((s) => s.kind === "grounding" && s.answer[0] === "none")).toBe(true);
    expect(samples.some((s) => s.kind === "grounding" && s.answer.includes("then"))).toBe(true);
    expect(samples.some((s) => s.kind === "whatnow" && s.answer[0] === "done")).toBe(true);
    expect(samples.some((s) => s.kind === "done" && s.answer[0] === "yes")).toBe(true);
    expect(samples.some((s) => s.kind === "done" && s.answer[0] === "no")).toBe(true);
  });

  it("frames re-rendered byte-exact from the scene + state", () => {
    for (const s of samples) {
      const h = createHash("sha256").update(frameOf(s)).digest("hex");
      expect(h).toBe(s.frame_sha256);
    }
  });

  it("identical token ids and parsed answers on every sample", async () => {
    const r = runner();
    await r.load();
    const tok = r.tok as Tokenizer;
    const ms: Record<string, number[]> = {};
    const passes: Record<string, number[]> = {};
    const split: Record<string, number[][]> = {};
    let same = 0;
    for (const s of samples) {
      expect(tok.tokenize(s.prompt.join(" ")).ids).toEqual(s.prompt_ids);
      const p = await r.predict(frameOf(s), s.prompt);
      expect(p.traceIds).toEqual(s.trace_ids);
      expect(p.answerIds).toEqual(s.answer_ids);
      expect(p.trace).toEqual(s.trace);
      expect(p.answer).toEqual(s.answer);
      if (s.kind === "grounding") {
        const g = classifyGrounding(p.answer);
        expect(g.kind).toBe(s.parsed.kind);
        expect(g.kind === "pairs" ? g.pairs : null).toEqual(s.parsed.pairs);
      } else if (s.kind === "whatnow") {
        const w = classifyWhatnow(p.answer);
        expect(w.kind).toBe(s.parsed.kind);
        expect(w.kind === "pair" ? w.pair : null).toEqual(s.parsed.pair);
      }
      same++;
      (ms[s.kind] ??= []).push(p.ms);
      (passes[s.kind] ??= []).push(p.passes);
      (split[s.kind] ??= []).push([p.split.visionMs, p.split.prefixMs,
                                   p.split.stepsMs]);
    }
    expect(same).toBe(samples.length);
    const med = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1];
    report("LANG_LATENCY_NODE", (Object.fromEntries(
      Object.keys(ms).map((k) => [k, { median_ms: Math.round(med(ms[k])),
        max_ms: Math.round(Math.max(...ms[k])),
        median_passes: med(passes[k]),
        median_vision_prefix_steps_ms: [0, 1, 2].map((j) =>
          Math.round(med(split[k].map((x) => x[j])))) }]))));
  }, 600000);
});
