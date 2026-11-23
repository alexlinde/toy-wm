import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { FrameFacts, frameFacts } from "../lib/facts";
import {
  doneSample, groundingSample, questionSample, whatnowSample,
} from "../lib/grammar";
import {
  CANNOT as LANG_CANNOT, Tokenizer, classifyGrounding, classifyWhatnow,
  pairIds, questionForm, refusalOf, routeOf,
} from "../lib/lang";
import {
  ALL_DEST_KINDS, CANNOT, DEST_REF_KINDS, HELDOUT_COMBOS,
  HELDOUT_STACK_COMBOS, OBJ_DEST_KINDS, OBJ_REF_KINDS, REFUSAL_REASONS,
  destPhrasings, truthGrounding,
} from "../lib/phrases";
import { Shape } from "../lib/scenes";
import { LANG_GATE, gated } from "./helpers";

// The language-layer grammar twin against Python goldens
// (web/scripts/export_lang_grammar_goldens.py; R9 amendment #44: stacking
// and the two new question types). Independent of any checkpoint.

interface Frame {
  name: string;
  scene: { objects: { shape: Shape; color_idx: number }[]; tile_xa: number;
           tile_xb: number; tile_colors: [number, number]; ped_x: number };
  bodies: [number, number][];
  eff: [number, number]; grip: boolean; held: number;
  resting_on: string[];
}
interface Case {
  frame: number; kind: "grounding" | "whatnow" | "done" | "question";
  prompt: string[]; trace: string[] | null; answer: string[];
  meta: { gold?: string; refusal?: string | null; qtype?: string;
          answer_kind?: string; stack?: boolean };
}
const fx: { vocab: Record<string, number>; grammar: Record<string, unknown>;
            frames: Frame[]; cases: Case[] } = JSON.parse(
  readFileSync("fixtures/lang_grammar.json", "utf8"));

const factsOf = (fr: Frame): FrameFacts => frameFacts(
  { objects: fr.scene.objects.map((o) => ({ shape: o.shape,
                                            colorIdx: o.color_idx })),
    tileXa: fr.scene.tile_xa, tileXb: fr.scene.tile_xb,
    tileColors: fr.scene.tile_colors, pedX: fr.scene.ped_x },
  fr.bodies, fr.eff, fr.grip, fr.held);
const facts = fx.frames.map(factsOf);

describe("vocabulary and word sets (vocab.py, tasks.py at #44)", () => {
  const tok = new Tokenizer(fx.vocab);
  it("146 entries: 13 specials and the 133 declared words, cannot / "
     + "twice / first among them", () => {
    expect(tok.size).toBe(146);
    const dw = fx.grammar.declared_words as string[];
    expect(dw.length).toBe(133);
    for (const w of dw) expect(fx.vocab[w]).toBeGreaterThanOrEqual(13);
    for (const w of ["cannot", "twice", "first"]) expect(dw).toContain(w);
  });
  it("every case's words are in the vocabulary", () => {
    for (const c of fx.cases) {
      for (const w of [...c.prompt, ...(c.trace ?? []), ...c.answer]) {
        expect(fx.vocab[w], w).toBeDefined();
      }
    }
  });
  it("reference kinds, phrasings, combinations, refusal words", () => {
    const g = fx.grammar;
    expect([...OBJ_REF_KINDS]).toEqual(g.obj_ref_kinds);
    expect([...DEST_REF_KINDS]).toEqual(g.dest_ref_kinds);
    expect([...OBJ_DEST_KINDS]).toEqual(g.obj_dest_kinds);
    const dp = g.dest_phrasings as Record<string, string[][]>;
    expect(ALL_DEST_KINDS).toEqual(Object.keys(dp));
    for (const k of ALL_DEST_KINDS) expect(destPhrasings(k)).toEqual(dp[k]);
    expect(HELDOUT_COMBOS).toEqual(g.heldout_combos);
    expect(HELDOUT_STACK_COMBOS).toEqual(g.heldout_stack_combos);
    expect(CANNOT).toBe(g.cannot);
    expect(LANG_CANNOT).toBe(g.cannot);
    expect([...REFUSAL_REASONS]).toEqual(g.refusal_reasons);
  });
});

describe("single-frame facts (facts.py)", () => {
  it("what rests on what, per object", () => {
    fx.frames.forEach((fr, i) => {
      expect(facts[i].objects.map((o) => o.restingOn), fr.name)
        .toEqual(fr.resting_on);
    });
  });
});

describe("samples: prompt -> trace and answer (tasks.py)", () => {
  it("covers every refusal reason, stacks, and both new question types",
     () => {
    const refusals = new Set(fx.cases.map((c) => c.meta.refusal)
      .filter((r) => r));
    expect([...refusals].sort()).toEqual(["ball", "order", "twice"]);
    for (const q of ["what_on", "is_on", "where"]) {
      expect(fx.cases.some((c) => c.meta.qtype === q)).toBe(true);
    }
    expect(fx.cases.some((c) => c.kind === "whatnow"
      && c.answer[0] === "cannot")).toBe(true);
    expect(fx.cases.some((c) => c.kind === "done" && c.meta.stack
      && c.answer[0] === "yes")).toBe(true);
    // where on an object: two words, `<colour> <shape>`
    expect(fx.cases.some((c) => c.meta.qtype === "where"
      && c.answer.length === 2)).toBe(true);
  });

  for (const kind of ["grounding", "whatnow", "done", "question"] as const) {
    it(`${kind}: the twin writes Python's trace and answer`, () => {
      const cs = fx.cases.filter((c) => c.kind === kind);
      expect(cs.length).toBeGreaterThan(20);
      for (const c of cs) {
        const f = facts[c.frame];
        const got = kind === "grounding" ? groundingSample(f, c.prompt)
          : kind === "whatnow" ? whatnowSample(f, c.prompt)
          : kind === "done" ? doneSample(f, c.prompt)
          : questionSample(f, c.prompt);
        const tag = `${fx.frames[c.frame].name}: ${c.prompt.join(" ")}`;
        expect(got, tag).not.toBeNull();
        expect(got?.answer, tag).toEqual(c.answer);
        expect(got?.trace ?? null, tag).toEqual(c.trace);
      }
    });
  }

  it("the honest check reads the words as the generator did", () => {
    for (const c of fx.cases.filter((x) => x.kind === "grounding")) {
      const g = truthGrounding(facts[c.frame], c.prompt);
      expect(g.kind, c.prompt.join(" ")).toBe(c.meta.gold);
      if (g.kind === "cannot") expect(g.reason).toBe(c.meta.refusal);
      if (g.kind === "pairs") {
        expect(g.pairs.flatMap((p, k) => k ? ["then", ...p] : p))
          .toEqual(c.answer);
      }
    }
  });
});

describe("decoding the answers (loop.py)", () => {
  it("grounding: pairs (stacks too), none, cannot", () => {
    for (const c of fx.cases.filter((x) => x.kind === "grounding")) {
      const g = classifyGrounding(c.answer);
      expect(g.kind).toBe(c.meta.gold);
      if (g.kind === "pairs") {
        for (const p of g.pairs) {
          const ids = pairIds(p);
          expect(ids[1]).toBe(c.meta.stack && ["red", "green", "blue",
            "pink"].includes(p[1]) ? 5 : ids[1]);
        }
      }
    }
    expect(pairIds(["green", "red"])).toEqual([1, 5]);
    expect(pairIds(["green", "pedestal"])).toEqual([1, 4]);
    expect(classifyGrounding(["green", "green"]).kind).toBe("malformed");
  });
  it("what now: a stack pair, done, none, cannot", () => {
    for (const c of fx.cases.filter((x) => x.kind === "whatnow")) {
      const w = classifyWhatnow(c.answer);
      const want = c.answer.length === 2 ? "pair" : c.answer[0];
      expect(w.kind).toBe(want);
    }
  });
  it("the refusal's reason is read from the trace", () => {
    const cs = fx.cases.filter((c) => c.answer[0] === "cannot");
    expect(cs.length).toBeGreaterThan(10);
    for (const c of cs) {
      const r = refusalOf(c.trace as string[]);
      expect(r, c.prompt.join(" ")).not.toBeNull();
      if (c.meta.refusal) expect(r?.reason).toBe(c.meta.refusal);
    }
    expect(refusalOf(["red", "block", "at", "3", "."])).toBeNull();
  });
});

describe("routing typed text", () => {
  it("stack instructions are instructions; is_on / what_on are questions; "
     + "`is <colour> on <colour>` is the done prompt", () => {
    for (const c of fx.cases) {
      const r = routeOf(c.prompt);
      if (c.kind === "grounding") expect(r).toBe("instruction");
      else if (c.kind === "whatnow") expect(r).toBe("unrouted");
      else expect(r).toBe("question");
      if (c.kind === "done") expect(questionForm(c.prompt)).toBe("done");
      if (c.meta.qtype === "is_on") expect(questionForm(c.prompt)).toBe("is_on");
      if (c.meta.qtype === "what_on") {
        expect(questionForm(c.prompt)).toBe("what_on");
      }
      if (c.kind === "question" && !["is_on", "what_on"].includes(
        c.meta.qtype as string)) expect(questionForm(c.prompt)).toBe("other");
    }
    expect(questionForm("is red on green".split(" "))).toBe("done");
    expect(questionForm("is the red ball on the green block".split(" ")))
      .toBe("is_on");
  });
});

describe.skipIf(LANG_GATE !== null)(gated("the shipped language model",
                                          LANG_GATE), () => {
  it("carries this vocabulary", () => {
    const m = JSON.parse(readFileSync("public/model/lang/manifest.json",
                                      "utf8"));
    expect(m.vocab).toEqual(fx.vocab);
  });
});
