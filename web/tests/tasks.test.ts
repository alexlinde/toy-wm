import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { World } from "../lib/episode";
import { frameFacts } from "../lib/facts";
import { questionSample } from "../lib/grammar";
import { Tokenizer, questionForm, routeOf } from "../lib/lang";
import { trackerForPairs } from "../lib/loop";
import {
  exampleChips, factsOf, parseClauses, slotsOf, truthPairs,
} from "../lib/phrases";
import { C, restZ } from "../lib/scenes";
import { OBJ_COLOR_NAMES, generateScene4 } from "../lib/scenes4";
import {
  DEFAULT_CFG, chipsNow, cfgFromQuery, makeScene, meantNow, queryFromCfg,
  seedPathFor, wordsOf,
} from "../app/tasks";
import { EXAMPLE } from "../app/content";

const cfg = (q: string) => cfgFromQuery(new URLSearchParams(q));
const tok = new Tokenizer(
  JSON.parse(readFileSync("fixtures/lang_grammar.json", "utf8")).vocab);

describe("viewer task state", () => {
  it("no seed (or a retired link without one) opens the example", () => {
    for (const q of ["", "task=commanded2&obj=1&goal=ped", "say=hello",
                     "nm=1&say=hello"]) {
      expect(cfg(q)).toEqual(DEFAULT_CFG);
    }
  });

  it("deep links carry the conversation in order and round-trip", () => {
    for (const c of [
      { seed: "7", says: ["put the red one on the cyan tile"] },
      { seed: "9", says: ["where is the green ball"] },
      { seed: "9", says: [] },
      { seed: "3", says: ["put the red one on the cyan tile",
                          "where is the red ball",
                          "place the green ball on the pedestal",
                          "where is the red ball"] }]) {
      const q = queryFromCfg(c);
      expect(cfg(q)).toEqual(c);
      expect(queryFromCfg(cfg(q))).toBe(q);
    }
    expect(queryFromCfg({ seed: "3", says: ["a b", "c?"] }))
      .toBe("seed=3&say=a+b&say=c%3F");
  });

  it("a single say still works; blank ones are dropped", () => {
    expect(cfg("seed=7&say=%20Put%20the%20RED%20one%20")).toEqual(
      { seed: "7", says: ["Put the RED one"] });
    expect(cfg("seed=7&say=one&say=%20&say=&say=two")).toEqual(
      { seed: "7", says: ["one", "two"] });
  });

  it("the retired obj/dest/nm parameters are ignored", () => {
    expect(cfg("seed=7&obj=red&dest=cyan")).toEqual({ seed: "7", says: [] });
    expect(cfg("seed=7&say=hi&nm=1")).toEqual({ seed: "7", says: ["hi"] });
    expect(queryFromCfg(cfg("seed=7&say=hi&nm=1"))).toBe("seed=7&say=hi");
  });

  it("typed text -> words: preprocess_text, a final '.' dropped", () => {
    expect(wordsOf("Put the red ball on the CYAN tile.")).toEqual(
      ["put", "the", "red", "ball", "on", "the", "cyan", "tile"]);
    expect(wordsOf("Where is the red ball?")).toEqual(
      ["where", "is", "the", "red", "ball"]);
    expect(wordsOf("   ")).toEqual([]);
  });

  it("the example: its words mean pink -> cyan in its scene", async () => {
    expect(DEFAULT_CFG.says).toEqual([EXAMPLE.say]);
    const scene = await makeScene(DEFAULT_CFG.seed);
    expect(meantNow(scene, new World(scene).engine,
                    wordsOf(EXAMPLE.say))).toEqual([["pink", "cyan"]]);
  });

  it("words are read on the world as it is now, not the start", async () => {
    const s = await generateScene4(seedPathFor("35"));
    const w = new World(s);
    const xs = w.engine.bodies.map((b) => b.x);
    const left = xs[0] < xs[1] ? 0 : 1;
    const name = (i: number) => factsOf(s, null).objects[i].colour;
    const words = wordsOf("put the left one on the pedestal");
    expect(meantNow(s, w.engine, words)?.[0][0]).toBe(name(left));
    // swap the two objects' places: "the left one" is now the other
    w.engine.bodies[0].x = xs[1];
    w.engine.bodies[1].x = xs[0];
    expect(meantNow(s, w.engine, words)?.[0][0]).toBe(name(1 - left));
  });
});

describe("example chips (tasks.py templates)", () => {
  it("every chip is in the vocabulary, routes, and instructions resolve "
     + "in their scene", async () => {
    for (let i = 0; i < 40; i++) {
      const s = await generateScene4(seedPathFor(String(i)));
      const chips = exampleChips(s, null);
      const f = factsOf(s, null);
      const n = (k: string) => chips.filter((c) => c.kind === k).length;
      expect(n("instruction")).toBeGreaterThanOrEqual(3);
      expect(n("two")).toBeGreaterThanOrEqual(1);
      expect(n("question")).toBe(3);
      expect(new Set(chips.map((c) => c.text)).size).toBe(chips.length);
      for (const c of chips) {
        const w = wordsOf(c.text);
        expect(tok.tokenize(w.join(" ")).unknown).toEqual([]);
        if (c.kind === "question") {
          expect(routeOf(w)).toBe("question");
          continue;
        }
        expect(routeOf(w)).toBe("instruction");
        const cls = parseClauses(w);
        expect(cls).not.toBeNull();
        const tp = truthPairs(f, w);
        expect(tp, c.text).not.toBeNull();
        expect(tp?.length).toBe(c.kind === "two" ? 2 : 1);
        if (tp && tp.length === 2) {
          expect(tp[0][0]).not.toBe(tp[1][0]);
          expect(tp[0][1]).not.toBe(tp[1][1]);
        }
      }
    }
  });
});

describe("stack chips (R9 #44)", () => {
  it("a scene with a legal stack offers one stack, one two-step that ends "
     + "in it, and the new question forms; a scene without offers none",
     async () => {
    let withStack = 0, without = 0;
    for (let i = 0; i < 40; i++) {
      const s = await generateScene4(seedPathFor(String(i)));
      const w = new World(s);
      const chips = exampleChips(s, null);
      const f = factsOf(s, null);
      const ff = frameFacts(s, w.engine.bodies.map((b) => [b.x, b.z]),
                            [w.engine.effX, w.engine.effZ], false, -1);
      const legal = s.objects.some((o) => o.shape === "block");
      const stacks = chips.filter((c) => c.kind !== "question").map((c) =>
        truthPairs(f, wordsOf(c.text)) as [string, string][])
        .filter((tp) => tp.some((p) => OBJ_COLOR_NAMES.includes(
          p[1] as typeof OBJ_COLOR_NAMES[number])));
      if (!legal) {
        without++;
        expect(stacks).toEqual([]);
      } else {
        withStack++;
        expect(stacks.length).toBe(2);
        const [one, two] = stacks;
        expect(one.length).toBe(1);
        expect(two.length).toBe(2);
        // A on a tile, then B on A
        expect(factsOf(s, null).tiles.map((t) => t.colour))
          .toContain(two[0][1]);
        expect(two[1][1]).toBe(two[0][0]);
        expect(one[0]).toEqual(two[1]);
        for (const tp of stacks) {
          const tr = trackerForPairs(s, tp);
          expect(tr, JSON.stringify(tp)).not.toBeNull();
        }
      }
      expect(chips.filter((c) => c.kind === "instruction").length).toBe(4);
      expect(chips.filter((c) => c.kind === "two").length).toBeLessThanOrEqual(2);
      const qs = chips.filter((c) => c.kind === "question");
      expect(qs.map((c) => questionForm(wordsOf(c.text))))
        .toEqual(["other", "what_on", "is_on"]);
      for (const q of qs) {
        expect(questionSample(ff, wordsOf(q.text)), q.text).not.toBeNull();
      }
    }
    expect(withStack).toBeGreaterThan(5);
    expect(without).toBeGreaterThan(2);
  });

  it("after a stack, the chip asks what is on the base, and the stack "
     + "chip is dropped", async () => {
    let n = 0;
    for (let i = 0; i < 20 && n < 3; i++) {
      const s = await generateScene4(seedPathFor(String(i)));
      const w = new World(s);
      const st = exampleChips(s, null).find((c) => c.kind === "instruction"
        && /block$/.test(c.text) && c.text.startsWith("put the")
        && c.text.split(" ").length === 8);
      if (!st) continue;
      const tp = meantNow(s, w.engine, wordsOf(st.text)) as [string, string][];
      const ti = s.objects.findIndex((o) => OBJ_COLOR_NAMES[o.colorIdx] === tp[0][0]);
      const bi = 1 - ti;
      const b = w.engine.bodies[bi], t = w.engine.bodies[ti];
      t.x = b.x + 1;
      t.z = b.z + b.half + t.half;
      for (let k = 0; k < 40; k++) w.step([0, 0, 0]);
      const now = chipsNow(s, w.engine);
      expect(now.some((c) => c.text === st.text)).toBe(false);
      expect(now.find((c) => c.kind === "question" && c.text.startsWith(
        "what is on"))?.text).toBe(`what is on the ${tp[0][1]} block`);
      n++;
    }
    expect(n).toBe(3);
  });
});

describe("chips for the world as it is now", () => {
  it("follow the objects and drop instructions already met", async () => {
    let dropped = 0;
    for (let i = 0; i < 20; i++) {
      const s = await generateScene4(seedPathFor(String(i)));
      const w = new World(s);
      const start = chipsNow(s, w.engine);
      expect(start).toEqual(exampleChips(s, null));
      // put the first instruction chip's object on its destination, at rest
      const first = start.find((c) => c.kind === "instruction");
      const meant = first ? meantNow(s, w.engine, wordsOf(first.text)) : null;
      if (!first || !meant || meant[0][1] === "pedestal") continue;
      const slot = (slotsOf(s, meant[0]) as { objSlot: number }).objSlot;
      const tile = factsOf(s, null).tiles.find((t) => t.colour === meant[0][1]);
      const b = w.engine.bodies[slot];
      const other = w.engine.bodies[1 - slot];
      if (!tile || Math.abs(other.x - tile.x) < b.half + other.half + 1) {
        continue;
      }
      b.x = tile.x;
      b.z = restZ(b.shape);
      b.vx = 0;
      b.vz = 0;
      expect(Math.abs(b.x - tile.x)).toBeLessThanOrEqual(C.tolSuccess);
      const now = chipsNow(s, w.engine);
      // the chip is gone or (positions moved) reads differently now
      const still = now.find((c) => c.text === first.text);
      if (still) {
        expect(meantNow(s, w.engine, wordsOf(still.text))).not.toEqual(meant);
      } else dropped++;
      for (const c of now) {
        expect(tok.tokenize(wordsOf(c.text).join(" ")).unknown).toEqual([]);
      }
    }
    expect(dropped).toBeGreaterThan(0);
  });
});
