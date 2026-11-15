import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Tokenizer, routeOf } from "../lib/lang";
import { exampleChips, factsOf, parseClauses, truthPairs } from "../lib/phrases";
import { generateScene4 } from "../lib/scenes4";
import {
  DEFAULT_CFG, cfgFromQuery, makeScene, queryFromCfg, seedPathFor, wordsOf,
} from "../app/tasks";
import { EXAMPLE } from "../app/content";

const cfg = (q: string) => cfgFromQuery(new URLSearchParams(q));
const tok = new Tokenizer(
  JSON.parse(readFileSync("fixtures/lang_io.json", "utf8")).vocab);

describe("viewer task state", () => {
  it("no seed (or a retired link without one) opens the example", () => {
    for (const q of ["", "task=commanded2&obj=1&goal=ped", "say=hello"]) {
      expect(cfg(q)).toEqual(DEFAULT_CFG);
    }
  });

  it("deep links carry the typed text and round-trip", () => {
    for (const c of [
      { seed: "7", say: "put the red one on the cyan tile", nearMiss: true },
      { seed: "9", say: "where is the green ball", nearMiss: false },
      { seed: "9", say: null, nearMiss: false }]) {
      const q = queryFromCfg(c);
      expect(cfg(q)).toEqual(c);
      expect(queryFromCfg(cfg(q))).toBe(q);
    }
    expect(cfg("seed=7&say=%20Put%20the%20RED%20one%20")).toEqual(
      { seed: "7", say: "Put the RED one", nearMiss: false });
  });

  it("the retired obj/dest parameters are ignored", () => {
    expect(cfg("seed=7&obj=red&dest=cyan")).toEqual(
      { seed: "7", say: null, nearMiss: false });
  });

  it("typed text -> words: preprocess_text, a final '.' dropped", () => {
    expect(wordsOf("Put the red ball on the CYAN tile.")).toEqual(
      ["put", "the", "red", "ball", "on", "the", "cyan", "tile"]);
    expect(wordsOf("Where is the red ball?")).toEqual(
      ["where", "is", "the", "red", "ball"]);
    expect(wordsOf("   ")).toEqual([]);
  });

  it("the example: its words mean pink -> cyan in its scene", async () => {
    expect(DEFAULT_CFG.say).toBe(EXAMPLE.say);
    const made = await makeScene(DEFAULT_CFG);
    expect(made.truth).toEqual([["pink", "cyan"]]);
    expect(made.nearMissUnavailable).toBe(false);
  });

  it("near-miss: honoured for an instruction the page can read, else "
     + "reported", async () => {
    let honoured = 0;
    for (let i = 0; i < 12; i++) {
      const seed = String(i);
      const s = await generateScene4(seedPathFor(seed));
      const chip = exampleChips(s).find((c) => c.kind === "instruction");
      const made = await makeScene({ seed, say: chip?.text ?? null,
                                     nearMiss: true });
      if (!made.nearMissUnavailable) {
        honoured++;
        expect(made.scene.sceneId).toContain("_rec");
      }
      const q = await makeScene({ seed, say: "what is the robot holding",
                                  nearMiss: true });
      expect(q.nearMissUnavailable).toBe(true);
      expect(q.scene.sceneId).not.toContain("_rec");
    }
    expect(honoured).toBeGreaterThan(0);
  });
});

describe("example chips (tasks.py templates)", () => {
  it("every chip is in the vocabulary, routes, and instructions resolve "
     + "in their scene", async () => {
    for (let i = 0; i < 40; i++) {
      const s = await generateScene4(seedPathFor(String(i)));
      const chips = exampleChips(s);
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
