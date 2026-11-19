import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { World } from "../lib/episode";
import { Tokenizer, routeOf } from "../lib/lang";
import {
  exampleChips, factsOf, parseClauses, slotsOf, truthPairs,
} from "../lib/phrases";
import { C, restZ } from "../lib/scenes";
import { generateScene4 } from "../lib/scenes4";
import {
  DEFAULT_CFG, chipsNow, cfgFromQuery, makeScene, meantNow, queryFromCfg,
  seedPathFor, wordsOf,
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

  it("deep links carry the conversation in order and round-trip", () => {
    for (const c of [
      { seed: "7", says: ["put the red one on the cyan tile"], nearMiss: true },
      { seed: "9", says: ["where is the green ball"], nearMiss: false },
      { seed: "9", says: [], nearMiss: false },
      { seed: "3", says: ["put the red one on the cyan tile",
                          "where is the red ball",
                          "place the green ball on the pedestal",
                          "where is the red ball"], nearMiss: false }]) {
      const q = queryFromCfg(c);
      expect(cfg(q)).toEqual(c);
      expect(queryFromCfg(cfg(q))).toBe(q);
    }
    expect(queryFromCfg({ seed: "3", says: ["a b", "c?"], nearMiss: false }))
      .toBe("seed=3&say=a+b&say=c%3F");
  });

  it("a single say still works; blank ones are dropped", () => {
    expect(cfg("seed=7&say=%20Put%20the%20RED%20one%20")).toEqual(
      { seed: "7", says: ["Put the RED one"], nearMiss: false });
    expect(cfg("seed=7&say=one&say=%20&say=&say=two")).toEqual(
      { seed: "7", says: ["one", "two"], nearMiss: false });
  });

  it("the retired obj/dest parameters are ignored", () => {
    expect(cfg("seed=7&obj=red&dest=cyan")).toEqual(
      { seed: "7", says: [], nearMiss: false });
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
    const made = await makeScene(DEFAULT_CFG);
    expect(meantNow(made.scene, new World(made.scene).engine,
                    wordsOf(EXAMPLE.say))).toEqual([["pink", "cyan"]]);
    expect(made.nearMissUnavailable).toBe(false);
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

  it("near-miss: honoured for an instruction the page can read, else "
     + "reported", async () => {
    let honoured = 0;
    for (let i = 0; i < 12; i++) {
      const seed = String(i);
      const s = await generateScene4(seedPathFor(seed));
      const chip = exampleChips(s, null).find((c) => c.kind === "instruction");
      const made = await makeScene({ seed, says: chip ? [chip.text] : [],
                                     nearMiss: true });
      if (!made.nearMissUnavailable) {
        honoured++;
        expect(made.scene.sceneId).toContain("_rec");
      }
      const q = await makeScene({ seed, says: ["what is the robot holding",
                                               chip?.text ?? ""],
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
