import { describe, expect, it } from "vitest";
import { GOALS4, INSTRUCTIONS4X2, Pair } from "../lib/scenes4";
import {
  DEFAULT_CFG, cfgFromQuery, editDouble, makeScene, queryFromCfg,
  validDouble,
} from "../app/tasks";

const legal = new Set(INSTRUCTIONS4X2.map((c) => JSON.stringify(c)));

describe("viewer task state", () => {
  it("retired or unknown task ids open the default example", () => {
    for (const t of ["push", "push_push", "pick_place", "nonsense", ""]) {
      expect(cfgFromQuery(new URLSearchParams(`task=${t}&seed=5&band=B`)))
        .toEqual(DEFAULT_CFG);
    }
  });

  it("deep links round-trip for both tasks", () => {
    for (const q of ["task=commanded&seed=7&obj=1&goal=tile_b&nm=1",
                     "task=commanded&seed=7&obj=0&goal=ped",
                     "task=commanded2&seed=9&obj=1&goal=ped&obj2=0&goal2=tile_b"]) {
      expect(queryFromCfg(cfgFromQuery(new URLSearchParams(q)))).toBe(q);
    }
  });

  it("an illegal two-instruction link falls back to the example pairs", () => {
    const c = cfgFromQuery(new URLSearchParams(
      "task=commanded2&seed=9&obj=1&goal=ped&obj2=1&goal2=tile_b"));
    expect(c.seed).toBe("9");
    expect(c.double).toEqual(DEFAULT_CFG.double);
  });

  it("editing a row always leaves one of the lab's 12 ordered cells", () => {
    let seen = 0;
    for (const start of INSTRUCTIONS4X2) {
      for (const k of [0, 1]) {
        for (const o of [0, 1]) {
          const d = editDouble(start, k, { obj: o });
          expect(legal.has(JSON.stringify(d))).toBe(true);
          expect(d[k][0]).toBe(o);
          seen++;
        }
        for (const g of GOALS4) {
          const d = editDouble(start, k, { goal: g });
          expect(legal.has(JSON.stringify(d))).toBe(true);
          expect(d[k][1]).toBe(g);
          seen++;
        }
      }
    }
    expect(seen).toBe(12 * 2 * 5);
    expect(validDouble(DEFAULT_CFG.double as Pair[])).toBe(true);
  });

  it("the default example is two instructions on trained pairings", async () => {
    expect(DEFAULT_CFG.task).toBe("commanded2");
    expect(DEFAULT_CFG.double.some(([o, g]) => o === 1 && g === "tile_b"))
      .toBe(false);
    const made = await makeScene(DEFAULT_CFG);
    expect(made.scene.pairs).toEqual(DEFAULT_CFG.double);
  });
});
