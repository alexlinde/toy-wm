import { describe, expect, it } from "vitest";
import {
  DEST_PED, OBJ_COLOR_NAMES, TILE_COLOR_NAMES, generateScene4,
} from "../lib/scenes4";
import {
  Cfg, DEFAULT_CFG, DEST_URL_NAMES, cfgFromQuery, destChoices, makeScene,
  namesOf, queryFromCfg, resolve, seedPathFor,
} from "../app/tasks";

const cfg = (q: string) => cfgFromQuery(new URLSearchParams(q));

describe("viewer task state", () => {
  it("no seed (or a retired link without one) opens the example", () => {
    for (const q of ["", "task=commanded2&obj=1&goal=ped", "obj=red"]) {
      expect(cfg(q)).toEqual(DEFAULT_CFG);
    }
  });

  it("deep links name colours and round-trip", () => {
    for (const q of ["seed=7&obj=red&dest=cyan&nm=1",
                     "seed=7&obj=pink&dest=pedestal",
                     "seed=9&obj=green"]) {
      expect(queryFromCfg(cfg(q))).toBe(q);
    }
    expect(cfg("seed=7&obj=Red&dest=CYAN"))
      .toEqual({ seed: "7", obj: "red", dest: "cyan", nearMiss: false });
  });

  it("the example opens on colours its scene contains, honoured", async () => {
    const made = await makeScene(DEFAULT_CFG);
    expect(made.missingObj).toBeNull();
    expect(made.missingDest).toBeNull();
    expect(namesOf(made.scene)).toEqual(
      { obj: DEFAULT_CFG.obj, dest: DEFAULT_CFG.dest });
    expect(made.scene.heldout).toBe(false);
  });

  it("every colour present in the scene is honoured", async () => {
    const seed = "7";
    const s = await generateScene4(seedPathFor(seed));
    for (const o of s.objects) {
      for (const d of destChoices(s)) {
        const c: Cfg = { seed, obj: OBJ_COLOR_NAMES[o.colorIdx],
                         dest: DEST_URL_NAMES[d], nearMiss: false };
        const made = await makeScene(c);
        expect(namesOf(made.scene)).toEqual({ obj: c.obj, dest: c.dest });
        expect(made.missingObj).toBeNull();
        expect(made.missingDest).toBeNull();
        expect(made.scene.pair).toEqual([o.colorIdx, d]);
      }
    }
  });

  it("a colour absent from the scene falls back VISIBLY", async () => {
    const seed = "7";
    const s = await generateScene4(seedPathFor(seed));
    const absentObj = OBJ_COLOR_NAMES.find(
      (_, i) => !s.objects.some((o) => o.colorIdx === i)) as string;
    const absentTile = TILE_COLOR_NAMES.find(
      (_, i) => !s.tileColors.includes(i)) as string;
    const made = await makeScene({ seed, obj: absentObj, dest: absentTile,
                                   nearMiss: false });
    expect(made.missingObj).toBe(absentObj);
    expect(made.missingDest).toBe(absentTile);
    expect(made.scene.objSlot).toBe(0);
    expect(made.scene.goalSlot).toBe("tile_a");
    // not a colour at all: same, reported as asked
    const r = resolve(s, { seed, obj: "purple", dest: "moon",
                           nearMiss: false });
    expect([r.missingObj, r.missingDest]).toEqual(["purple", "moon"]);
    // nothing asked: fallback, nothing to report
    const n = resolve(s, { seed, obj: null, dest: null, nearMiss: false });
    expect([n.objSlot, n.goalSlot, n.missingObj, n.missingDest])
      .toEqual([0, "tile_a", null, null]);
  });

  it("destination choices: the two tiles and the pedestal, left to right",
     async () => {
    const s = await generateScene4(seedPathFor("7"));
    const d = destChoices(s);
    expect([...d].sort()).toEqual(
      [...s.tileColors, DEST_PED].sort());
  });

  it("near-miss request: honoured or reported as unavailable", async () => {
    let honoured = 0, unavailable = 0;
    for (let i = 0; i < 12; i++) {
      const made = await makeScene({ seed: String(i), obj: null, dest: null,
                                     nearMiss: true });
      if (made.nearMissUnavailable) {
        unavailable++;
        expect(made.scene.sceneId).not.toContain("_rec");
      } else {
        honoured++;
        expect(made.scene.sceneId).toContain("_rec__");
      }
    }
    expect(honoured).toBeGreaterThan(0);
    expect(honoured + unavailable).toBe(12);
  });
});
