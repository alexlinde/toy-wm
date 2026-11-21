import { describe, expect, it } from "vitest";
import { LAB, fmtFrac } from "../app/content";
import {
  FORECAST, FORECAST_DIAGRAM, LIMITS, PARAM_TABLE, RECIPE, SECTIONS, policyParamsSum,
  resultsTable, SYSTEM, SYSTEM_DIAGRAM,
} from "../app/model/content";

describe("the /model write-up copy", () => {
  it("the policy parameter parts sum to the stated total", () => {
    expect(policyParamsSum).toBe(1_906_396);
    expect(RECIPE.policyParamsTotal).toBe(policyParamsSum);
    const rows = PARAM_TABLE.rows;
    const parts = rows.slice(0, -1).map((r) => Number(r[1].replace(/,/g, "")));
    expect(parts.reduce((a, b) => a + b, 0)).toBe(policyParamsSum);
    expect(rows[rows.length - 1][1]).toBe("1,906,396");
  });

  it("the results rows are the LAB values, formatted", () => {
    const rows = new Map(resultsTable().rows.map((r) => [r[0], r]));
    const cell = (test: string) => rows.get(test) as string[];
    expect(cell("Trained instructions, fresh scenes").slice(1)).toEqual(
      [fmtFrac(LAB.singleTrained), fmtFrac(LAB.pooledTrained)]);
    expect(cell("Near-miss starts").slice(1)).toEqual(
      [fmtFrac(LAB.nearMissTrained), fmtFrac(LAB.pooledNearMiss)]);
    expect(cell("Never-demonstrated blue → pedestal").slice(1)).toEqual(
      [fmtFrac(LAB.neverBluePed), fmtFrac(LAB.pooledNeverBluePed)]);
    expect(cell("Shoved mid-episode").slice(1)).toEqual(
      [fmtFrac(LAB.disturbedTrained), ""]);
    expect(cell("Object starts on the pedestal").slice(1)).toEqual(
      ["689 of 720", "2,071 of 2,160"]);
    expect(cell("Whole system: two instructions in one sentence")[2])
      .toBe(fmtFrac(LAB.pooledTwo));
    expect(cell("Language layer: questions")[1]).toBe(fmtFrac(LAB.questionAcc));
    expect(cell("Language layer: “is it done?”")[1])
      .toBe(`${LAB.doneAcc} of 8,000 frames`);
    expect(resultsTable().rows).toHaveLength(13);
  });

  it("the limits quote the whole-system two-instruction figure", () => {
    expect(LIMITS[1]).toContain(fmtFrac(LAB.systemTwo));
  });

  it("has the nine sections with unique ids", () => {
    expect(SECTIONS).toHaveLength(9);
    expect(new Set(SECTIONS.map((s) => s.id)).size).toBe(9);
    const ids = SECTIONS.map((s) => s.id);
    expect(ids.indexOf("forecast")).toBe(ids.indexOf("language") + 1);
    expect(ids.indexOf("measured")).toBe(ids.indexOf("forecast") + 1);
  });

  it("the look-ahead figures agree with their gained and lost counts", () => {
    const t = RECIPE.forecast.test;
    expect(t.runsPerRow).toBe(t.policies * t.scenes);
    const net = (g: { gained: number; lost: number }) =>
      (100 * (g.gained - g.lost)) / t.runsPerRow;
    for (const kind of [t.disturbed, t.stacked]) {
      for (const g of [kind.learned, kind.sim]) {
        expect(net(g).toFixed(1)).toBe(g.points.toFixed(1));
      }
      expect(Math.round((100 * net(kind.learned)) / net(kind.sim)))
        .toBe(kind.sharePct);
    }
    for (const g of [t.pageCopy.disturbed, t.pageCopy.stacked]) {
      expect(net(g).toFixed(1)).toBe(g.points.toFixed(1));
    }
    expect(FORECAST.table.rows[0][1]).toBe("+1.4 points (151 gained, 105 lost)");
    expect(FORECAST.table.rows[1][2]).toBe("+9.5 points (388 gained, 81 lost)");
  });

  it("the write-up names the one World model switch, not two", () => {
    const text = JSON.stringify([FORECAST.detail, FORECAST.browser, FORECAST.after]);
    expect(text).toContain("World model");
    expect(text).not.toMatch(/Show forecast|Look ahead|either switch/);
    expect(FORECAST.after).toContain("gained 44 and lost 40");
  });

  it("the figures' labels carry the RECIPE numbers", () => {
    const F = RECIPE.forecast;
    const sys = SYSTEM_DIAGRAM;
    expect(sys.plans.join(" ")).toContain(`${F.plans} candidate`);
    expect(sys.chosen.join(" ")).toContain(`${RECIPE.denoiser.executed} actions`);
    expect(sys.predictor.join(" ")).toContain(`${(F.params / 1e6).toFixed(1)} M parameters`);
    expect(`${SYSTEM.paragraphs.join(" ")} ${SYSTEM.alt}`)
      .toContain(`${F.plans} candidate plans`);
    const fd = FORECAST_DIAGRAM;
    expect(fd.tokens.join(" ")).toContain(`${F.entities} entity tokens`);
    expect(fd.tokens.join(" ")).toContain(`${F.colours} colours`);
    expect(fd.dynamics.join(" ")).toContain(`${F.rounds} rounds`);
    expect(fd.repeat.join(" ")).toContain(`${RECIPE.denoiser.executed} times`);
    expect(fd.forecast.join(" ")).toContain(`${RECIPE.denoiser.executed} steps`);
    expect(fd.alt).toContain("six entity tokens");
    expect(fd.alt).toContain("two rounds");
    expect(fd.alt).toContain(`repeated ${RECIPE.denoiser.executed} times`);
  });
});
