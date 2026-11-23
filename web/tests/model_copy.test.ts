import { describe, expect, it } from "vitest";
import { LAB, fmtFrac } from "../app/content";
import {
  FORECAST, FORECAST_DIAGRAM, LIMITS, PARAM_TABLE, RECIPE, SECTIONS, policyParamsSum,
  resultsTable, SYSTEM, SYSTEM_DIAGRAM,
} from "../app/model/content";

describe("the /model write-up copy", () => {
  it("the policy parameter parts sum to the stated total", () => {
    expect(policyParamsSum).toBe(1_906_428);
    expect(RECIPE.policyParamsTotal).toBe(policyParamsSum);
    const rows = PARAM_TABLE.rows;
    const parts = rows.slice(0, -1).map((r) => Number(r[1].replace(/,/g, "")));
    expect(parts.reduce((a, b) => a + b, 0)).toBe(policyParamsSum);
    expect(rows[rows.length - 1][1]).toBe("1,906,428");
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
      ["787 of 850", "2,364 of 2,550"]);
    expect(cell("Object starts on the pedestal").slice(1)).toEqual(
      ["691 of 720", "2,092 of 2,160"]);
    expect(cell("Stacking, fresh scenes").slice(1)).toEqual(
      ["592 of 600", "1,782 of 1,800"]);
    expect(cell("Stacking, shoved mid-episode").slice(1)).toEqual(
      ["462 of 600", "1,472 of 1,800"]);
    expect(cell("Object starts on top of the other (unstacking)").slice(1))
      .toEqual(["1,053 of 1,080", "3,172 of 3,240"]);
    expect(cell("Whole system: typed instruction").slice(1)).toEqual(
      ["1,018 of 1,024", "3,054 of 3,072"]);
    expect(cell("Language layer: refuses what cannot be done")[1])
      .toBe("839 of 855");
    expect(cell("Whole system: two instructions in one sentence")[2])
      .toBe(fmtFrac(LAB.pooledTwo));
    expect(cell("Language layer: questions")[1]).toBe(fmtFrac(LAB.questionAcc));
    expect(cell("Language layer: “is it done?”")[1])
      .toBe(`${LAB.doneAcc} of 8,000 frames`);
    const labels = resultsTable().rows.map((r) => r[0]);
    expect(new Set(labels).size).toBe(labels.length);
    expect(labels).toHaveLength(26);
  });

  it("the limits quote the whole-system two-instruction figure", () => {
    expect(LIMITS[1]).toContain(fmtFrac(LAB.systemTwo));
  });

  it("the comparison runs' side with this recipe is this recipe's census", () => {
    const E = RECIPE.evidence;
    // the recipe with unstacking demonstrations at 100,000 steps is the
    // shipped recipe: its three seeds pooled are the results' pooled column
    expect(E.unstack.top.with).toEqual(LAB.pooledStackedStart);
    expect(E.unstack.stackShoved.with).toEqual(LAB.pooledStackDisturbed);
    expect(E.unstack.stack.with).toEqual(LAB.pooledStack);
    expect(E.longStage2.top.long).toEqual(LAB.pooledStackedStart);
    expect(E.longStage2.stackShoved.long).toEqual(LAB.pooledStackDisturbed);
    expect(E.longStage2.stack.long).toEqual(LAB.pooledStack);
    expect(E.longStage2.stackParked.long).toEqual(LAB.pooledStackParked);
    expect(E.longStage2.stackOnPed.long).toEqual(LAB.pooledStackOnPed);
    // the cost of the unstacking demonstrations is stated in the limits
    const cost = LIMITS.find((l) => l.includes("unstacking demonstrations"));
    expect(cost).toBeDefined();
    for (const k of ["stackShoved", "under", "shoved", "stack"] as const) {
      expect(cost).toContain(fmtFrac(E.unstack[k].without));
    }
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
    for (const kind of [t.disturbed, t.stacked, t.stackShoved]) {
      const runs = t.policies * kind.scenes;
      const net = (g: { gained: number; lost: number }) =>
        (100 * (g.gained - g.lost)) / runs;
      for (const g of [kind.learned, kind.sim]) {
        expect(net(g).toFixed(1)).toBe(g.points.toFixed(1));
      }
      expect(Math.round((100 * net(kind.learned)) / net(kind.sim)))
        .toBe(kind.sharePct);
    }
    expect(FORECAST.table.rows).toHaveLength(3);
    expect(FORECAST.table.rows[0][1]).toBe("+2.8 points (188 gained, 96 lost)");
    expect(FORECAST.table.rows[1][2]).toBe("+1.7 points (67 gained, 12 lost)");
    expect(FORECAST.table.rows[2][1]).toBe("+5.6 points (219 gained, 118 lost)");
  });

  it("the write-up names the one World model switch, not two", () => {
    const text = JSON.stringify([FORECAST.detail, FORECAST.browser, FORECAST.after]);
    expect(text).toContain("World model");
    expect(text).not.toMatch(/Show forecast|Look ahead|either switch/);
    expect(FORECAST.after).toContain("gained 62 and lost 47");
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
