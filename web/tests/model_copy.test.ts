import { describe, expect, it } from "vitest";
import { LAB, fmtFrac } from "../app/content";
import {
  LIMITS, PARAM_TABLE, RECIPE, SECTIONS, policyParamsSum, resultsTable,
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
    expect(cell("Whole system: two instructions in one sentence")[2])
      .toBe(fmtFrac(LAB.pooledTwo));
    expect(cell("Language layer: questions")[1]).toBe(fmtFrac(LAB.questionAcc));
    expect(cell("Language layer: “is it done?”")[1])
      .toBe(`${LAB.doneAcc} of 8,000 frames`);
    expect(resultsTable().rows).toHaveLength(12);
  });

  it("the limits quote the whole-system two-instruction figure", () => {
    expect(LIMITS[1]).toContain(fmtFrac(LAB.systemTwo));
  });

  it("has the eight sections with unique ids", () => {
    expect(SECTIONS).toHaveLength(8);
    expect(new Set(SECTIONS.map((s) => s.id)).size).toBe(8);
  });
});
