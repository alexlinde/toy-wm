import { describe, expect, it } from "vitest";
import * as content from "../app/model/content";
import { GLOSSARY, pieces, plain } from "../app/model/glossary";

/** Every string of the page's copy, in no particular order. */
function strings(v: unknown): string[] {
  if (typeof v === "string") return [v];
  if (Array.isArray(v)) return v.flatMap(strings);
  if (v && typeof v === "object") return Object.values(v).flatMap(strings);
  return [];
}
const copy = strings({ ...content, results: content.resultsTable() });

describe("the /model page's explanations", () => {
  it("marks every entry exactly once in the copy", () => {
    const used = copy.flatMap(pieces).flatMap((p) => p.term ?? []);
    expect([...used].sort()).toEqual(Object.keys(GLOSSARY).sort());
  });

  it("leaves no broken marks, and none where they would show", () => {
    for (const s of copy) expect(plain(s)).not.toMatch(/\[\[|\]\]/);
    // drawn or read aloud as plain text, never through Rich
    for (const s of strings([
      content.PAGE, content.SECTIONS, content.SYSTEM_DIAGRAM,
      content.POLICY_DIAGRAM, content.FORECAST_DIAGRAM, content.POLICY.alt,
      content.POLICY.figCaption, content.SYSTEM.alt, content.LIMITS,
      content.SYSTEM.figCaption, content.MEASURED_DETAIL,
      content.POLICY.subsections.map((x) => x.title),
      content.FORECAST.after, content.FORECAST.browser,
      content.FORECAST.detail.map((x) => x.lead),
      content.BROWSER.paragraphs, content.TRAINING.stageTable.caption,
      content.TRAINING.stageTable.head,
      content.TRAINING.stageTable.rows.map((r) => r.slice(1)),
      content.LANGUAGE.taskTable.rows.map((r) => r.slice(1)),
    ])) expect(s).not.toContain("[[");
  });

  it("every entry is complete and links out over https", () => {
    for (const [id, e] of Object.entries(GLOSSARY)) {
      expect(id).toMatch(/^[a-z]+$/);
      for (const t of [e.title, e.what, e.here, e.link.label]) {
        expect(t.length).toBeGreaterThan(3);
        expect(t).not.toMatch(/undefined|NaN/);
      }
      expect(e.link.href).toMatch(/^https:\/\//);
      expect(e.what.length + e.here.length).toBeLessThan(620);
    }
    const links = Object.values(GLOSSARY).map((e) => e.link.href);
    expect(new Set(links).size).toBe(links.length);
  });

  it("splits a text into words and terms, and refuses an unknown term", () => {
    expect(pieces("a [[film|FiLM layer]].")).toEqual([
      { text: "a " }, { text: "FiLM layer", term: "film" }, { text: "." }]);
    expect(plain("a [[film|FiLM layer]].")).toBe("a FiLM layer.");
    expect(() => pieces("[[nope|x]]")).toThrow("nope");
  });
});
