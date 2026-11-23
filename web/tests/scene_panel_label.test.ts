import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import ScenePanel from "../app/components/ScenePanel";
import { UI } from "../app/content";

const props = (wmLine: string | null) => ({
  label: "scene", help: "h", paused: false, wmLine, announce: "",
  progress: null, onRetry: () => {}, canvasProps: {}, canvasRef: { current: null },
  panel: { phase: "running", t: 3, tMax: 150 },
}) as never;

describe("the live line under the scene is labelled as the world model's", () => {
  it("renders the tag before the line, in the same paragraph", () => {
    const line = UI.worldModelLive(8, 2, 2.14, 2, null);
    const html = renderToStaticMarkup(createElement(ScenePanel, props(line)));
    const m = html.match(/<p class="[^"]*"><span class="[^"]*">([^<]*)<\/span>([^<]*)<\/p>/);
    expect(m).not.toBeNull();
    expect(m![1]).toBe("World model");
    expect(m![2]).toBe("8 plans · chose plan 3 · predicted 2.1 units from the cyan tile");
  });

  it("renders neither tag nor line when there is no line", () => {
    const html = renderToStaticMarkup(createElement(ScenePanel, props(null)));
    expect(html).not.toContain("plans");
    expect(html).not.toContain(">World model<");
  });
});
