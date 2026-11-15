import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Episode } from "../lib/episode";
import { downsampleToObs, drawSceneHi, sceneTiles } from "../lib/raster";
import { sceneOf } from "./helpers";

const fx = JSON.parse(readFileSync("fixtures/frames4.json", "utf8"));

const diffCount = (a: Uint8Array, b: Uint8Array) => {
  let d = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++;
  return d;
};

describe("rasterizer, world v5 palette (byte-exact obs)", () => {
  it("t=0 frames via Episode.renderHi, every object and tile colour",
     async () => {
    const rows = fx.filter((r: { t: number }) => r.t === 0);
    expect(rows.length).toBeGreaterThanOrEqual(9);
    const obj = new Set<number>();
    const tile = new Set<number>();
    for (const row of rows) {
      const s = await sceneOf(row);
      s.objects.forEach((o) => obj.add(o.colorIdx));
      s.tileColors.forEach((c) => tile.add(c));
      const obs = downsampleToObs(new Episode(s).renderHi());
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      expect(obs.length).toBe(golden.length);
      expect(diffCount(obs, golden)).toBe(0);
    }
    expect([...obj].sort()).toEqual([0, 1, 2, 3]);    // pink is 3
    expect([...tile].sort()).toEqual([0, 1, 2, 3]);   // cyan 2, brown 3
  });

  it("mid-episode frames (gripper closed, objects lifted or on the pedestal)",
     async () => {
    const rows = fx.filter((r: { t: number }) => r.t > 0);
    expect(rows.length).toBeGreaterThanOrEqual(6);
    expect(rows.some((r: { state: { grip: boolean } }) => r.state.grip))
      .toBe(true);
    for (const row of rows) {
      const s = await sceneOf(row);
      const st = row.state;
      const img = drawSceneHi(st.eff_x, st.eff_z, st.grip,
        s.objects.map((o, i) => ({ shape: o.shape, colorIdx: o.colorIdx,
          x: st.bodies[i][0], z: st.bodies[i][1], angle: 0 })),
        s.pedX, sceneTiles(s));
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      expect(diffCount(downsampleToObs(img), golden)).toBe(0);
    }
  });
});
