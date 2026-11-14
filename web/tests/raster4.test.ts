import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Episode } from "../lib/episode";
import { downsampleToObs, drawScene256 } from "../lib/raster";
import { TILE_COLOR_A, TILE_COLOR_B } from "../lib/scenes";
import { sceneOf } from "./helpers";

const fx = JSON.parse(readFileSync("fixtures/frames4.json", "utf8"));

const diffCount = (a: Uint8Array, b: Uint8Array) => {
  let d = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++;
  return d;
};

describe("marker-free rasterizer (byte-exact obs)", () => {
  it("t=0 frames via Episode.render256", async () => {
    const rows = fx.filter((r: { t: number }) => r.t === 0);
    expect(rows.length).toBeGreaterThanOrEqual(9);
    for (const row of rows) {
      const obs = downsampleToObs(new Episode(await sceneOf(row)).render256());
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      expect(obs.length).toBe(golden.length);
      expect(diffCount(obs, golden)).toBe(0);
    }
  });

  it("mid-episode frames (gripper closed, objects lifted or on the pedestal)",
     async () => {
    const rows = fx.filter((r: { t: number }) => r.t > 0);
    expect(rows.length).toBeGreaterThanOrEqual(10);
    expect(rows.some((r: { state: { grip: boolean } }) => r.state.grip))
      .toBe(true);
    for (const row of rows) {
      const s = await sceneOf(row);
      const st = row.state;
      const img = drawScene256(st.eff_x, st.eff_z, st.grip,
        s.objects.map((o, i) => ({ shape: o.shape, colorIdx: o.colorIdx,
          x: st.bodies[i][0], z: st.bodies[i][1], angle: 0 })),
        s.pedX, [[s.tileXa, TILE_COLOR_A], [s.tileXb, TILE_COLOR_B]]);
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      expect(diffCount(downsampleToObs(img), golden)).toBe(0);
    }
  });
});
