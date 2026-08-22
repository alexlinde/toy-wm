import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { downsampleToObs, drawScene256, markersFor } from "../lib/raster";
import { TILE_COLOR_A, TILE_COLOR_B, restZ } from "../lib/scenes";
import { bindInstruction, generateScene4 } from "../lib/scenes4";

const fx = JSON.parse(readFileSync("fixtures/frames4.json", "utf8"));

describe("tile+marker rasterizer (byte-exact t=0 obs)", () => {
  it("reproduces every golden commanded frame", async () => {
    for (const row of fx) {
      const base = await generateScene4(
        row.seed_path.replace(/__.*$/, "").replace(/_/g, "/"));
      const s = bindInstruction(base, row.instr[0], row.instr[1], true);
      const objects = s.objects.map((o) => ({
        shape: o.shape, colorIdx: o.colorIdx, x: o.x0, z: restZ(o.shape),
        angle: 0,
      }));
      const tiles: [number, readonly number[]][] = [
        [s.tileXa, TILE_COLOR_A], [s.tileXb, TILE_COLOR_B]];
      const obs = downsampleToObs(drawScene256(
        s.effX0, s.effZ0, false, objects, markersFor(s), s.pedX, tiles));
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      let diff = 0;
      for (let i = 0; i < obs.length; i++) if (obs[i] !== golden[i]) diff++;
      expect(diff).toBe(0);
    }
  });
});
