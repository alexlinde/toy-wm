import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { downsampleToObs, drawScene256, markersFor } from "../lib/raster";
import { restZ } from "../lib/scenes";
import { generateScene3 } from "../lib/scenes3";

const fx = JSON.parse(readFileSync("fixtures/frames3.json", "utf8"));

describe("pedestal rasterizer (byte-exact t=0 obs)", () => {
  it("reproduces every golden pick-place frame", async () => {
    for (const row of fx) {
      const parts = row.seed_path.split("/");
      const s = await generateScene3(row.seed_path, parts[1]);
      const objects = s.objects.map((o) => ({
        shape: o.shape, colorIdx: o.colorIdx, x: o.x0, z: restZ(o.shape),
        angle: 0,
      }));
      const obs = downsampleToObs(
        drawScene256(s.effX0, s.effZ0, false, objects, markersFor(s), s.pedX, null));
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      let diff = 0;
      for (let i = 0; i < obs.length; i++) if (obs[i] !== golden[i]) diff++;
      expect(diff).toBe(0);
    }
  });
});
