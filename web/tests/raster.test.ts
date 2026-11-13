import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { downsampleToObs, drawScene256, markersFor } from "../lib/raster";
import { generateScene, restZ } from "../lib/scenes";

const fx = JSON.parse(readFileSync("fixtures/frames.json", "utf8"));

describe("rasterizer contract (byte-exact t=0 obs)", () => {
  it("reproduces every golden frame", async () => {
    for (const row of fx) {
      const parts = row.seed_path.split("/");
      const s = await generateScene(row.seed_path, parts[1]);
      const objects = s.objects.map((o) => ({
        shape: o.shape, colorIdx: o.colorIdx, x: o.x0, z: restZ(o.shape),
        angle: 0,
      }));
      const obs = downsampleToObs(
        drawScene256(s.effX0, s.effZ0, false, objects, markersFor(s), null, null));
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      expect(obs.length).toBe(golden.length);
      let diff = 0;
      for (let i = 0; i < obs.length; i++) if (obs[i] !== golden[i]) diff++;
      expect(diff).toBe(0);
    }
  });
});
