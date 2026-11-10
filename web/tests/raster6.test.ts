import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Episode } from "../lib/episode";
import { downsampleToObs } from "../lib/raster";
import { generateScene6 } from "../lib/scenes6";

const fx = JSON.parse(readFileSync("fixtures/frames6.json", "utf8"));

describe("TF1/TF2 rasterizer (byte-exact t=0 obs)", () => {
  it("reproduces every golden TF frame (TF1: pedestal + 2 markers; TF2: no cue)",
     async () => {
    expect(fx.length).toBeGreaterThan(0);
    for (const row of fx) {
      const s = await generateScene6(row.kind, row.seed_path);
      const obs = downsampleToObs(new Episode(s).render256());
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      let diff = 0;
      for (let i = 0; i < obs.length; i++) if (obs[i] !== golden[i]) diff++;
      expect(diff).toBe(0);
    }
  });
});
