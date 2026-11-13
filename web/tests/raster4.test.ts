import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Episode } from "../lib/episode";
import { downsampleToObs } from "../lib/raster";
import { bindInstruction, generateScene4 } from "../lib/scenes4";

const fx = JSON.parse(readFileSync("fixtures/frames4.json", "utf8"));

describe("tile+pedestal+marker rasterizer (byte-exact t=0 obs)", () => {
  it("reproduces every golden commanded frame via Episode.render256", async () => {
    expect(fx.length).toBeGreaterThanOrEqual(8);
    for (const row of fx) {
      const base = await generateScene4(row.seed_path);
      const s = bindInstruction(base, row.instr[0], row.instr[1], true);
      const obs = downsampleToObs(new Episode(s).render256());
      const golden = new Uint8Array(Buffer.from(row.obs_b64, "base64"));
      expect(obs.length).toBe(golden.length);
      let diff = 0;
      for (let i = 0; i < obs.length; i++) if (obs[i] !== golden[i]) diff++;
      expect(diff).toBe(0);
    }
  });
});
