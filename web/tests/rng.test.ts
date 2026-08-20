import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SceneRandom, seedFromPath } from "../lib/rng";

const fx = JSON.parse(readFileSync("fixtures/rng.json", "utf8"));

describe("PCG32 contract", () => {
  it("matches golden u32 vectors", () => {
    for (const [seed, expected] of Object.entries(fx.u32)) {
      const r = new SceneRandom(BigInt(seed));
      const got = (expected as number[]).map(() => r.nextU32());
      expect(got).toEqual(expected);
    }
  });

  it("matches golden seed64 path hashes", async () => {
    for (const [path, dec] of Object.entries(fx.seed64)) {
      expect((await seedFromPath(path)).toString()).toBe(dec as string);
    }
  });
});
