import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { headPair, selectCandidate } from "../lib/policy";
import { SceneRandom } from "../lib/rng";

// The R6 RL export (model files) is no longer shipped; the committed
// policy_io_r6.json goldens still pin the TS candidate-selection rule and
// head-pair draw (the RL code path stays in lib/policy.ts for the next
// RL arm). ONNX / replan parity for the RL graphs was removed with the
// R6 model files; dp arms are covered by policy_io.test.ts.
const fx = JSON.parse(readFileSync("fixtures/policy_io_r6.json", "utf8"));

const f32b = (b64: string) => {
  const b = Buffer.from(b64, "base64");
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};

describe("R6 RL selection goldens (model-free)", () => {
  for (const arm of ["r6_rl", "r6_rl_tf2"]) {
    it(`${arm}: TS selection on the golden Q == lab pick`, () => {
      for (const row of fx[`${arm}_score`]) {
        const gQ = f32b(row.q_b64);
        const n = f32b(row.draws_b64).length / 24;
        expect(selectCandidate(gQ, 2 * n, row.pair).idx).toBe(row.idx);
      }
    });
  }

  it("headPair draws two distinct heads in range", () => {
    const rng = new SceneRandom(BigInt(7));
    for (let i = 0; i < 500; i++) {
      const [a, b] = headPair(rng, 10);
      expect(a).not.toBe(b);
      expect(a).toBeGreaterThanOrEqual(0);
      expect(b).toBeLessThan(10);
    }
  });
});
