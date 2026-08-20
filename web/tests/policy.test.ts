import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-node";

const fx = JSON.parse(readFileSync("fixtures/policy_io.json", "utf8"));

describe("ONNX parity (onnxruntime-node vs export-time goldens)", () => {
  it("chunk outputs match within 1e-3", async () => {
    const sess = await ort.InferenceSession.create("public/model/policy.onnx");
    for (const row of fx) {
      const u8 = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));
      const f32 = (u: Uint8Array) => {
        const out = new Float32Array(u.length);
        for (let i = 0; i < u.length; i++) out[i] = u[i];
        return out;
      };
      const feeds = {
        obs_t: new ort.Tensor("float32", f32(u8(row.obs_t_b64)), [1, 64, 64, 3]),
        obs_tm1: new ort.Tensor("float32", f32(u8(row.obs_tm1_b64)), [1, 64, 64, 3]),
        proprio: new ort.Tensor("float32", Float32Array.from(row.proprio), [1, 4]),
      };
      const out = await sess.run(feeds);
      const chunk = out["chunk"].data as Float32Array;
      const golden = (row.chunk as number[][]).flat();
      for (let i = 0; i < golden.length; i++) {
        expect(Math.abs(chunk[i] - golden[i])).toBeLessThan(1e-3);
      }
    }
  });
});
