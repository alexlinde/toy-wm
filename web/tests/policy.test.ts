import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-node";

const fx = JSON.parse(readFileSync("fixtures/policy_io.json", "utf8"));

const u8 = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));
const f32 = (u: Uint8Array) => {
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) out[i] = u[i];
  return out;
};

function obsFeeds(row: { obs_t_b64: string; obs_tm1_b64: string;
                         proprio: number[]; task: number }) {
  return {
    obs_t: new ort.Tensor("float32", f32(u8(row.obs_t_b64)), [1, 64, 64, 3]),
    obs_tm1: new ort.Tensor("float32", f32(u8(row.obs_tm1_b64)),
                            [1, 64, 64, 3]),
    proprio: new ort.Tensor("float32", Float32Array.from(row.proprio), [1, 4]),
    task: new ort.Tensor("int64", BigInt64Array.from([BigInt(row.task)]), [1]),
  };
}

describe("ONNX parity per arm (onnxruntime-node vs export goldens)", () => {
  it("l1: chunk outputs within 1e-3", async () => {
    const sess = await ort.InferenceSession.create("public/model/l1.onnx");
    for (const row of fx.l1) {
      const out = await sess.run(obsFeeds(row));
      const chunk = out["chunk"].data as Float32Array;
      const golden = (row.chunk as number[][]).flat();
      for (let i = 0; i < golden.length; i++) {
        expect(Math.abs(chunk[i] - golden[i])).toBeLessThan(1e-3);
      }
    }
  });

  it("dp: cond + eps within 1e-3", async () => {
    const sc = await ort.InferenceSession.create("public/model/dp_cond.onnx");
    const se = await ort.InferenceSession.create("public/model/dp_eps.onnx");
    for (const row of fx.dp_eps) {
      const condOut = await sc.run(obsFeeds(row));
      const cond = condOut["cond"].data as Float32Array;
      const goldenCond = row.cond as number[];
      expect(cond.length).toBe(goldenCond.length);
      for (let i = 0; i < goldenCond.length; i++) {
        expect(Math.abs(cond[i] - goldenCond[i])).toBeLessThan(1e-3);
      }
      const xBytes = Buffer.from(row.x_b64, "base64");
      const x = new Float32Array(xBytes.buffer, xBytes.byteOffset,
                                 xBytes.byteLength / 4);
      const eps = (await se.run({
        x: new ort.Tensor("float32", x, [1, 3, 16]),
        t: new ort.Tensor("int64", BigInt64Array.from([BigInt(row.k)]), [1]),
        cond: new ort.Tensor("float32", Float32Array.from(goldenCond),
                             [1, goldenCond.length]),
      }))["eps"].data as Float32Array;
      const goldenEps = (row.eps as number[][]).flat();
      for (let i = 0; i < goldenEps.length; i++) {
        expect(Math.abs(eps[i] - goldenEps[i])).toBeLessThan(1e-3);
      }
    }
  });
});
