import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-node";
import { Manifest, PolicyRunner } from "../lib/policy";
import { GOALS4, GOAL_NULL, HELDOUT_COMBO, OBJ_NULL } from "../lib/scenes4";

// The exported model (scripts/export_web.py): ORT cond + batched eps vs the
// torch goldens, and the TS DDIM-10 loop on the lab's pinned noise vs the
// lab's own sampler (PolicyModel.sample_chunk, ddim10).
const fx = JSON.parse(readFileSync("fixtures/policy_io.json", "utf8"));
const manifest: Manifest = JSON.parse(
  readFileSync("public/model/manifest.json", "utf8"));

const u8 = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));
const f32b = (b64: string) => {
  const b = Buffer.from(b64, "base64");
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};

function runner(): PolicyRunner {
  const r = new PolicyRunner();
  r.createSession = (url) => ort.InferenceSession.create(url) as never;
  r.useManifest(manifest, "public/model");
  return r;
}

type Row = { obs_t_b64: string; obs_tm1_b64: string; proprio: number[];
             instr: number[] };
const feedsOf = (r: PolicyRunner, row: Row) => r.feeds(
  u8(row.obs_t_b64), u8(row.obs_tm1_b64), Float32Array.from(row.proprio),
  row.instr) as unknown as Record<string, ort.Tensor>;

describe("manifest", () => {
  it("one instruction arm, both tasks, DDIM-10, vocabulary as the twins", () => {
    expect(manifest.tasks).toEqual(["commanded", "commanded2"]);
    expect(["film", "filmg"]).toContain(manifest.instr_mode);
    expect(manifest.sampler).toEqual({ kind: "ddim", steps: 10, eta: 0 });
    expect(manifest.instr.obj_null).toBe(OBJ_NULL);
    expect(manifest.instr.goal_null).toBe(GOAL_NULL);
    expect(manifest.instr.goals).toEqual([...GOALS4]);
    expect(manifest.heldout_combo).toEqual(HELDOUT_COMBO);
    expect(manifest.schedule.abar.length).toBe(manifest.schedule.n_steps);
    expect(manifest.ckpt.sha256).toMatch(/^[0-9a-f]{64}$/);
  });
});

describe("ONNX parity (onnxruntime-node vs export goldens)", () => {
  it("cond (with instruction ids) + BATCHED eps within 1e-3", async () => {
    const r = runner();
    await r.load();
    const se = await ort.InferenceSession.create(
      `public/model/${manifest.eps_file}`);
    expect(fx.eps.some((row: Row) => row.instr[2] !== OBJ_NULL)).toBe(true);
    for (const row of fx.eps) {
      const cond = (await r.condition(feedsOf(r, row))).data as Float32Array;
      expect(cond.length).toBe(manifest.cond_dim);
      for (let i = 0; i < row.cond.length; i++) {
        expect(Math.abs(cond[i] - row.cond[i])).toBeLessThan(1e-3);
      }
      const n = row.n as number;
      const condB = new Float32Array(n * cond.length);
      for (let k = 0; k < n; k++) condB.set(Float32Array.from(row.cond), k * cond.length);
      const eps = (await se.run({
        x: new ort.Tensor("float32", f32b(row.x_b64), [n, 3, 16]),
        t: new ort.Tensor("int64", new BigInt64Array(n).fill(BigInt(row.k)), [n]),
        cond: new ort.Tensor("float32", condB, [n, cond.length]),
      }))["eps"].data as Float32Array;
      const golden = f32b(row.eps_b64);
      expect(eps.length).toBe(golden.length);
      for (let i = 0; i < golden.length; i++) {
        expect(Math.abs(eps[i] - golden[i])).toBeLessThan(1e-3);
      }
    }
  });

  it("TS DDIM-10 chunk on pinned noise matches the lab's sampler", async () => {
    const r = runner();
    await r.load();
    expect(fx.ddim.length).toBeGreaterThanOrEqual(2);
    for (const row of fx.ddim) {
      const cond = await r.condition(feedsOf(r, row));
      const chunk = await r.sampleChunk(cond, f32b(row.noise_b64));
      const g = f32b(row.chunk_b64);
      expect(chunk.length).toBe(g.length);
      let dMax = 0;
      for (let i = 0; i < g.length; i++) dMax = Math.max(dMax, Math.abs(chunk[i] - g[i]));
      expect(dMax).toBeLessThan(1e-3);
    }
  });
});
