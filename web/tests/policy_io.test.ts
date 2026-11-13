import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-node";
import { Manifest, PolicyRunner } from "../lib/policy";

// dp arms of the current export (scripts/export_web.py): ORT cond + batched
// eps vs the torch goldens, and the TS batched DDIM loop on the lab's pinned
// noise vs BaseProposer.draws.
const fx = JSON.parse(readFileSync("fixtures/policy_io_r7b.json", "utf8"));
const manifest: Manifest = JSON.parse(
  readFileSync("public/model/manifest.json", "utf8"));

const u8 = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));
const f32b = (b64: string) => {
  const b = Buffer.from(b64, "base64");
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};

function obsFeeds(row: { obs_t_b64: string; obs_tm1_b64: string;
                         proprio: number[] }) {
  return {
    obs_t: new ort.Tensor("float32", Float32Array.from(u8(row.obs_t_b64)), [1, 64, 64, 3]),
    obs_tm1: new ort.Tensor("float32", Float32Array.from(u8(row.obs_tm1_b64)), [1, 64, 64, 3]),
    proprio: new ort.Tensor("float32", Float32Array.from(row.proprio), [1, 4]),
  };
}

const ARMS = ["r7b_before", "r7b_after"];

describe("manifest", () => {
  it("lists both arms for every task, kind ddpm, no critic", () => {
    expect(Object.keys(manifest.tasks ?? {}).sort()).toEqual(
      ["commanded", "pick_place", "push", "push_push"]);
    for (const arms of Object.values(manifest.tasks ?? {})) {
      expect(arms).toEqual(ARMS);
    }
    for (const a of ARMS) {
      expect(manifest.models[a].kind).toBe("ddpm");
      expect(manifest.models[a].score_file).toBeUndefined();
      expect(manifest.models[a].heldout.length).toBeGreaterThan(20);
    }
  });
});

describe("dp ONNX parity (onnxruntime-node vs export goldens)", () => {
  for (const arm of ARMS) {
    it(`${arm}: cond + BATCHED eps within 1e-3`, async () => {
      const sc = await ort.InferenceSession.create(`public/model/${arm}_cond.onnx`);
      const se = await ort.InferenceSession.create(`public/model/${arm}_eps.onnx`);
      for (const row of fx[`${arm}_eps`]) {
        const cond = (await sc.run(obsFeeds(row)))["cond"].data as Float32Array;
        for (let i = 0; i < row.cond.length; i++) {
          expect(Math.abs(cond[i] - row.cond[i])).toBeLessThan(1e-3);
        }
        const n = row.n as number;
        const condB = new Float32Array(n * cond.length);
        for (let r = 0; r < n; r++) condB.set(Float32Array.from(row.cond), r * cond.length);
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

    it(`${arm}: TS batched DDIM draws on pinned noise match the lab`, async () => {
      const runner = new PolicyRunner();
      runner.createSession = (url) => ort.InferenceSession.create(url) as never;
      runner.useManifest(manifest, "public/model");
      await runner.loadArm(arm);
      runner.setArm(arm);
      const spec = manifest.models[arm];
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const r = runner as any;
      for (const row of fx[`${arm}_ddim`]) {
        const cond = (await r.sessions[`${arm}_cond`].run(obsFeeds(row)))["cond"]
          .data as Float32Array;
        const draws: Float32Array = await r.ddimDraws(
          cond, row.n, r.sessions[`${arm}_eps`], spec.schedule,
          row.ddim_steps, f32b(row.noise_b64));
        const gD = f32b(row.draws_b64);
        expect(draws.length).toBe(gD.length);
        let dMax = 0;
        for (let i = 0; i < gD.length; i++) dMax = Math.max(dMax, Math.abs(draws[i] - gD[i]));
        expect(dMax).toBeLessThan(1e-3);
      }
    });
  }
});
