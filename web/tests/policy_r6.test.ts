import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-node";
import { Manifest, PolicyRunner, headPair, selectCandidate } from "../lib/policy";
import { SceneRandom } from "../lib/rng";

const fx = JSON.parse(readFileSync("fixtures/policy_io_r6.json", "utf8"));

const u8 = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));
const f32b = (b64: string) => {
  const b = Buffer.from(b64, "base64");
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const toF = (u: Uint8Array) => Float32Array.from(u);

function obsFeeds(row: { obs_t_b64: string; obs_tm1_b64: string;
                         proprio: number[] }) {
  return {
    obs_t: new ort.Tensor("float32", toF(u8(row.obs_t_b64)), [1, 64, 64, 3]),
    obs_tm1: new ort.Tensor("float32", toF(u8(row.obs_tm1_b64)), [1, 64, 64, 3]),
    proprio: new ort.Tensor("float32", Float32Array.from(row.proprio), [1, 4]),
  };
}

describe("R6 ONNX parity (onnxruntime-node vs export goldens)", () => {
  for (const arm of ["r6_base", "r6_base_tf2"]) {
    it(`${arm}: cond + BATCHED eps (dynamic batch) within 1e-3`, async () => {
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
  }

  for (const arm of ["r6_rl", "r6_rl_tf2"]) {
    it(`${arm}: rl_score edited + Q within 1e-3; TS selection == lab pick`,
       async () => {
      const ss = await ort.InferenceSession.create(`public/model/${arm}_score.onnx`);
      for (const row of fx[`${arm}_score`]) {
        const draws = f32b(row.draws_b64);
        const n = draws.length / 24;
        const out = await ss.run({
          ...obsFeeds(row),
          draws: new ort.Tensor("float32", draws, [n, 8, 3]),
        });
        const edited = out["edited"].data as Float32Array;
        const q = out["q"].data as Float32Array;
        const gE = f32b(row.edited_b64), gQ = f32b(row.q_b64);
        expect(edited.length).toBe(gE.length);
        expect(q.length).toBe(gQ.length);
        for (let i = 0; i < gE.length; i++) {
          expect(Math.abs(edited[i] - gE[i])).toBeLessThan(1e-3);
        }
        for (let i = 0; i < gQ.length; i++) {
          expect(Math.abs(q[i] - gQ[i])).toBeLessThan(1e-3);
        }
        // the export proved this pick == toy_wm/rl/act.py act_batch
        expect(selectCandidate(gQ, 2 * n, row.pair).idx).toBe(row.idx);
        // node ORT agrees with the golden pick whenever the margin is
        // resolvable at the observed float noise
        if (row.margin > 1e-5) {
          expect(selectCandidate(q, 2 * n, row.pair).idx).toBe(row.idx);
        }
      }
    });
  }

  for (const arm of ["r6_rl", "r6_rl_tf2"]) {
    it(`${arm}: the TS replan (batched DDIM + rl_score + select) on the lab's `
       + "pinned noise and head pair reproduces toy_wm/rl/act.py", async () => {
      const m: Manifest = JSON.parse(readFileSync("public/model/manifest.json", "utf8"));
      const runner = new PolicyRunner();
      runner.createSession = (url) => ort.InferenceSession.create(url) as never;
      runner.useManifest(m, "public/model");
      await runner.loadArm(arm);
      runner.setArm(arm);
      const spec = m.models[arm];
      const n = spec.n_draws!;
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const r = runner as any;
      for (const row of fx[`${arm}_score`]) {
        // 1) batched DDIM draws vs BaseProposer.draws (torch) on the same x_T
        const cond = (await r.sessions[`${arm}_cond`].run(obsFeeds(row)))["cond"]
          .data as Float32Array;
        const draws: Float32Array = await r.ddimDraws(
          cond, n, r.sessions[`${arm}_eps`], spec.schedule, spec.ddim_steps,
          f32b(row.noise_b64));
        const gD = f32b(row.draws_b64);
        let dMax = 0;
        for (let i = 0; i < gD.length; i++) dMax = Math.max(dMax, Math.abs(draws[i] - gD[i]));
        expect(dMax).toBeLessThan(1e-3);
        // 2) the full replan picks act_batch's candidate (same window)
        runner.reset();
        runner.injectNext = { xT: f32b(row.noise_b64), pair: row.pair };
        const chosen: Float32Array = await r.rlReplan(obsFeeds(row));
        expect(runner.lastDecision!.idx).toBe(row.idx);
        expect(runner.lastDecision!.fromEdit).toBe(row.idx >= n);
        const want = (row.chosen as number[][]).flat();
        for (let i = 0; i < want.length; i++) {
          expect(Math.abs(chosen[i] - want[i])).toBeLessThan(1e-3);
        }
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
