// Cross-check of the DDIM (eta=0) branch of PolicyRunner.ddpmSample against
// the Python twin DPHead.sample_ddim (tests/test_ddim_twin.py). The denoiser
// is replaced by an analytic eps(x,k) so only the sampler arithmetic is
// compared. Fixture: ../tests/fixtures/ddim_ts.json (inputs written by
// Python); set DDIM_WRITE=1 to (re)write the TS output into it.
import { readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PolicyRunner } from "../lib/policy";

const FX = "../tests/fixtures/ddim_ts.json";

describe("ddim twin", () => {
  it("TS ddim output matches fixture", async () => {
    const fx = JSON.parse(readFileSync(FX, "utf8"));
    const runner: any = new PolicyRunner();
    runner.arm = "dp";
    runner.manifest = { models: { dp: { schedule: {
      n_steps: fx.n_steps, abar: fx.abar } } } };
    runner.ddimSteps = fx.n_ddim;
    const trace: number[] = [];
    runner.sessions["dp_eps"] = { run: async (f: any) => {
      const x = f.x.data as Float32Array;
      const k = Number(f.t.data[0]);
      trace.push(k);
      const eps = new Float32Array(x.length);
      for (let i = 0; i < x.length; i++) {
        eps[i] = fx.coef_a * x[i]
          + fx.coef_b * Math.sin(fx.freq_k * k + fx.freq_i * i);
      }
      return { eps: { data: eps } };
    } };
    // inject x_T by overwriting the runner's own initial draw on the
    // first denoiser call.
    const realRun = runner.sessions["dp_eps"].run;
    let first = true;
    runner.sessions["dp_eps"].run = async (f: any) => {
      if (first) { f.x.data.set(Float32Array.from(fx.xT)); first = false; }
      return realRun(f);
    };
    const out: Float32Array = await runner.ddpmSample({});
    if (process.env.DDIM_WRITE) {
      fx.taus = trace; fx.out_ts = Array.from(out);
      writeFileSync(FX, JSON.stringify(fx));
    } else {
      expect(trace).toEqual(fx.taus);
      for (let i = 0; i < out.length; i++) {
        expect(out[i]).toBeCloseTo(fx.out_ts[i], 6);
      }
    }
  });
});
