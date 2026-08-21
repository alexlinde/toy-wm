/**
 * Multi-arm browser policy runner (user directive 2026-08-21): mirrors
 * toy_wm/train/policy.py CheckpointPolicy — predict T_p=16, execute
 * T_a=8, replan with fresh 2-frame obs.
 *
 * l1 / act: one ONNX call per replan. dp: cond once + a 100-step DDPM
 * sampling loop over the exported denoiser (fixed_small variance,
 * clip_sample, faithful to heads/dp.py). The dp noise stream is
 * NON-CONTRACT (PCG32 + Box-Muller here vs torch's generator in the
 * lab); the export gates eps-parity instead.
 */

import * as ort from "onnxruntime-web";
import { SceneRandom } from "./rng";

export const HORIZON = 16;
export const EXEC_HORIZON = 8;

interface DPSchedule {
  n_steps: number;
  betas: number[];
  alphas: number[];
  abar: number[];
  abar_prev: number[];
}

interface ManifestModel {
  kind: "full" | "ddpm";
  file?: string;
  cond_file?: string;
  eps_file?: string;
  heldout: string;
  ckpt: string;
  schedule?: DPSchedule;
}

export interface Manifest {
  code_git_sha: string;
  models: Record<string, ManifestModel>;
}

function gauss(rng: SceneRandom): number {
  const u1 = rng.uniform01();
  const u2 = rng.uniform01();
  return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
}

export class PolicyRunner {
  private manifest: Manifest | null = null;
  private sessions: Record<string, ort.InferenceSession> = {};
  private arm = "l1";
  private buffer: number[][] = [];
  private prevFrame: Uint8Array | null = null;
  private noise = new SceneRandom(BigInt(12345));

  async loadManifest(baseUrl: string): Promise<Manifest> {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    const m: Manifest = await (await fetch(`${baseUrl}/manifest.json`)).json();
    this.manifest = m;
    for (const [name, spec] of Object.entries(m.models)) {
      if (spec.kind === "full") {
        this.sessions[name] = await ort.InferenceSession.create(
          `${baseUrl}/${spec.file}`, { executionProviders: ["wasm"] });
      } else {
        this.sessions[`${name}_cond`] = await ort.InferenceSession.create(
          `${baseUrl}/${spec.cond_file}`, { executionProviders: ["wasm"] });
        this.sessions[`${name}_eps`] = await ort.InferenceSession.create(
          `${baseUrl}/${spec.eps_file}`, { executionProviders: ["wasm"] });
      }
    }
    return m;
  }

  arms(): string[] {
    return this.manifest ? Object.keys(this.manifest.models) : [];
  }

  setArm(arm: string): void {
    if (!this.manifest?.models[arm]) throw new Error(`unknown arm ${arm}`);
    this.arm = arm;
    this.reset();
  }

  currentArm(): string {
    return this.arm;
  }

  reset(): void {
    this.buffer = [];
    this.prevFrame = null;
    this.noise = new SceneRandom(BigInt(12345));
  }

  private obsFeeds(frame: Uint8Array, prev: Uint8Array,
                   proprio: Float32Array) {
    const f32 = (u8: Uint8Array) => {
      const out = new Float32Array(u8.length);
      for (let i = 0; i < u8.length; i++) out[i] = u8[i];
      return out;
    };
    return {
      obs_t: new ort.Tensor("float32", f32(frame), [1, 64, 64, 3]),
      obs_tm1: new ort.Tensor("float32", f32(prev), [1, 64, 64, 3]),
      proprio: new ort.Tensor("float32", proprio, [1, 4]),
    };
  }

  /** DDPM ancestral sampling (heads/dp.py sample(), fixed_small + clip). */
  private async ddpmSample(cond: ort.Tensor): Promise<Float32Array> {
    const spec = this.manifest!.models[this.arm];
    const sch = spec.schedule!;
    const sess = this.sessions[`${this.arm}_eps`];
    const N = 3 * HORIZON;
    let x = new Float32Array(N);
    for (let i = 0; i < N; i++) x[i] = gauss(this.noise);
    for (let k = sch.n_steps - 1; k >= 0; k--) {
      const feeds = {
        x: new ort.Tensor("float32", x, [1, 3, HORIZON]),
        t: new ort.Tensor("int64", BigInt64Array.from([BigInt(k)]), [1]),
        cond,
      };
      const eps = (await sess.run(feeds))["eps"].data as Float32Array;
      const ab = sch.abar[k], abp = sch.abar_prev[k];
      const c0 = Math.sqrt(abp) * sch.betas[k] / (1 - ab);
      const cx = Math.sqrt(sch.alphas[k]) * (1 - abp) / (1 - ab);
      const next = new Float32Array(N);
      const sd = k > 0 ? Math.sqrt(sch.betas[k] * (1 - abp) / (1 - ab)) : 0;
      for (let i = 0; i < N; i++) {
        let x0 = (x[i] - Math.sqrt(1 - ab) * eps[i]) / Math.sqrt(ab);
        x0 = Math.max(-1, Math.min(1, x0));
        next[i] = c0 * x0 + cx * x[i] + (sd > 0 ? sd * gauss(this.noise) : 0);
      }
      x = next;
    }
    // [3, H] -> [H, 3], clipped
    const chunk = new Float32Array(N);
    for (let h = 0; h < HORIZON; h++) {
      for (let d = 0; d < 3; d++) {
        chunk[h * 3 + d] = Math.max(-1, Math.min(1, x[d * HORIZON + h]));
      }
    }
    return chunk;
  }

  async act(frame: Uint8Array, proprioRaw: Float32Array):
      Promise<[number, number, number]> {
    if (!this.manifest) throw new Error("model not loaded");
    if (this.buffer.length === 0) {
      const prev = this.prevFrame ?? frame;
      const feeds = this.obsFeeds(frame, prev, proprioRaw);
      let chunk: Float32Array;
      if (this.manifest.models[this.arm].kind === "full") {
        const out = await this.sessions[this.arm].run(feeds);
        chunk = out["chunk"].data as Float32Array;
      } else {
        const condOut = await this.sessions[`${this.arm}_cond`].run(feeds);
        chunk = await this.ddpmSample(condOut["cond"]);
      }
      for (let i = 0; i < EXEC_HORIZON; i++) {
        this.buffer.push([chunk[i * 3], chunk[i * 3 + 1], chunk[i * 3 + 2]]);
      }
    }
    this.prevFrame = frame;
    const a = this.buffer.shift() as number[];
    const clip = (v: number) => Math.max(-1, Math.min(1, v));
    return [clip(a[0]), clip(a[1]), a[2] > 0.5 ? 1 : 0];
  }
}
