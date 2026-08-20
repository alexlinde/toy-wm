/**
 * Browser policy runner: mirrors toy_wm/train/policy.py CheckpointPolicy —
 * predict T_p=16 via ONNX, execute T_a=8, replan with fresh 2-frame obs.
 * l1/act arms are a single deterministic forward per replan.
 */

import * as ort from "onnxruntime-web";

export const HORIZON = 16;
export const EXEC_HORIZON = 8;

export class PolicyRunner {
  private session: ort.InferenceSession | null = null;
  private buffer: number[][] = [];
  private prevFrame: Uint8Array | null = null;

  async load(modelUrl: string): Promise<void> {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    this.session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
    });
  }

  reset(): void {
    this.buffer = [];
    this.prevFrame = null;
  }

  /** frame: 64x64x3 uint8 obs; proprio: raw [effX, effZ, grip, latched]. */
  async act(frame: Uint8Array, proprioRaw: Float32Array):
      Promise<[number, number, number]> {
    if (!this.session) throw new Error("model not loaded");
    if (this.buffer.length === 0) {
      const prev = this.prevFrame ?? frame;
      const f32 = (u8: Uint8Array) => {
        const out = new Float32Array(u8.length);
        for (let i = 0; i < u8.length; i++) out[i] = u8[i];
        return out;
      };
      const feeds = {
        obs_t: new ort.Tensor("float32", f32(frame), [1, 64, 64, 3]),
        obs_tm1: new ort.Tensor("float32", f32(prev), [1, 64, 64, 3]),
        proprio: new ort.Tensor("float32", proprioRaw, [1, 4]),
      };
      const out = await this.session.run(feeds);
      const chunk = out["chunk"].data as Float32Array;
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
