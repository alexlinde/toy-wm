/**
 * Browser policy runner: mirrors toy_wm/train/policy.py CheckpointPolicy
 * with the deploy sampler — predict T_p=16, execute T_a=8, replan with a
 * fresh 2-frame obs. Per replan: the cond graph maps (obs_t, obs_tm1,
 * proprio, instruction ids) to the diffusion head's conditioning vector,
 * then a DDIM-10 (eta=0) loop over the exported denoiser decodes one
 * 16-step action chunk (clip_sample, faithful to heads/dp.py
 * _ddim_loop). The noise stream is NON-CONTRACT (PCG32 + Box-Muller here
 * vs torch's generator in the lab); the export gates eps parity and a
 * pinned-noise DDIM chunk instead (fixtures/policy_io.json).
 */

import * as ort from "onnxruntime-web";
import { OBS_PX } from "./raster";
import { SceneRandom } from "./rng";
import { WORLD_VERSION } from "./scenes";
import { INSTR_LEN } from "./scenes4";

export const HORIZON = 16;
export const EXEC_HORIZON = 8;

interface DPSchedule {
  n_steps: number;
  abar: number[];
}

/** web/public/model/manifest.json (scripts/export_web.py). */
export interface Manifest {
  arm: string;
  tasks: string[];
  cond_file: string;
  eps_file: string;
  cond_dim: number;
  instr_mode: string;
  /** instruction ids [object colour id, destination id] (dataset.instr_ids) */
  instr: { len: number; layout: string[]; obj_names: string[];
           obj_null: number; dest_names: string[]; dest_null: number };
  /** never-trained pairing labels, e.g. "green-magenta" */
  never_trained: string[];
  horizon: number;
  exec_horizon: number;
  sampler: { kind: string; steps: number; eta: number };
  schedule: DPSchedule;
  ckpt: { path: string; sha256: string; step: number | null;
          weights: string };
  heldout: string;
  world_version: number;
  constants_hash: string;
  obs_px: number;
}

const yieldToUI = () => new Promise<void>((r) => setTimeout(r, 0));

function gauss(rng: SceneRandom): number {
  const u1 = rng.uniform01();
  const u2 = rng.uniform01();
  return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
}

/** Progress callback for model downloads: bytes so far / total bytes
 * (0 when the server sent no Content-Length). */
export type LoadProgress = (file: string, loaded: number, total: number)
  => void;

/** Browser session factory with real byte progress: streams the file
 * into an ArrayBuffer, then creates the wasm session from the buffer. */
export function progressSessionFactory(onProgress: LoadProgress):
    (url: string) => Promise<ort.InferenceSession> {
  return async (url: string) => {
    const file = url.slice(url.lastIndexOf("/") + 1);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`fetch ${file}: HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length") ?? 0);
    let bytes: Uint8Array;
    if (res.body) {
      const reader = res.body.getReader();
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      onProgress(file, 0, total);
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        onProgress(file, loaded, total);
      }
      bytes = new Uint8Array(loaded);
      let off = 0;
      for (const c of chunks) { bytes.set(c, off); off += c.length; }
      onProgress(file, loaded, loaded);
    } else {
      bytes = new Uint8Array(await res.arrayBuffer());
      onProgress(file, bytes.length, bytes.length);
    }
    return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  };
}

export const NOISE_SEED = BigInt(12345);

export class PolicyRunner {
  private manifest: Manifest | null = null;
  private cond: ort.InferenceSession | null = null;
  private eps: ort.InferenceSession | null = null;
  private buffer: number[][] = [];
  private prevFrame: Uint8Array | null = null;
  private noise = new SceneRandom(NOISE_SEED);
  private baseUrl = "";
  /** session factory (browser: onnxruntime-web; node tests may swap it). */
  createSession: (url: string) => Promise<ort.InferenceSession> =
    (url) => ort.InferenceSession.create(url, { executionProviders: ["wasm"] });

  /** Fetch the manifest only; the graphs load with load(). */
  async loadManifest(baseUrl: string): Promise<Manifest> {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    const m: Manifest = await (await fetch(`${baseUrl}/manifest.json`)).json();
    this.useManifest(m, baseUrl);
    return m;
  }

  /** The adopted manifest (null before loadManifest / useManifest). */
  get loadedManifest(): Manifest | null {
    return this.manifest;
  }

  /** Node/test entry: adopt an already-parsed manifest + base path. */
  useManifest(m: Manifest, baseUrl: string): void {
    if (m.obs_px !== OBS_PX) {
      throw new Error(`model expects ${m.obs_px} px observations; this ` +
                      `viewer renders ${OBS_PX} px`);
    }
    if (m.world_version !== WORLD_VERSION || m.instr.len !== INSTR_LEN) {
      throw new Error(`model is for world v${m.world_version} with ` +
                      `${m.instr.len} instruction ids; this viewer is ` +
                      `world v${WORLD_VERSION} with ${INSTR_LEN}`);
    }
    this.manifest = m;
    this.baseUrl = baseUrl;
  }

  /** Load both graphs (once). A failed load can be retried. */
  async load(): Promise<void> {
    const m = this.manifest;
    if (!m) throw new Error("manifest not loaded");
    if (!this.cond) {
      this.cond = await this.createSession(`${this.baseUrl}/${m.cond_file}`);
    }
    if (!this.eps) {
      this.eps = await this.createSession(`${this.baseUrl}/${m.eps_file}`);
    }
  }

  isLoaded(): boolean {
    return this.cond !== null && this.eps !== null;
  }

  /** Start a new episode: empty action buffer, the noise stream back at
   * its fixed seed (so a replay is identical). `prev` is the observation
   * one control step before the first act: null for a world at rest (the
   * lab's t = 0, where obs_tm1 = obs_t), or the real previous frame when
   * the page starts an instruction on a world that is still moving. */
  reset(prev: Uint8Array | null): void {
    this.buffer = [];
    this.prevFrame = prev;
    this.noise = new SceneRandom(NOISE_SEED);
  }

  /** An instruction switch mid-episode (loop.CheckpointLow.set_pair):
   * the remaining chunk is dropped so the next act re-plans from the
   * current observation; the previous-frame memory and the noise stream
   * carry on. (This runner has no coherence reference to drop: coherent
   * candidates are off in the viewer.) */
  dropPlan(): void {
    this.buffer = [];
  }

  /** Re-seed the browser noise stream (non-contract; lets a headless
   * driver pin other replayable streams). */
  seedNoise(seed: bigint): void {
    this.noise = new SceneRandom(seed);
  }

  /** cond graph feeds: raw pixels and proprio (normalised inside the
   * graph) and the instruction ids int64 [1,2] = [object colour id,
   * destination id]. */
  feeds(frame: Uint8Array, prev: Uint8Array, proprio: Float32Array,
        instr: number[]): Record<string, ort.Tensor> {
    if (instr.length !== INSTR_LEN) {
      throw new Error(`instruction must be ${INSTR_LEN} ids, got ` +
                      `${instr.length}`);
    }
    const f32 = (u8: Uint8Array) => {
      const out = new Float32Array(u8.length);
      for (let i = 0; i < u8.length; i++) out[i] = u8[i];
      return out;
    };
    return {
      obs_t: new ort.Tensor("float32", f32(frame), [1, OBS_PX, OBS_PX, 3]),
      obs_tm1: new ort.Tensor("float32", f32(prev), [1, OBS_PX, OBS_PX, 3]),
      proprio: new ort.Tensor("float32", proprio, [1, 4]),
      instr: new ort.Tensor("int64",
        BigInt64Array.from(instr.map((v) => BigInt(v))), [1, INSTR_LEN]),
    };
  }

  async condition(feeds: Record<string, ort.Tensor>): Promise<ort.Tensor> {
    if (!this.cond) throw new Error("model not loaded (call load)");
    return (await this.cond.run(feeds))["cond"];
  }

  /** DDIM (eta=0) over the manifest's step count: line-by-line twin of
   * heads/dp.py _ddim_loop (numpy twin: scripts/export_web.py
   * ts_ddim_chunk). x_T comes from the browser noise stream unless
   * pinned (tests). -> chunk [H*3] as [h][dim], clipped to [-1, 1]. */
  async sampleChunk(cond: ort.Tensor, xT: Float32Array | null):
      Promise<Float32Array> {
    if (!this.eps || !this.manifest) throw new Error("model not loaded");
    const sch = this.manifest.schedule;
    const K = this.manifest.sampler.steps;
    const N = 3 * HORIZON;
    let x = new Float32Array(N);
    if (xT !== null) x.set(xT);
    else for (let i = 0; i < N; i++) x[i] = gauss(this.noise);
    const taus: number[] = [];
    for (let j = K - 1; j >= 0; j--) {
      taus.push(Math.round((j * (sch.n_steps - 1)) / (K - 1)));
    }
    for (let j = 0; j < taus.length; j++) {
      const k = taus[j];
      const last = j + 1 >= taus.length;
      const ab = sch.abar[k];
      const abNext = last ? 1.0 : sch.abar[taus[j + 1]];
      const e = (await this.eps.run({
        x: new ort.Tensor("float32", x, [1, 3, HORIZON]),
        t: new ort.Tensor("int64", BigInt64Array.from([BigInt(k)]), [1]),
        cond,
      }))["eps"].data as Float32Array;
      const next = new Float32Array(N);
      for (let i = 0; i < N; i++) {
        let x0 = (x[i] - Math.sqrt(1 - ab) * e[i]) / Math.sqrt(ab);
        x0 = Math.max(-1, Math.min(1, x0));
        next[i] = last ? x0
          : Math.sqrt(abNext) * x0 + Math.sqrt(1 - abNext) * e[i];
      }
      x = next;
      await yieldToUI();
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

  async act(frame: Uint8Array, proprioRaw: Float32Array, instr: number[]):
      Promise<[number, number, number]> {
    if (this.buffer.length === 0) {
      const prev = this.prevFrame ?? frame;
      const cond = await this.condition(
        this.feeds(frame, prev, proprioRaw, instr));
      const chunk = await this.sampleChunk(cond, null);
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
