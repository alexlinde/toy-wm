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
 *
 * A plan hook (lib/wm.ts: the world model's forecast and the chooser of
 * R9 #31) may be attached; with none attached (the default) every
 * re-plan is exactly the path above. With a hook of k = 1 the draw is the
 * same (sampleChunk on the same stream) and the hook only looks at it.
 * With k > 1 the re-plan draws k candidates in one batched DDIM call
 * (sampleChunks): candidate 0 from the episode's stream, as the draw of
 * record, candidate j from its own stream (candidateSeed), and executes
 * the first EXEC_HORIZON steps of the one the hook picks. As in the lab
 * (research/artifacts/r9h_chooser.py), candidate 0's stream does not
 * depend on k; unlike the lab, the streams are PCG32 + Box-Muller and
 * run on through the episode instead of being re-seeded per re-plan.
 */

import { ModelStore } from "./modelCache";
import * as ort from "onnxruntime-web";
import { OBS_PX } from "./raster";
import { SceneRandom } from "./rng";
import { WORLD_VERSION } from "./scenes";
import {
  DEST_NAMES, DEST_NULL, INSTR_LEN, OBJ_COLOR_NAMES, OBJ_NULL,
} from "./scenes4";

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
  /** instruction ids [object colour id, destination id]
   * (dataset.instr_ids). n_dest_ids: rows of the checkpoint's own
   * destination table (every destination id plus the NULL row). */
  instr: { len: number; layout: string[]; obj_names: string[];
           obj_null: number; dest_names: string[]; dest_null: number;
           n_dest_ids?: number };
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

/** Why this viewer cannot drive a policy with this manifest's
 * instruction vocabulary, or null when it can. The viewer's destinations
 * are scenes4.DEST_NAMES (tile colours, the pedestal, "obj": on the other
 * object) with NULL id DEST_NULL; the manifest must declare exactly those
 * and a destination table of DEST_NULL + 1 rows (instr.n_dest_ids, read
 * from the checkpoint by scripts/export_web.py). Nothing is guessed: a
 * policy exported before the stack destination has 6 rows and no
 * n_dest_ids, and is refused. */
export function instrMismatch(m: Manifest): string | null {
  const ins = m.instr;
  const same = (a: readonly string[], b: readonly string[]) =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  if (ins.len !== INSTR_LEN) {
    return `${ins.len} instruction ids (this viewer: ${INSTR_LEN})`;
  }
  if (!same(ins.obj_names, OBJ_COLOR_NAMES) || ins.obj_null !== OBJ_NULL) {
    return `object colours ${ins.obj_names.join(",")} / NULL ${ins.obj_null}`
      + ` (this viewer: ${OBJ_COLOR_NAMES.join(",")} / NULL ${OBJ_NULL})`;
  }
  if (!same(ins.dest_names, DEST_NAMES) || ins.dest_null !== DEST_NULL) {
    return `destinations ${ins.dest_names.join(",")} / NULL ${ins.dest_null}`
      + ` (this viewer: ${DEST_NAMES.join(",")} / NULL ${DEST_NULL})`;
  }
  if (ins.n_dest_ids === undefined) {
    return "no instr.n_dest_ids (the size of the policy's destination "
      + `table; this viewer needs ${DEST_NULL + 1})`;
  }
  if (ins.n_dest_ids !== DEST_NULL + 1) {
    return `a destination table of ${ins.n_dest_ids} rows (this viewer `
      + `needs ${DEST_NULL + 1})`;
  }
  return null;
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

/** Browser session factory with real byte progress: gets the file's bytes
 * from the model store (browser cache or network), then creates the wasm
 * session from them. */
export function progressSessionFactory(onProgress: LoadProgress,
    store: ModelStore): (url: string) => Promise<ort.InferenceSession> {
  return async (url: string) => {
    const file = url.slice(url.lastIndexOf("/") + 1);
    const bytes = await store.bytes(url,
      (loaded, total) => onProgress(file, loaded, total));
    return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  };
}

export const NOISE_SEED = BigInt(12345);

const MASK64 = BigInt("0xffffffffffffffff");
/** odd 64-bit salt between candidate streams (the golden-ratio constant) */
const CAND_SALT = BigInt("0x9e3779b97f4a7c15");

/** Seed of candidate j's noise stream (j >= 1) for an episode stream
 * seeded `base` (NON-CONTRACT; the lab salts its seed path with
 * `/cand{j}` instead). */
export function candidateSeed(base: bigint, j: number): bigint {
  return (base + BigInt(j) * CAND_SALT) & MASK64;
}

/** What a plan hook sees at a re-plan: what the policy sees (frame t,
 * frame t-1, raw proprio), its instruction ids and the candidate chunks
 * ([H*3] each, [h][dim], as sampleChunk returns them). */
export interface PlanContext {
  frame: Uint8Array;
  prev: Uint8Array;
  proprio: Float32Array;
  instr: number[];
  chunks: Float32Array[];
}

/** Looks at (k = 1) or chooses among (k > 1) a re-plan's candidates;
 * returns the index of the chunk to execute. */
export interface PlanHook {
  readonly k: number;
  plan(ctx: PlanContext): Promise<number>;
}

export class PolicyRunner {
  private manifest: Manifest | null = null;
  private cond: ort.InferenceSession | null = null;
  private eps: ort.InferenceSession | null = null;
  private buffer: number[][] = [];
  private prevFrame: Uint8Array | null = null;
  private noise = new SceneRandom(NOISE_SEED);
  /** candidate streams 1..k-1 (created on first use; see candidateSeed) */
  private candNoise: SceneRandom[] = [];
  private candBase = NOISE_SEED;
  private baseUrl = "";
  /** null: every re-plan is the plain draw (the page's default) */
  planHook: PlanHook | null = null;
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
    const bad = instrMismatch(m);
    if (bad !== null) {
      throw new Error(`policy manifest does not match this viewer: ${bad}`);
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
    this.candNoise = [];
    this.candBase = NOISE_SEED;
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
    this.candNoise = [];
    this.candBase = seed;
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

  /** sampleChunk over k rows in one batched eps call per DDIM step:
   * xT [k*3*H] (row-major [k][3][H]) -> k chunks [H*3], each row's
   * arithmetic exactly as sampleChunk's (heads/dp.py _ddim_loop on a
   * batch, as r9h_chooser draws its candidates). */
  async sampleChunks(cond: ort.Tensor, xT: Float32Array, k: number):
      Promise<Float32Array[]> {
    if (!this.eps || !this.manifest) throw new Error("model not loaded");
    const sch = this.manifest.schedule;
    const K = this.manifest.sampler.steps;
    const N = 3 * HORIZON;
    if (k < 1 || xT.length !== k * N) {
      throw new Error(`sampleChunks: x_T has ${xT.length} numbers for ` +
                      `${k} rows of ${N}`);
    }
    const c = cond.data as Float32Array;
    const condK = new Float32Array(k * c.length);
    for (let r = 0; r < k; r++) condK.set(c, r * c.length);
    const condT = new ort.Tensor("float32", condK, [k, c.length]);
    let x = Float32Array.from(xT);
    const taus: number[] = [];
    for (let j = K - 1; j >= 0; j--) {
      taus.push(Math.round((j * (sch.n_steps - 1)) / (K - 1)));
    }
    for (let j = 0; j < taus.length; j++) {
      const t = taus[j];
      const last = j + 1 >= taus.length;
      const ab = sch.abar[t];
      const abNext = last ? 1.0 : sch.abar[taus[j + 1]];
      const e = (await this.eps.run({
        x: new ort.Tensor("float32", x, [k, 3, HORIZON]),
        t: new ort.Tensor("int64", new BigInt64Array(k).fill(BigInt(t)), [k]),
        cond: condT,
      }))["eps"].data as Float32Array;
      const next = new Float32Array(k * N);
      for (let i = 0; i < k * N; i++) {
        let x0 = (x[i] - Math.sqrt(1 - ab) * e[i]) / Math.sqrt(ab);
        x0 = Math.max(-1, Math.min(1, x0));
        next[i] = last ? x0
          : Math.sqrt(abNext) * x0 + Math.sqrt(1 - abNext) * e[i];
      }
      x = next;
      await yieldToUI();
    }
    const out: Float32Array[] = [];
    for (let r = 0; r < k; r++) {
      const chunk = new Float32Array(N);
      for (let h = 0; h < HORIZON; h++) {
        for (let d = 0; d < 3; d++) {
          chunk[h * 3 + d] = Math.max(-1, Math.min(1,
            x[r * N + d * HORIZON + h]));
        }
      }
      out.push(chunk);
    }
    return out;
  }

  /** k candidates for one re-plan: x_T of candidate 0 from the episode's
   * stream (the same draws sampleChunk would make), candidate j >= 1 from
   * its own stream; one batched DDIM call. */
  async sampleCandidates(cond: ort.Tensor, k: number):
      Promise<Float32Array[]> {
    const N = 3 * HORIZON;
    const xT = new Float32Array(k * N);
    for (let i = 0; i < N; i++) xT[i] = gauss(this.noise);
    for (let j = 1; j < k; j++) {
      while (this.candNoise.length < j) {
        this.candNoise.push(new SceneRandom(
          candidateSeed(this.candBase, this.candNoise.length + 1)));
      }
      const rng = this.candNoise[j - 1];
      for (let i = 0; i < N; i++) xT[j * N + i] = gauss(rng);
    }
    return this.sampleChunks(cond, xT, k);
  }

  async act(frame: Uint8Array, proprioRaw: Float32Array, instr: number[]):
      Promise<[number, number, number]> {
    if (this.buffer.length === 0) {
      const prev = this.prevFrame ?? frame;
      const cond = await this.condition(
        this.feeds(frame, prev, proprioRaw, instr));
      const hook = this.planHook;
      let chunk: Float32Array;
      if (hook === null) {
        chunk = await this.sampleChunk(cond, null);
      } else {
        const chunks = hook.k > 1 ? await this.sampleCandidates(cond, hook.k)
          : [await this.sampleChunk(cond, null)];
        const best = await hook.plan({ frame, prev, proprio: proprioRaw,
                                       instr, chunks });
        if (!(best >= 0 && best < chunks.length)) {
          throw new Error(`plan hook chose ${best} of ${chunks.length}`);
        }
        chunk = chunks[best];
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
