/**
 * Multi-arm browser policy runner: mirrors toy_wm/train/policy.py
 * CheckpointPolicy — predict T_p=16, execute T_a=8, replan with fresh
 * 2-frame obs.
 *
 * ddpm (the frozen base dp): cond once + a DDIM-10 (default) or 100-step
 * DDPM sampling loop over the exported denoiser (fixed_small variance,
 * clip_sample, faithful to heads/dp.py). The dp noise stream is
 * NON-CONTRACT (PCG32 + Box-Muller here vs torch's generator in the
 * lab); the export gates eps-parity instead.
 *
 * rl (R6, toy_wm/rl/policy.py RLPolicy at deploy): per replan, the frozen
 * base dp decodes N draws with ONE batched DDIM-10 loop (eps graph with a
 * dynamic batch axis: 10 calls of batch N), the rl_score graph returns
 * the mean-edited draws and the critic TARGET ensemble Q over base ∪
 * edited, and this file does the rest: a random pair of distinct heads,
 * min over the pair, argmax, execute the first 8 steps. Draw noise and
 * the head pair come from the browser's own (non-contract) RNG.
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

export interface ManifestModel {
  kind: "ddpm" | "rl";
  cond_file?: string;
  eps_file?: string;
  score_file?: string;
  heldout: string;
  ckpt: string;
  step?: number;
  schedule?: DPSchedule;
  // rl only
  base_arm?: string;
  run?: string;
  base_ckpt?: string;
  base_run?: string;
  n_draws?: number;
  beta?: number;
  n_heads?: number;
  ddim_steps?: number;
}

export interface Manifest {
  code_git_sha: string;
  models: Record<string, ManifestModel>;
  r6_tasks?: Record<string, string[]>;
}

/** What the RL arm decided at its last replan (UI readout). */
export interface RLDecision {
  replan: number;
  idx: number;          // index into base(0..N-1) ∪ edited(N..2N-1)
  fromEdit: boolean;
  q: number;            // min-2 target Q of the chosen candidate
  bestBaseQ: number;
  bestEditQ: number;
  pair: [number, number];
  ms: number;
}

/** Two distinct heads of n (browser RNG; non-contract). */
export function headPair(rng: SceneRandom, n: number): [number, number] {
  const a = rng.randbelow(n);
  let b = rng.randbelow(n - 1);
  if (b >= a) b += 1;
  return [a, b];
}

/** min over the head pair, argmax over the C candidates (first max wins,
 * as torch.max does for ties). q is row-major [nHeads, C]. */
export function selectCandidate(q: Float32Array | number[], nCand: number,
                                pair: [number, number]):
    { idx: number; qm: Float32Array } {
  const qm = new Float32Array(nCand);
  let idx = 0;
  for (let c = 0; c < nCand; c++) {
    qm[c] = Math.min(q[pair[0] * nCand + c], q[pair[1] * nCand + c]);
    if (qm[c] > qm[idx]) idx = c;
  }
  return { idx, qm };
}

const yieldToUI = () => new Promise<void>((r) => setTimeout(r, 0));

function gauss(rng: SceneRandom): number {
  const u1 = rng.uniform01();
  const u2 = rng.uniform01();
  return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
}

/** Loaded ONNX sessions keyed by file name, shareable between runners
 * (e.g. the Compare view: the RL arm reuses its base's cond/eps graphs,
 * so two runners load each file once). Holds sessions only — all
 * per-episode state lives in the PolicyRunner. */
export class SessionCache {
  readonly files: Record<string, Promise<ort.InferenceSession>> = {};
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

export class PolicyRunner {
  private manifest: Manifest | null = null;
  private sessions: Record<string, ort.InferenceSession> = {};
  private arm = "";
  private buffer: number[][] = [];
  private prevFrame: Uint8Array | null = null;
  private noise = new SceneRandom(BigInt(12345));
  private baseUrl = "";
  private fileSessions: Record<string, Promise<ort.InferenceSession>>;
  private replans = 0;
  /** last RL replan decision (null for non-rl arms / before the first). */
  lastDecision: RLDecision | null = null;
  /** TEST HOOK (never set by the UI): pin the next RL replan's draw noise
   * x_T [N,3,H] and head pair, to cross-check against the lab's
   * act_batch on its own pinned noise (fixtures/policy_io_r6.json). */
  injectNext: { xT: Float32Array; pair: [number, number] } | null = null;
  /** session factory (browser: onnxruntime-web; node tests may swap it). */
  createSession: (url: string) => Promise<ort.InferenceSession> =
    (url) => ort.InferenceSession.create(url, { executionProviders: ["wasm"] });

  constructor(cache?: SessionCache) {
    this.fileSessions = (cache ?? new SessionCache()).files;
  }

  /** Fetch the manifest only; model graphs load lazily per arm
   * (loadArm), shared by file name (the R6 RL arm reuses its base's
   * cond/eps graphs). */
  async loadManifest(baseUrl: string): Promise<Manifest> {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    const m: Manifest = await (await fetch(`${baseUrl}/manifest.json`)).json();
    this.manifest = m;
    this.baseUrl = baseUrl;
    return m;
  }

  /** Node/test entry: adopt an already-parsed manifest + base path. */
  useManifest(m: Manifest, baseUrl: string): void {
    this.manifest = m;
    this.baseUrl = baseUrl;
  }

  private file(name: string): Promise<ort.InferenceSession> {
    if (!this.fileSessions[name]) {
      const p = this.createSession(`${this.baseUrl}/${name}`);
      // a failed load must not poison the cache (retry on next loadArm)
      p.catch(() => { delete this.fileSessions[name]; });
      this.fileSessions[name] = p;
    }
    return this.fileSessions[name];
  }

  /** Load (once) every graph an arm needs. */
  async loadArm(arm: string): Promise<void> {
    const spec = this.manifest?.models[arm];
    if (!spec) throw new Error(`unknown arm ${arm}`);
    this.sessions[`${arm}_cond`] = await this.file(spec.cond_file!);
    this.sessions[`${arm}_eps`] = await this.file(spec.eps_file!);
    if (spec.kind === "rl") {
      this.sessions[`${arm}_score`] = await this.file(spec.score_file!);
    }
  }

  isLoaded(arm: string): boolean {
    const spec = this.manifest?.models[arm];
    if (!spec) return false;
    return `${arm}_eps` in this.sessions
      && (spec.kind !== "rl" || `${arm}_score` in this.sessions);
  }

  arms(): string[] {
    return this.manifest ? Object.keys(this.manifest.models) : [];
  }

  /** Select an arm (call loadArm first; act() throws if not loaded). */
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
    this.replans = 0;
    this.lastDecision = null;
  }

  /** Re-seed the browser noise stream (non-contract; lets a headless
   * driver or the UI pin a replayable stream). */
  seedNoise(seed: bigint): void {
    this.noise = new SceneRandom(seed);
  }

  private obsFeeds(frame: Uint8Array, prev: Uint8Array,
                   proprio: Float32Array) {
    const f32 = (u8: Uint8Array) => {
      const out = new Float32Array(u8.length);
      for (let i = 0; i < u8.length; i++) out[i] = u8[i];
      return out;
    };
    const feeds: Record<string, ort.Tensor> = {
      obs_t: new ort.Tensor("float32", f32(frame), [1, 64, 64, 3]),
      obs_tm1: new ort.Tensor("float32", f32(prev), [1, 64, 64, 3]),
      proprio: new ort.Tensor("float32", proprio, [1, 4]),
    };
    return feeds;
  }

  /** dp sampling. Full mode = DDPM-100 ancestral (heads/dp.py sample(),
   * fixed_small + clip). Fast mode = DDIM (eta=0) over `ddimSteps`
   * timesteps — DP's own real-time deployment recipe; 10x fewer denoiser
   * passes, which is what phone-browser WASM needs. */
  ddimSteps = 10; // 0 => full DDPM-100

  private async ddpmSample(cond: ort.Tensor): Promise<Float32Array> {
    const spec = this.manifest!.models[this.arm];
    const sch = spec.schedule!;
    const sess = this.sessions[`${this.arm}_eps`];
    const N = 3 * HORIZON;
    let x = new Float32Array(N);
    for (let i = 0; i < N; i++) x[i] = gauss(this.noise);

    const runEps = async (xa: Float32Array, k: number) =>
      (await sess.run({
        x: new ort.Tensor("float32", xa, [1, 3, HORIZON]),
        t: new ort.Tensor("int64", BigInt64Array.from([BigInt(k)]), [1]),
        cond,
      }))["eps"].data as Float32Array;

    if (this.ddimSteps > 0) {
      // DDIM eta=0 over a descending subsequence of timesteps
      const K = this.ddimSteps;
      const taus: number[] = [];
      for (let j = K - 1; j >= 0; j--) {
        taus.push(Math.round((j * (sch.n_steps - 1)) / (K - 1)));
      }
      for (let j = 0; j < taus.length; j++) {
        const k = taus[j];
        const abNext = j + 1 < taus.length ? sch.abar[taus[j + 1]] : 1.0;
        const ab = sch.abar[k];
        const eps = await runEps(x, k);
        const next = new Float32Array(N);
        for (let i = 0; i < N; i++) {
          let x0 = (x[i] - Math.sqrt(1 - ab) * eps[i]) / Math.sqrt(ab);
          x0 = Math.max(-1, Math.min(1, x0));
          next[i] = j + 1 < taus.length
            ? Math.sqrt(abNext) * x0 + Math.sqrt(1 - abNext) * eps[i]
            : x0;
        }
        x = next;
      }
    } else {
      for (let k = sch.n_steps - 1; k >= 0; k--) {
        const eps = await runEps(x, k);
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

  /** N base draws with ONE batched DDIM (eta=0) loop: x [N,3,H], t [N],
   * cond tiled to [N,c] — 10 eps calls total (not 10*N). Arithmetic is
   * the per-element DDIM branch of ddpmSample (numpy twin in
   * scripts/export_web.py ts_ddim_draws, gated against
   * toy_wm/rl/base.py BaseProposer.draws). -> first-8 windows [N,8,3]. */
  async ddimDraws(cond: Float32Array, n: number, eps: ort.InferenceSession,
                  sch: DPSchedule, nDdim: number,
                  xT: Float32Array | null): Promise<Float32Array> {
    const L = 3 * HORIZON;
    const cDim = cond.length;
    const condB = new Float32Array(n * cDim);
    for (let r = 0; r < n; r++) condB.set(cond, r * cDim);
    const condT = new ort.Tensor("float32", condB, [n, cDim]);
    let x = new Float32Array(n * L);
    if (xT !== null) x.set(xT);
    else for (let i = 0; i < x.length; i++) x[i] = gauss(this.noise);
    const taus: number[] = [];
    for (let j = nDdim - 1; j >= 0; j--) {
      taus.push(Math.round((j * (sch.n_steps - 1)) / (nDdim - 1)));
    }
    for (let j = 0; j < taus.length; j++) {
      const k = taus[j];
      const last = j + 1 >= taus.length;
      const ab = sch.abar[k];
      const abNext = last ? 1.0 : sch.abar[taus[j + 1]];
      const tk = new BigInt64Array(n).fill(BigInt(k));
      const e = (await eps.run({
        x: new ort.Tensor("float32", x, [n, 3, HORIZON]),
        t: new ort.Tensor("int64", tk, [n]),
        cond: condT,
      }))["eps"].data as Float32Array;
      const next = new Float32Array(n * L);
      for (let i = 0; i < next.length; i++) {
        let x0 = (x[i] - Math.sqrt(1 - ab) * e[i]) / Math.sqrt(ab);
        x0 = Math.max(-1, Math.min(1, x0));
        next[i] = last ? x0
          : Math.sqrt(abNext) * x0 + Math.sqrt(1 - abNext) * e[i];
      }
      x = next;
      await yieldToUI();
    }
    // [N,3,H] -> first EXEC_HORIZON steps as [N,8,3], clipped
    const out = new Float32Array(n * EXEC_HORIZON * 3);
    for (let r = 0; r < n; r++) {
      for (let h = 0; h < EXEC_HORIZON; h++) {
        for (let d = 0; d < 3; d++) {
          out[(r * EXEC_HORIZON + h) * 3 + d] = Math.max(-1, Math.min(1,
            x[r * L + d * HORIZON + h]));
        }
      }
    }
    return out;
  }

  /** One R6 replan: base draws -> rl_score -> pair/min/argmax. Returns
   * the chosen CONTINUOUS window [8*3] (execution clips/binarizes). */
  async rlReplan(feeds: Record<string, ort.Tensor>): Promise<Float32Array> {
    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    const spec = this.manifest!.models[this.arm];
    const n = spec.n_draws!;
    const nH = spec.n_heads!;
    const condOut = await this.sessions[`${this.arm}_cond`].run(feeds);
    const cond = condOut["cond"].data as Float32Array;
    const inj = this.injectNext;
    this.injectNext = null;
    const draws = await this.ddimDraws(cond, n, this.sessions[`${this.arm}_eps`],
                                       spec.schedule!, spec.ddim_steps!,
                                       inj ? inj.xT : null);
    const out = await this.sessions[`${this.arm}_score`].run({
      ...feeds,
      draws: new ort.Tensor("float32", draws, [n, EXEC_HORIZON, 3]),
    });
    const edited = out["edited"].data as Float32Array;
    const q = out["q"].data as Float32Array;
    const pair = inj ? inj.pair : headPair(this.noise, nH);
    const { idx, qm } = selectCandidate(q, 2 * n, pair);
    let bestBase = -Infinity, bestEdit = -Infinity;
    for (let c = 0; c < n; c++) bestBase = Math.max(bestBase, qm[c]);
    for (let c = n; c < 2 * n; c++) bestEdit = Math.max(bestEdit, qm[c]);
    const W = EXEC_HORIZON * 3;
    const chosen = idx < n ? draws.slice(idx * W, (idx + 1) * W)
      : edited.slice((idx - n) * W, (idx - n + 1) * W);
    this.lastDecision = {
      replan: this.replans, idx, fromEdit: idx >= n, q: qm[idx],
      bestBaseQ: bestBase, bestEditQ: bestEdit, pair,
      ms: (typeof performance !== "undefined" ? performance.now() : 0) - t0,
    };
    this.replans += 1;
    return chosen;
  }

  async act(frame: Uint8Array, proprioRaw: Float32Array):
      Promise<[number, number, number]> {
    if (!this.manifest) throw new Error("model not loaded");
    if (this.buffer.length === 0) {
      const prev = this.prevFrame ?? frame;
      const feeds = this.obsFeeds(frame, prev, proprioRaw);
      let chunk: Float32Array;
      const kind = this.manifest.models[this.arm].kind;
      if (!this.isLoaded(this.arm)) {
        throw new Error(`arm ${this.arm} not loaded (call loadArm)`);
      }
      if (kind === "rl") {
        chunk = await this.rlReplan(feeds);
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
