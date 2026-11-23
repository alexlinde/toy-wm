/**
 * The learned world model in the browser (R9 #31): `slots` seed 0 of R9
 * #28, exported by scripts/export_wm_web.py (web/public/model/wm/). It
 * reads what the policy reads at a re-plan (frame t, frame t-1, raw
 * proprioception; never simulator state), encodes it into a 391-number
 * latent, steps the latent 8 control steps per candidate plan and reads
 * object positions out of it. The lab reference is
 * research/artifacts/r9h_chooser.py's `wm:` path (wm_positions); the
 * fixture web/fixtures/wm_io.json is written from it.
 *
 *  - WorldModelRunner: the two graphs (encode, 8-step roll; dynamic batch
 *    over candidates) and forecast().
 *  - The chooser of R9 #20 / #27 (planScorer, scoreOf, chooseBest,
 *    goalOf): each candidate scored by its 8-step forecast, instructed
 *    object nearest its destination (rounded to 0.25 u, Python's
 *    round-half-even), tie to the gripper nearest the object, then the
 *    lowest index. The rule is selected by destination kind (planScorer):
 *    a stack's resting point is on the plan's forecast base
 *    (research/artifacts/r9t_wm_stack.md).
 *  - ForecastHook: a PlanHook (lib/policy.ts) that forecasts each re-plan
 *    for the page and, with k > 1, chooses. The page attaches it only
 *    while its "World model" switch is on, with k = the manifest's
 *    chooser.k.
 */

import * as ort from "onnxruntime-web";
import type { PlanContext, PlanHook } from "./policy";
import { OBS_PX } from "./raster";
import { C, Shape, WORLD_VERSION, objectHalfWidth } from "./scenes";
import { DEST_OBJ, DEST_PED, N_OBJ_COLORS } from "./scenes4";

export const WM_LATENT = 391;
export const WM_STATE_DIM = 11;
export const WM_ROLL_STEPS = 8;
/** #20's score rounding (r9h_chooser.CAND_SIZE) */
export const CAND_SIZE = 0.25;

/** web/public/model/wm/manifest.json (scripts/export_wm_web.py). */
export interface WMManifest {
  id: string;
  variant: string;
  encode_file: string;
  roll_file: string;
  latent: number;
  state_dim: number;
  n_colors: number;
  layout: { tok: number; n_ent: number; presence_offset: number;
            colour_presence: number[]; ped_x: number; read_slot: string;
            read_eff: number[] };
  pos_scale: number;
  pos_shift: number;
  roll_steps: number;
  /** positions / dest_obj / stack_goal: written by the export from the
   * stack note on (r9t_wm_stack.md); the graphs are unchanged by it */
  chooser: { k: number; cand_size: number; horizon: number;
             positions?: string[]; dest_obj?: number; stack_goal?: string };
  ckpt: { path: string; sha256: string; step: number | null;
          seed: number | null };
  policy_ckpt: { path: string; sha256: string; step: number | null };
  accuracy: string;
  world_version: number;
  constants_hash: string;
  obs_px: number;
  parity: Record<string, number | boolean>;
}

/** Positions read out of a latent, world units. */
export interface WMReading {
  /** (x, z) per object colour id 0..3 (meaningful where present) */
  slots: [number, number][];
  eff: [number, number];
  latched: number;
}

export interface Forecast {
  /** the model's own presence per colour id at the re-plan (0..1) */
  presence: number[];
  /** its pedestal x, world units */
  pedX: number;
  /** the read-out of the current frame */
  now: WMReading;
  /** per plan: the read-out after its first 8 (binarised) steps */
  after: WMReading[];
  /** raw outputs (tests): z [391], read [11], z8 [P*391], read8 [P*11] */
  z: Float32Array;
  read: Float32Array;
  z8: Float32Array;
  read8: Float32Array;
}

const denorm = (v: number) => (v + 1.0) * 32.0;

/** read [.., 11] at row r -> world units (state.py layout). */
export function readingOf(read: ArrayLike<number>, r: number): WMReading {
  const o = r * WM_STATE_DIM;
  const slots: [number, number][] = [];
  for (let c = 0; c < N_OBJ_COLORS; c++) {
    slots.push([denorm(read[o + 2 * c]), denorm(read[o + 2 * c + 1])]);
  }
  return { slots, eff: [denorm(read[o + 8]), denorm(read[o + 9])],
           latched: read[o + 10] };
}

/** The first `steps` actions of a plan ([h][dim]) as executed: dx, dz as
 * drawn, grip binarised at 0.5 (r9h_chooser.binarised). */
export function binarisedSteps(plan: ArrayLike<number>, steps: number):
    Float32Array {
  if (plan.length < steps * 3) {
    throw new Error(`plan has ${plan.length / 3} steps, need ${steps}`);
  }
  const out = new Float32Array(steps * 3);
  for (let i = 0; i < steps; i++) {
    out[i * 3] = plan[i * 3];
    out[i * 3 + 1] = plan[i * 3 + 1];
    out[i * 3 + 2] = plan[i * 3 + 2] > 0.5 ? 1 : 0;
  }
  return out;
}

function f32(u8: Uint8Array): Float32Array {
  const out = new Float32Array(u8.length);
  for (let i = 0; i < u8.length; i++) out[i] = u8[i];
  return out;
}

export class WorldModelRunner {
  private manifest: WMManifest | null = null;
  private enc: ort.InferenceSession | null = null;
  private roll: ort.InferenceSession | null = null;
  private baseUrl = "";
  /** session factory (browser: onnxruntime-web; node tests swap it). */
  createSession: (url: string) => Promise<ort.InferenceSession> =
    (url) => ort.InferenceSession.create(url, { executionProviders: ["wasm"] });

  async loadManifest(baseUrl: string): Promise<WMManifest> {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    const res = await fetch(`${baseUrl}/manifest.json`);
    if (!res.ok) throw new Error(`fetch manifest.json: HTTP ${res.status}`);
    const m: WMManifest = await res.json();
    this.useManifest(m, baseUrl);
    return m;
  }

  get loadedManifest(): WMManifest | null {
    return this.manifest;
  }

  useManifest(m: WMManifest, baseUrl: string): void {
    if (m.obs_px !== OBS_PX || m.world_version !== WORLD_VERSION) {
      throw new Error(`world model is for world v${m.world_version} at ` +
                      `${m.obs_px} px; this viewer is v${WORLD_VERSION} at ` +
                      `${OBS_PX} px`);
    }
    if (m.variant !== "slots" || m.latent !== WM_LATENT
        || m.state_dim !== WM_STATE_DIM || m.roll_steps !== WM_ROLL_STEPS
        || m.n_colors !== N_OBJ_COLORS || m.chooser.cand_size !== CAND_SIZE) {
      throw new Error(`world-model manifest does not match this viewer ` +
                      `(${m.variant}, latent ${m.latent}, roll ` +
                      `${m.roll_steps})`);
    }
    const c = m.chooser;
    if ((c.dest_obj !== undefined && c.dest_obj !== DEST_OBJ)
        || (c.positions !== undefined
            && c.positions.join(",") !== CHOOSER_POSITIONS.join(","))) {
      throw new Error(`world-model chooser reads ${c.positions?.join(",")} `
                      + `with stack destination ${c.dest_obj}; this viewer `
                      + `reads ${CHOOSER_POSITIONS.join(",")} with ${DEST_OBJ}`);
    }
    this.manifest = m;
    this.baseUrl = baseUrl;
  }

  async load(): Promise<void> {
    const m = this.manifest;
    if (!m) throw new Error("world-model manifest not loaded");
    if (!this.enc) {
      this.enc = await this.createSession(`${this.baseUrl}/${m.encode_file}`);
    }
    if (!this.roll) {
      this.roll = await this.createSession(`${this.baseUrl}/${m.roll_file}`);
    }
  }

  isLoaded(): boolean {
    return this.enc !== null && this.roll !== null;
  }

  /** E: raw frames t and t-1 (uint8 [OBS_PX*OBS_PX*3]) and raw proprio
   * [4] -> the latent [391] and its read-out [11]. */
  async encode(frame: Uint8Array, prev: Uint8Array, proprio: Float32Array):
      Promise<{ z: Float32Array; read: Float32Array }> {
    if (!this.enc) throw new Error("world model not loaded (call load)");
    const out = await this.enc.run({
      obs_t: new ort.Tensor("float32", f32(frame), [1, OBS_PX, OBS_PX, 3]),
      obs_tm1: new ort.Tensor("float32", f32(prev), [1, OBS_PX, OBS_PX, 3]),
      proprio: new ort.Tensor("float32", Float32Array.from(proprio), [1, 4]),
    });
    return { z: out["z"].data as Float32Array,
             read: out["read"].data as Float32Array };
  }

  /** The latent z [391] rolled 8 steps under each of B executed-action
   * rows (actions [B*8*3]) in one batched call -> z8 [B*391], read8
   * [B*11]. */
  async rollFrom(z: Float32Array, actions: Float32Array, b: number):
      Promise<{ z8: Float32Array; read8: Float32Array }> {
    if (!this.roll) throw new Error("world model not loaded (call load)");
    if (actions.length !== b * WM_ROLL_STEPS * 3 || z.length !== WM_LATENT) {
      throw new Error(`rollFrom: z ${z.length}, actions ${actions.length} ` +
                      `for ${b} rows`);
    }
    const zb = new Float32Array(b * WM_LATENT);
    for (let r = 0; r < b; r++) zb.set(z, r * WM_LATENT);
    const out = await this.roll.run({
      z: new ort.Tensor("float32", zb, [b, WM_LATENT]),
      actions: new ort.Tensor("float32", actions, [b, WM_ROLL_STEPS, 3]),
    });
    return { z8: out["z8"].data as Float32Array,
             read8: out["read8"].data as Float32Array };
  }

  /** The forecast of r9h_chooser.wm_positions for every plan ([h][dim],
   * at least 8 steps; grip binarised here) from what the policy sees. */
  async forecast(frame: Uint8Array, prev: Uint8Array, proprio: Float32Array,
                 plans: ArrayLike<number>[]): Promise<Forecast> {
    const m = this.manifest;
    if (!m) throw new Error("world-model manifest not loaded");
    const { z, read } = await this.encode(frame, prev, proprio);
    const b = plans.length;
    const acts = new Float32Array(b * WM_ROLL_STEPS * 3);
    plans.forEach((p, r) => acts.set(binarisedSteps(p, WM_ROLL_STEPS),
                                     r * WM_ROLL_STEPS * 3));
    const { z8, read8 } = await this.rollFrom(z, acts, b);
    const after: WMReading[] = [];
    for (let r = 0; r < b; r++) after.push(readingOf(read8, r));
    return {
      presence: m.layout.colour_presence.map((i) => z[i]),
      pedX: denorm(z[m.layout.ped_x]), now: readingOf(read, 0), after,
      z, read, z8, read8,
    };
  }
}

// ---- the chooser (R9 #20 / #27; r9h_chooser.score_of) -----------------------

/** Python's round() on a float: half to even. */
export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** What the chooser reads of a scene: the layout the page built it from
 * (Scene4Spec satisfies it). Not simulator state, and never a forecast
 * input: it only places the destination the score measures to. */
export interface GoalScene {
  objects: { shape: Shape; colorIdx: number }[];
  tileXa: number;
  tileXb: number;
  tileColors: [number, number];
  pedX: number;
}

/** r9h_chooser.goal_of: the delivered resting point (x, z) of the
 * instructed object's centre, for instruction ids [object colour,
 * destination: a tile colour id or DEST_PED]; null when the scene has no
 * such object or destination. A stack's resting point moves with the
 * base and is read from the forecast (planScorer), not from the scene. */
export function goalOf(s: GoalScene, instr: number[]):
    [number, number] | null {
  const obj = s.objects.find((o) => o.colorIdx === instr[0]);
  if (!obj) return null;
  const half = objectHalfWidth(obj.shape);
  const dest = instr[1];
  if (dest === DEST_OBJ) {
    throw new Error("goalOf: a stack's resting point is on the forecast "
                    + "base (planScorer)");
  }
  if (dest === DEST_PED) return [s.pedX, C.groundZ + C.pedHeight + half];
  const x = dest === s.tileColors[0] ? s.tileXa
    : dest === s.tileColors[1] ? s.tileXb : null;
  return x === null ? null : [x, C.groundZ + half];
}

/** The names of ChooserPos's fields (the manifest's chooser.positions). */
export const CHOOSER_POSITIONS = ["obj_x", "obj_z", "eff_x", "eff_z",
                                  "base_x", "base_z"];

/** One plan's positions as the chooser reads them (r9h_chooser
 * wm_positions): (obj_x, obj_z, eff_x, eff_z, base_x, base_z), base =
 * the other object (a stack's base). */
export type ChooserPos = [number, number, number, number, number, number];

/** r9h_chooser.score_of on pos = (obj_x, obj_z, eff_x, eff_z, ...):
 * (object to resting point, rounded to CAND_SIZE; gripper to object). */
export function scoreOf(pos: readonly number[],
                        goal: [number, number]): [number, number] {
  const d = Math.hypot(pos[0] - goal[0], pos[1] - goal[1]);
  const g = Math.hypot(pos[2] - pos[0], pos[3] - pos[1]);
  return [roundHalfEven(d / CAND_SIZE) * CAND_SIZE, g];
}

/** How far the forecast leaves the instructed object from its
 * destination, world units: the x-distance to the goal's x, the same
 * measure as the distance in the read-out (so forecast and outcome
 * can be compared), not rounded. scoreOf ranks plans by the rounded
 * distance to the resting point, which also counts height. */
export function goalDistance(pos: readonly number[],
                             goal: [number, number]): number {
  return Math.abs(pos[0] - goal[0]);
}

/** The kind of destination an instruction names: a tile, the pedestal,
 * or the other object (a stack, R9 #44). */
export type DestKind = "tile" | "ped" | "obj";

export function destKindOf(dest: number): DestKind {
  return dest === DEST_OBJ ? "obj" : dest === DEST_PED ? "ped" : "tile";
}

/** One plan's chooser score and the live line's distance. */
export interface PlanScore {
  score: [number, number];
  /** the point the score measured to (fixed for a tile or the pedestal;
   * on this plan's forecast base for a stack) */
  goal: [number, number];
  /** the instructed object's predicted horizontal distance to its
   * destination, u (|obj_x - goal_x|; the read-out's measure) */
  distance: number;
}

/** A plan's positions -> its score. */
export type PlanScorer = (pos: ChooserPos) => PlanScore;

/** The chooser's scoring rule for an instruction [object colour,
 * destination] in a scene, selected by destination kind; null when the
 * scene has no such object or destination (the hook then executes plan
 * 0). Tile and pedestal: r9h_chooser.score_of against goalOf's fixed
 * resting point. Stack (research/artifacts/r9t_wm_stack.md): the same
 * score against the resting point on the plan's forecast base
 * (stackGoal). */
export function planScorer(s: GoalScene, instr: number[]): PlanScorer | null {
  const at = (goal: [number, number], pos: ChooserPos): PlanScore =>
    ({ score: scoreOf(pos, goal), goal, distance: goalDistance(pos, goal) });
  switch (destKindOf(instr[1])) {
    case "obj": {
      const tgt = s.objects.find((o) => o.colorIdx === instr[0]);
      if (!tgt) return null;
      return (pos) => at(stackGoal(pos, tgt.shape), pos);
    }
    case "tile":
    case "ped": {
      const goal = goalOf(s, instr);
      if (goal === null) return null;
      return (pos) => at(goal, pos);
    }
  }
}

/** The other object's colour id (a stack's base; read for every
 * instruction, used only by a stack's score), or null. */
export function baseColourOf(s: GoalScene, colour: number): number | null {
  return s.objects.find((o) => o.colorIdx !== colour)?.colorIdx ?? null;
}

/** min over (rounded object distance, gripper distance, index). */
export function chooseBest(scores: [number, number][]): number {
  let best = 0;
  for (let j = 1; j < scores.length; j++) {
    const a = scores[j], b = scores[best];
    if (a[0] < b[0] || (a[0] === b[0] && a[1] < b[1])) best = j;
  }
  return best;
}

/** One forecast read-out -> ChooserPos for the instructed colour and
 * the base colour. */
export function positionsOf(r: WMReading, colour: number, base: number):
    ChooserPos {
  return [r.slots[colour][0], r.slots[colour][1], r.eff[0], r.eff[1],
          r.slots[base][0], r.slots[base][1]];
}

/** The instructed object's forecast, the gripper's and the base's, per
 * plan, as wm_positions returns them. */
export function chooserPositions(f: Forecast, colour: number, base: number):
    ChooserPos[] {
  return f.after.map((r) => positionsOf(r, colour, base));
}

/** r9h_chooser.stack_goal: the resting point of the target on top of the
 * FORECAST base (truth.rests_on's geometry): (base_x, base_z +
 * blockHalf + the target's half width). The base of a legal stack is a
 * block. */
export function stackGoal(pos: ChooserPos, targetShape: Shape):
    [number, number] {
  return [pos[4], pos[5] + C.blockHalf + objectHalfWidth(targetShape)];
}

// ---- the hook the page attaches ----------------------------------------------

/** What the page draws for one re-plan. */
export interface ForecastView {
  /** the model's presence per colour id at the re-plan */
  presence: number[];
  /** where it expects each colour after the 8 steps about to run */
  after: WMReading;
  /** the plan executed, 0-based (the page numbers plans from 1) */
  chosen: number;
  k: number;
  /** chooser scores (k > 1 with a goal), else null */
  scores: [number, number][] | null;
  /** the instructed object's colour id (k > 1 with a goal), else null */
  instructed: number | null;
  /** its forecast (x, z) after the 8 steps of each plan, index-aligned
   * with the plans (k > 1 with a goal), else null */
  candidates: [number, number][] | null;
  /** the chosen plan's predicted x-distance of the instructed object to
   * its destination (k > 1 with a goal), else null */
  distance: number | null;
  /** the instruction's destination id (tile colour id, DEST_PED or
   * DEST_OBJ), same condition as `distance`, else null */
  dest: number | null;
  /** a stack's base (dest DEST_OBJ): its colour id and shape, else null */
  base: { colour: number; shape: Shape } | null;
  /** wall-clock ms of the forecast (and choice) */
  ms: number;
}

export class ForecastHook implements PlanHook {
  readonly k: number;
  private readonly wm: WorldModelRunner;
  private readonly scene: () => GoalScene | null;
  private readonly onForecast: (v: ForecastView) => void;

  /** k: the chooser's K (tests also use 1). */
  constructor(wm: WorldModelRunner, scene: () => GoalScene | null, k: number,
              onForecast: (v: ForecastView) => void) {
    if (!Number.isInteger(k) || k < 1) throw new Error(`bad k ${k}`);
    this.wm = wm;
    this.scene = scene;
    this.k = k;
    this.onForecast = onForecast;
  }

  async plan(ctx: PlanContext): Promise<number> {
    const t0 = typeof performance !== "undefined" ? performance.now()
      : Date.now();
    const f = await this.wm.forecast(ctx.frame, ctx.prev, ctx.proprio,
                                     ctx.chunks);
    let chosen = 0;
    let scores: [number, number][] | null = null;
    let instructed: number | null = null;
    let candidates: [number, number][] | null = null;
    let distance: number | null = null;
    let dest: number | null = null;
    let base: { colour: number; shape: Shape } | null = null;
    const s = this.scene();
    const scorer = s && ctx.chunks.length > 1 ? planScorer(s, ctx.instr)
      : null;
    const bc = s ? baseColourOf(s, ctx.instr[0]) : null;
    if (s && scorer !== null && bc !== null) {
      const pos = chooserPositions(f, ctx.instr[0], bc);
      const ps = pos.map(scorer);
      scores = ps.map((p) => p.score);
      chosen = chooseBest(scores);
      instructed = ctx.instr[0];
      candidates = pos.map((p) => [p[0], p[1]]);
      distance = ps[chosen].distance;
      dest = ctx.instr[1];
      if (dest === DEST_OBJ) {
        const b = s.objects.find((o) => o.colorIdx === bc);
        base = b ? { colour: bc, shape: b.shape } : null;
      }
    }
    const t1 = typeof performance !== "undefined" ? performance.now()
      : Date.now();
    this.onForecast({ presence: f.presence, after: f.after[chosen], chosen,
                      k: ctx.chunks.length, scores, instructed, candidates,
                      distance, dest, base, ms: t1 - t0 });
    return chosen;
  }
}
