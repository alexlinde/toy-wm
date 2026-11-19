/**
 * Demonstrations (a page feature with no Python counterpart): the person
 * takes over the gripper, the page records every control step it takes,
 * and the recordings are exported for the lab to replay exactly.
 *
 * Everything here is pure (no React, no DOM): the pointer / key -> action
 * mapping, the "take a step?" rule, the recorder, the finish (settle,
 * then the lab rule), the export file and the browser store. The export
 * format (DemoFile, "toy-wm-demo/1") is a contract with the lab's
 * importer; its one TypeScript definition is here, and
 * fixtures/demo_export.json (tests/demo.test.ts) is a file the page
 * would write.
 *
 * Replay contract: build the scene's World, set `start` (every body's
 * x, z, vx, vz; the gripper; the latch; the previous grip command), then
 * World.step each of `actions` in order: the state after step t equals
 * `checkpoints` (every CHECKPOINT_EVERY steps and after the last) and,
 * after the last, `end`, bit for bit. Then `settle_steps` still steps
 * ([0, 0, end.grip_cmd_prev]) give the state `verified` was decided on.
 */

import { SETTLE_CAP, SETTLE_QUIET, allSlow } from "./drag";
import { E, Engine, engineState, setEngineState } from "./engine";
import { World } from "./episode";
import { Pair } from "./lang";
import { STILL_CAP_FACTOR, trackerForPairs } from "./loop";
import { C } from "./scenes";
import { Scene4Spec } from "./scenes4";

export const DEMO_FORMAT = "toy-wm-demo/1";
/** The most control steps one demonstration records; at the cap it
 * finishes itself. */
export const DEMO_CAP = 600;
/** A checkpoint after every this many recorded steps (and the last). */
export const CHECKPOINT_EVERY = 8;
/** Arrow keys with Shift: this fraction of full speed. */
export const KEY_SLOW = 0.3;
/** The pointer is reached when the gripper is this close on an axis, u
 * (finer than a canvas pixel): that axis's action is then 0, so a
 * pointer held still records nothing once the gripper is there. */
export const POINTER_DEAD = 0.05;
/** scenes4.SCENE_DICT_V: the lab's scene-dict format. */
export const SCENE_DICT_V = 5;

/** One control step's action as passed to World.step: [dx, dz, grip]. */
export type Action = [number, number, number];

export interface Pt { x: number; z: number }

// ---- the export format ("toy-wm-demo/1") -----------------------------------

/** A scene in the lab's dict format (scenes4.scene4_to_dict of a base
 * Scene4Spec; no instruction fields). */
export interface LabSceneDict {
  scene_id: string;
  seed_path: string;
  objects: { shape: string; color_idx: number; x0: number }[];
  tile_xa: number;
  tile_xb: number;
  tile_colors: number[];
  ped_x: number;
  eff_x0: number;
  eff_z0: number;
  v: number;
}

/** The full engine + world state; bodies in scene.objects order. */
export interface DemoState {
  eff_x: number;
  eff_z: number;
  grip_cmd_prev: 0 | 1;
  latched_idx: number | null;
  latch_dx: number;
  latch_dz: number;
  bodies: { x: number; z: number; vx: number; vz: number }[];
}

/** Positions after recorded step t. */
export interface DemoCheckpoint {
  t: number;
  eff: [number, number];
  bodies: [number, number][];
}

export interface Demo {
  id: string;
  /** ISO UTC */
  recorded_at: string;
  /** the page seed string */
  seed: string;
  seed_path: string;
  /** the seed's scene as generated (start positions, no instruction) */
  scene: LabSceneDict;
  /** the instruction as the language model read it */
  words: string[];
  /** what the words mean on the frame the instruction started on */
  meant: Pair[] | null;
  /** what the language model understood */
  grounded: Pair[];
  /** the pair demonstrated */
  pair: Pair;
  /** control steps of the run whose pair is demonstrated, before it was
   * taken over (or before it ended) */
  policy_steps_before: number;
  /** an object was dragged in this scene before the demonstration */
  edited: boolean;
  start: DemoState;
  actions: Action[];
  checkpoints: DemoCheckpoint[];
  end: DemoState;
  settle_steps: number;
  /** the lab rule for `pair` after the settle; null: not checkable */
  verified: boolean | null;
}

/** Which models the page was running. */
export interface DemoPage {
  policy: string;
  policy_sha256: string;
  lang: string;
}

export interface DemoFile {
  format: typeof DEMO_FORMAT;
  saved_at: string;
  page: DemoPage;
  demos: Demo[];
}

/** A base scene in the lab's dict format, field for field (the lab's key
 * order). */
export function sceneLabDict(s: Scene4Spec): LabSceneDict {
  return {
    scene_id: s.sceneId,
    seed_path: s.seedPath,
    objects: s.objects.map((o) => ({ shape: o.shape, color_idx: o.colorIdx,
                                     x0: o.x0 })),
    tile_xa: s.tileXa,
    tile_xb: s.tileXb,
    tile_colors: [s.tileColors[0], s.tileColors[1]],
    ped_x: s.pedX,
    eff_x0: s.effX0,
    eff_z0: s.effZ0,
    v: SCENE_DICT_V,
  };
}

// ---- state capture / restore -----------------------------------------------

export function captureState(w: World): DemoState {
  const s = engineState(w.engine);
  return {
    eff_x: s.effX, eff_z: s.effZ, grip_cmd_prev: w.gripPrev ? 1 : 0,
    latched_idx: s.latchedIdx, latch_dx: s.latchDx, latch_dz: s.latchDz,
    bodies: s.bodies,
  };
}

/** Put a World (of the same scene) into a recorded state. */
export function restoreState(w: World, s: DemoState): void {
  setEngineState(w.engine, {
    effX: s.eff_x, effZ: s.eff_z, latchedIdx: s.latched_idx,
    latchDx: s.latch_dx, latchDz: s.latch_dz,
    bodies: s.bodies.map((b) => ({ x: b.x, z: b.z, vx: b.vx, vz: b.vz })),
  });
  w.gripPrev = s.grip_cmd_prev === 1;
}

export function checkpointOf(w: World, t: number): DemoCheckpoint {
  const e = w.engine;
  return { t, eff: [e.effX, e.effZ],
           bodies: e.bodies.map((b) => [b.x, b.z] as [number, number]) };
}

// ---- input -> action ---------------------------------------------------------

const clamp = (v: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, v));

/** Where the gripper can be nearest to a point: inside its reach, and
 * out of the pedestal (onto its nearer face), so a gripper that has got
 * there gets a zero action. */
export function reachable(eng: Engine, p: Pt): Pt {
  let x = clamp(p.x, E.effXLo, E.effXHi);
  let z = clamp(p.z, E.effZLo, E.effZHi);
  if (eng.pedX !== null) {
    const hw = E.pedHalfW + E.effectorRadius;
    const top = E.groundZ + E.pedHeight + E.effectorRadius;
    const dx = x - eng.pedX;
    const penX = hw - Math.abs(dx);
    const penTop = top - z;
    if (penX > 0 && penTop > 0) {
      if (penTop <= penX) z = top;
      else x = dx > 0 ? eng.pedX + hw : eng.pedX - hw;
    }
  }
  return { x, z };
}

const toward = (d: number) => Math.abs(d) < POINTER_DEAD ? 0
  : clamp(d / E.maxStep, -1, 1);

/** The gripper toward a pointer: per axis clamp((target - gripper) /
 * maxStep, -1, 1), the action a policy would emit, with the target made
 * reachable first and an axis already there (POINTER_DEAD) at 0. */
export function pointerAction(eng: Engine, target: Pt): [number, number] {
  const t = reachable(eng, target);
  return [toward(t.x - eng.effX), toward(t.z - eng.effZ)];
}

export interface Keys { left: boolean; right: boolean; up: boolean;
                        down: boolean }

/** Arrow keys: full speed, or KEY_SLOW with Shift. */
export function keyAction(k: Keys, slow: boolean): [number, number] {
  const v = slow ? KEY_SLOW : 1;
  const ax = (k.right ? v : 0) - (k.left ? v : 0);
  const az = (k.up ? v : 0) - (k.down ? v : 0);
  return [ax === 0 ? 0 : ax, az === 0 ? 0 : az];
}

/** What the person is doing right now. */
export interface DemoInput {
  /** a pointer held on the scene, u (null: none) */
  target: Pt | null;
  keys: Keys;
  slow: boolean;
  /** the grip they want */
  grip: boolean;
}

export function noKeys(): Keys {
  return { left: false, right: false, up: false, down: false };
}

/** This step's action: a held pointer wins over the keys. */
export function demoAction(eng: Engine, inp: DemoInput): Action {
  const [ax, az] = inp.target ? pointerAction(eng, inp.target)
    : keyAction(inp.keys, inp.slow);
  return [ax, az, inp.grip ? 1 : 0];
}

/** Every body's x and z, to tell whether a step moved anything. */
export function positionsOf(eng: Engine): number[] {
  return eng.bodies.flatMap((b) => [b.x, b.z]);
}

/** A step left the world at rest: every body slow (the drop settle's
 * test, lib/drag.ts allSlow), or no body moved at all (a stack keeps a
 * small resting speed at the end of each step while nothing moves).
 * `before`: positionsOf before the step. */
export function restStep(before: number[], eng: Engine): boolean {
  if (allSlow(eng)) return true;
  const now = positionsOf(eng);
  return now.every((v, i) => v === before[i]);
}

/** Take a step? Only for input (motion, or a grip change since the last
 * step) or while something still moves (`quiet`: steps in a row that
 * ended at rest, restStep; SETTLE_QUIET of them as after a drop). */
export function wantsStep(a: Action, gripPrev: boolean, quiet: number):
    boolean {
  return a[0] !== 0 || a[1] !== 0 || (a[2] > 0.5) !== gripPrev
    || quiet < SETTLE_QUIET;
}

/** The at-rest bookkeeping for wantsStep. At the start the world counts
 * as at rest if one still step, tried on a copy, ends at rest (a body
 * held in the air at zero speed is not at rest). */
export class StepGate {
  quiet: number;

  constructor(w: World) {
    const probe = new World(w.scene);
    restoreState(probe, captureState(w));
    const before = positionsOf(probe.engine);
    probe.step([0, 0, w.gripPrev ? 1 : 0]);
    this.quiet = restStep(before, probe.engine) ? SETTLE_QUIET : 0;
  }

  wants(a: Action, gripPrev: boolean): boolean {
    return wantsStep(a, gripPrev, this.quiet);
  }

  /** After a step; `before`: positionsOf before it. */
  stepped(before: number[], eng: Engine): void {
    this.quiet = restStep(before, eng) ? this.quiet + 1 : 0;
  }
}

// ---- recording ---------------------------------------------------------------

/** Records a demonstration: the state at the start, then every step
 * taken (the exact action passed to World.step) with checkpoints. */
export class DemoRecorder {
  readonly start: DemoState;
  readonly actions: Action[] = [];
  readonly checkpoints: DemoCheckpoint[] = [];
  private end: DemoState | null = null;

  constructor(w: World) {
    this.start = captureState(w);
  }

  get steps(): number {
    return this.actions.length;
  }

  get full(): boolean {
    return this.actions.length >= DEMO_CAP;
  }

  /** Take one control step and record it. */
  step(w: World, a: Action): void {
    if (this.end !== null) throw new Error("DemoRecorder: closed");
    if (this.full) throw new Error("DemoRecorder: at the cap");
    // float32 values, like a policy's output: the lab stores actions as
    // float32, so a demonstration replays exactly from its stored episode
    const act: Action = [Math.fround(a[0]), Math.fround(a[1]),
                         Math.fround(a[2])];
    w.step(act);
    this.actions.push(act);
    const t = this.actions.length;
    if (t % CHECKPOINT_EVERY === 0) this.checkpoints.push(checkpointOf(w, t));
  }

  /** No more steps: the last checkpoint and the end state. */
  close(w: World): DemoState {
    if (this.end !== null) return this.end;
    if (this.actions.length === 0) throw new Error("DemoRecorder: no steps");
    const t = this.actions.length;
    if (t % CHECKPOINT_EVERY !== 0) this.checkpoints.push(checkpointOf(w, t));
    this.end = captureState(w);
    return this.end;
  }
}

/** One tick of demonstrate mode (the page's driver calls it at its pace):
 * the action from the person's input, and a recorded step only if the
 * gate wants one (`before` runs just before it). True: a step was
 * taken. */
export function demoInputStep(w: World, rec: DemoRecorder, gate: StepGate,
                              inp: DemoInput, before?: () => void): boolean {
  const a = demoAction(w.engine, inp);
  if (!gate.wants(a, w.gripPrev)) return false;
  before?.();
  const pos = positionsOf(w.engine);
  rec.step(w, a);
  gate.stepped(pos, w.engine);
  return true;
}

/** After Finish: still steps (zero motion, grip unchanged) until the
 * world is at rest (SETTLE_QUIET steps in a row ending at rest, restStep;
 * at most SETTLE_CAP, as after a drop), then the lab rule for the pair as
 * a run checks it after "done": a fresh tracker over at most
 * STILL_CAP_FACTOR x holdSteps more still steps (delivered and held). */
export class DemoFinish {
  steps = 0;
  verified: boolean | null = null;
  done = false;
  private readonly grip: number;
  private quiet = 0;
  private settled = false;
  private checks = 0;
  private readonly tracker: ReturnType<typeof trackerForPairs>;

  constructor(w: World, pair: Pair) {
    this.grip = w.gripPrev ? 1 : 0;
    this.tracker = trackerForPairs(w.scene, [pair]);
  }

  /** Still settling (the page draws these steps at its pace). */
  get settling(): boolean {
    return !this.settled;
  }

  /** One still step; true once finished. */
  step(w: World): boolean {
    if (this.done) return true;
    const before = positionsOf(w.engine);
    w.step([0, 0, this.grip]);
    this.steps += 1;
    if (!this.settled) {
      this.quiet = restStep(before, w.engine) ? this.quiet + 1 : 0;
      this.settled = this.quiet >= SETTLE_QUIET || this.steps >= SETTLE_CAP;
      if (this.settled && this.tracker === null) this.done = true;
      return this.done;
    }
    const tr = this.tracker as NonNullable<typeof this.tracker>;
    this.checks += 1;
    if (tr.update(w.engine)) {
      this.verified = true;
      this.done = true;
    } else if (this.checks >= STILL_CAP_FACTOR * C.holdSteps) {
      this.verified = false;
      this.done = true;
    }
    return this.done;
  }
}

/** Everything about a demonstration that is not its steps. */
export type DemoMeta = Pick<Demo, "id" | "recorded_at" | "seed" | "seed_path"
  | "scene" | "words" | "meant" | "grounded" | "pair" | "policy_steps_before"
  | "edited">;

/** A finished demonstration (the recorder closed, the finish done). */
export function buildDemo(m: DemoMeta, rec: DemoRecorder, end: DemoState,
                          fin: DemoFinish): Demo {
  if (!fin.done) throw new Error("buildDemo: finish not done");
  return {
    id: m.id, recorded_at: m.recorded_at, seed: m.seed,
    seed_path: m.seed_path, scene: m.scene, words: m.words, meant: m.meant,
    grounded: m.grounded, pair: m.pair,
    policy_steps_before: m.policy_steps_before, edited: m.edited,
    start: rec.start, actions: rec.actions, checkpoints: rec.checkpoints,
    end, settle_steps: fin.steps, verified: fin.verified,
  };
}

/** A fresh demonstration id. */
export function demoId(now: Date): string {
  const r = typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : Math.random().toString(16).slice(2) + Math.random().toString(16).slice(2);
  return `${now.toISOString()}-${r}`;
}

// ---- the export file ---------------------------------------------------------

export function demoFile(demos: Demo[], page: DemoPage, savedAt: Date):
    DemoFile {
  return { format: DEMO_FORMAT, saved_at: savedAt.toISOString(), page,
           demos };
}

/** The file's text: plain JSON numbers at full double precision. */
export function serializeDemoFile(f: DemoFile): string {
  return JSON.stringify(f, null, 1) + "\n";
}

/** toy-wm-demos-<UTC timestamp>.json, e.g. toy-wm-demos-20261119T041700Z.json */
export function demoFileName(d: Date): string {
  const stamp = d.toISOString().replace(/\.\d+Z$/, "Z").replace(/[-:]/g, "");
  return `toy-wm-demos-${stamp}.json`;
}

// ---- the browser store ---------------------------------------------------------

export const DEMO_STORE_KEY = "toy-wm-demos";

/** The part of localStorage the store uses. */
export interface KV {
  getItem(k: string): string | null;
  setItem(k: string, v: string): void;
  removeItem(k: string): void;
}

/**
 * Saved demonstrations: in localStorage when it works (every access
 * guarded), else in memory for this visit. `kv` returns the storage (it
 * may throw, or return null). A demonstration that could not be written
 * (no storage, or it is full) is kept in memory.
 */
export class DemoStore {
  private readonly kv: () => KV | null;
  /** the stored list last read (all of them when there is no storage) */
  private cache: Demo[] = [];
  /** saved this visit but not written to storage */
  private unsaved: Demo[] = [];

  constructor(kv: () => KV | null) {
    this.kv = kv;
    this.cache = this.read() ?? [];
  }

  private read(): Demo[] | null {
    try {
      const kv = this.kv();
      if (!kv) return null;
      const t = kv.getItem(DEMO_STORE_KEY);
      if (t === null) return [];
      const v: unknown = JSON.parse(t);
      return Array.isArray(v) ? v as Demo[] : [];
    } catch {
      return null;
    }
  }

  private write(ds: Demo[]): boolean {
    try {
      const kv = this.kv();
      if (!kv) return false;
      kv.setItem(DEMO_STORE_KEY, JSON.stringify(ds));
      return true;
    } catch {
      return false;
    }
  }

  /** Every saved demonstration, oldest first. */
  list(): Demo[] {
    const base = this.read();
    if (base !== null) this.cache = base;
    return [...this.cache, ...this.unsaved];
  }

  get count(): number {
    return this.list().length;
  }

  /** Save one; `persisted`: it is in this browser's storage. */
  add(d: Demo): { count: number; persisted: boolean } {
    const base = this.read();
    if (base === null) {
      this.cache = [...this.cache, d];
      return { count: this.cache.length + this.unsaved.length,
               persisted: false };
    }
    const all = [...base, ...this.unsaved, d];
    if (this.write(all)) {
      this.cache = all;
      this.unsaved = [];
      return { count: all.length, persisted: true };
    }
    this.cache = base;
    this.unsaved = [...this.unsaved, d];
    return { count: base.length + this.unsaved.length, persisted: false };
  }

  clear(): void {
    this.cache = [];
    this.unsaved = [];
    try {
      this.kv()?.removeItem(DEMO_STORE_KEY);
    } catch { /* nothing stored */ }
  }
}
