/**
 * Closed-loop episode driver on the BIT-EXACT engine (world v5):
 * TS engine twin + TS raster + ONNX policy, mirroring the Python
 * rollout loop (obs BEFORE step; success-hold terminator; T <= tMax).
 * World is the scene's physics + rendering, independent of any
 * instruction (world.py World); Episode binds one instruction to a World
 * (the policy-only runner the episodes harness uses); the language
 * layer's loop (loop.ts) drives a World directly. Physics is
 * bit-identical to the lab; policy rollouts can diverge at NN-inference
 * float level (ORT-wasm vs torch, ~1e-6/call).
 */

import { Engine } from "./engine";
import { PolicyRunner } from "./policy";
import { C, objectHalfWidth, restZ } from "./scenes";
import { DrawObject, downsampleToObs, drawSceneHi, sceneTiles } from "./raster";
import { Scene4Spec, Task4, instrIds } from "./scenes4";

export interface EpisodeStatus {
  t: number;
  /** the target object's x-distance to its goal centre, u (the lab's dist) */
  dist: number;
  done: boolean;
  success: boolean;
}

const f32 = Math.fround;

/** The success predicate (eval/truth.py make_tracker twin): the target
 * object within C.tolSuccess (5 u) of its goal centre in x AND settled
 * (speed <= vSettle), plus, for the pedestal, resting ON it (z >= min-z),
 * for holdSteps consecutive control steps — SuccessTracker (tile) /
 * PlaceTracker (pedestal). The lab feeds the float32 priv_state, so
 * positions and speeds are rounded to float32 here too. */
export class CommandTracker {
  private hold = 0;
  private readonly ti: number;
  private readonly gx: number;
  private readonly minZ: number | null;

  constructor(scene: Task4) {
    this.ti = scene.objSlot;
    this.gx = scene.goalX;
    this.minZ = scene.goalSlot === "ped"
      ? C.groundZ + C.pedHeight
        + objectHalfWidth(scene.objects[scene.objSlot].shape) - 0.5
      : null;
  }

  dist(eng: Engine): number {
    return Math.abs(f32(eng.bodies[this.ti].x) - this.gx);
  }

  /** This step's condition (no hold bookkeeping). */
  ok(eng: Engine): boolean {
    const b = eng.bodies[this.ti];
    const speed = f32(Math.hypot(f32(b.vx), f32(b.vz)));
    let ok = this.dist(eng) <= C.tolSuccess && speed <= C.vSettle;
    if (this.minZ !== null) ok = ok && f32(b.z) >= this.minZ;
    return ok;
  }

  update(eng: Engine): boolean {
    this.hold = this.ok(eng) ? this.hold + 1 : 0;
    return this.hold >= C.holdSteps;
  }
}

/** One or two bound instructions on one scene (eval/truth.py
 * Commanded2Tracker twin): every pair's own CommandTracker condition
 * holds on the same step, for holdSteps consecutive steps. With one pair
 * this is that pair's CommandTracker (make_tracker's single-instruction
 * case). dist is the worst pair's. */
export class PairsTracker {
  private hold = 0;
  private readonly parts: CommandTracker[];

  constructor(bound: Task4[]) {
    if (bound.length < 1) throw new Error("PairsTracker: no pairs");
    this.parts = bound.map((t) => new CommandTracker(t));
  }

  dist(eng: Engine): number {
    return Math.max(...this.parts.map((p) => p.dist(eng)));
  }

  /** This step's condition for every pair (no hold bookkeeping). */
  ok(eng: Engine): boolean {
    return this.parts.every((p) => p.ok(eng));
  }

  update(eng: Engine): boolean {
    let all = true;
    for (const p of this.parts) all = p.ok(eng) && all;
    this.hold = all ? this.hold + 1 : 0;
    return this.hold >= C.holdSteps;
  }
}

/** Nudge magnitude range, u: always beyond the finish tolerance, so a
 * nudge knocks the object out of its goal whichever side it rested on. */
export const NUDGE_MIN = C.tolSuccess + 1.0;
export const NUDGE_MAX = C.tolSuccess + 4.0;

/** A scene's physics and rendering (world.py World): every body at
 * ground rest height, the effector at its start, the grip command of the
 * previous step. No instruction. */
export class World {
  readonly scene: Scene4Spec;
  engine: Engine;
  gripPrev = false;

  constructor(scene: Scene4Spec) {
    this.scene = scene;
    this.engine = new Engine(
      scene.objects.map((o) => [
        o.shape, objectHalfWidth(o.shape),
        o.shape === "ball" ? C.ballMass : C.blockMass, o.x0, restZ(o.shape),
      ] as [string, number, number, number, number]),
      scene.effX0, scene.effZ0, scene.pedX);
  }

  drawObjects(): DrawObject[] {
    return this.engine.bodies.map((b, i) => ({
      shape: b.shape, colorIdx: this.scene.objects[i].colorIdx,
      x: b.x, z: b.z, angle: 0,
    }));
  }

  renderHi(): Uint8Array {
    return drawSceneHi(this.engine.effX, this.engine.effZ, this.gripPrev,
      this.drawObjects(), this.scene.pedX, sceneTiles(this.scene));
  }

  /** The OBS_PX observation (world.py render_obs). */
  renderObs(): Uint8Array {
    return downsampleToObs(this.renderHi());
  }

  proprio(): Float32Array {
    return new Float32Array([
      this.engine.effX, this.engine.effZ, this.gripPrev ? 1 : 0,
      this.engine.latchedIdx !== null ? 1 : 0,
    ]);
  }

  /** One control step (world.py World.step): dx, dz clipped to [-1, 1]
   * and scaled by maxStep, grip = action[2] > 0.5. */
  step(action: ArrayLike<number>): void {
    const clip = (v: number) => Math.max(-1, Math.min(1, v));
    const grip = action[2] > 0.5;
    this.engine.controlStep(clip(action[0]) * C.maxStep,
                            clip(action[1]) * C.maxStep, grip);
    this.gripPrev = grip;
  }

  /**
   * Interactive "nudge" (no Python counterpart): put object `slot`
   * `offset` world units (signed) from `goalX` (callers use |offset| in
   * [NUDGE_MIN, NUDGE_MAX], beyond the success tolerance). Clamped inside
   * the walls, never overlapping the other object or the pedestal body.
   * An object resting on the pedestal that is still over its footprint
   * stays on top; otherwise it is placed at ground rest height. Velocity
   * is zeroed and any latch released. Returns the displacement applied.
   */
  nudgeObject(slot: number, goalX: number, offset: number): number {
    const ti = slot;
    const tgx = goalX;
    const eng = this.engine;
    const b = eng.bodies[ti];
    const pedX = eng.pedX;
    const x0 = b.x;
    const dx = tgx + offset - x0;
    const s = dx >= 0 ? 1 : -1;
    const wasOnPed = pedX !== null && Math.abs(x0 - pedX) < C.pedHalfW + b.half
      && b.z >= C.groundZ + C.pedHeight + b.half - 0.5;
    const lo = C.wallXLo + b.half + 1.0;
    const hi = C.wallXHi - b.half - 1.0;
    let x = Math.max(lo, Math.min(hi, x0 + dx));
    for (let i = 0; i < eng.bodies.length; i++) {
      if (i === ti) continue;
      const o = eng.bodies[i];
      const gap = b.half + o.half + 1.0;
      if (Math.abs(x - o.x) < gap) x = o.x - s * gap;
    }
    if (pedX !== null && !wasOnPed
        && Math.abs(x - pedX) < C.pedHalfW + b.half) {
      x = pedX - s * (C.pedHalfW + b.half + 0.25);
    }
    x = Math.max(lo, Math.min(hi, x));
    // squeezed out by walls / neighbours / the pedestal: stay where it was
    const stillOnPed = wasOnPed && pedX !== null
      && Math.abs(x - pedX) < C.pedHalfW + b.half;
    const clash = eng.bodies.some((o, i) => i !== ti
      && Math.abs(x - o.x) < b.half + o.half + 0.5)
      || (pedX !== null && !stillOnPed
          && Math.abs(x - pedX) < C.pedHalfW + b.half);
    if (clash) x = x0;
    const finalOnPed = wasOnPed && pedX !== null
      && Math.abs(x - pedX) < C.pedHalfW + b.half;
    b.x = x;
    b.z = finalOnPed ? C.groundZ + C.pedHeight + b.half : restZ(b.shape);
    b.vx = 0.0;
    b.vz = 0.0;
    eng.latchedIdx = null;
    return x - x0;
  }
}

/** One bound instruction on a World, run by the policy alone with the
 * truth tracker as terminator (the episodes harness). */
export class Episode {
  readonly world: World;
  tracker: CommandTracker;
  status: EpisodeStatus;
  readonly scene: Task4;
  /** the policy's instruction ids [object colour, destination] */
  readonly instr: number[];
  private t = 0;

  constructor(scene: Task4) {
    this.scene = scene;
    this.instr = instrIds(scene);
    this.world = new World(scene);
    this.tracker = new CommandTracker(scene);
    this.status = this.freshStatus();
  }

  get engine(): Engine {
    return this.world.engine;
  }

  private freshStatus(): EpisodeStatus {
    return { t: 0, dist: this.tracker.dist(this.engine), done: false,
             success: false };
  }

  /** Episode horizon in control steps (the timeout). */
  get maxSteps(): number {
    return C.tMax;
  }

  renderHi(): Uint8Array {
    return this.world.renderHi();
  }

  /** World.nudgeObject on the target, from its GOAL centre; the episode
   * clock and success hold restart so the policy gets a fresh budget. */
  nudge(offset: number): number {
    const d = this.world.nudgeObject(this.scene.objSlot, this.scene.goalX,
                                     offset);
    this.t = 0;
    this.tracker = new CommandTracker(this.scene);
    this.status = this.freshStatus();
    return d;
  }

  async tick(policy: PolicyRunner): Promise<EpisodeStatus> {
    if (this.status.done) return this.status;
    const action = await policy.act(this.world.renderObs(),
                                    this.world.proprio(), this.instr);
    this.world.step(action);
    this.t += 1;
    const success = this.tracker.update(this.engine);
    this.status = {
      t: this.t,
      dist: this.tracker.dist(this.engine),
      done: success || this.t >= C.tMax,
      success,
    };
    return this.status;
  }
}
