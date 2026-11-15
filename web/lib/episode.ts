/**
 * Closed-loop episode driver on the BIT-EXACT engine (world v5):
 * TS engine twin + TS raster + ONNX policy, mirroring the Python
 * rollout loop (obs BEFORE step; success-hold terminator; T <= tMax).
 * One bound instruction per episode. Physics is bit-identical to the
 * lab; policy rollouts can diverge at NN-inference float level (ORT-wasm
 * vs torch, ~1e-6/call).
 */

import { Engine } from "./engine";
import { PolicyRunner } from "./policy";
import { C, objectHalfWidth, restZ } from "./scenes";
import { DrawObject, downsampleToObs, drawSceneHi, sceneTiles } from "./raster";
import { Task4, instrIds } from "./scenes4";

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

  update(eng: Engine): boolean {
    const b = eng.bodies[this.ti];
    const speed = f32(Math.hypot(f32(b.vx), f32(b.vz)));
    let ok = this.dist(eng) <= C.tolSuccess && speed <= C.vSettle;
    if (this.minZ !== null) ok = ok && f32(b.z) >= this.minZ;
    this.hold = ok ? this.hold + 1 : 0;
    return this.hold >= C.holdSteps;
  }
}

/** Nudge magnitude range, u: always beyond the finish tolerance, so a
 * nudge knocks the object out of its goal whichever side it rested on. */
export const NUDGE_MIN = C.tolSuccess + 1.0;
export const NUDGE_MAX = C.tolSuccess + 4.0;

export class Episode {
  engine: Engine;
  tracker: CommandTracker;
  status: EpisodeStatus;
  readonly scene: Task4;
  /** the policy's instruction ids [object colour, destination] */
  readonly instr: number[];
  private gripPrev = false;
  private t = 0;

  constructor(scene: Task4) {
    this.scene = scene;
    this.instr = instrIds(scene);
    // world.py: every body starts at ground rest height
    this.engine = new Engine(
      scene.objects.map((o) => [
        o.shape, objectHalfWidth(o.shape),
        o.shape === "ball" ? C.ballMass : C.blockMass, o.x0, restZ(o.shape),
      ] as [string, number, number, number, number]),
      scene.effX0, scene.effZ0, scene.pedX);
    this.tracker = new CommandTracker(scene);
    this.status = this.freshStatus();
  }

  private freshStatus(): EpisodeStatus {
    return { t: 0, dist: this.tracker.dist(this.engine), done: false,
             success: false };
  }

  /** Episode horizon in control steps (the timeout). */
  get maxSteps(): number {
    return C.tMax;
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

  /**
   * Interactive "nudge" (no Python counterpart): put the target object
   * `offset` world units (signed) from its GOAL centre (callers use
   * |offset| in [NUDGE_MIN, NUDGE_MAX], beyond the success tolerance).
   * Clamped inside the walls, never overlapping the other object or the
   * pedestal body. An object resting on the pedestal that is still over
   * its footprint stays on top; otherwise it is placed at ground rest
   * height. Velocity is zeroed, any latch released, and the episode clock
   * and success hold restart so the policy gets a fresh time budget.
   * Returns the displacement actually applied.
   */
  nudge(offset: number): number {
    const ti = this.scene.objSlot;
    const tgx = this.scene.goalX;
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
    this.t = 0;
    this.tracker = new CommandTracker(this.scene);
    this.status = this.freshStatus();
    return x - x0;
  }

  proprio(): Float32Array {
    return new Float32Array([
      this.engine.effX, this.engine.effZ, this.gripPrev ? 1 : 0,
      this.engine.latchedIdx !== null ? 1 : 0,
    ]);
  }

  async tick(policy: PolicyRunner): Promise<EpisodeStatus> {
    if (this.status.done) return this.status;
    const obs = downsampleToObs(this.renderHi());
    const action = await policy.act(obs, this.proprio(), this.instr);
    const clip = (v: number) => Math.max(-1, Math.min(1, v));
    const grip = action[2] > 0.5;
    this.engine.controlStep(clip(action[0]) * C.maxStep,
                            clip(action[1]) * C.maxStep, grip);
    this.gripPrev = grip;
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
