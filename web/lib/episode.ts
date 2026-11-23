/**
 * Closed-loop episode driver on the BIT-EXACT engine (world v6):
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

/** truth.rests_on twin (R9 design #44 / #45), one step: the top body's
 * centre over the base (|x_top - x_base| <= blockHalf) at the height of
 * resting on it (|z_top - (z_base + halfBase + halfTop)| <= 0.5). Read
 * as float32, as the lab's priv_state. */
export function restsOn(eng: Engine, topIdx: number, baseIdx: number,
                        halfTop: number, halfBase: number): boolean {
  const t = eng.bodies[topIdx], b = eng.bodies[baseIdx];
  return Math.abs(f32(t.x) - f32(b.x)) <= C.blockHalf
    && Math.abs(f32(t.z) - (f32(b.z) + halfBase + halfTop)) <= 0.5;
}

/** A block target's possible load (truth.make_tracker load_of): the
 * other object's index and both half widths; null for a ball target. */
export interface Load { other: number; halfTarget: number; halfOther: number }

/** truth.settled twin (R9 design #45): if the other object rests on the
 * (block) target this step, |vx| <= vSettle (a loaded body reads |vz|
 * 0.7-1.0 u/s at the instant the state is read); otherwise the full
 * speed hypot(vx, vz) <= vSettle. */
export function settled(eng: Engine, ti: number, load: Load | null):
    boolean {
  const b = eng.bodies[ti];
  if (load !== null
      && restsOn(eng, load.other, ti, load.halfOther, load.halfTarget)) {
    return Math.abs(f32(b.vx)) <= C.vSettle;
  }
  return f32(Math.hypot(f32(b.vx), f32(b.vz))) <= C.vSettle;
}

/** truth.stack_ok twin: the target rests on the base and both bodies are
 * horizontally settled (|vx| <= vSettle). Vertical speed is not used. */
export function stackOk(eng: Engine, ti: number, bi: number,
                        halfTarget: number, halfBase: number): boolean {
  return restsOn(eng, ti, bi, halfTarget, halfBase)
    && Math.abs(f32(eng.bodies[ti].vx)) <= C.vSettle
    && Math.abs(f32(eng.bodies[bi].vx)) <= C.vSettle;
}

/** The success predicate of one bound instruction (eval/truth.py
 * make_tracker twin), for holdSteps consecutive control steps:
 *  - tile (SuccessTracker): the target within C.tolSuccess (5 u) of the
 *    tile centre in x AND settled;
 *  - pedestal (PlaceTracker): the same at the pedestal's x, plus resting
 *    ON it (z >= min-z);
 *  - stack, "obj" (StackTracker): stackOk on the other object, the
 *    distance |x_target - x_base| at current positions.
 * A block target of a tile / pedestal goal settles by `settled` with its
 * load (#45); a ball target keeps the full speed test. The lab feeds the
 * float32 priv_state, so positions and speeds are rounded to float32
 * here too. */
export class CommandTracker {
  private hold = 0;
  private readonly ti: number;
  private readonly bi: number;
  private readonly gx: number;
  private readonly stack: boolean;
  private readonly halfT: number;
  private readonly halfB: number;
  private readonly load: Load | null;
  private readonly minZ: number | null;

  constructor(scene: Task4) {
    this.ti = scene.objSlot;
    this.bi = 1 - scene.objSlot;
    this.gx = scene.goalX;
    this.stack = scene.goalSlot === "obj";
    this.halfT = objectHalfWidth(scene.objects[this.ti].shape);
    this.halfB = objectHalfWidth(scene.objects[this.bi].shape);
    this.load = !this.stack && scene.objects[this.ti].shape === "block"
      ? { other: this.bi, halfTarget: this.halfT, halfOther: this.halfB }
      : null;
    this.minZ = scene.goalSlot === "ped"
      ? C.groundZ + C.pedHeight + this.halfT - 0.5
      : null;
  }

  dist(eng: Engine): number {
    const x = f32(eng.bodies[this.ti].x);
    return Math.abs(x - (this.stack ? f32(eng.bodies[this.bi].x) : this.gx));
  }

  /** This step's condition (no hold bookkeeping). */
  ok(eng: Engine): boolean {
    if (this.stack) {
      return stackOk(eng, this.ti, this.bi, this.halfT, this.halfB);
    }
    let ok = this.dist(eng) <= C.tolSuccess
      && settled(eng, this.ti, this.load);
    if (this.minZ !== null) {
      ok = ok && f32(eng.bodies[this.ti].z) >= this.minZ;
    }
    return ok;
  }

  update(eng: Engine): boolean {
    this.hold = this.ok(eng) ? this.hold + 1 : 0;
    return this.hold >= C.holdSteps;
  }
}

/** One or two bound instructions on one scene (eval/truth.py
 * Commanded2Tracker twin): every pair's own CommandTracker condition
 * (a stack pair on the CURRENT base) holds on the same step, for holdSteps consecutive steps. With one pair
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
