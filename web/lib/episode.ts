/**
 * Closed-loop episode driver on the BIT-EXACT engine (world v3):
 * TS engine twin + TS raster + ONNX policy, mirroring the Python
 * rollout loop (obs BEFORE step; success-hold terminator; T <= tMax,
 * the two-stage budget for two instructions). Physics is bit-identical to
 * the lab; policy rollouts can diverge at NN-inference float level
 * (ORT-wasm vs torch, ~1e-6/call).
 */

import { Engine } from "./engine";
import { PolicyRunner } from "./policy";
import { C, TILE_COLOR_A, TILE_COLOR_B, objectHalfWidth, restZ } from "./scenes";
import { DrawObject, downsampleToObs, drawScene256 } from "./raster";
import { Task4, instrIds } from "./scenes4";

export interface EpisodeStatus {
  t: number;
  /** worst instruction's distance (the lab's dist) */
  dist: number;
  /** per-instruction distance, in instruction order */
  dists: number[];
  done: boolean;
  success: boolean;
}

const f32 = Math.fround;

/** The success predicate (eval/truth.py make_tracker twin): every
 * instruction's object within tolerance of its destination AND settled,
 * plus, for a pedestal destination, resting ON the pedestal (min-z), all
 * at once for holdSteps consecutive control steps. With one instruction
 * this is SuccessTracker (tile) / PlaceTracker (pedestal); with two it is
 * Commanded2Tracker (completion order not enforced; stageDoneT[k] = first
 * step pair k's own condition had held holdSteps). The lab feeds the
 * float32 priv_state, so positions and speeds are rounded to float32
 * here too. */
export class CommandTracker {
  private hold = 0;
  private goalHold: number[];
  readonly stageDoneT: number[];
  private t = 0;
  private goals: [number, number][];
  private minZs: (number | null)[];

  constructor(scene: Task4) {
    this.goals = scene.goals;
    this.minZs = scene.pairs.map(([o, g]) => g === "ped"
      ? C.groundZ + C.pedHeight + objectHalfWidth(scene.objects[o].shape) - 0.5
      : null);
    this.goalHold = this.goals.map(() => 0);
    this.stageDoneT = this.goals.map(() => -1);
  }

  dists(eng: Engine): number[] {
    return this.goals.map(([ti, gx]) => Math.abs(f32(eng.bodies[ti].x) - gx));
  }

  dist(eng: Engine): number {
    return Math.max(...this.dists(eng));
  }

  update(eng: Engine): boolean {
    let allOk = true;
    this.goals.forEach(([ti, gx], k) => {
      const b = eng.bodies[ti];
      const speed = f32(Math.hypot(f32(b.vx), f32(b.vz)));
      let ok = Math.abs(f32(b.x) - gx) <= C.tolSuccess && speed <= C.vSettle;
      const mz = this.minZs[k];
      if (mz !== null) ok = ok && f32(b.z) >= mz;
      this.goalHold[k] = ok ? this.goalHold[k] + 1 : 0;
      if (this.goalHold[k] >= C.holdSteps && this.stageDoneT[k] < 0) {
        this.stageDoneT[k] = this.t;
      }
      allOk = allOk && ok;
    });
    this.hold = allOk ? this.hold + 1 : 0;
    this.t += 1;
    return this.hold >= C.holdSteps;
  }
}

export class Episode {
  engine: Engine;
  tracker: CommandTracker;
  status: EpisodeStatus;
  readonly scene: Task4;
  /** the policy's instruction ids [obj1, goal1, obj2, goal2] */
  readonly instr: number[];
  private tMax: number;
  private gripPrev = false;
  private t = 0;

  constructor(scene: Task4) {
    this.scene = scene;
    this.instr = instrIds(scene);
    const pedX = scene.pedX;
    this.engine = new Engine(
      scene.objects.map((o) => {
        const half = objectHalfWidth(o.shape);
        // R7 amendment #12 spawn rule (world.py): a body whose x0 lies
        // over the pedestal footprint starts on its top
        const onPed = pedX !== null && Math.abs(o.x0 - pedX) < C.pedHalfW + half;
        return [
          o.shape, half, o.shape === "ball" ? C.ballMass : C.blockMass,
          o.x0, restZ(o.shape) + (onPed ? C.pedHeight : 0),
        ] as [string, number, number, number, number];
      }),
      scene.effX0, scene.effZ0, pedX);
    this.tracker = new CommandTracker(scene);
    this.tMax = scene.pairs.length > 1 ? C.tMaxTwoStage : C.tMax;
    this.status = this.freshStatus();
  }

  private freshStatus(): EpisodeStatus {
    return { t: 0, dist: this.tracker.dist(this.engine),
             dists: this.tracker.dists(this.engine), done: false,
             success: false };
  }

  /** Episode horizon in control steps (the timeout). */
  get maxSteps(): number {
    return this.tMax;
  }

  drawObjects(): DrawObject[] {
    return this.engine.bodies.map((b, i) => ({
      shape: b.shape, colorIdx: this.scene.objects[i].colorIdx,
      x: b.x, z: b.z, angle: 0,
    }));
  }

  render256(): Uint8Array {
    return drawScene256(this.engine.effX, this.engine.effZ, this.gripPrev,
      this.drawObjects(), this.scene.pedX,
      [[this.scene.tileXa, TILE_COLOR_A], [this.scene.tileXb, TILE_COLOR_B]]);
  }

  /**
   * Interactive "nudge" (no Python counterpart): put the target object
   * `offset` world units (signed) from its GOAL centre, so a nudge of
   * more than the success tolerance always knocks it out of its goal
   * whichever side it was resting on. Clamped inside the walls, never
   * overlapping another object or the pedestal body. An object resting
   * on the pedestal that is still over its footprint stays on top;
   * otherwise it is placed at ground rest height. Velocity is zeroed, any
   * latch released, and the episode clock and success hold restart so
   * the policy gets a fresh time budget. The target is the goal object
   * currently closest to its goal (the one a nudge undoes). Returns the
   * displacement actually applied.
   */
  nudge(offset: number): number {
    const goals = this.scene.goals;
    let ti = goals[0][0];
    let tgx = goals[0][1];
    let best = Infinity;
    for (const [i, gx] of goals) {
      const d = Math.abs(this.engine.bodies[i].x - gx);
      if (d < best) { best = d; ti = i; tgx = gx; }
    }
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
    const obs = downsampleToObs(this.render256());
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
      dists: this.tracker.dists(this.engine),
      done: success || this.t >= this.tMax,
      success,
    };
    return this.status;
  }
}
