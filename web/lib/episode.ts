/**
 * Closed-loop episode driver on the BIT-EXACT engine (world v2):
 * TS engine twin + TS raster + ONNX policy, mirroring the Python
 * rollout loop (obs BEFORE step; success-hold terminator; T <= tMax).
 * Physics is bit-identical to the lab; policy rollouts can diverge at
 * NN-inference float level (ORT-wasm vs torch, ~1e-6/call).
 */

import { Engine } from "./engine";
import { PolicyRunner } from "./policy";
import { C, TILE_COLOR_A, TILE_COLOR_B, objectHalfWidth,
         restZ } from "./scenes";
import { AnyScene, goalsOf, pedXOf } from "./scenes2";
import { DrawObject, downsampleToObs, drawScene256, markersFor } from "./raster";
import { TF1Tracker, TF2Tracker, Tracker } from "./truth6";

export interface EpisodeStatus {
  t: number;
  dist: number;
  done: boolean;
  success: boolean;
}

/** The one success predicate (eval/truth.py mirror): every goal at
 * tolerance AND settled — plus, for the pedestal goal, resting ON the
 * pedestal (min-z) — held holdSteps consecutive control steps. */
export class SuccessTracker implements Tracker {
  private hold = 0;
  private goals: [number, number][];
  private minZ: number | null;

  constructor(scene: AnyScene) {
    this.goals = goalsOf(scene);
    const pedX = pedXOf(scene);
    // world-v3 bound instructions carry goalKind: F4 scenes always
    // have a pedestal, so min-z applies only to PED goals (truth.py
    // make_tracker contract)
    const kind = (scene as { goalKind?: string }).goalKind;
    const pedGoal = kind !== undefined ? kind === "ped" : pedX !== null;
    if (pedGoal && pedX !== null) {
      const t = scene.objects[this.goals[0][0]];
      this.minZ = C.groundZ + C.pedHeight + objectHalfWidth(t.shape) - 0.5;
    } else {
      this.minZ = null;
    }
  }

  update(eng: Engine): boolean {
    let allOk = true;
    for (const [ti, gx] of this.goals) {
      const b = eng.bodies[ti];
      const speed = Math.hypot(b.vx, b.vz);
      let ok = Math.abs(b.x - gx) <= C.tolSuccess && speed <= C.vSettle;
      if (this.minZ !== null) ok = ok && b.z >= this.minZ;
      allOk = allOk && ok;
    }
    if (allOk) this.hold += 1; else this.hold = 0;
    return this.hold >= C.holdSteps;
  }

  dist(eng: Engine): number {
    let d = 0;
    for (const [ti, gx] of this.goals) {
      d = Math.max(d, Math.abs(eng.bodies[ti].x - gx));
    }
    return d;
  }
}

/** The truth factory (truth.py make_tracker mirror): the R6
 * teacher-free families dispatch on their explicit kind; everything else
 * keeps the goal/pedestal SuccessTracker. */
export function makeTracker(scene: AnyScene): Tracker {
  if ("tfKind" in scene) {
    if (scene.tfKind === "tf1") {
      return new TF1Tracker(scene.objects.map((o) => o.shape), scene.pedX,
                            scene.markerX);
    }
    if (scene.tfKind === "tf2") return new TF2Tracker();
    throw new Error(`unknown scene kind ${(scene as { tfKind: string }).tfKind}`);
  }
  return new SuccessTracker(scene);
}

export class Episode {
  engine: Engine;
  tracker: Tracker;
  status: EpisodeStatus;
  private scene: AnyScene;
  private tMax: number;
  private gripPrev = false;
  private t = 0;

  constructor(scene: AnyScene) {
    this.scene = scene;
    this.engine = new Engine(
      scene.objects.map((o) => [
        o.shape, objectHalfWidth(o.shape),
        o.shape === "ball" ? C.ballMass : C.blockMass,
        o.x0, restZ(o.shape),
      ] as [string, number, number, number, number]),
      scene.effX0, scene.effZ0, pedXOf(scene));
    this.tracker = makeTracker(scene);
    this.tMax = goalsOf(scene).length > 1 ? C.tMaxTwoStage : C.tMax;
    this.status = { t: 0, dist: this.tracker.dist(this.engine), done: false,
                    success: false };
  }

  drawObjects(): DrawObject[] {
    return this.engine.bodies.map((b, i) => ({
      shape: b.shape, colorIdx: this.scene.objects[i].colorIdx,
      x: b.x, z: b.z, angle: 0,
    }));
  }

  render256(): Uint8Array {
    const sc = this.scene as { tileXa?: number; tileXb?: number;
                               marker?: boolean };
    const tiles: [number, readonly number[]][] = [];
    if (sc.tileXa !== undefined) tiles.push([sc.tileXa, TILE_COLOR_A]);
    if (sc.tileXb !== undefined) tiles.push([sc.tileXb, TILE_COLOR_B]);
    const markers = sc.marker === false ? [] : markersFor(this.scene);
    return drawScene256(this.engine.effX, this.engine.effZ, this.gripPrev,
      this.drawObjects(), markers, pedXOf(this.scene),
      tiles.length ? tiles : null);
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
    const action = await policy.act(obs, this.proprio());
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
      done: success || this.t >= this.tMax,
      success,
    };
    return this.status;
  }
}
