/**
 * APPROXIMATE browser physics (web viewer design note §"approximate").
 * pymunk does not run in a browser; this is a small bespoke integrator
 * covering exactly our regime: kinematic circle effector, gravity,
 * ground/wall contacts, block sliding friction, ball rolling decay,
 * grip latch. Constants are TUNED against golden pymunk trajectories
 * (fixtures/trajectories.json, tolerance-gated by npm test) — fidelity
 * is approximate by declaration; the record of truth stays Python.
 */

import { C, Shape, objectHalfWidth, restZ } from "./scenes";
import { AnyScene, goalsOf } from "./scenes2";

// Tuned to the R0 probe measurements (see design note):
// ball coast decays ~x0.243 per control step -> 0.889 per substep;
// block sliding decel ~28.6 u/s^2.
const BALL_GROUND_DECAY = 0.889;
const BLOCK_SLIDE_DECEL = 28.6;
const AIR_DAMPING_PER_S = 0.9; // pymunk space.damping analog

export interface ObjState {
  shape: Shape;
  colorIdx: number;
  x: number;
  z: number;
  vx: number;
  vz: number;
  angle: number;
}

export interface WorldState {
  effX: number;
  effZ: number;
  gripPrev: number;
  latchedIdx: number | null;
  latchDx: number;
  latchDz: number;
  objects: ObjState[];
  t: number;
}

export function initWorld(scene: AnyScene): WorldState {
  return {
    effX: scene.effX0,
    effZ: scene.effZ0,
    gripPrev: 0,
    latchedIdx: null,
    latchDx: 0,
    latchDz: 0,
    objects: scene.objects.map((o) => ({
      shape: o.shape,
      colorIdx: o.colorIdx,
      x: o.x0,
      z: restZ(o.shape),
      vx: 0,
      vz: 0,
      angle: 0,
    })),
    t: 0,
  };
}

function separation(w: WorldState, i: number): number {
  const ob = w.objects[i];
  const half = objectHalfWidth(ob.shape);
  if (ob.shape === "ball") {
    return Math.hypot(w.effX - ob.x, w.effZ - ob.z) - (C.effectorRadius + half);
  }
  const qu = Math.max(Math.abs(w.effX - ob.x) - half, 0);
  const qv = Math.max(Math.abs(w.effZ - ob.z) - half, 0);
  const outside = Math.hypot(qu, qv);
  const inside = Math.min(
    Math.max(Math.abs(w.effX - ob.x), Math.abs(w.effZ - ob.z)) - half, 0);
  return (outside > 0 ? outside : inside) - C.effectorRadius;
}

/** One control step: action = [dx, dz, grip] in [-1,1]^2 x {0,1}. */
export function step(w: WorldState, action: [number, number, number]): void {
  const dx = Math.max(-1, Math.min(1, action[0])) * C.maxStep;
  const dz = Math.max(-1, Math.min(1, action[1])) * C.maxStep;
  const grip = action[2] > 0.5;

  // latch update (before motion, as in world.py)
  if (grip && w.latchedIdx === null) {
    let best: number | null = null;
    let bestSep = C.latchGap;
    for (let i = 0; i < w.objects.length; i++) {
      const s = separation(w, i);
      if (s <= bestSep) { best = i; bestSep = s; }
    }
    if (best !== null) {
      w.latchedIdx = best;
      w.latchDx = w.objects[best].x - w.effX;
      w.latchDz = w.objects[best].z - w.effZ;
    }
  } else if (!grip && w.latchedIdx !== null) {
    w.latchedIdx = null;
  }

  const tx = Math.max(C.effXLo, Math.min(C.effXHi, w.effX + dx));
  const tz = Math.max(C.effZLo, Math.min(C.effZHi, w.effZ + dz));
  const ctrlDt = C.dt * C.substeps;
  const evx = (tx - w.effX) / ctrlDt;
  const evz = (tz - w.effZ) / ctrlDt;

  for (let s = 0; s < C.substeps; s++) {
    w.effX += evx * C.dt;
    w.effZ += evz * C.dt;

    for (let i = 0; i < w.objects.length; i++) {
      const ob = w.objects[i];
      const half = objectHalfWidth(ob.shape);

      if (w.latchedIdx === i) {
        ob.x = w.effX + w.latchDx;
        ob.z = w.effZ + w.latchDz;
        ob.vx = evx;
        ob.vz = evz;
        continue;
      }

      // gravity + air damping + integrate
      ob.vz -= C.gravity * C.dt;
      const damp = Math.pow(AIR_DAMPING_PER_S, C.dt);
      ob.vx *= damp;
      ob.vz *= damp;
      ob.x += ob.vx * C.dt;
      ob.z += ob.vz * C.dt;

      // ground contact
      const rz = restZ(ob.shape);
      if (ob.z <= rz) {
        ob.z = rz;
        if (ob.vz < 0) ob.vz = 0;
        if (ob.shape === "ball") {
          ob.vx *= BALL_GROUND_DECAY;
          ob.angle -= (ob.vx * C.dt) / half;
        } else {
          const dec = BLOCK_SLIDE_DECEL * C.dt;
          if (Math.abs(ob.vx) <= dec) ob.vx = 0;
          else ob.vx -= Math.sign(ob.vx) * dec;
        }
      }

      // walls
      if (ob.x < C.wallXLo + half) { ob.x = C.wallXLo + half; ob.vx = 0; }
      if (ob.x > C.wallXHi - half) { ob.x = C.wallXHi - half; ob.vx = 0; }

      // effector push (quasi-static contact resolution)
      const sep = separation(w, i);
      if (sep < 0) {
        let nx = ob.x - w.effX;
        let nz = ob.z - w.effZ;
        const n = Math.hypot(nx, nz) || 1;
        nx /= n; nz /= n;
        ob.x -= nx * sep;         // push out of overlap
        if (ob.z < rz) ob.z = rz; // never through the ground
        else ob.z -= nz * sep * (ob.shape === "ball" ? 1 : 0.3);
        const evn = evx * nx + evz * nz;   // effector speed along normal
        const ovn = ob.vx * nx + ob.vz * nz;
        if (evn > ovn) {
          ob.vx += (evn - ovn) * nx;
          ob.vz += (evn - ovn) * nz;
        }
      }

      // object-object (rare; crude circle approximation)
      for (let j = 0; j < w.objects.length; j++) {
        if (j === i) continue;
        const o2 = w.objects[j];
        const rr = half + objectHalfWidth(o2.shape);
        const ddx = o2.x - ob.x;
        if (Math.abs(ddx) < rr && Math.abs(o2.z - ob.z) < rr) {
          const push = (rr - Math.abs(ddx)) / 2;
          const dir = Math.sign(ddx) || 1;
          ob.x -= dir * push;
          o2.x += dir * push;
          const shared = (ob.vx + o2.vx) / 2;
          ob.vx = shared; o2.vx = shared;
        }
      }
    }
  }
  w.gripPrev = grip ? 1 : 0;
  w.t += 1;
}

export function proprio(w: WorldState): Float32Array {
  return new Float32Array([
    w.effX, w.effZ, w.gripPrev, w.latchedIdx !== null ? 1 : 0,
  ]);
}

/** Success predicate mirror (eval/truth.py): center within tol AND slow,
 * held holdSteps consecutive control steps. */
export class SuccessTracker {
  private hold = 0;
  private goals: [number, number][];
  constructor(scene: AnyScene) {
    this.goals = goalsOf(scene);
  }
  update(w: WorldState): boolean {
    let allOk = true;
    for (const [ti, gx] of this.goals) {
      const t = w.objects[ti];
      const speed = Math.hypot(t.vx, t.vz);
      const ok = Math.abs(t.x - gx) <= C.tolSuccess && speed <= C.vSettle;
      allOk = allOk && ok;
    }
    if (allOk) this.hold += 1; else this.hold = 0;
    return this.hold >= C.holdSteps;
  }
  dist(w: WorldState): number {
    let d = 0;
    for (const [ti, gx] of this.goals) {
      d = Math.max(d, Math.abs(w.objects[ti].x - gx));
    }
    return d;
  }
}
