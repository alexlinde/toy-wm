/**
 * R6 teacher-free success predicates: TS twins of TF1Tracker / TF2Tracker
 * in toy_wm/eval/truth.py. The lab feeds the trackers the FLOAT32
 * priv_state, so every engine read here is Math.fround-ed first and the
 * comparisons are then done in doubles exactly as Python does
 * (float(priv[i]) arithmetic). Golden: fixtures/tf_episodes.json (lab
 * episodes replayed through the TS engine, per-step hold counts).
 */

import { Engine } from "./engine";
import { C, Shape, objectHalfWidth } from "./scenes";

const f32 = Math.fround;

/** np.hypot on two float32 scalars returns float32. */
function speed32(vx: number, vz: number): number {
  return f32(Math.hypot(f32(vx), f32(vz)));
}

export interface Tracker {
  update(eng: Engine): boolean;
  dist(eng: Engine): number;
}

/** TF1 "compose": one object resting ON the pedestal and the other on
 * the ground at marker_x, either assignment, settled, held holdSteps. */
export class TF1Tracker implements Tracker {
  private hold = 0;
  private minZ: number[];
  private maxZ: number[];
  private pedX: number;
  private markerX: number;

  constructor(shapes: Shape[], pedX: number, markerX: number) {
    this.pedX = pedX;
    this.markerX = markerX;
    const halves = shapes.map((s) => objectHalfWidth(s));
    this.minZ = halves.map((h) => C.groundZ + C.pedHeight + h - 0.5);
    this.maxZ = halves.map((h) => C.groundZ + h + 0.5);
  }

  private placed(eng: Engine, i: number): boolean {
    const b = eng.bodies[i];
    return Math.abs(f32(b.x) - this.pedX) <= C.tolSuccess
      && speed32(b.vx, b.vz) <= C.vSettle
      && f32(b.z) >= this.minZ[i];
  }

  private grounded(eng: Engine, i: number): boolean {
    const b = eng.bodies[i];
    return Math.abs(f32(b.x) - this.markerX) <= C.tolSuccess
      && speed32(b.vx, b.vz) <= C.vSettle
      && f32(b.z) <= this.maxZ[i];
  }

  dists(eng: Engine): [number, number] {
    let best: [number, number] | null = null;
    for (const [i, j] of [[0, 1], [1, 0]]) {
      const dp = Math.abs(f32(eng.bodies[i].x) - this.pedX);
      const dm = Math.abs(f32(eng.bodies[j].x) - this.markerX);
      if (best === null || Math.max(dp, dm) < Math.max(best[0], best[1])) {
        best = [dp, dm];
      }
    }
    return best as [number, number];
  }

  dist(eng: Engine): number {
    const d = this.dists(eng);
    return Math.max(d[0], d[1]);
  }

  update(eng: Engine): boolean {
    const ok = (this.placed(eng, 0) && this.grounded(eng, 1))
      || (this.placed(eng, 1) && this.grounded(eng, 0));
    this.hold = ok ? this.hold + 1 : 0;
    return this.hold >= C.holdSteps;
  }

  holdCount(): number {
    return this.hold;
  }
}

/** TF2 "stack": for some ordering (lo, hi), |x_hi-x_lo| <= 2,
 * z_hi >= z_lo + 2*block_half - 0.5, z_lo on the ground, both SETTLED by
 * DISPLACEMENT (|dx|,|dz| over the last control step <= v_settle*dt_ctl;
 * the first update has no previous positions and never counts). */
export class TF2Tracker implements Tracker {
  static readonly TOL_X = 2.0;
  private hold = 0;
  private prev: [number, number][] | null = null;

  dist(eng: Engine): number {
    return Math.abs(f32(eng.bodies[0].x) - f32(eng.bodies[1].x));
  }

  update(eng: Engine): boolean {
    const pos: [number, number][] = [0, 1].map(
      (i) => [f32(eng.bodies[i].x), f32(eng.bodies[i].z)]);
    let settled = false;
    if (this.prev !== null) {
      const lim = C.vSettle * (C.dt * C.substeps);
      const prev = this.prev;
      settled = pos.every((p, k) => Math.abs(p[0] - prev[k][0]) <= lim
        && Math.abs(p[1] - prev[k][1]) <= lim);
    }
    this.prev = pos;
    let ok = false;
    if (settled) {
      for (const [lo, hi] of [[0, 1], [1, 0]]) {
        const [xl, zl] = pos[lo];
        const [xh, zh] = pos[hi];
        if (Math.abs(xh - xl) <= TF2Tracker.TOL_X
            && zh >= zl + 2.0 * C.blockHalf - 0.5
            && zl <= C.groundZ + C.blockHalf + 0.5) {
          ok = true;
        }
      }
    }
    this.hold = ok ? this.hold + 1 : 0;
    return this.hold >= C.holdSteps;
  }

  holdCount(): number {
    return this.hold;
  }
}
