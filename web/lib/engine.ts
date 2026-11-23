/**
 * World v2 engine — TS twin of toy_wm/world/engine.py (R3 design §1).
 * LINE-FOR-LINE port; the Python file is the reference. Bit-exactness
 * contract: doubles only; + - * / sqrt and comparisons; identical
 * evaluation order; derived constants are the same decimal literals.
 * Golden fixtures: fixtures/engine_goldens.json (hex-float compare,
 * tests/engine.test.ts).
 */

// v2 engine constants — mirror toy_wm/world/constants.py EXACTLY.
export const E = {
  gravity: 120.0,
  dt: 1.0 / 120.0,
  substeps: 8,
  airDampSub: 0.9991223810358414,
  muBlockGround: 0.18,
  ballRollDecaySub: 0.86,
  muObjObj: 0.3,
  restitution: 0.0,
  vMaxObject: 20.0,
  effectorRadius: 3.0,
  maxStep: 2.5,
  latchGap: 0.5,
  pedHalfW: 6.0,
  pedHeight: 6.0,
  groundZ: 6.0,
  wallXLo: 2.0,
  wallXHi: 62.0,
  effXLo: 5.5,
  effXHi: 58.5,
  effZLo: 9.5,
  effZHi: 58.0,
};

export interface EBody {
  shape: "ball" | "block";
  half: number;
  mass: number;
  x: number;
  z: number;
  vx: number;
  vz: number;
}

export class Engine {
  bodies: EBody[];
  effX: number;
  effZ: number;
  pedX: number | null;
  latchedIdx: number | null = null;
  latchDx = 0.0;
  latchDz = 0.0;

  constructor(objects: [string, number, number, number, number][],
              effX0: number, effZ0: number, pedX: number | null) {
    this.bodies = objects.map(([s, h, m, x, z]) => ({
      shape: s as "ball" | "block", half: h, mass: m, x, z, vx: 0.0, vz: 0.0,
    }));
    this.effX = effX0;
    this.effZ = effZ0;
    this.pedX = pedX;
  }

  separation(i: number): number {
    const b = this.bodies[i];
    if (b.shape === "ball") {
      const dx = this.effX - b.x;
      const dz = this.effZ - b.z;
      const d = Math.sqrt(dx * dx + dz * dz);
      return d - (E.effectorRadius + b.half);
    }
    const ax = Math.abs(this.effX - b.x) - b.half;
    const az = Math.abs(this.effZ - b.z) - b.half;
    const qx = ax > 0.0 ? ax : 0.0;
    const qz = az > 0.0 ? az : 0.0;
    const outside = Math.sqrt(qx * qx + qz * qz);
    let inside = ax > az ? ax : az;
    if (inside > 0.0) inside = 0.0;
    return (outside > 0.0 ? outside : inside) - E.effectorRadius;
  }

  private pedTop(): number {
    return E.groundZ + E.pedHeight;
  }

  latchUpdate(grip: boolean): void {
    if (grip && this.latchedIdx === null) {
      let best = -1;
      let bestSep = E.latchGap;
      for (let i = 0; i < this.bodies.length; i++) {
        const sep = this.separation(i);
        if (sep <= bestSep) { best = i; bestSep = sep; }
      }
      if (best >= 0) {
        this.latchedIdx = best;
        this.latchDx = this.bodies[best].x - this.effX;
        this.latchDz = this.bodies[best].z - this.effZ;
      }
    } else if (!grip && this.latchedIdx !== null) {
      this.latchedIdx = null;
    }
  }

  controlStep(dxU: number, dzU: number, grip: boolean): void {
    this.latchUpdate(grip);
    let tx = this.effX + dxU;
    if (tx < E.effXLo) tx = E.effXLo;
    if (tx > E.effXHi) tx = E.effXHi;
    let tz = this.effZ + dzU;
    if (tz < E.effZLo) tz = E.effZLo;
    if (tz > E.effZHi) tz = E.effZHi;
    const n = E.substeps;
    const exStep = (tx - this.effX) / n;
    const ezStep = (tz - this.effZ) / n;
    const evx = exStep / E.dt;
    const evz = ezStep / E.dt;
    for (let k = 0; k < n; k++) this.substep(exStep, ezStep, evx, evz);
  }

  private substep(exStep: number, ezStep: number, evx: number,
                  evz: number): void {
    this.effX = this.effX + exStep;
    this.effZ = this.effZ + ezStep;
    this.effectorVsPedestal();

    const li = this.latchedIdx;
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      if (i === li) {
        b.x = this.effX + this.latchDx;
        b.z = this.effZ + this.latchDz;
        b.vx = evx;
        b.vz = evz;
        continue;
      }
      b.vz = b.vz - E.gravity * E.dt;
      b.vx = b.vx * E.airDampSub;
      b.vz = b.vz * E.airDampSub;
      b.x = b.x + b.vx * E.dt;
      b.z = b.z + b.vz * E.dt;
      this.bodyVsGround(b);
      this.bodyVsWalls(b);
      if (this.pedX !== null) this.bodyVsPedestal(b);
      this.bodyVsEffector(i, evx, evz);
    }
    const nb = this.bodies.length;
    for (let i = 0; i < nb; i++) {
      for (let j = i + 1; j < nb; j++) this.pair(i, j);
    }
    for (let i = 0; i < nb; i++) {
      const b = this.bodies[i];
      const vmax = E.vMaxObject;
      if (b.vx > vmax) b.vx = vmax;
      else if (b.vx < -vmax) b.vx = -vmax;
    }
  }

  private bodyVsGround(b: EBody): void {
    const rest = E.groundZ + b.half;
    if (b.z <= rest) {
      b.z = rest;
      if (b.vz < 0.0) b.vz = -b.vz * E.restitution;
      if (b.shape === "ball") {
        b.vx = b.vx * E.ballRollDecaySub;
      } else {
        const dec = E.muBlockGround * E.gravity * E.dt;
        if (b.vx > dec) b.vx = b.vx - dec;
        else if (b.vx < -dec) b.vx = b.vx + dec;
        else b.vx = 0.0;
      }
    }
  }

  private bodyVsWalls(b: EBody): void {
    const lo = E.wallXLo + b.half;
    const hi = E.wallXHi - b.half;
    if (b.x < lo) {
      b.x = lo;
      if (b.vx < 0.0) b.vx = -b.vx * E.restitution;
    } else if (b.x > hi) {
      b.x = hi;
      if (b.vx > 0.0) b.vx = -b.vx * E.restitution;
    }
  }

  private bodyVsPedestal(b: EBody): void {
    const px = this.pedX as number;
    const hw = E.pedHalfW + b.half;
    const top = this.pedTop() + b.half;
    const dx = b.x - px;
    if (dx < -hw || dx > hw) return;
    if (b.z >= top) return;
    const penX = hw - (dx > 0.0 ? dx : -dx);
    const penTop = top - b.z;
    if (penTop <= 0.0 || penX <= 0.0) return;
    const fromAbove = (b.z - b.half) >= (this.pedTop() - 1.0);
    if (fromAbove && penTop < penX) {
      b.z = top;
      if (b.vz < 0.0) b.vz = -b.vz * E.restitution;
      if (b.shape === "ball") {
        b.vx = b.vx * E.ballRollDecaySub;
      } else {
        const dec = E.muBlockGround * E.gravity * E.dt;
        if (b.vx > dec) b.vx = b.vx - dec;
        else if (b.vx < -dec) b.vx = b.vx + dec;
        else b.vx = 0.0;
      }
    } else if (dx > 0.0) {
      b.x = px + hw;
      if (b.vx < 0.0) b.vx = -b.vx * E.restitution;
    } else {
      b.x = px - hw;
      if (b.vx > 0.0) b.vx = -b.vx * E.restitution;
    }
  }

  private effectorVsPedestal(): void {
    if (this.pedX === null) return;
    const hw = E.pedHalfW + E.effectorRadius;
    const top = this.pedTop() + E.effectorRadius;
    const dx = this.effX - this.pedX;
    const adx = dx > 0.0 ? dx : -dx;
    if (adx >= hw || this.effZ >= top) return;
    const penX = hw - adx;
    const penTop = top - this.effZ;
    const fromAbove = (this.effZ - E.effectorRadius) >= (this.pedTop() - 1.0);
    if (fromAbove && penTop < penX) this.effZ = top;
    else if (dx > 0.0) this.effX = this.pedX + hw;
    else this.effX = this.pedX - hw;
  }

  private bodyVsEffector(i: number, evx: number, evz: number): void {
    const b = this.bodies[i];
    const sep = this.separation(i);
    if (sep >= 0.0) return;
    let nx: number, nz: number;
    if (b.shape === "ball") {
      nx = b.x - this.effX;
      nz = b.z - this.effZ;
    } else {
      let cx = this.effX;
      if (cx < b.x - b.half) cx = b.x - b.half;
      if (cx > b.x + b.half) cx = b.x + b.half;
      let cz = this.effZ;
      if (cz < b.z - b.half) cz = b.z - b.half;
      if (cz > b.z + b.half) cz = b.z + b.half;
      nx = b.x - cx;
      nz = b.z - cz;
      if (nx === 0.0 && nz === 0.0) {
        nx = b.x - this.effX;
        nz = b.z - this.effZ;
      }
    }
    let nlen = Math.sqrt(nx * nx + nz * nz);
    if (nlen === 0.0) {
      nx = 1.0;
      nz = 0.0;
      nlen = 1.0;
    }
    nx = nx / nlen;
    nz = nz / nlen;
    b.x = b.x - nx * sep;
    b.z = b.z - nz * sep;
    if (b.z < E.groundZ + b.half) b.z = E.groundZ + b.half;
    const evn = evx * nx + evz * nz;
    const bvn = b.vx * nx + b.vz * nz;
    if (evn > bvn) {
      const dvn = evn - bvn;
      b.vx = b.vx + dvn * nx;
      b.vz = b.vz + dvn * nz;
    }
  }

  /** Mixed pair with the ball's centre at or above the block's top face
   * (world v6). */
  private static ballOverBlock(a: EBody, b: EBody): boolean {
    const ball = a.shape === "ball" ? a : b;
    const blk = a.shape === "ball" ? b : a;
    return ball.z >= blk.z + blk.half;
  }

  private pair(i: number, j: number): void {
    const a = this.bodies[i];
    const b = this.bodies[j];
    let nx: number, nz: number, pen: number;
    if (a.shape === "block" && b.shape === "block") {
      const ox = (a.half + b.half) - Math.abs(b.x - a.x);
      const oz = (a.half + b.half) - Math.abs(b.z - a.z);
      if (ox <= 0.0 || oz <= 0.0) return;
      if (ox < oz) {
        nx = b.x > a.x ? 1.0 : -1.0;
        nz = 0.0;
        pen = ox;
      } else {
        nx = 0.0;
        nz = b.z > a.z ? 1.0 : -1.0;
        pen = oz;
      }
    } else if (a.shape !== b.shape && Engine.ballOverBlock(a, b)) {
      // world v6 (R9 design #44): a ball whose centre is at or above a
      // block's top face meets that face (and its corners), so a block
      // has a flat top. Closest point of the face to the ball's centre;
      // normal from it to the centre.
      const ball = a.shape === "ball" ? a : b;
      const blk = a.shape === "ball" ? b : a;
      const lo = blk.x - blk.half;
      const hi = blk.x + blk.half;
      let cx = ball.x;
      if (cx < lo) cx = lo;
      else if (cx > hi) cx = hi;
      let fx = ball.x - cx;
      let fz = ball.z - (blk.z + blk.half);
      const d = Math.sqrt(fx * fx + fz * fz);
      if (d >= ball.half) return;
      if (d === 0.0) {
        fx = 0.0;
        fz = 1.0;
      } else {
        fx = fx / d;
        fz = fz / d;
      }
      pen = ball.half - d;
      // (fx, fz) points block -> ball; the pair normal points a -> b
      if (a === blk) {
        nx = fx;
        nz = fz;
      } else {
        nx = -fx;
        nz = -fz;
      }
    } else {
      const dx = b.x - a.x;
      const dz = b.z - a.z;
      const d = Math.sqrt(dx * dx + dz * dz);
      const rr = a.half + b.half;
      if (d >= rr) return;
      if (d === 0.0) {
        nx = 1.0;
        nz = 0.0;
      } else {
        nx = dx / d;
        nz = dz / d;
      }
      pen = rr - d;
    }
    const wa = b.mass / (a.mass + b.mass);
    const wb = a.mass / (a.mass + b.mass);
    a.x = a.x - nx * pen * wa;
    a.z = a.z - nz * pen * wa;
    b.x = b.x + nx * pen * wb;
    b.z = b.z + nz * pen * wb;
    if (a.z < E.groundZ + a.half) a.z = E.groundZ + a.half;
    if (b.z < E.groundZ + b.half) b.z = E.groundZ + b.half;
    const rvn = (b.vx - a.vx) * nx + (b.vz - a.vz) * nz;
    if (rvn < 0.0) {
      const jn = -(1.0 + E.restitution) * rvn / (1.0 / a.mass + 1.0 / b.mass);
      a.vx = a.vx - jn * nx / a.mass;
      a.vz = a.vz - jn * nz / a.mass;
      b.vx = b.vx + jn * nx / b.mass;
      b.vz = b.vz + jn * nz / b.mass;
      const tx = -nz;
      const tz = nx;
      const rvt = (b.vx - a.vx) * tx + (b.vz - a.vz) * tz;
      let jt = -rvt / (1.0 / a.mass + 1.0 / b.mass);
      const cap = E.muObjObj * jn;
      if (jt > cap) jt = cap;
      if (jt < -cap) jt = -cap;
      a.vx = a.vx - jt * tx / a.mass;
      a.vz = a.vz - jt * tz / a.mass;
      b.vx = b.vx + jt * tx / b.mass;
      b.vz = b.vz + jt * tz / b.mass;
    }
  }
}

// ---- web-only edits (OUTSIDE the lab contract) ------------------------------
// The page lets a user drag an object, and records demonstrations (the
// state capture / restore at the end). These are not part of
// toy_wm/world/engine.py and are never called by a normal step: they only
// read or set state between steps. controlStep and everything it calls
// above stay the bit-exact twin.

/** The arena's ceiling, u (the rendered view is ARENA_U = 64 u tall). */
export const ARENA_TOP = 64.0;

/** Would body `i` placed at (x, z) overlap anything solid: the walls, the
 * ground, the ceiling of the view, the pedestal, the other bodies or the
 * gripper? Same geometry as the step's collisions (world v6): the
 * pedestal and walls as boxes, block/block as boxes, ball/ball as
 * circles, a ball and a block as the engine's pair does it (ballOverBlock
 * for its test): a ball whose centre is at or above the block's top face
 * against that face (so a ball can be put down ON a block), otherwise as
 * two circles; the gripper as a circle against the body's real shape.
 * Touching is not overlapping. */
export function overlapsAt(eng: Engine, i: number, x: number, z: number):
    boolean {
  const b = eng.bodies[i];
  const h = b.half;
  if (x - h < E.wallXLo || x + h > E.wallXHi) return true;
  if (z - h < E.groundZ || z + h > ARENA_TOP) return true;
  if (eng.pedX !== null) {
    const dx = Math.abs(x - eng.pedX);
    if (dx < E.pedHalfW + h && z < E.groundZ + E.pedHeight + h) return true;
  }
  for (let j = 0; j < eng.bodies.length; j++) {
    if (j === i) continue;
    const o = eng.bodies[j];
    if (b.shape === "block" && o.shape === "block") {
      if (Math.abs(o.x - x) < h + o.half && Math.abs(o.z - z) < h + o.half) {
        return true;
      }
    } else if (b.shape !== o.shape) {
      if (mixedPairOverlaps(b.shape === "ball" ? [x, z, h] : [o.x, o.z, o.half],
                            b.shape === "ball" ? [o.x, o.z, o.half] : [x, z, h])) {
        return true;
      }
    } else if (Math.hypot(o.x - x, o.z - z) < h + o.half) return true;
  }
  return gripperSeparationAt(eng, i, x, z) < 0.0;
}

/** A ball [x, z, r] and a block [x, z, half] overlap, by the engine's
 * world-v6 pair rule: the ball's centre at or above the block's top face
 * meets that face (the closest point of the face, its corners included),
 * else the two meet as circles. */
export function mixedPairOverlaps(ball: [number, number, number],
                                  blk: [number, number, number]): boolean {
  const [bx, bz, r] = ball;
  const [kx, kz, kh] = blk;
  const top = kz + kh;
  if (bz >= top) {
    const cx = Math.min(kx + kh, Math.max(kx - kh, bx));
    return Math.hypot(bx - cx, bz - top) < r;
  }
  return Math.hypot(bx - kx, bz - kz) < r + kh;
}

/** Engine.separation for body `i` if it were at (x, z). */
export function gripperSeparationAt(eng: Engine, i: number, x: number,
                                    z: number): number {
  const b = eng.bodies[i];
  if (b.shape === "ball") {
    return Math.hypot(eng.effX - x, eng.effZ - z) - (E.effectorRadius + b.half);
  }
  const ax = Math.abs(eng.effX - x) - b.half;
  const az = Math.abs(eng.effZ - z) - b.half;
  const outside = Math.hypot(Math.max(ax, 0.0), Math.max(az, 0.0));
  const inside = Math.min(Math.max(ax, az), 0.0);
  return (outside > 0.0 ? outside : inside) - E.effectorRadius;
}

/** Put body `i` at (x, z) at rest (velocity zero). */
export function placeBody(eng: Engine, i: number, x: number, z: number): void {
  const b = eng.bodies[i];
  b.x = x;
  b.z = z;
  b.vx = 0.0;
  b.vz = 0.0;
}

/** Take body `i` out of the gripper if it is carried. The grip command is
 * left as it is; the next step's latch rule may take it again if it is
 * left touching a closed gripper. */
export function releaseLatch(eng: Engine, i: number): void {
  if (eng.latchedIdx === i) eng.latchedIdx = null;
}

/** The engine's whole dynamic state (the demonstrate feature records it
 * and the tests replay from it). The pedestal and every body's shape,
 * size and mass come from the scene and never change. */
export interface EngineState {
  effX: number;
  effZ: number;
  latchedIdx: number | null;
  latchDx: number;
  latchDz: number;
  bodies: { x: number; z: number; vx: number; vz: number }[];
}

/** A copy of the engine's dynamic state. */
export function engineState(eng: Engine): EngineState {
  return {
    effX: eng.effX, effZ: eng.effZ, latchedIdx: eng.latchedIdx,
    latchDx: eng.latchDx, latchDz: eng.latchDz,
    bodies: eng.bodies.map((b) => ({ x: b.x, z: b.z, vx: b.vx, vz: b.vz })),
  };
}

/** Set the engine's dynamic state (same scene: same bodies in the same
 * order). */
export function setEngineState(eng: Engine, s: EngineState): void {
  if (s.bodies.length !== eng.bodies.length) {
    throw new Error(`setEngineState: ${s.bodies.length} bodies for an `
                    + `engine with ${eng.bodies.length}`);
  }
  eng.effX = s.effX;
  eng.effZ = s.effZ;
  eng.latchedIdx = s.latchedIdx;
  eng.latchDx = s.latchDx;
  eng.latchDz = s.latchDz;
  s.bodies.forEach((v, i) => {
    const b = eng.bodies[i];
    b.x = v.x;
    b.z = v.z;
    b.vx = v.vx;
    b.vz = v.vz;
  });
}
