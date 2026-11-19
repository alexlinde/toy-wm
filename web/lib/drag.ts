/**
 * Dragging an object (a page feature with no Python counterpart): hit
 * testing, a kinematic move that never overlaps anything solid, and the
 * "is everything at rest" test for the settle after a drop. Built on the
 * engine's web-only edits (engine.ts, outside the lab contract); a normal
 * step is never changed.
 */

import {
  ARENA_TOP, E, Engine, overlapsAt, placeBody,
} from "./engine";
import { ARENA_U } from "./raster";
import { C } from "./scenes";

/** Extra reach of a touch, u (a fingertip is wide). */
export const TOUCH_SLOP = 1.5;
/** Extra reach of a mouse pointer, u. */
export const MOUSE_SLOP = 0.5;
/** Keyboard moves, u (Shift: the big step). */
export const KEY_STEP = 1.0;
export const KEY_STEP_BIG = 4.0;
/** The longest settle after a drop, control steps. */
export const SETTLE_CAP = 40;
/** At rest: every body this slow (the lab's settle speed) for this many
 * steps in a row. */
export const SETTLE_QUIET = 2;
/** A drag moves in pieces no longer than this, u, so a fast pointer can
 * not carry an object through something solid. */
export const DRAG_PIECE = 0.5;

export interface Pt { x: number; z: number }

/** A point on the scene canvas (CSS px from its top-left, of a w x h
 * drawing area) in world units. */
export function canvasToWorld(px: number, py: number, w: number,
                              h: number): Pt {
  return { x: (px / w) * ARENA_U, z: ARENA_U - (py / h) * ARENA_U };
}

/** The object under a point (its real shape grown by `slop`), the nearer
 * centre winning when both qualify; null: none. */
export function hitTest(eng: Engine, p: Pt, slop: number): number | null {
  let best: number | null = null;
  let bestD = Infinity;
  eng.bodies.forEach((b, i) => {
    const dx = p.x - b.x, dz = p.z - b.z;
    const r = b.half + slop;
    const hit = b.shape === "ball" ? Math.hypot(dx, dz) <= r
      : Math.abs(dx) <= r && Math.abs(dz) <= r;
    const d = Math.hypot(dx, dz);
    if (hit && d < bestD) { best = i; bestD = d; }
  });
  return best;
}

/** Clamp a centre inside the arena for body `i`. */
function clampIn(eng: Engine, i: number, p: Pt): Pt {
  const h = eng.bodies[i].half;
  return {
    x: Math.min(E.wallXHi - h, Math.max(E.wallXLo + h, p.x)),
    z: Math.min(ARENA_TOP - h, Math.max(E.groundZ + h, p.z)),
  };
}

/**
 * Move body `i` toward `target`, kinematically (velocity zero), in pieces
 * of at most DRAG_PIECE. Each piece is taken whole if the body would not
 * overlap anything there, else its x part alone, else its z part alone,
 * else the body stays (so it slides along what it meets). A body that
 * already overlaps something where it starts may move freely until it is
 * clear. Returns where the body ends up.
 */
export function dragTo(eng: Engine, i: number, target: Pt): Pt {
  const b = eng.bodies[i];
  const goal = clampIn(eng, i, target);
  let cur: Pt = { x: b.x, z: b.z };
  const n = Math.max(1, Math.ceil(
    Math.hypot(goal.x - cur.x, goal.z - cur.z) / DRAG_PIECE));
  const sx = (goal.x - cur.x) / n, sz = (goal.z - cur.z) / n;
  const free = (p: Pt) => !overlapsAt(eng, i, p.x, p.z);
  for (let k = 1; k <= n; k++) {
    const want = k === n ? goal : { x: cur.x + sx, z: cur.z + sz };
    const stuck = !free(cur);
    if (stuck || free(want)) cur = want;
    else if (free({ x: want.x, z: cur.z })) cur = { x: want.x, z: cur.z };
    else if (free({ x: cur.x, z: want.z })) cur = { x: cur.x, z: want.z };
  }
  placeBody(eng, i, cur.x, cur.z);
  return cur;
}

/** Every body slower than the lab's settle speed. */
export function allSlow(eng: Engine): boolean {
  return eng.bodies.every((b) => Math.hypot(b.vx, b.vz) <= C.vSettle);
}

/** Settle bookkeeping after a drop: call after each still step; true when
 * the world is at rest (SETTLE_QUIET slow steps in a row) or the cap is
 * reached. */
export class Settle {
  steps = 0;
  private quiet = 0;

  stepped(eng: Engine): boolean {
    this.steps += 1;
    this.quiet = allSlow(eng) ? this.quiet + 1 : 0;
    return this.quiet >= SETTLE_QUIET || this.steps >= SETTLE_CAP;
  }
}
