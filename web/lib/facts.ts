/**
 * Single-frame scene facts: TS twin of toy_wm/lang/facts.py (R8 amendment
 * #9; stacking, R9 amendment #44). What one frame shows: positions,
 * colours, shapes, what rests on what, whether the grip is closed, which
 * object is held. These are the language layer's LABELS in the lab; on
 * the page they are bookkeeping only (the grammar twin's golden tests and
 * the example chips) and never reach a model input.
 *
 * Resting (checked in this order, the first that holds):
 *   floor      not held, z <= ground_z + half + Z_REST_SLACK (a tile when
 *              also within tol_success of its centre);
 *   pedestal   not held, |x - ped_x| <= ped_half_w + half and z within
 *              Z_REST_SLACK of resting on its top;
 *   the other object (restingOn = the BASE's colour) not held, the base a
 *              block, truth.rests_on (lib/episode.ts restsOn's geometry);
 *   air        anything else.
 * delivered: within tol_success of the destination's x, not held, resting
 * on it; finished: delivered and the effector at least CLEAR_GAP clear of
 * the object's surface.
 */

import { C, Shape, objectHalfWidth } from "./scenes";
import { OBJ_COLOR_NAMES, TILE_COLOR_NAMES } from "./scenes4";

export const Z_REST_SLACK = 0.5;
export const CLEAR_GAP = 1.0;
export const PEDESTAL = "pedestal";
export const FLOOR = "floor";
export const AIR = "air";

export interface FrameObj {
  slot: number;
  colour: string;
  shape: Shape;
  x: number;
  z: number;
  held: boolean;
  /** floor | pedestal | a tile colour | an object colour (on that object)
   * | air */
  restingOn: string;
}

export interface FrameFacts {
  objects: FrameObj[];
  tiles: { colour: string; x: number }[];
  pedX: number;
  effector: { x: number; z: number; gripClosed: boolean };
}

/** What a frame is made from: the scene layout and the drawn state. */
export interface FrameInput {
  objects: { shape: Shape; colorIdx: number }[];
  tileXa: number;
  tileXb: number;
  tileColors: [number, number];
  pedX: number;
}

/** facts._resting_on. */
function restingOn(s: FrameInput, i: number, xs: number[], zs: number[],
                   held: boolean): string {
  if (held) return AIR;
  const x = xs[i], z = zs[i];
  const half = objectHalfWidth(s.objects[i].shape);
  if (z <= C.groundZ + half + Z_REST_SLACK) {
    const tx = [s.tileXa, s.tileXb];
    for (let k = 0; k < 2; k++) {
      if (Math.abs(x - tx[k]) <= C.tolSuccess) {
        return TILE_COLOR_NAMES[s.tileColors[k]];
      }
    }
    return FLOOR;
  }
  const top = C.groundZ + C.pedHeight + half;
  if (Math.abs(x - s.pedX) <= C.pedHalfW + half
      && top - Z_REST_SLACK <= z && z <= top + Z_REST_SLACK) {
    return PEDESTAL;
  }
  const b = 1 - i;
  if (s.objects[b].shape === "block"
      && Math.abs(x - xs[b]) <= C.blockHalf
      && Math.abs(z - (zs[b] + C.blockHalf + half)) <= 0.5) {
    return OBJ_COLOR_NAMES[s.objects[b].colorIdx];
  }
  return AIR;
}

/** facts.frame_facts: bodies [x, z] per object slot, the effector, the
 * grip command, the held slot (-1: none). */
export function frameFacts(s: FrameInput, bodies: [number, number][],
                           eff: [number, number], gripClosed: boolean,
                           heldIdx: number): FrameFacts {
  if (![-1, 0, 1].includes(heldIdx)) throw new Error(`bad held ${heldIdx}`);
  const xs = bodies.map((b) => b[0]), zs = bodies.map((b) => b[1]);
  return {
    objects: s.objects.map((o, i) => ({
      slot: i, colour: OBJ_COLOR_NAMES[o.colorIdx], shape: o.shape,
      x: xs[i], z: zs[i], held: heldIdx === i,
      restingOn: restingOn(s, i, xs, zs, heldIdx === i) })),
    tiles: [{ colour: TILE_COLOR_NAMES[s.tileColors[0]], x: s.tileXa },
            { colour: TILE_COLOR_NAMES[s.tileColors[1]], x: s.tileXb }],
    pedX: s.pedX,
    effector: { x: eff[0], z: eff[1], gripClosed },
  };
}

/** facts.is_stack_dest: the destination word names an object. */
export function isStackDest(dest: string): boolean {
  return (OBJ_COLOR_NAMES as readonly string[]).includes(dest);
}

/** facts.dest_x: a present tile colour, "pedestal" or a present object
 * colour (on that object). */
export function destX(f: FrameFacts, dest: string): number {
  if (dest === PEDESTAL) return f.pedX;
  const t = f.tiles.find((u) => u.colour === dest);
  if (t) return t.x;
  const o = f.objects.find((u) => u.colour === dest);
  if (o) return o.x;
  throw new Error(`destination ${dest} not in this frame`);
}

/** facts.effector_separation (the engine's formula). */
export function effectorSeparation(ex: number, ez: number, shape: Shape,
                                   x: number, z: number): number {
  if (shape === "ball") {
    const dx = ex - x, dz = ez - z;
    return Math.sqrt(dx * dx + dz * dz) - (C.effectorRadius + C.ballRadius);
  }
  const ax = Math.abs(ex - x) - C.blockHalf;
  const az = Math.abs(ez - z) - C.blockHalf;
  const qx = ax > 0 ? ax : 0, qz = az > 0 ? az : 0;
  const outside = Math.sqrt(qx * qx + qz * qz);
  let inside = ax > az ? ax : az;
  if (inside > 0) inside = 0;
  return (outside > 0 ? outside : inside) - C.effectorRadius;
}

export function delivered(f: FrameFacts, o: FrameObj, dest: string):
    boolean {
  if (Math.abs(o.x - destX(f, dest)) > C.tolSuccess || o.held) return false;
  return o.restingOn === dest;
}

export function clearance(f: FrameFacts, o: FrameObj): number {
  return effectorSeparation(f.effector.x, f.effector.z, o.shape, o.x, o.z);
}

export function finished(f: FrameFacts, o: FrameObj, dest: string):
    boolean {
  return delivered(f, o, dest) && clearance(f, o) >= CLEAR_GAP;
}
