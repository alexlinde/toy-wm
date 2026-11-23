/**
 * Shared world constants and object specs: TS half of
 * toy_wm/world/constants.py and toy_wm/world/scenes.py (shapes, sizes,
 * rest heights). Scene generation lives in scenes4.ts. Every literal here
 * is compared against the Python values by tests/constants.test.ts
 * (fixtures/constants.json, written by scripts/export_web.py).
 */

/** constants.WORLD_VERSION this twin implements. */
export const WORLD_VERSION = 6;

export const SHAPES = ["ball", "block"] as const;
export type Shape = (typeof SHAPES)[number];

// world constants mirrored from toy_wm/world/constants.py (pinned)
export const C = {
  ballRadius: 4.0,
  blockHalf: 4.0,
  effectorRadius: 3.0,
  groundZ: 6.0,
  wallXLo: 2.0,
  wallXHi: 62.0,
  effXLo: 5.5,
  effXHi: 58.5,
  effZLo: 9.5,
  effZHi: 58.0,
  maxStep: 2.5,
  tolSuccess: 5.0,
  vSettle: 0.5,
  holdSteps: 10,
  tMax: 150,
  /** the time limit of a two-instruction run (the language layer's loop) */
  tMaxTwoStage: 300,
  gravity: 120.0,
  dt: 1.0 / 120.0,
  substeps: 8,
  latchGap: 0.5,
  pedHalfW: 6.0,
  pedHeight: 6.0,
  tileHalfW: 5.0,
  ballMass: 1.0,
  blockMass: 1.4,
};

/** RGB per tile colour id (constants.tile_colors): 0 yellow, 1 magenta,
 * 2 cyan, 3 brown. A scene paints two distinct ones (Scene4Spec
 * tileColors). */
export const TILE_COLORS = [
  [230, 200, 60],
  [200, 70, 200],
  [40, 220, 230],
  [140, 90, 30],
] as const;

export interface ObjectSpec {
  shape: Shape;
  colorIdx: number;
  x0: number;
}

export function objectHalfWidth(shape: Shape): number {
  return shape === "ball" ? C.ballRadius : C.blockHalf;
}

export function restZ(shape: Shape): number {
  return C.groundZ + objectHalfWidth(shape);
}
