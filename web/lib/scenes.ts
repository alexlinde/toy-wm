/**
 * Shared world constants and object specs: TS half of
 * toy_wm/world/constants.py and toy_wm/world/scenes.py (shapes, sizes,
 * rest heights). Scene generation lives in scenes4.ts.
 */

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
  tolSuccess: 3.0,
  vSettle: 0.5,
  holdSteps: 10,
  tMax: 150,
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

export const TILE_COLOR_A = [230, 200, 60] as const;
export const TILE_COLOR_B = [200, 70, 200] as const;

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
