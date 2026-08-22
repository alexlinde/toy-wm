/**
 * Rasterizer: TS half of the contract with toy_wm/world/raster.py.
 * Same 256x256 supersampled grid, same painter order, same colors; the
 * 64x64 obs downsample uses round-half-to-even to match numpy exactly.
 * Golden fixtures: web/fixtures/frames.json (byte-exact t=0 obs).
 */

import { C, Shape, objectHalfWidth, restZ } from "./scenes";

export const SCALE = 4;
export const HI = 64 * SCALE;

export const COLOR_BG = [18, 18, 24] as const;
export const COLOR_GROUND = [70, 70, 78] as const;
export const COLOR_EFFECTOR = [240, 240, 240] as const;
export const COLOR_EFFECTOR_GRIP = [250, 150, 60] as const;
export const OBJECT_COLORS = [
  [220, 60, 60],
  [60, 200, 90],
  [80, 120, 240],
] as const;

export interface DrawObject {
  shape: Shape;
  colorIdx: number;
  x: number;
  z: number;
  angle: number;
}

export interface Marker {
  shape: Shape;
  colorIdx: number;
  x: number;
  z: number;
}

// world coords of supersampled pixel centers (row 0 = top)
function worldX(col: number): number {
  return (col + 0.5) / SCALE;
}
function worldZ(row: number): number {
  return 64.0 - (row + 0.5) / SCALE;
}

function paintCircle(
  img: Uint8Array, cx: number, cz: number, r: number, color: readonly number[],
): void {
  const r2 = r * r;
  const rowLo = Math.max(0, Math.floor((64 - cz - r) * SCALE) - 1);
  const rowHi = Math.min(HI - 1, Math.ceil((64 - cz + r) * SCALE) + 1);
  const colLo = Math.max(0, Math.floor((cx - r) * SCALE) - 1);
  const colHi = Math.min(HI - 1, Math.ceil((cx + r) * SCALE) + 1);
  for (let row = rowLo; row <= rowHi; row++) {
    const dz = worldZ(row) - cz;
    for (let col = colLo; col <= colHi; col++) {
      const dx = worldX(col) - cx;
      if (dx * dx + dz * dz <= r2) {
        const o = (row * HI + col) * 3;
        img[o] = color[0]; img[o + 1] = color[1]; img[o + 2] = color[2];
      }
    }
  }
}

function paintRing(
  img: Uint8Array, cx: number, cz: number, rOut: number, rIn: number,
  color: readonly number[],
): void {
  const ro2 = rOut * rOut, ri2 = rIn * rIn;
  const rowLo = Math.max(0, Math.floor((64 - cz - rOut) * SCALE) - 1);
  const rowHi = Math.min(HI - 1, Math.ceil((64 - cz + rOut) * SCALE) + 1);
  const colLo = Math.max(0, Math.floor((cx - rOut) * SCALE) - 1);
  const colHi = Math.min(HI - 1, Math.ceil((cx + rOut) * SCALE) + 1);
  for (let row = rowLo; row <= rowHi; row++) {
    const dz = worldZ(row) - cz;
    for (let col = colLo; col <= colHi; col++) {
      const dx = worldX(col) - cx;
      const d2 = dx * dx + dz * dz;
      if (d2 <= ro2 && d2 > ri2) {
        const o = (row * HI + col) * 3;
        img[o] = color[0]; img[o + 1] = color[1]; img[o + 2] = color[2];
      }
    }
  }
}

function boxMask(
  dx: number, dz: number, half: number, ca: number, sa: number,
): boolean {
  const u = dx * ca + dz * sa;
  const v = -dx * sa + dz * ca;
  return Math.abs(u) <= half && Math.abs(v) <= half;
}

function paintBox(
  img: Uint8Array, cx: number, cz: number, half: number, angle: number,
  color: readonly number[],
): void {
  const rad = half * Math.SQRT2 + 0.5;
  const ca = Math.cos(angle), sa = Math.sin(angle);
  const rowLo = Math.max(0, Math.floor((64 - cz - rad) * SCALE) - 1);
  const rowHi = Math.min(HI - 1, Math.ceil((64 - cz + rad) * SCALE) + 1);
  const colLo = Math.max(0, Math.floor((cx - rad) * SCALE) - 1);
  const colHi = Math.min(HI - 1, Math.ceil((cx + rad) * SCALE) + 1);
  for (let row = rowLo; row <= rowHi; row++) {
    const dz = worldZ(row) - cz;
    for (let col = colLo; col <= colHi; col++) {
      const dx = worldX(col) - cx;
      if (boxMask(dx, dz, half, ca, sa)) {
        const o = (row * HI + col) * 3;
        img[o] = color[0]; img[o + 1] = color[1]; img[o + 2] = color[2];
      }
    }
  }
}

function paintBoxOutline(
  img: Uint8Array, cx: number, cz: number, halfOut: number, halfIn: number,
  color: readonly number[],
): void {
  const rowLo = Math.max(0, Math.floor((64 - cz - halfOut) * SCALE) - 1);
  const rowHi = Math.min(HI - 1, Math.ceil((64 - cz + halfOut) * SCALE) + 1);
  const colLo = Math.max(0, Math.floor((cx - halfOut) * SCALE) - 1);
  const colHi = Math.min(HI - 1, Math.ceil((cx + halfOut) * SCALE) + 1);
  for (let row = rowLo; row <= rowHi; row++) {
    const dz = worldZ(row) - cz;
    for (let col = colLo; col <= colHi; col++) {
      const dx = worldX(col) - cx;
      if (boxMask(dx, dz, halfOut, 1, 0) && !boxMask(dx, dz, halfIn, 1, 0)) {
        const o = (row * HI + col) * 3;
        img[o] = color[0]; img[o + 1] = color[1]; img[o + 2] = color[2];
      }
    }
  }
}

/** Render one frame at 256x256 RGB (Uint8Array length HI*HI*3). */
export function drawScene256(
  effectorX: number, effectorZ: number, gripClosed: boolean,
  objects: DrawObject[], markers: Marker[], pedX: number | null,
  tiles: [number, readonly number[]][] | null,
): Uint8Array {
  const img = new Uint8Array(HI * HI * 3);
  // background
  for (let i = 0; i < HI * HI; i++) {
    const o = i * 3;
    img[o] = COLOR_BG[0]; img[o + 1] = COLOR_BG[1]; img[o + 2] = COLOR_BG[2];
  }
  // ground (Z <= groundZ), walls (X <= lo | X >= hi), pedestal (v2)
  for (let row = 0; row < HI; row++) {
    const z = worldZ(row);
    for (let col = 0; col < HI; col++) {
      const x = worldX(col);
      const ped = pedX !== null && z <= C.groundZ + C.pedHeight &&
        Math.abs(x - pedX) <= C.pedHalfW;
      if (z <= C.groundZ || x <= C.wallXLo || x >= C.wallXHi || ped) {
        const o = (row * HI + col) * 3;
        img[o] = COLOR_GROUND[0]; img[o + 1] = COLOR_GROUND[1];
        img[o + 2] = COLOR_GROUND[2];
      }
      // tiles: colored ground columns (world v3; raster.py contract)
      if (tiles !== null && z <= C.groundZ) {
        for (const [tx, tcol] of tiles) {
          if (Math.abs(x - tx) <= C.tileHalfW) {
            const o = (row * HI + col) * 3;
            img[o] = tcol[0]; img[o + 1] = tcol[1]; img[o + 2] = tcol[2];
          }
        }
      }
    }
  }
  // goal markers (hollow, under bodies), in list order (multi-goal, R2)
  for (const marker of markers) {
    const mcol = OBJECT_COLORS[marker.colorIdx];
    if (marker.shape === "ball") {
      paintRing(img, marker.x, marker.z, 5.7, 4.5, mcol);
    } else {
      paintBoxOutline(img, marker.x, marker.z, 5.5, 4.3, mcol);
    }
  }
  // objects in index order
  for (const ob of objects) {
    const col = OBJECT_COLORS[ob.colorIdx];
    if (ob.shape === "ball") paintCircle(img, ob.x, ob.z, C.ballRadius, col);
    else paintBox(img, ob.x, ob.z, C.blockHalf, ob.angle, col);
  }
  // effector
  paintCircle(img, effectorX, effectorZ,
    C.effectorRadius, gripClosed ? COLOR_EFFECTOR_GRIP : COLOR_EFFECTOR);
  return img;
}

/** numpy-compatible round-half-to-even. */
function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff < 0.5) return f;
  if (diff > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

/** Box-downsample 256 -> 64x64x3 uint8, matching raster.py exactly. */
export function downsampleToObs(img256: Uint8Array): Uint8Array {
  const out = new Uint8Array(64 * 64 * 3);
  for (let r = 0; r < 64; r++) {
    for (let c = 0; c < 64; c++) {
      for (let ch = 0; ch < 3; ch++) {
        let sum = 0;
        for (let dr = 0; dr < SCALE; dr++) {
          for (let dc = 0; dc < SCALE; dc++) {
            sum += img256[((r * SCALE + dr) * HI + (c * SCALE + dc)) * 3 + ch];
          }
        }
        out[(r * 64 + c) * 3 + ch] = roundHalfEven(sum / 16.0);
      }
    }
  }
  return out;
}

export function markersFor(scene: {
  objects: { shape: Shape; colorIdx: number }[];
  goals?: [number, number][];
  targetIdx?: number;
  goalX?: number;
  pedX?: number;
}): Marker[] {
  const goals: [number, number][] = scene.goals ??
    [[scene.targetIdx as number, scene.goalX as number]];
  return goals.map(([ti, gx]) => {
    const t = scene.objects[ti];
    // pedestal goal: marker floats at the placed object's rest height
    // (world.py render256 contract)
    const z = scene.pedX !== undefined && gx === scene.pedX
      ? C.groundZ + C.pedHeight + objectHalfWidth(t.shape)
      : restZ(t.shape);
    return { shape: t.shape, colorIdx: t.colorIdx, x: gx, z };
  });
}
