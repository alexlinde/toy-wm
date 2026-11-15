/**
 * Rasterizer: TS half of the contract with toy_wm/world/raster.py.
 * Same named constants (ARENA_U units, OBS_PX obs side, SS supersample,
 * HI = OBS_PX * SS hi-res grid), same painter order, same colors; the
 * SS x SS obs downsample uses round-half-to-even to match numpy exactly.
 * No goal marker is drawn (retired with the marker-based tasks). Tiles
 * are painted in the scene's two tile colours (world v5: sceneTiles).
 * Golden fixtures: web/fixtures/frames4.json (byte-exact obs).
 */

import { C, Shape, TILE_COLORS } from "./scenes";

export const ARENA_U = 64;              // arena width and height, units
export const OBS_PX = 128;              // observation side, px (world v4+)
export const SS = 2;                    // supersample factor
export const HI = OBS_PX * SS;          // hi-res side, px
export const HI_PER_U = HI / ARENA_U;   // hi-res px per unit

export const COLOR_BG = [18, 18, 24] as const;
export const COLOR_GROUND = [70, 70, 78] as const;
export const COLOR_EFFECTOR = [240, 240, 240] as const;
export const COLOR_EFFECTOR_GRIP = [250, 150, 60] as const;
/** by object colour id: 0 red, 1 green, 2 blue, 3 pink */
export const OBJECT_COLORS = [
  [220, 60, 60],
  [60, 200, 90],
  [80, 120, 240],
  [255, 160, 200],
] as const;

export interface DrawObject {
  shape: Shape;
  colorIdx: number;
  x: number;
  z: number;
  angle: number;
}

/** The ground-paint columns of an F4 scene, each in its scene colour
 * (world.py render_hi: (tile_xa, colour of tile_colors[0]), then tile_xb). */
export function sceneTiles(s: { tileXa: number; tileXb: number;
                                tileColors: readonly number[] }):
    [number, readonly number[]][] {
  return [[s.tileXa, TILE_COLORS[s.tileColors[0]]],
          [s.tileXb, TILE_COLORS[s.tileColors[1]]]];
}

// world coords of supersampled pixel centers (row 0 = top)
function worldX(col: number): number {
  return (col + 0.5) / HI_PER_U;
}
function worldZ(row: number): number {
  return ARENA_U - (row + 0.5) / HI_PER_U;
}

function paintCircle(
  img: Uint8Array, cx: number, cz: number, r: number, color: readonly number[],
): void {
  const r2 = r * r;
  const rowLo = Math.max(0, Math.floor((ARENA_U - cz - r) * HI_PER_U) - 1);
  const rowHi = Math.min(HI - 1, Math.ceil((ARENA_U - cz + r) * HI_PER_U) + 1);
  const colLo = Math.max(0, Math.floor((cx - r) * HI_PER_U) - 1);
  const colHi = Math.min(HI - 1, Math.ceil((cx + r) * HI_PER_U) + 1);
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
  const rowLo = Math.max(0, Math.floor((ARENA_U - cz - rad) * HI_PER_U) - 1);
  const rowHi = Math.min(HI - 1, Math.ceil((ARENA_U - cz + rad) * HI_PER_U) + 1);
  const colLo = Math.max(0, Math.floor((cx - rad) * HI_PER_U) - 1);
  const colHi = Math.min(HI - 1, Math.ceil((cx + rad) * HI_PER_U) + 1);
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

/** Render one frame at HI x HI RGB (Uint8Array length HI*HI*3). */
export function drawSceneHi(
  effectorX: number, effectorZ: number, gripClosed: boolean,
  objects: DrawObject[], pedX: number | null,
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

/** Box-downsample HI -> OBS_PX x OBS_PX x 3 uint8 (SS x SS mean),
 * matching raster.py exactly. */
export function downsampleToObs(imgHi: Uint8Array): Uint8Array {
  const out = new Uint8Array(OBS_PX * OBS_PX * 3);
  for (let r = 0; r < OBS_PX; r++) {
    for (let c = 0; c < OBS_PX; c++) {
      for (let ch = 0; ch < 3; ch++) {
        let sum = 0;
        for (let dr = 0; dr < SS; dr++) {
          for (let dc = 0; dc < SS; dc++) {
            sum += imgHi[((r * SS + dr) * HI + (c * SS + dc)) * 3 + ch];
          }
        }
        out[(r * OBS_PX + c) * 3 + ch] = roundHalfEven(sum / (SS * SS));
      }
    }
  }
  return out;
}
