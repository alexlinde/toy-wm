"""Deterministic pure-numpy rasterizer (design §1).

Draws at 256x256 (4x supersample), box-downsamples to the 64x64
observation. The same 256 path (plus HUD, added elsewhere) is the video
renderer. World coords: x right, z up, 1 unit = 1 obs pixel; image row 0
is the top of the arena.
"""

import numpy as np

from toy_wm.world.constants import PhysicsConstants

SCALE = 4
HI = 64 * SCALE

# Fixed palette (design §1).
COLOR_BG = (18, 18, 24)
COLOR_GROUND = (70, 70, 78)
COLOR_EFFECTOR = (240, 240, 240)
COLOR_EFFECTOR_GRIP = (250, 150, 60)
OBJECT_COLORS = ((220, 60, 60), (60, 200, 90), (80, 120, 240))

# World coordinate of each supersampled pixel center.
_cols = (np.arange(HI, dtype=np.float64) + 0.5) / SCALE          # x
_rows = 64.0 - (np.arange(HI, dtype=np.float64) + 0.5) / SCALE   # z
_X = np.broadcast_to(_cols[None, :], (HI, HI))
_Z = np.broadcast_to(_rows[:, None], (HI, HI))


def _paint(img: np.ndarray, mask: np.ndarray, color: tuple) -> None:
    img[mask] = np.array(color, dtype=np.uint8)


def _circle_mask(cx: float, cz: float, r: float) -> np.ndarray:
    return (_X - cx) ** 2 + (_Z - cz) ** 2 <= r * r


def _box_mask(cx: float, cz: float, half: float, angle: float) -> np.ndarray:
    dx = _X - cx
    dz = _Z - cz
    ca = np.cos(angle)
    sa = np.sin(angle)
    u = dx * ca + dz * sa
    v = -dx * sa + dz * ca
    return (np.abs(u) <= half) & (np.abs(v) <= half)


def draw_scene_256(c: PhysicsConstants, effector_xz: tuple, grip_closed: bool,
                   objects: list, markers: list, ped_x,
                   tiles) -> np.ndarray:
    """Render one frame at 256x256.

    objects: list of dicts {shape, color_idx, x, z, angle} in draw order.
    markers: list of {shape, color_idx, x, z} — hollow goal markers, drawn
    under bodies in list order (multi-goal support, R2 amendment; a
    single-goal scene passes a 1-list and renders byte-identically).
    tiles: list of (x, rgb) ground-paint columns (world v3; visual only —
    the engine never sees them), or None.
    """
    img = np.empty((HI, HI, 3), dtype=np.uint8)
    img[:] = np.array(COLOR_BG, dtype=np.uint8)

    # Ground slab and walls (visible statics).
    _paint(img, _Z <= c.ground_z, COLOR_GROUND)
    _paint(img, (_X <= c.wall_x_lo) | (_X >= c.wall_x_hi), COLOR_GROUND)
    # Pedestal (F3 static), same palette as ground.
    if ped_x is not None:
        _paint(img, (_Z <= c.ground_z + c.ped_height) &
               (np.abs(_X - ped_x) <= c.ped_half_w), COLOR_GROUND)
    # Tiles: full-depth colored columns inside the ground band.
    if tiles is not None:
        for tx, tcol in tiles:
            _paint(img, (_Z <= c.ground_z) &
                   (np.abs(_X - tx) <= c.tile_half_w), tuple(tcol))

    # Goal markers: hollow outlines in the target objects' colors.
    for marker in markers:
        mcol = OBJECT_COLORS[marker["color_idx"]]
        if marker["shape"] == "ball":
            ring = _circle_mask(marker["x"], marker["z"], 5.7) & ~_circle_mask(
                marker["x"], marker["z"], 4.5)
        else:
            ring = _box_mask(marker["x"], marker["z"], 5.5, 0.0) & ~_box_mask(
                marker["x"], marker["z"], 4.3, 0.0)
        _paint(img, ring, mcol)

    for o in objects:
        col = OBJECT_COLORS[o["color_idx"]]
        if o["shape"] == "ball":
            _paint(img, _circle_mask(o["x"], o["z"], c.ball_radius), col)
        else:
            _paint(img, _box_mask(o["x"], o["z"], c.block_half, o["angle"]), col)

    ecol = COLOR_EFFECTOR_GRIP if grip_closed else COLOR_EFFECTOR
    ex, ez = effector_xz
    _paint(img, _circle_mask(ex, ez, c.effector_radius), ecol)
    return img


def downsample_to_obs(img256: np.ndarray) -> np.ndarray:
    """Box-downsample 256 -> 64, deterministic."""
    x = img256.reshape(64, SCALE, 64, SCALE, 3).astype(np.float32)
    x = x.mean(axis=(1, 3))
    return np.round(x).astype(np.uint8)
