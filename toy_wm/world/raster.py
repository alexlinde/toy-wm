"""Deterministic pure-numpy rasterizer (design §1; world v4, R8 design §3).

The arena is ARENA_U units square; the observation is OBS_PX x OBS_PX
(world v4: 128 px, 2 px per unit). Frames are drawn at HI = OBS_PX * SS
(SS x supersample; 256 px) and box-downsampled by SS to the observation;
the hi-res path is also what the viewer draws. World coords: x right, z up; image
row 0 is the top of the arena. OBS_PX must be a multiple of ARENA_U.
Twin: web/lib/raster.ts (byte-exact obs).
"""

import numpy as np

from toy_wm.world.constants import CONSTANTS, PhysicsConstants

ARENA_U = 64                 # arena width and height, units
OBS_PX = 128                 # observation side, px (world v4)
SS = 2                       # supersample factor of the hi-res render
HI = OBS_PX * SS             # hi-res side, px
HI_PER_U = HI / ARENA_U      # hi-res px per unit
if ARENA_U != CONSTANTS.arena_size or OBS_PX % ARENA_U:
    raise ValueError(f"raster: ARENA_U {ARENA_U} must equal arena_size "
                     f"{CONSTANTS.arena_size} and divide OBS_PX {OBS_PX}")

# Fixed palette (design §1; world v5, R8 amendment #5). Every pair of
# {background, ground (= pedestal), effector, effector gripping, the 4
# object colours, the 4 tile colours (constants.tile_colors)} is >= 75
# apart in RGB in the observation, except grip orange vs the yellow tile
# (54; they never share a surface: one is the effector, the other ground
# paint, and they have coexisted since R4). tests/test_f5.py enforces it.
COLOR_BG = (18, 18, 24)
COLOR_GROUND = (70, 70, 78)
COLOR_EFFECTOR = (240, 240, 240)
COLOR_EFFECTOR_GRIP = (250, 150, 60)
# by object colour id: 0 red, 1 green, 2 blue, 3 pink
OBJECT_COLORS = ((220, 60, 60), (60, 200, 90), (80, 120, 240),
                 (255, 160, 200))

# World coordinate of each supersampled pixel center.
_cols = (np.arange(HI, dtype=np.float64) + 0.5) / HI_PER_U             # x
_rows = ARENA_U - (np.arange(HI, dtype=np.float64) + 0.5) / HI_PER_U   # z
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


def draw_scene_hi(c: PhysicsConstants, effector_xz: tuple, grip_closed: bool,
                  objects: list, ped_x, tiles) -> np.ndarray:
    """Render one frame at HI x HI.

    objects: list of dicts {shape, color_idx, x, z, angle} in draw order.
    tiles: list of (x, rgb) ground-paint columns (world v3; visual only —
    the engine never sees them), or None.
    """
    img = np.empty((HI, HI, 3), dtype=np.uint8)
    img[:] = np.array(COLOR_BG, dtype=np.uint8)

    # Ground slab and walls (visible statics).
    _paint(img, _Z <= c.ground_z, COLOR_GROUND)
    _paint(img, (_X <= c.wall_x_lo) | (_X >= c.wall_x_hi), COLOR_GROUND)
    # Pedestal (static), same palette as ground.
    if ped_x is not None:
        _paint(img, (_Z <= c.ground_z + c.ped_height) &
               (np.abs(_X - ped_x) <= c.ped_half_w), COLOR_GROUND)
    # Tiles: full-depth colored columns inside the ground band.
    if tiles is not None:
        for tx, tcol in tiles:
            _paint(img, (_Z <= c.ground_z) &
                   (np.abs(_X - tx) <= c.tile_half_w), tuple(tcol))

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


def downsample_to_obs(img_hi: np.ndarray) -> np.ndarray:
    """Box-downsample HI -> OBS_PX (SS x SS mean, round half to even),
    deterministic."""
    x = img_hi.reshape(OBS_PX, SS, OBS_PX, SS, 3).astype(np.float32)
    x = x.mean(axis=(1, 3))
    return np.round(x).astype(np.uint8)
