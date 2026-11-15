"""World v4 observation (R8 design §3, v4a): OBS_PX x OBS_PX obs, the
SS x SS box-downsample of the HI x HI render; 2 px per unit."""

import numpy as np

from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.raster import (ARENA_U, HI, OBJECT_COLORS, OBS_PX, SS,
                                 downsample_to_obs, draw_scene_hi)
from toy_wm.world.scenes4 import bind_instruction, generate_scene4
from toy_wm.world.world import World


def test_constants_derived():
    assert (ARENA_U, OBS_PX) == (64, 128) and HI == OBS_PX * SS
    assert ARENA_U == C.arena_size and OBS_PX % ARENA_U == 0


def test_obs_is_ss_box_mean_of_render_hi():
    w = World(bind_instruction(generate_scene4("test/raster/0", C), 0,
                               "tile_a"), C)
    hi = w.render_hi()
    obs = w.render_obs()
    assert hi.shape == (HI, HI, 3) and hi.dtype == np.uint8
    assert obs.shape == (OBS_PX, OBS_PX, 3) and obs.dtype == np.uint8
    acc = np.zeros((OBS_PX, OBS_PX, 3), dtype=np.float64)
    for dr in range(SS):
        for dc in range(SS):
            acc += hi[dr::SS, dc::SS]
    np.testing.assert_array_equal(obs, np.round(acc / (SS * SS)))


def test_block_is_two_px_per_unit():
    """A resting block of half-width 4 u, edges on pixel boundaries, is
    16 obs px wide (8 u x 2 px/u) on a row inside it, and 16 rows tall."""
    px_per_u = OBS_PX // ARENA_U
    assert px_per_u == 2
    x0, z0 = 32.0, C.ground_z + C.block_half
    img = downsample_to_obs(draw_scene_hi(
        C, (16.0, 50.0), False,
        [{"shape": "block", "color_idx": 0, "x": x0, "z": z0, "angle": 0.0}],
        None, None))
    col = np.array(OBJECT_COLORS[0], dtype=np.uint8)
    is_blk = (img == col).all(axis=-1)
    row = int((ARENA_U - z0) * px_per_u)          # a row at the block centre
    width = int(is_blk[row].sum())
    assert width == int(2 * C.block_half * px_per_u) == 16
    cols = np.flatnonzero(is_blk[row])
    assert cols[0] == int((x0 - C.block_half) * px_per_u)
    assert int(is_blk[:, int(x0 * px_per_u)].sum()) == 16
