"""System 2 single-frame facts on hand-built states (toy_wm/lang/facts.py)."""

import numpy as np
import pytest

from toy_wm.lang import facts as F
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.engine import Engine

# scene: red block (slot 0), green ball (slot 1); cyan tile at 20, brown
# tile at 40; pedestal at 52
SCENE = {"objects": [{"shape": "block", "color_idx": 0, "x0": 12.0},
                     {"shape": "ball", "color_idx": 1, "x0": 30.0}],
         "tile_xa": 20.0, "tile_xb": 40.0, "tile_colors": [2, 3],
         "ped_x": 52.0}
INFO = F.scene_info(SCENE)
GROUND_BLOCK = C.ground_z + C.block_half          # 10
GROUND_BALL = C.ground_z + C.ball_radius          # 10
TOP_BLOCK = C.ground_z + C.ped_height + C.block_half   # 16
TOP_BALL = C.ground_z + C.ped_height + C.ball_radius   # 16


def _row(eff, o0, o1):
    return np.array([eff[0], eff[1], o0[0], o0[1], 0, 0, 0,
                     o1[0], o1[1], 0, 0, 0], dtype=np.float32)


def _facts(o0, o1, held, grip):
    return F.frame_facts(C, INFO, _row((30.0, 40.0), o0, o1), grip, held)


def test_scene_info_names():
    assert INFO.colours == ("red", "green")
    assert INFO.tile_colours == ("cyan", "brown")
    assert INFO.shapes == ("block", "ball")


def test_resting_on_tile_is_delivered_and_line_at_5u():
    f = _facts((24.5, GROUND_BLOCK), (30.0, GROUND_BALL), -1, False)
    red = f.objects[0]
    assert red.resting_on == "cyan" and not red.held
    assert F.delivered(C, f, red, "cyan")
    assert not F.delivered(C, f, red, "brown")
    assert not F.delivered(C, f, red, "pedestal")
    f = _facts((25.0, GROUND_BLOCK), (30.0, GROUND_BALL), -1, False)
    assert F.delivered(C, f, f.objects[0], "cyan")          # exactly 5 u
    f = _facts((25.25, GROUND_BLOCK), (30.0, GROUND_BALL), -1, False)
    assert f.objects[0].resting_on == "floor"
    assert not F.delivered(C, f, f.objects[0], "cyan")


def test_held_object_is_never_delivered():
    f = _facts((20.0, GROUND_BLOCK), (30.0, GROUND_BALL), 0, True)
    assert f.objects[0].held and f.objects[0].resting_on == "air"
    assert not F.delivered(C, f, f.objects[0], "cyan")
    assert f.effector.grip_closed
    # grip closed on nothing: nothing held
    f = _facts((20.0, GROUND_BLOCK), (30.0, GROUND_BALL), -1, True)
    assert not any(o.held for o in f.objects)
    assert F.delivered(C, f, f.objects[0], "cyan")


def test_in_air_over_tile_not_delivered():
    f = _facts((20.0, GROUND_BLOCK + 0.6), (30.0, GROUND_BALL), -1, False)
    assert f.objects[0].resting_on == "air"
    assert not F.delivered(C, f, f.objects[0], "cyan")
    f = _facts((20.0, GROUND_BLOCK + 0.5), (30.0, GROUND_BALL), -1, False)
    assert f.objects[0].resting_on == "cyan"


def test_on_pedestal_delivered_within_5u_only():
    f = _facts((30.0, GROUND_BLOCK), (55.0, TOP_BALL), -1, False)
    g = f.objects[1]
    assert g.resting_on == "pedestal"
    assert F.delivered(C, f, g, "pedestal")
    # block resting near the pedestal edge: on it, but 7 u from its centre
    f = _facts((59.0, TOP_BLOCK), (30.0, GROUND_BALL), -1, False)
    assert f.objects[0].resting_on == "pedestal"
    assert not F.delivered(C, f, f.objects[0], "pedestal")
    # PlaceTracker's lower bound: top - 0.5
    f = _facts((30.0, GROUND_BLOCK), (52.0, TOP_BALL - 0.5), -1, False)
    assert F.delivered(C, f, f.objects[1], "pedestal")
    f = _facts((30.0, GROUND_BLOCK), (52.0, TOP_BALL - 0.6), -1, False)
    assert f.objects[1].resting_on == "air"
    assert not F.delivered(C, f, f.objects[1], "pedestal")


def test_falling_above_pedestal_and_beside_it():
    f = _facts((30.0, GROUND_BLOCK), (52.0, TOP_BALL + 3.0), -1, False)
    assert f.objects[1].resting_on == "air"
    assert not F.delivered(C, f, f.objects[1], "pedestal")
    # on the ground beside the pedestal, within 5 u of nothing
    f = _facts((30.0, GROUND_BLOCK), (52.0 - 10.0, GROUND_BALL), -1, False)
    assert f.objects[1].resting_on == "brown"     # 2 u from the brown tile
    assert not F.delivered(C, f, f.objects[1], "pedestal")
    # held over the pedestal at rest height: held wins
    f = _facts((30.0, GROUND_BLOCK), (52.0, TOP_BALL), 1, True)
    assert not F.delivered(C, f, f.objects[1], "pedestal")


def test_effector_separation_matches_engine():
    rng = np.random.default_rng(0)
    for _ in range(300):
        shape = ["ball", "block"][int(rng.integers(2))]
        half = C.ball_radius if shape == "ball" else C.block_half
        x, z = rng.uniform(10, 50), rng.uniform(10, 30)
        ex, ez = x + rng.uniform(-12, 12), z + rng.uniform(-12, 12)
        eng = Engine(C, [(shape, half, 1.0, x, z)], ex, ez, None)
        assert F.effector_separation(C, ex, ez, shape, x, z) == \
            pytest.approx(eng.separation(0), abs=1e-12)


def test_held_track_replays_the_latch_choice():
    # frame 0: effector 0.3 u above the block's top, nothing latched;
    # frame 1: latched (decided on frame 0's positions) and lifted
    eff0 = (12.0, GROUND_BLOCK + C.block_half + C.effector_radius + 0.3)
    priv = np.stack([_row(eff0, (12.0, GROUND_BLOCK), (30.0, GROUND_BALL)),
                     _row((12.0, eff0[1] + 2), (12.0, GROUND_BLOCK + 2),
                          (30.0, GROUND_BALL)),
                     _row((12.0, eff0[1] + 4), (12.0, GROUND_BLOCK + 4),
                          (30.0, GROUND_BALL))])
    prop = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
                    dtype=np.float32)
    assert list(F.held_track(C, INFO, priv, prop)) == [-1, 0, 0]
    # a latch with no body within latch_gap at the decision frame is an
    # engine/recording mismatch and raises
    far = priv.copy()
    far[0, 1] += 3.0
    with pytest.raises(ValueError):
        F.held_track(C, INFO, far, prop)
    # a run that starts at frame 0 takes the nearest body there
    prop0 = np.array([[0, 0, 1, 1]] * 3, dtype=np.float32)
    assert list(F.held_track(C, INFO, priv, prop0)) == [0, 0, 0]


def test_scene_info_fails_loudly():
    bad = dict(SCENE)
    del bad["ped_x"]
    with pytest.raises(KeyError):
        F.scene_info(bad)
    bad = dict(SCENE, tile_colors=[1, 1])
    with pytest.raises(ValueError):
        F.scene_info(bad)
