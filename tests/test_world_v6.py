"""R9 design #44 contract: world v6 contact (a block's top is flat for a
ball), the stack truth rule and the stacking census."""


import numpy as np
import pytest

import toy_wm.data.collect as col
from toy_wm.data import rollout as R
from toy_wm.eval.truth import (Commanded2Tracker, StackTracker,
                               make_tracker, stack_ok)
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.constants import WORLD_VERSION
from toy_wm.world.engine import Engine
from toy_wm.world.scenes4 import (bind_instruction, bind_instructions2,
                                  build_suite4_stack, demo_scene4,
                                  scene_stack_pairings)

STACK_BANDS = ["red-obj", "green-obj", "blue-obj", "pink-obj"]


def _mass(shape):
    return C.ball_mass if shape == "ball" else C.block_mass


def _drop(top: str, base: str, off: float, steps: int = 150):
    """`top` placed 0.4 u above `base` (on the ground at x 32) at a
    horizontal offset, left alone (no pedestal)."""
    e = Engine(C, [(base, 4.0, _mass(base), 32.0, C.ground_z + 4.0),
                   (top, 4.0, _mass(top), 32.0 + off,
                    C.ground_z + 8.0 + 4.0 + 0.4)], 50.0, 50.0, None)
    for _ in range(steps):
        e.control_step(0.0, 0.0, False)
    b, t = e.bodies
    return t.z - b.z > 7.0 and abs(t.x - b.x) <= off + 0.5


# ------------------------------------------------------------ world v6

def test_world_version_6():
    assert WORLD_VERSION == 6


@pytest.mark.parametrize("off", [0.0, 1.0, 2.5, 4.0])
def test_ball_rests_on_block_within_4u(off):
    assert _drop("ball", "block", off)


@pytest.mark.parametrize("off", [4.5, 6.0, 7.5])
def test_ball_leaves_block_beyond_4u(off):
    assert not _drop("ball", "block", off)


@pytest.mark.parametrize("off", [0.0, 3.0, 7.0])
def test_block_rests_on_block(off):
    assert _drop("block", "block", off)


@pytest.mark.parametrize("top", ["block", "ball"])
def test_nothing_rests_on_a_ball(top):
    assert not _drop(top, "ball", 1.0)


def _ground_episodes(n):
    """Teacher episodes of placement instructions (pushes and carries;
    bodies meet on the ground)."""
    out = []
    for i in range(n):
        base = demo_scene4("test/stack/ground", i, C, frozenset())
        for o, g in ((0, "tile_a"), (1, "tile_b"), (0, "ped")):
            sc = bind_instruction(base, o, g)
            col._POLICY_SCENE["scene"] = sc
            out.append(sc)
    return out


def _run(sc):
    col._POLICY_SCENE["scene"] = sc
    pol = col.make_policy("teacher:auto4_v2", sc.seed_path, "")
    return R.rollout(sc, pol, C, 0.0, sc.seed_path, False, None, None, None)


def test_ground_contacts_identical_to_v5(monkeypatch):
    """Where no ball's centre is at or above a touching block's top the
    new branch is never entered and trajectories are bit-identical to
    the v5 rule (the branch disabled)."""
    entered = []
    orig = Engine._ball_over_block

    def spy(a, b):
        r = orig(a, b)
        if r:
            entered.append(1)
        return r
    # pushes along the ground: bodies meet side by side
    scenes = [sc for sc in _ground_episodes(8) if sc.goal_kind == "tile"]
    monkeypatch.setattr(Engine, "_ball_over_block", staticmethod(spy))
    v6 = []
    for sc in scenes:
        entered.clear()
        r = _run(sc)
        v6.append((r.priv_state, bool(entered)))
    monkeypatch.setattr(Engine, "_ball_over_block",
                        staticmethod(lambda a, b: False))
    n_clean = 0
    for sc, (priv, hit) in zip(scenes, v6):
        if hit:
            continue
        n_clean += 1
        assert np.array_equal(_run(sc).priv_state, priv)
    assert n_clean >= len(scenes) // 2


def test_branch_not_entered_side_by_side_on_ground():
    e = Engine(C, [("block", 4.0, C.block_mass, 30.0, C.ground_z + 4.0),
                   ("ball", 4.0, C.ball_mass, 37.5, C.ground_z + 4.0)],
               50.0, 50.0, None)
    a, b = e.bodies
    assert not Engine._ball_over_block(a, b)
    assert not Engine._ball_over_block(b, a)


# --------------------------------------------------------------- truth

def _priv(xt, zt, vxt, xb, zb, vxb, vzt=0.0, vzb=0.0):
    return np.array([0.0, 0.0, xt, zt, 0.0, vxt, vzt,
                     xb, zb, 0.0, vxb, vzb], dtype=np.float32)


def test_stack_ok_rule():
    zb = C.ground_z + 4.0
    zt = zb + 8.0
    assert stack_ok(C, _priv(30.0, zt, 0.0, 30.0, zb, 0.0), 0, 1, 4.0, 4.0)
    # vertical speed is not used
    assert stack_ok(C, _priv(30.0, zt, 0.0, 30.0, zb, 0.0, -1.0, -1.0),
                    0, 1, 4.0, 4.0)
    assert stack_ok(C, _priv(34.0, zt + 0.5, 0.0, 30.0, zb, 0.0),
                    0, 1, 4.0, 4.0)
    assert not stack_ok(C, _priv(34.1, zt, 0.0, 30.0, zb, 0.0),
                        0, 1, 4.0, 4.0)
    assert not stack_ok(C, _priv(30.0, zt + 0.6, 0.0, 30.0, zb, 0.0),
                        0, 1, 4.0, 4.0)
    assert not stack_ok(C, _priv(30.0, zt, 0.6, 30.0, zb, 0.0),
                        0, 1, 4.0, 4.0)
    assert not stack_ok(C, _priv(30.0, zt, 0.0, 30.0, zb, -0.6),
                        0, 1, 4.0, 4.0)


def test_stack_tracker_hold_and_dist():
    tr = StackTracker(C, 0, 1, 4.0, 4.0)
    zb = C.ground_z + 4.0
    p = _priv(31.0, zb + 8.0, 0.0, 30.0, zb, 0.0)
    assert tr.dist(p) == pytest.approx(1.0)
    for _ in range(C.hold_steps - 1):
        assert not tr.update(p)
    assert tr.update(p)
    with pytest.raises(ValueError):
        StackTracker(C, 1, 1, 4.0, 4.0)


def _stack_scene(i0=0, shape=None):
    i = i0
    while True:
        base = demo_scene4("test/stack/scene", i, C, frozenset())
        for (o, g), _p in scene_stack_pairings(base):
            if shape is None or base.objects[o].shape == shape:
                return bind_instruction(base, o, g)
        i += 1


def test_make_tracker_dispatches_stack():
    sc = _stack_scene()
    tr = make_tracker(C, sc)
    assert isinstance(tr, StackTracker)
    assert (tr.target_idx, tr.base_idx) == (sc.obj_slot, 1 - sc.obj_slot)


def test_commanded2_stack_clause():
    i = 0
    while True:
        base = demo_scene4("test/stack/c2", i, C, frozenset())
        if base.objects[0].shape == "block":
            break
        i += 1
    t = bind_instructions2(base, ((0, "tile_a"), (1, "obj")))
    tr = make_tracker(C, t)
    assert isinstance(tr, Commanded2Tracker)
    assert tr.stacks[0] is None and tr.stacks[1][0] == 0
    assert tr.loads[0] is not None and tr.loads[1] is None
    # A (the base) on tile a; B on A: both clauses hold, although both
    # read a vertical speed (A has B resting on it)
    hb = 4.0
    ht = 4.0
    za = C.ground_z + hb
    p = np.zeros(12, dtype=np.float32)
    p[2:7] = [t.tile_xa, za, 0.0, 0.0, -0.9]
    p[7:12] = [t.tile_xa + 1.0, za + hb + ht, 0.0, 0.0, -0.9]
    assert tr.dists(p) == [pytest.approx(0.0), pytest.approx(1.0)]
    fired = [tr.update(p) for _ in range(C.hold_steps)]
    assert fired[-1] and not any(fired[:-1])


# ------------------------------- loaded targets (R9 design #45)

def _scene_shapes(tshape, oshape, goal):
    """A demo scene whose target (slot 0) / other have these shapes,
    bound to (0, goal)."""
    i = 0
    while True:
        base = demo_scene4("test/stack/load", i, C, frozenset())
        if (base.objects[0].shape, base.objects[1].shape) == (tshape, oshape):
            return bind_instruction(base, 0, goal)
        i += 1


def _loaded_priv(tx, tz, ox, oz, vz=-0.9):
    """slot 0 = target, slot 1 = other; both read vertical speed vz."""
    p = np.zeros(12, dtype=np.float32)
    p[2:7] = [tx, tz, 0.0, 0.0, vz]
    p[7:12] = [ox, oz, 0.0, 0.0, vz]
    return p


def _fires(tr, p):
    out = [tr.update(p) for _ in range(C.hold_steps)]
    return out[-1] and not any(out[:-1])


def test_loaded_block_at_tile_succeeds():
    sc = _scene_shapes("block", "ball", "tile_a")
    tr = make_tracker(C, sc)
    assert tr.load is not None
    z = C.ground_z + 4.0
    # ball resting on the block at its tile: |vz| 0.9 ignored
    assert _fires(tr, _loaded_priv(sc.tile_xa, z, sc.tile_xa + 2.0, z + 8.0))
    # without the ball (other far away) the rule is unchanged: vz counts
    tr = make_tracker(C, sc)
    assert not any(tr.update(_loaded_priv(sc.tile_xa, z, 50.0, z))
                   for _ in range(2 * C.hold_steps))
    tr = make_tracker(C, sc)
    assert _fires(tr, _loaded_priv(sc.tile_xa, z, 50.0, z, vz=0.0))


def test_loaded_block_real_physics():
    """Engine, not synthetic states: a block at its tile with a ball
    resting on it, left still; the tracker fires (v5's rule would not:
    the block reads |vz| ~0.7)."""
    from toy_wm.world.world import World
    sc = _scene_shapes("block", "ball", "tile_a")
    w = World(sc, C)
    T, O = w.engine.bodies
    T.x = sc.tile_xa
    O.x, O.z = sc.tile_xa + 1.5, T.z + 8.0 + 0.4
    tr = make_tracker(C, sc)
    still = np.zeros(3, dtype=np.float32)
    fired = False
    for _ in range(40):
        w.step(still)
        p = w.priv_state()
        fired = fired or tr.update(p)
    assert fired and abs(float(p[2 + 4])) > C.v_settle


def test_ball_target_on_a_block_on_the_tile_does_not_succeed():
    sc = _scene_shapes("ball", "block", "tile_a")
    tr = make_tracker(C, sc)
    assert tr.load is None
    z = C.ground_z + 4.0
    # the ball rests ON the block sitting on the goal tile: full speed rule
    assert not any(tr.update(_loaded_priv(sc.tile_xa, z + 8.0, sc.tile_xa,
                                          z)) for _ in range(2 * C.hold_steps))


def test_loaded_block_on_pedestal_succeeds():
    sc = _scene_shapes("block", "ball", "ped")
    tr = make_tracker(C, sc)
    z = C.ground_z + C.ped_height + 4.0
    assert _fires(tr, _loaded_priv(sc.ped_x, z, sc.ped_x - 1.0, z + 8.0))
    tr = make_tracker(C, sc)
    assert not any(tr.update(_loaded_priv(sc.ped_x, z, 50.0,
                                          C.ground_z + 4.0))
                   for _ in range(2 * C.hold_steps))


# --------------------------------------------------------------- suite

def test_stack_suite_balanced_and_legal():
    s = build_suite4_stack("test_stack", 40, C)
    assert s["n_scenes"] == 40 and len(s["scenes"]) == 40
    assert s["label_counts"] == {b: 10 for b in STACK_BANDS}
    assert all(r["scene"]["goal_slot"] == "obj" for r in s["scenes"])
    assert s == build_suite4_stack("test_stack", 40, C)


def test_truth_recheck_reproduces_fresh_collection(tmp_path):
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "truth_recheck", os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "scripts", "truth_recheck.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = str(tmp_path / "c")
    col.run_collection("demos", "", 3, "test/recheck", ["all"],
                       "teacher:auto4_v2", 0.0, out, "", "commanded", None,
                       None, None, None)
    r = mod.recheck_dir(out)
    assert (r["episodes"], r["unchanged"], r["n_changed"]) == (3, 3, 0)
