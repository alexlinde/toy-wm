"""R9 design #44: the stack_v1 teacher (single and two-instruction forms)
and the stack start arrangements."""

import pytest

import toy_wm.data.collect as col
from toy_wm.data import rollout as R
from toy_wm.teachers.stack import StackTeacher
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes4 import (bind_instruction, bind_instructions2,
                                  demo_scene4, scene_stack_pairings)


def _run(sc):
    col._POLICY_SCENE["scene"] = sc
    pol = col.make_policy("teacher:auto4_v3", sc.seed_path, "")
    return R.rollout(sc, pol, C, 0.0, sc.seed_path, False, None, None, None)


def _stack_scene(i0=0, shape=None):
    i = i0
    while True:
        base = demo_scene4("test/stack/scene", i, C, frozenset())
        for (o, g), _p in scene_stack_pairings(base):
            if shape is None or base.objects[o].shape == shape:
                return bind_instruction(base, o, g)
        i += 1


# ------------------------------------------------------------- teacher

def test_stack_teacher_is_memoryless_and_dispatched():
    sc = _stack_scene()
    for name in ("teacher:auto4_v3", "teacher:auto4_v2", "teacher:stack_v1"):
        col._POLICY_SCENE["scene"] = sc
        assert isinstance(col.make_policy(name, sc.seed_path, ""),
                          StackTeacher)
    assert StackTeacher(C).__dict__.keys() == {"c"}
    plain = bind_instruction(demo_scene4("test/stack/scene", 0, C,
                                         frozenset()), 0, "ped")
    col._POLICY_SCENE["scene"] = plain
    with pytest.raises(ValueError):
        col.make_policy("teacher:stack_v1", plain.seed_path, "")


@pytest.mark.parametrize("shape", ["ball", "block"])
def test_stack_teacher_delivers_fresh(shape):
    for k in range(3):
        sc = _stack_scene(10 * k, shape)
        r = _run(sc)
        assert r.success, sc.scene_id


@pytest.mark.parametrize("kind", ["wall", "onped", "parked"])
def test_stack_teacher_delivers_arranged(kind):
    n = 0
    for i in range(40):
        sc = _stack_scene(i)
        col._POLICY_SCENE["scene"] = sc
        pol = col.make_policy("teacher:auto4_v3", sc.seed_path, "")
        try:
            r = R.rollout(sc, pol, C, 0.0, sc.seed_path, False, None, None,
                          R.ArrangeSpec(kind))
        except R.ArrangementInfeasible:
            continue
        assert r.success, (kind, sc.scene_id)
        assert r.initial_dist == pytest.approx(
            abs(r.priv_state[0][2 + 5 * sc.obj_slot]
                - r.priv_state[0][2 + 5 * sc.base_idx]), abs=1e-4)
        n += 1
        if n == 3:
            break
    assert n == 3


@pytest.mark.parametrize("kind", ["top", "under", "occupied", "ontile"])
def test_other_arrangements_infeasible_for_stack(kind):
    sc = _stack_scene()
    col._POLICY_SCENE["scene"] = sc
    pol = col.make_policy("teacher:auto4_v3", sc.seed_path, "")
    with pytest.raises(R.ArrangementInfeasible):
        R.rollout(sc, pol, C, 0.0, sc.seed_path, False, None, None,
                  R.ArrangeSpec(kind))


def test_two_instruction_stack_teacher():
    n = 0
    for i in range(30):
        base = demo_scene4("test/stack/x2", i, C, frozenset())
        for pairs in (((0, "tile_a"), (1, "obj")), ((1, "ped"), (0, "obj"))):
            if base.objects[pairs[0][0]].shape != "block":
                continue
            t = bind_instructions2(base, pairs)
            col._POLICY_SCENE["scene"] = t
            pol = col.make_policy("teacher:auto4x2_v2", t.seed_path, "")
            r = R.rollout(t, pol, C, 0.0, t.seed_path, False, None, None,
                          None)
            assert r.success, t.scene_id
            n += 1
        if n >= 4:
            break
    assert n >= 4


