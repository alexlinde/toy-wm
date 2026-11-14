import numpy as np

from toy_wm.data.collect import _POLICY_SCENE, make_policy
from toy_wm.data.rollout import max_idle_run, rollout
from toy_wm.eval.truth import make_tracker
from toy_wm.teachers.auto4 import Auto4V3Teacher, auto4_method
from toy_wm.teachers.base import PHASE_RETREAT
from toy_wm.teachers.pick_place import ST_RETREAT, PickPlaceTeacher
from toy_wm.teachers.push import STOP_FRAC_V2, PushTeacher
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes4 import (INSTRUCTIONS4, bind_instruction,
                                  generate_scene4)
from toy_wm.world.world import ObservableState, ObsGoal, ObsObject, World

MAX_IDLE = 12   # tests/test_teacher.py's stalled-teacher bound


def _obj(idx, shape, x, z):
    size = C.ball_radius if shape == "ball" else C.block_half
    return ObsObject(index=idx, shape=shape, color_idx=idx, x=x, z=z,
                     size=size, angle_obs=0.0)


def _state(objs, gx, eff, ped_x):
    s0 = ObservableState(effector_x=eff[0], effector_z=eff[1],
                         grip_cmd_prev=0.0, latched=0.0, objects=objs,
                         goals=(ObsGoal(goal_x=gx, target_color_idx=0,
                                        marker_shape="none"),),
                         ped_x=ped_x, prev=None)
    # one settled step of history (objects unchanged)
    return ObservableState(effector_x=eff[0], effector_z=eff[1],
                           grip_cmd_prev=0.0, latched=0.0, objects=objs,
                           goals=s0.goals, ped_x=ped_x, prev=s0)


def _same(a, b):
    np.testing.assert_array_equal(a[0], b[0])
    assert tuple(a[1:]) == tuple(b[1:])


def test_pedestal_goal_is_pick_place_action_for_action():
    n = 0
    for i in range(3):
        base = generate_scene4(f"test/auto4v3/{i}", C)
        for o in (0, 1):
            sc = bind_instruction(base, o, "ped")
            assert auto4_method(sc) == "place"
            v3 = Auto4V3Teacher(C, "place")
            ref = PickPlaceTeacher(C, C.ground_z + C.ped_height)
            w, tr = World(sc, C), make_tracker(C, sc)
            for _ in range(C.t_max):
                s = w.observable_state()
                out = v3.act(s)
                _same(out, ref.act(s))
                w.step(out[0])
                n += 1
                if tr.update(w.priv_state()):
                    break
    assert n > 100


def test_wall_pinned_dispatches_to_carry():
    # block at the right wall: the push contact x (58 + 7) is outside the
    # effector clamp box, so a leftward push is impossible
    objs = (_obj(0, "block", C.eff_x_hi - 0.5, C.ground_z + C.block_half),
            _obj(1, "ball", 20.0, C.ground_z + C.ball_radius))
    s = _state(objs, 30.0, (40.0, 20.0), 10.0)
    v3 = Auto4V3Teacher(C, "push")
    carry = PickPlaceTeacher(C, C.ground_z)
    assert v3.hemmed(s, objs[0], objs[1], 30.0)
    _same(v3.act(s), carry.act(s))


def test_approach_blocked_dispatches_to_carry():
    # push right toward 45: approach column at 30 - 8 = 22, other at 21
    objs = (_obj(0, "block", 30.0, C.ground_z + C.block_half),
            _obj(1, "ball", 21.0, C.ground_z + C.ball_radius))
    s = _state(objs, 45.0, (50.0, 20.0), 10.0)
    v3 = Auto4V3Teacher(C, "push")
    assert v3.hemmed(s, objs[0], objs[1], 45.0)
    _same(v3.act(s), PickPlaceTeacher(C, C.ground_z).act(s))
    # same scene with the other object out of the way -> the push teacher
    objs2 = (objs[0], _obj(1, "ball", 10.0, C.ground_z + C.ball_radius))
    s2 = _state(objs2, 45.0, (50.0, 20.0), 56.0)
    _same(v3.act(s2), PushTeacher(C, STOP_FRAC_V2).act(s2))


def test_resting_inside_tol_is_left_alone_under_both_methods():
    gx = 30.0
    # 2 u off (inside tol 3, outside push_v2's 0.33*tol stop radius)
    objs = (_obj(0, "block", gx + 2.0, C.ground_z + C.block_half),
            _obj(1, "ball", 50.0, C.ground_z + C.ball_radius))
    s = _state(objs, gx, (12.0, 22.0), 20.0)
    push_out = PushTeacher(C, STOP_FRAC_V2).act(s)
    assert push_out[1] != PHASE_RETREAT      # v2's push would re-engage
    for method in ("push", "carry"):
        v3 = Auto4V3Teacher(C, method)
        assert v3.finished(s, objs[0], gx)
        out = v3.act(s)
        assert out[1] == PHASE_RETREAT and out[2] == ST_RETREAT
        assert np.hypot(out[0][0], out[0][1]) > 0.0     # never idle
    # effector right above the object (a carry's set-down pose): still
    # not push-engaged, still left alone
    o0 = objs[0]
    s_up = _state(objs, gx, (o0.x, o0.z + o0.size + C.effector_radius),
                  20.0)
    for method in ("push", "carry"):
        v3 = Auto4V3Teacher(C, method)
        assert not v3.push_engaged(s_up, o0)
        assert v3.act(s_up)[1] == PHASE_RETREAT


def test_push_engaged_inside_tol_is_centred_by_the_push_teacher():
    gx = 30.0
    # 0.6 tol short of the goal (pushing right), effector at pushing
    # height 2 u behind the contact point (trailing): push-engaged
    o0 = _obj(0, "block", gx - 0.6 * C.tol_success,
              C.ground_z + C.block_half)
    objs = (o0, _obj(1, "ball", 50.0, C.ground_z + C.ball_radius))
    eff = (o0.x - (o0.size + C.effector_radius + 2.0), C.ground_z + o0.size)
    s = _state(objs, gx, eff, 10.0)
    v3 = Auto4V3Teacher(C, "push")
    assert v3.push_engaged(s, o0) and not v3.finished(s, o0, gx)
    out = v3.act(s)
    _same(out, PushTeacher(C, STOP_FRAC_V2).act(s))
    assert out[1] != PHASE_RETREAT


def test_pure_function_of_observable_state():
    states, outs = [], []
    for i in range(2):
        base = generate_scene4(f"test/auto4v3/{i}", C)
        for o, g in INSTRUCTIONS4:
            sc = bind_instruction(base, o, g)
            pol = Auto4V3Teacher(C, auto4_method(sc))
            w, tr = World(sc, C), make_tracker(C, sc)
            for _ in range(C.t_max):
                s = w.observable_state()
                out = pol.act(s)
                states.append((auto4_method(sc), s))
                outs.append(out)
                w.step(out[0])
                if tr.update(w.priv_state()):
                    break
    fresh = {m: Auto4V3Teacher(C, m) for m in ("push", "carry", "place")}
    for (m, s), out in zip(reversed(states), reversed(outs)):
        _same(out, fresh[m].act(s))


def test_auto4_v3_solves_and_never_idles():
    eps = []
    for i in range(4):
        base = generate_scene4(f"test/teacher/{i}", C)
        for o, g in INSTRUCTIONS4:
            sc = bind_instruction(base, o, g)
            _POLICY_SCENE["scene"] = sc
            pol = make_policy("teacher:auto4_v3", sc.seed_path, "")
            assert pol.version == "auto4_v3"
            eps.append(rollout(sc, pol, C, 0.0, sc.seed_path, False, None,
                               None))
    assert sum(r.success for r in eps) == 24, \
        [(r.termination, r.final_dist) for r in eps if not r.success]
    assert max(max_idle_run(r.actions) for r in eps) < MAX_IDLE
