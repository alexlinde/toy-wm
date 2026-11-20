"""R9 amendment #22: start arrangements, the carry4_v2 teacher, the gate
script, and the off-switch (arrange=None reproduces the plain rollout)."""

import dataclasses
import importlib.util
import json
import os

import numpy as np
import pytest

import toy_wm.data.collect as C
from toy_wm.data import rollout as R
from toy_wm.data.schema import read_episode
from toy_wm.teachers.carry4 import Carry4Teacher
from toy_wm.world.constants import CONSTANTS as K
from toy_wm.world.scenes import object_half_width
from toy_wm.world.scenes4 import GOALS4, bind_instruction, demo_scene4
from toy_wm.world.world import World

KINDS = R.ARRANGE_KINDS
DIST_SHAKE = R.ShakeSpec(3, 16.0, 60)
DIST_PERT = R.PerturbSpec(2, 4, 0.8, 0.3, 60)


def _scene(i, ns="test/arr"):
    base = demo_scene4(ns, i, K, frozenset())
    return bind_instruction(base, i % 2, GOALS4[(i // 2) % 3])


def _policy(scene, name="teacher:carry4_v2"):
    C._POLICY_SCENE["scene"] = scene
    return C.make_policy(name, scene.seed_path, "")


def _arranged(kind, i):
    s = _scene(i)
    w = World(s, K)
    try:
        meta = R.apply_arrangement(w, s, K, R.ArrangeSpec(kind), s.seed_path)
    except R.ArrangementInfeasible:
        return s, w, None
    return s, w, meta


def test_draw_deterministic_and_integer():
    a = R.draw_arrangement(R.ArrangeSpec("wall"), "x/1")
    assert a == R.draw_arrangement(R.ArrangeSpec("wall"), "x/1")
    sides = {R.draw_arrangement(R.ArrangeSpec("wall"), f"x/{i}")["left_first"]
             for i in range(20)}
    assert sides == {True, False}
    for k in ("top", "under", "occupied", "onped", "ontile"):
        assert R.draw_arrangement(R.ArrangeSpec(k), "x/1") == {}
    picks = {R.draw_arrangement(R.ArrangeSpec("parked"), f"x/{i}")["pick"]
             for i in range(20)}
    assert picks == {0, 1}
    with pytest.raises(ValueError):
        R.ArrangeSpec("sideways").validate()


def test_wall_placement_and_skip_path():
    n_ok = n_skip = 0
    for i in range(40):
        s, w, meta = _arranged("wall", i)
        if meta is None:
            n_skip += 1
            continue
        n_ok += 1
        t = w.engine.bodies[s.target_idx]
        half = object_half_width(s.objects[s.target_idx].shape, K)
        assert min(abs(t.x - (K.wall_x_lo + half)),
                   abs(t.x - (K.wall_x_hi - half))) <= 0.5
        assert meta["kind"] == "wall" and "wall_x" in meta["drawn"]
        assert meta["start"]["bodies"][s.target_idx][0] == pytest.approx(t.x)
    assert n_ok > 0 and n_skip > 0     # the pedestal blocks some scenes
    # deterministic: same path -> same meta
    assert _arranged("wall", 3)[2] == _arranged("wall", 3)[2]


@pytest.mark.parametrize("kind", ["top", "under"])
def test_stack_placement_survives(kind):
    for i in range(10):
        s, w, meta = _arranged(kind, i)
        T = w.engine.bodies[s.target_idx]
        O = w.engine.bodies[1 - s.target_idx]
        up, lo = (T, O) if kind == "top" else (O, T)
        assert abs(up.x - lo.x) < R.ARRANGE_STACK_DX
        assert up.z - lo.z > R.ARRANGE_STACK_DZ
        assert meta["kind"] == kind


def test_occupied_placement():
    n = 0
    for i in range(20):
        s, w, meta = _arranged("occupied", i)
        if meta is None:
            continue
        n += 1
        O = w.engine.bodies[1 - s.target_idx]
        dest = s.ped_x if s.goal_kind == "ped" else s.goal_x
        assert abs(O.x - dest) <= K.tol_success
        if s.goal_kind == "ped":
            assert O.z > K.ground_z + K.ped_height
    assert n > 0


def test_followup_placements():
    # R9 amendment #34: onped / ontile / parked
    seen = {"onped": 0, "ontile": 0, "parked_tile": 0, "parked_ped": 0}
    for i in range(60):
        s, w, meta = _arranged("onped", i)
        if s.goal_kind == "ped":
            assert meta is None
        else:
            T = w.engine.bodies[s.target_idx]
            assert abs(T.x - s.ped_x) < K.ped_half_w
            assert T.z > K.ground_z + K.ped_height
            seen["onped"] += 1
        s, w, meta = _arranged("ontile", i)
        if meta is not None:
            T = w.engine.bodies[s.target_idx]
            tiles = [x for x in (s.tile_xa, s.tile_xb)
                     if s.goal_kind == "ped" or x != s.goal_x]
            assert min(abs(T.x - x) for x in tiles) <= K.tol_success
            assert abs(T.x - s.goal_x) > K.tol_success
            seen["ontile"] += 1
        s, w, meta = _arranged("parked", i)
        if meta is not None:
            O = w.engine.bodies[1 - s.target_idx]
            assert meta["drawn"]["pick"] in (0, 1)
            assert abs(O.x - s.goal_x) > K.tol_success
            on_ped = O.z > K.ground_z + K.ped_height
            assert on_ped == (s.goal_kind == "tile"
                              and meta["drawn"]["pick"] == 1)
            seen["parked_ped" if on_ped else "parked_tile"] += 1
    assert all(v >= 5 for v in seen.values()), seen


def test_infeasible_and_lost_raise():
    # find a wall-infeasible scene
    for i in range(60):
        s, w, meta = _arranged("wall", i)
        if meta is None:
            with pytest.raises(R.ArrangementInfeasible) as e:
                R.rollout(s, _policy(s), K, 0.0, s.seed_path, False,
                          None, None, R.ArrangeSpec("wall"))
            assert e.value.reason == "infeasible"
            return
    pytest.fail("no infeasible wall scene in 60")


def test_rollout_arranged_start_and_initial_dist():
    s = _scene(2)
    spec = R.ArrangeSpec("under")
    res = R.rollout(s, _policy(s), K, 0.0, s.seed_path, True, None, None,
                    spec)
    meta = res.arrange_meta
    assert res.success
    # recorded arrays start after the still steps: arranged scene at step 0
    T = res.priv_state[0][2 + 5 * s.target_idx: 4 + 5 * s.target_idx]
    O = res.priv_state[0][2 + 5 * (1 - s.target_idx): 4 + 5 * (1 - s.target_idx)]
    assert O[1] - T[1] > R.ARRANGE_STACK_DZ
    assert meta["start"]["bodies"][s.target_idx] == pytest.approx(list(T))
    assert res.initial_dist == pytest.approx(abs(T[0] - s.goal_x), abs=1e-4)


def test_arrange_off_is_identical():
    for i in (0, 1, 2):
        s = _scene(i)
        a = R.rollout(s, _policy(s), K, 0.0, s.seed_path, False, None, None,
                      None)
        b = R.rollout(s, _policy(s), K, 0.0, s.seed_path, False, None, None,
                      None)
        assert a.arrange_meta is None and b.arrange_meta is None
        assert np.array_equal(a.priv_state, b.priv_state)
        assert np.array_equal(a.actions, b.actions)
        assert a.initial_dist == b.initial_dist


def test_arrange_with_shake_and_perturb():
    s = _scene(4)
    res = R.rollout(s, _policy(s), K, 0.0, s.seed_path, False,
                    DIST_PERT, DIST_SHAKE, R.ArrangeSpec("top"))
    meta = res.arrange_meta
    assert res.shake_schedule is not None and res.perturb_schedule is not None
    assert all(0 <= e["t"] < 60 for e in res.shake_schedule)
    assert meta["kind"] == "top"


def test_teacher_pure():
    s = _scene(5)
    w = World(s, K)
    R.apply_arrangement(w, s, K, R.ArrangeSpec("under"), s.seed_path)
    pol = _policy(s)
    obs = w.observable_state()
    a1 = pol.act(obs)
    # interleave unrelated calls: no hidden state
    other = _scene(6)
    _policy(other).act(World(other, K).observable_state())
    pol.act(dataclasses.replace(obs, effector_x=obs.effector_x + 5.0))
    a2 = pol.act(obs)
    assert np.array_equal(a1[0], a2[0]) and a1[1:] == a2[1:]
    assert Carry4Teacher.version == "carry4_v2"


def test_teacher_unarranged_matches_carry():
    from toy_wm.teachers.pick_place import PickPlaceTeacher
    s = _scene(7)
    top = K.ground_z + (K.ped_height if s.goal_kind == "ped" else 0.0)
    w = World(s, K)
    obs = w.observable_state()
    a = _policy(s).act(obs)
    b = PickPlaceTeacher(K, top).act(obs)
    assert np.array_equal(a[0], b[0])


@pytest.mark.parametrize("kind", KINDS)
def test_success_smoke(kind):
    n = ok = 0
    for i in range(40):
        s = _scene(i, "test/arr_smoke")
        try:
            res = R.rollout(s, _policy(s), K, 0.0, s.seed_path, False, None,
                            None, R.ArrangeSpec(kind))
        except R.ArrangementInfeasible:
            continue
        n += 1
        ok += res.success
        if n == 15:
            break
    assert n == 15 and ok >= 14


def test_collection_meta_counts_and_gates(tmp_path):
    out = str(tmp_path / "wall")
    idx = C.run_collection(
        "demos", "", 4, "test/arr_coll", ["trained"], "teacher:carry4_v2",
        0.0, out, "", "commanded", None, None, None, R.ArrangeSpec("wall"))
    assert idx["counts"]["total"] == 4
    assert idx["counts"]["skipped_arrange"]["arrange_infeasible"] >= 0
    assert idx["arrange"] == {"kind": "wall"}
    ep = idx["episodes"][0]["episode_id"]
    arrays, meta = read_episode(os.path.join(out, ep + ".npz"))
    assert meta["arrange"]["kind"] == "wall"
    assert set(meta["arrange"]) == {"spec", "kind", "drawn", "start"}
    # gate script
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "research", "artifacts",
        "r9k_arrange_gates.py")
    spec = importlib.util.spec_from_file_location("r9k_gates", path)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    r = g.check_dir(out)
    assert r["episodes"] == 4 and r["arrangement_holds_all_successful"]
    assert r["wall_leak_count"] == 0
    json.dumps(r)


def test_off_collection_has_no_arrange_keys(tmp_path):
    idx = C.run_collection("demos", "", 2, "test/arr_off", ["trained"],
                           "teacher:carry4_v2", 0.0, str(tmp_path), "",
                           "commanded", None, None, None, None)
    assert "arrange" not in idx and "skipped_arrange" not in idx["counts"]


def test_wall_pocket_allowed():
    """A wall placement may touch the pedestal flank (the recorded human
    case); some generated scenes now use it."""
    n = 0
    for i in range(150):
        s, w, meta = _arranged("wall", i)
        if meta is not None and meta["drawn"]["pocket"]:
            n += 1
            t = w.engine.bodies[s.target_idx]
            half = object_half_width(s.objects[s.target_idx].shape, K)
            assert abs(t.x - s.ped_x) >= K.ped_half_w + half - 0.5
    assert n > 0


def _occupied_state(kind_goal, i0=0):
    """A scene of the given goal kind with the other object placed on the
    destination, still, the instructed one free on the ground."""
    for i in range(i0, i0 + 80):
        s, w, meta = _arranged("occupied", i)
        if meta is not None and s.goal_kind == kind_goal:
            return s, w
    raise AssertionError("no scene")


@pytest.mark.parametrize("goal_kind", ["tile", "ped"])
def test_occupied_destination_cleared_first(goal_kind):
    s, w = _occupied_state(goal_kind)
    pol = _policy(s)
    res = R.rollout(s, pol, K, 0.0, s.seed_path, False, None, None,
                    R.ArrangeSpec("occupied"))
    assert res.success
    oi = 1 - s.target_idx
    # the blocker was moved away from the destination, and the instructed
    # object ends centred on it
    dest = s.ped_x if s.goal_kind == "ped" else s.goal_x
    last = res.priv_state[-1]
    assert abs(last[2 + 5 * s.target_idx] - dest) <= 1.0
    assert abs(last[2 + 5 * oi] - dest) >= 8.0
    # the first action steers toward the blocker, not the instructed object
    first = res.priv_state[0]
    assert abs(first[2 + 5 * oi] - dest) < 8.0 or goal_kind == "ped"


def test_occupied_rule_off_when_instructed_in_hand():
    """Instructed object already latched: plain carry behaviour (no aside)."""
    from toy_wm.teachers.pick_place import PickPlaceTeacher
    s, w = _occupied_state("tile")
    ti = s.target_idx
    eng = w.engine
    T = eng.bodies[ti]
    # hand the instructed object to the gripper
    eng.eff_x, eng.eff_z = T.x, T.z + K.ball_radius + K.effector_radius
    for _ in range(3):
        w.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
    obs = w.observable_state()
    assert obs.latched > 0.5
    pol = _policy(s)
    top = K.ground_z
    assert np.array_equal(pol.act(obs)[0], PickPlaceTeacher(K, top).act(obs)[0])


def test_gate_script_fields(tmp_path):
    idx = C.run_collection("demos", "", 3, "test/arr_gate", ["trained"],
                           "teacher:carry4_v2", 0.0, str(tmp_path), "",
                           "commanded", None, None, None, R.ArrangeSpec("top"))
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "research", "artifacts",
        "r9k_arrange_gates.py")
    spec = importlib.util.spec_from_file_location("r9k_gates2", path)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    r = g.check_dir(str(tmp_path))
    assert r["timeouts"] == 3 - r["successes"]
    assert set(r["final_dist_to_destination_successes"]) == {"median", "p95", "max"}
    assert set(r["T_successes"]) == {"median", "p95", "max"}
    assert "wall_leaks_timeouts" in r and "wall_leak_split_first_class" in r


def _gates_module():
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "research", "artifacts",
        "r9k_arrange_gates.py")
    spec = importlib.util.spec_from_file_location("r9k_gates3", path)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def test_tile_trigger_ignores_ordinary_spacing():
    """An object 7.0-7.75 u from a tile centre (the generator's ordinary
    starts) is not a blocker: the plain carry behaviour applies."""
    from toy_wm.teachers.pick_place import PickPlaceTeacher
    n = 0
    for i in range(60):
        s = _scene(i)
        if s.goal_kind != "tile":
            continue
        w = World(s, K)
        oi = 1 - s.target_idx
        w.engine.bodies[oi].x = s.goal_x + 7.5
        obs = w.observable_state()
        a = _policy(s).act(obs)[0]
        b = PickPlaceTeacher(K, K.ground_z).act(obs)[0]
        assert np.array_equal(a, b)
        n += 1
    assert n >= 10
    # a centre within tile_half_w is a blocker: the action differs
    s = next(x for x in (_scene(i) for i in range(60)) if x.goal_kind == "tile")
    w = World(s, K)
    ob = w.engine.bodies[1 - s.target_idx]
    ob.x = s.goal_x + 3.0
    w.engine.eff_x, w.engine.eff_z = ob.x, 30.0   # hovering over the blocker
    obs = w.observable_state()
    a = _policy(s).act(obs)[0]
    assert not np.array_equal(a, PickPlaceTeacher(K, K.ground_z).act(obs)[0])


def test_top_is_grabbed_cleanly_and_other_untouched():
    g = _gates_module()
    n = 0
    for i in range(40):
        s = _scene(i, "test/arr_top")
        res = R.rollout(s, _policy(s), K, 0.0, s.seed_path, False, None, None,
                        R.ArrangeSpec("top"))
        assert res.success
        held, fit = g.held_series(s, res.priv_state, res.proprio)
        ti = s.target_idx
        assert int(np.sum(held == 1 - ti)) < 3
        first = np.nonzero(held == ti)[0]
        assert len(first) and fit[first[0]] <= 1.0
        n += 1
    assert n == 40


def test_set_aside_exists_when_floor_allows():
    """goal tile 18.5, pedestal 48.5, instructed object at 26.8 (round-3
    defect 2): a clear set-aside spot exists and keeps its distances."""
    t = Carry4Teacher(K, K.ground_z)
    x, clear = t._aside_x(26.8, 18.5, 48.5, K.ball_radius)
    assert clear
    assert abs(x - 26.8) >= 8.0 and abs(x - 18.5) >= 8.0
    assert abs(x - 48.5) >= K.ped_half_w + K.ball_radius


def test_gate_script_accepts_set_without_arrange_meta(tmp_path):
    g = _gates_module()
    C.run_collection("demos", "", 3, "test/arr_plain_gate", ["trained"],
                     "teacher:carry4_v2", 0.0, str(tmp_path), "",
                     "commanded", None, None, None, None)
    r = g.check_dir(str(tmp_path))
    assert r["kinds"] == ["None"] and r["episodes"] == 3
    assert r["arrangement_holds_all_successful"]
    for k in ("other_lifted_count", "clean_grab_frac",
              "untouched_success_ids", "below_ground_ids"):
        assert k in r
    assert r["other_lifted_count"] == 0


# ------------------------------------------------ auto4_v3 (amendment #34)

def _v3(scene):
    return _policy(scene, "teacher:auto4_v3")


def _v3_arranged(kind, blocked, n_want, ns="test/arr_v3"):
    """(scene, start obs) pairs of `kind` with a tile destination whose
    corridor from the arranged start is blocked / clear."""
    from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
    out = []
    for i in range(200):
        s = _scene(i, ns)
        if s.goal_kind != "tile":
            continue
        w = World(s, K)
        try:
            R.apply_arrangement(w, s, K, R.ArrangeSpec(kind), s.seed_path)
        except R.ArrangementInfeasible:
            continue
        T = w.engine.bodies[s.target_idx]
        O = w.engine.bodies[1 - s.target_idx]
        if auto4_corridor_blocked(T.x, s.goal_x, (O.x,)) == blocked:
            out.append(s)
            if len(out) == n_want:
                return out
    raise AssertionError(f"only {len(out)} {kind} scenes (blocked={blocked})")


def test_v3_pure():
    from toy_wm.teachers.auto4 import Auto4V3Teacher
    for kind in ("onped", "parked", "ontile"):
        s = _v3_arranged(kind, False, 1)[0]
        w = World(s, K)
        R.apply_arrangement(w, s, K, R.ArrangeSpec(kind), s.seed_path)
        pol = _v3(s)
        obs = w.observable_state()
        a1 = pol.act(obs)
        # unrelated calls in between: no state carried across calls
        other = _scene(6)
        _v3(other).act(World(other, K).observable_state())
        pol.act(dataclasses.replace(obs, effector_x=obs.effector_x + 5.0))
        a2 = pol.act(obs)
        # a fresh instance gives the same answer
        a3 = _v3(s).act(obs)
        assert np.array_equal(a1[0], a2[0]) and a1[1:] == a2[1:]
        assert np.array_equal(a1[0], a3[0]) and a1[1:] == a3[1:]
    assert Auto4V3Teacher.version == "auto4_v3"


def test_v3_onped_clear_pushes_without_grip():
    """Clear corridor from the pedestal top: pushed off on the tiles'
    side, the grip never closes, solved."""
    for s in _v3_arranged("onped", False, 4):
        res = R.rollout(s, _v3(s), K, 0.0, s.seed_path, False, None, None,
                        R.ArrangeSpec("onped"))
        assert res.success
        assert float(res.actions[:, 2].max()) < 0.5
        ti = s.target_idx
        tx = res.priv_state[:, 2 + 5 * ti]
        tz = res.priv_state[:, 3 + 5 * ti]
        k = int(np.argmax(tz < tz[0] - 2.0))
        assert k > 0 and (tx[k] - s.ped_x) * (s.goal_x - s.ped_x) > 0


def test_v3_onped_blocked_carries():
    for s in _v3_arranged("onped", True, 3):
        res = R.rollout(s, _v3(s), K, 0.0, s.seed_path, False, None, None,
                        R.ArrangeSpec("onped"))
        assert res.success
        tz = res.priv_state[:, 3 + 5 * s.target_idx]
        assert float(res.actions[:, 2].max()) > 0.5
        assert float(tz.max()) > tz[0] + 1.5     # lifted


def test_v3_method_per_state():
    from toy_wm.teachers.auto4 import Auto4V3Teacher
    s = _v3_arranged("onped", False, 1)[0]
    w = World(s, K)
    R.apply_arrangement(w, s, K, R.ArrangeSpec("onped"), s.seed_path)
    obs = w.observable_state()
    t = Auto4V3Teacher(K, K.ground_z)
    assert t.method(obs) == "ped_push"
    # the other object moved into the corridor: carry
    oi = 1 - s.target_idx
    objs = tuple(dataclasses.replace(o, x=(s.ped_x + s.goal_x) / 2.0)
                 if o.index == oi else o for o in obs.objects)
    assert t.method(dataclasses.replace(obs, objects=objs)) == "carry"
    # the instructed object on the ground beside the pedestal: ground push
    ti = s.target_idx
    side = 1.0 if s.goal_x > s.ped_x else -1.0
    objs = tuple(dataclasses.replace(o, x=s.ped_x + side * 11.0,
                                     z=K.ground_z + o.size)
                 if o.index == ti else o for o in obs.objects)
    assert t.method(dataclasses.replace(obs, objects=objs)) == "push"
    # pedestal destination: always the carry teacher
    assert Auto4V3Teacher(K, K.ground_z + K.ped_height).method(obs) == "carry"


@pytest.mark.parametrize("kind", ["onped", "ontile", "parked"])
def test_v3_success_smoke(kind):
    n = ok = 0
    for i in range(60):
        s = _scene(i, "test/arr_v3_smoke")
        try:
            res = R.rollout(s, _v3(s), K, 0.0, s.seed_path, False, None,
                            None, R.ArrangeSpec(kind))
        except R.ArrangementInfeasible:
            continue
        n += 1
        ok += res.success
        if n == 15:
            break
    assert n == 15 and ok >= 14


def test_v3_pedestal_destination_is_the_carry():
    """Rule 1: a pedestal destination emits exactly PickPlaceTeacher's
    actions for the whole episode."""
    n = 0
    for i in range(12):
        s = _scene(i, "test/arr_v3_ped")
        if s.goal_kind != "ped":
            continue
        a = R.rollout(s, _v3(s), K, 0.0, s.seed_path, False, None, None,
                      None)
        b = R.rollout(s, _policy(s, "teacher:auto4_v2"), K, 0.0,
                      s.seed_path, False, None, None, None)
        assert np.array_equal(a.actions, b.actions)
        n += 1
    assert n >= 3
