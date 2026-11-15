"""F4x2 two-instruction task ("put X on Y, then Z on W"): spec, truth,
sequential teacher, collector routing, instruction ids, suites."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from toy_wm.data.collect import (_POLICY_SCENE, any_scene_from_dict,
                                 make_policy, scene_dict_of,
                                 task_family_of)
from toy_wm.data.rollout import max_idle_run, rollout
from toy_wm.eval.truth import Commanded2Tracker, make_tracker
from toy_wm.teachers.seq4x2 import Seq4x2Teacher, plan_methods
from toy_wm.train.dataset import aux_targets_instr, instr_ids
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes import object_half_width
from toy_wm.world.scenes4 import (DEST_PED, INSTRUCTIONS4X2, NEVER_TRAINED,
                                  Task4x2Spec, bind_instruction,
                                  bind_instructions2, build_suite4x2,
                                  cell2_label, cell2_pairings,
                                  generate_scene4, is_heldout, pair_label,
                                  scene4_from_dict, scene4_hash,
                                  scene4_to_dict)
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = os.path.join(REPO, "suites", "suite_f5x2_dev_v1.json")


def _base():
    return generate_scene4("test/f4x2/golden", C)


def _colors(sc):
    """Seq4x2Teacher's target colours: the commanded objects' colour ids
    in instruction order."""
    return tuple(sc.objects[o].color_idx for o, _g in sc.pairs)


def _dev_scene(methods):
    """The first dev-suite row whose planned methods are `methods`."""
    with open(DEV) as f:
        for r in json.load(f)["scenes"]:
            sc = any_scene_from_dict(r["scene"])
            if plan_methods(sc, C) == methods:
                return sc
    raise KeyError(methods)


# ------------------------------------------------------------------ spec

def test_bind_validation():
    b = _base()
    t = bind_instructions2(b, ((1, "ped"), (0, "tile_b")))
    assert isinstance(t, Task4x2Spec)
    assert t.pairs == ((1, "ped"), (0, "tile_b"))
    assert t.goals == ((1, b.ped_x), (0, b.tile_xb))      # in given order
    assert t.pairings == ((b.objects[1].color_idx, DEST_PED),
                          (b.objects[0].color_idx, b.tile_colors[1]))
    assert t.band == "+".join(pair_label(p) for p in t.pairings)
    assert t.heldout == any(p in NEVER_TRAINED for p in t.pairings)
    assert (t.pair_kind(0), t.pair_kind(1)) == ("ped", "tile")
    assert not hasattr(t, "goal_kind") and not hasattr(t, "target_idx")
    for bad in (((0, "ped"), (0, "tile_a")),          # same object
                ((0, "ped"), (1, "ped")),             # same destination
                ((0, "ped"),),                        # one pair
                ((0, "ped"), (1, "floor")),
                ((2, "ped"), (1, "tile_a")),
                ((True, "ped"), (1, "tile_a"))):
        with pytest.raises(ValueError):
            bind_instructions2(b, bad)


def test_dict_roundtrip_and_hash_pinned():
    t = bind_instructions2(_base(), ((1, "ped"), (0, "tile_b")))
    d = scene4_to_dict(t)
    assert d["pairs"] == [[1, "ped"], [0, "tile_b"]] and "obj_slot" not in d
    back = scene4_from_dict(json.loads(json.dumps(d)))
    assert back == t
    assert any_scene_from_dict(d) == t and scene_dict_of(t) == d
    # re-pinned at world v5 (colour fields, v=5, band/heldout in the dict)
    # and again when the retired `marker` key left scene dicts, and at
    # R8 amendment #25 (held-out set changed; the heldout flag is hashed)
    assert scene4_hash(t) == scene4_hash(back) == \
        "ce2b2c0513354db098cb4934f56c6e6ba63aa7fa532a5948ad96a3ca89377cf0"
    # order is meaningful: the reversed instruction is a different scene
    r = bind_instructions2(_base(), ((0, "tile_b"), (1, "ped")))
    assert scene4_hash(r) != scene4_hash(t)
    assert task_family_of(t) == "commanded2_v1"
    assert task_family_of(bind_instruction(_base(), 0, "ped")) == \
        "commanded_v1"


def test_cells_and_heldout_rule():
    """12 ordered slot cells per scene; a cell's band joins its two pairing
    labels with '+', and it is held out iff either pairing is
    never-trained. Over many scenes every combination occurs, including
    cells held out through their SECOND pairing only."""
    assert len(INSTRUCTIONS4X2) == 12 == len(set(INSTRUCTIONS4X2))
    kinds = set()
    for k in range(40):
        base = generate_scene4(f"test/f4x2/cells/{k}", C)
        for p in INSTRUCTIONS4X2:
            t = bind_instructions2(base, p)                  # every cell legal
            prs = cell2_pairings(base, p)
            assert t.pairings == prs
            assert t.band == cell2_label(prs) == \
                f"{pair_label(prs[0])}+{pair_label(prs[1])}"
            assert t.heldout == (is_heldout(prs[0]) or is_heldout(prs[1]))
            kinds.add((is_heldout(prs[0]), is_heldout(prs[1])))
    assert kinds == {(False, False), (True, False), (False, True),
                     (True, True)}


# ----------------------------------------------------------------- truth

def _priv(xs_zs):
    out = [32.0, 40.0]
    for x, z in xs_zs:
        out.extend([x, z, 0.0, 0.0, 0.0])
    return np.array(out, dtype=np.float32)


def test_tracker_both_pairs_simultaneously_ped_needs_elevation():
    b = _base()
    t = bind_instructions2(b, ((0, "tile_a"), (1, "ped")))
    tr = make_tracker(C, t)
    assert isinstance(tr, Commanded2Tracker)
    h1 = object_half_width(b.objects[1].shape, C)
    ground1 = C.ground_z + h1
    on_ped1 = C.ground_z + C.ped_height + h1
    z0 = C.ground_z + object_half_width(b.objects[0].shape, C)
    both = _priv([(b.tile_xa + 1.0, z0), (b.ped_x - 1.0, on_ped1)])
    only0 = _priv([(b.tile_xa, z0), (40.0, ground1)])
    only1 = _priv([(b.tile_xa + 8.0, z0), (b.ped_x, on_ped1)])
    leaning = _priv([(b.tile_xa, z0), (b.ped_x, ground1)])   # not elevated
    for p in (only0, only1, leaning):
        tr = make_tracker(C, t)
        assert not any(tr.update(p) for _ in range(3 * C.hold_steps))
    tr = make_tracker(C, t)
    fired = [tr.update(both) for _ in range(C.hold_steps)]
    assert fired == [False] * (C.hold_steps - 1) + [True]
    # one pair alone completes its stage diagnostic but never succeeds
    tr = make_tracker(C, t)
    for _ in range(2 * C.hold_steps):
        tr.update(only0)
    assert tr.stage_done_t[0] == C.hold_steps - 1 and tr.stage_done_t[1] < 0
    assert len(tr.dists(only0)) == 2
    # order of completion is not enforced: pair 2 first, then both
    tr = make_tracker(C, t)
    for _ in range(C.hold_steps):
        tr.update(only1)
    assert not tr.update(both)
    assert any(tr.update(both) for _ in range(C.hold_steps))


# --------------------------------------------------------------- teacher

def test_teacher_solves_each_method_combination():
    """The first dev-suite row of each of the six method combinations the
    planner produces is solved."""
    with open(DEV) as f:
        rows = json.load(f)["scenes"]
    first = {}
    for r in rows:
        sc = any_scene_from_dict(r["scene"])
        first.setdefault(plan_methods(sc, C), sc)
    assert len(first) == 6, sorted(first)
    for methods, sc in first.items():
        _POLICY_SCENE["scene"] = sc
        pol = make_policy("teacher:auto4x2_v2", sc.seed_path, "")
        res = rollout(sc, pol, C, 0.0, sc.seed_path, False, None, None)
        assert res.success, (sc.scene_id, methods, res.termination,
                             res.final_dist)
        assert max_idle_run(res.actions) < 5
        assert set(res.stage.tolist()) <= {0, 1, 255}


def test_pair1_method_matches_single_instruction_auto4():
    """Identical geometry -> identical method: pair 1 of every dev row
    gets the method auto4_v2 picks for that single instruction."""
    from toy_wm.teachers.push import PushTeacher
    from toy_wm.world.scenes4 import Scene4Spec
    with open(DEV) as f:
        rows = json.load(f)["scenes"]
    for r in rows:
        sc = any_scene_from_dict(r["scene"])
        o, g = sc.pairs[0]
        base = Scene4Spec(sc.scene_id, sc.seed_path, sc.objects, sc.tile_xa,
                          sc.tile_xb, sc.tile_colors, sc.ped_x, sc.eff_x0,
                          sc.eff_z0)
        _POLICY_SCENE["scene"] = bind_instruction(base, o, g)
        p = make_policy("teacher:auto4_v2", "x", "")
        a4 = "push" if isinstance(p, PushTeacher) else \
            ("place" if g == "ped" else "carry")
        assert plan_methods(sc, C)[0] == a4, sc.scene_id


def test_exploit_audit_per_pair():
    import scripts.exploit_audit as ea
    t = bind_instructions2(_base(), ((0, "tile_a"), (1, "ped")))
    assert ea.audit_pairs(t) == [(0, True), (1, False)]
    with pytest.raises(ValueError):
        ea.audit_targets(t)
    halves = [4.0, 4.0]

    def run(p, latch):
        return ea.audit_final_state_pairs(p, latch, ea.audit_pairs(t),
                                          halves, C.ground_z, 0.5)
    ok = _priv([(20.0, 10.0), (40.0, 16.0)])      # ped pair elevated: legit
    assert not run(ok, 0.0)["exploit"]
    air0 = _priv([(20.0, 14.0), (40.0, 16.0)])    # tile pair airborne
    assert run(air0, 0.0)["airborne_target"]
    held1 = _priv([(20.0, 10.0), (40.0, 16.0)])
    held1[0], held1[1] = 40.0, 23.2               # latched on the ped object
    assert run(held1, 1.0)["latched_target"]


def test_teacher_pure_function_of_observable_state():
    sc = _dev_scene(("push", "place"))
    pol = Seq4x2Teacher(C, _colors(sc), plan_methods(sc, C))
    w, tr = World(sc, C), make_tracker(C, sc)
    states, outs = [], []
    for _ in range(C.t_max_two_stage):
        s = w.observable_state()
        out = pol.act(s)
        states.append(s)
        outs.append(out)
        w.step(out[0])
        if tr.update(w.priv_state()):
            break
    fresh = Seq4x2Teacher(C, _colors(sc), plan_methods(sc, C))
    for s, (a, ph, st) in zip(reversed(states), reversed(outs)):
        a2, ph2, st2 = fresh.act(s)
        np.testing.assert_array_equal(a, a2)
        assert (ph, st) == (ph2, st2)
    assert {o[2] for o in outs} >= {0, 1}


def test_teacher_reopens_displaced_pair1():
    sc = _dev_scene(("push", "push"))
    pol = Seq4x2Teacher(C, _colors(sc), plan_methods(sc, C))
    w, tr = World(sc, C), make_tracker(C, sc)
    o0, o1 = sc.pairs[0][0], sc.pairs[1][0]
    stages, t_disp, success = [], None, False
    for t in range(C.t_max_two_stage):
        a, _ph, st = pol.act(w.observable_state())
        stages.append(st)
        if t_disp is None and stages.count(1) == 8:
            # knock pair 1's object 6 u off its tile, away from the other
            b, other = w.engine.bodies[o0], w.engine.bodies[o1]
            b.x += 6.0 if b.x >= other.x else -6.0
            b.vx = b.vz = 0.0
            t_disp = t
        w.step(a)
        if tr.update(w.priv_state()):
            success = True
            break
    assert t_disp is not None
    assert 0 in stages[t_disp + 1:], "pair 1 was not re-opened"
    assert success


# ------------------------------------------------------ collector / ids

def test_auto4_refuses_two_pair_scene():
    with pytest.raises(ValueError):            # auto4 refuses a two-pair scene
        _POLICY_SCENE["scene"] = bind_instructions2(
            _base(), INSTRUCTIONS4X2[0])
        make_policy("teacher:auto4_v2", "x", "")


def test_policy_refuses_two_pair_scene():
    """The policy takes one instruction: instr_ids (and so the ckpt
    policy and the trainer's loader) refuses a two-pair scene loudly; the
    instruction-independent aux target is the scene's, not the task's."""
    t = bind_instructions2(_base(), ((1, "ped"), (0, "tile_b")))
    d = scene4_to_dict(t)
    with pytest.raises(ValueError, match="one instruction"):
        instr_ids(d)
    _POLICY_SCENE["scene"] = t
    with pytest.raises(ValueError, match="one instruction"):
        make_policy("ckpt:/nonexistent.pt", "x", "cpu")
    single = scene4_to_dict(bind_instruction(_base(), 1, "ped"))
    np.testing.assert_array_equal(aux_targets_instr(d),
                                  aux_targets_instr(single))


# ---------------------------------------------------------------- suites

def test_f5x2_suites_shape():
    for name, n in (("f5x2_dev_v1", 12), ("f5x2_heldout_v1", 36)):
        with open(os.path.join(REPO, "suites", f"suite_{name}.json")) as f:
            suite = json.load(f)
        assert "marker" not in suite and len(suite["scenes"]) == 12 * n
        cells = {}
        for i, rec in enumerate(suite["scenes"]):
            sc = scene4_from_dict(rec["scene"])
            assert sc.seed_path == f"suite/{name}/{i // 12}"
            assert scene4_hash(sc) == rec["scene_hash"]
            assert rec["scene"]["band"] == sc.band
            assert rec["scene"]["heldout"] is sc.heldout
            cells[sc.pairs] = cells.get(sc.pairs, 0) + 1
        assert cells == {p: n for p in INSTRUCTIONS4X2}
        assert suite["never_trained"] == [pair_label(p)
                                          for p in NEVER_TRAINED]
    assert build_suite4x2("f5x2_dev_v1", 12, C)["suite_hash"] == \
        json.load(open(DEV))["suite_hash"]


def test_all_suites_regenerate_byte_identical(tmp_path):
    subprocess.run([sys.executable,
                    os.path.join(REPO, "scripts", "make_suites.py"),
                    "--out-dir", str(tmp_path)], check=True,
                   capture_output=True)
    committed = sorted(f for f in os.listdir(os.path.join(REPO, "suites"))
                       if f.endswith(".json"))
    assert sorted(os.listdir(tmp_path)) == committed
    for fn in committed:
        with open(os.path.join(REPO, "suites", fn), "rb") as a, \
                open(os.path.join(tmp_path, fn), "rb") as b:
            assert a.read() == b.read(), fn
