"""Burst perturbation (clean labels, executed actions recorded) and
takeover demos (driver acts, teacher takes over from the live state)."""

import glob
import hashlib
import json

import numpy as np
import pytest

from toy_wm.data.collect import TakeoverSpec, collect_scene, run_collection
from toy_wm.data.rollout import (PerturbSpec, ShakeSpec, draw_shake_schedule, draw_perturb_schedule,
                                 draw_takeover_t, rollout, rollout_takeover)
from toy_wm.data.schema import read_episode
from toy_wm.teachers.push import PushTeacher
from toy_wm.teachers.pick_place import PickPlaceTeacher
from toy_wm.teachers.seq4x2 import auto4_corridor_blocked
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes4 import PAIR_LABELS, bind_instruction, demo_scene4
from toy_wm.world.world import World

PUSH_CELLS = [(0, "tile_a"), (0, "tile_b"), (1, "tile_a")]   # slot cells
# collect --bands for push-teacher collections: every tile-goal pairing
TILE_BANDS = [lab for lab in PAIR_LABELS if not lab.endswith("-ped")]

SPEC = PerturbSpec(bursts=3, length=4, motion=0.8, grip_prob=0.5, window=60)
# Episode-content hash of the no-perturbation collections below (F4 and
# F4x2 teacher demos, clean and action-noise, plus near-miss starts),
# computed at c65f545 (after the RL removal), before the marker removal;
# re-pinned at world v4 (2026-11-14, 128 px obs): every non-obs array and
# every meta field but world_version / constants_hash verified unchanged;
# re-pinned at world v5 (2026-11-15): new scenes (colours, OBJ_TILE_CLEAR,
# near-miss offsets), tol_success 5, --bands keywords; re-pinned
# 2026-11-15 when the retired `marker` key left scene dicts (verified:
# re-inserting "marker": false into each meta scene dict and its
# scene_hash reproduces the previous golden 9b1b912f...); re-pinned at
# world v6 (2026-11-23, R9 design #44): with the v6 ball-over-block branch
# disabled and world_version / constants_hash set back to v5, the
# collections reproduce the previous golden a840a7e0... exactly; the
# change is v6 physics in an episode where a ball passes over a block;
# re-pinned 2026-11-30: meta `versions` (python, numpy, host kernel) is no
# longer hashed. Before that edit, the previous kernel string in
# `versions` reproduced the previous golden 123235a0... exactly. The
# near-miss case then moved from the removed teacher:auto4 to auto4_v2
# (the code before the removal gives this same golden with that case).
HEAD_GOLDEN = "9a5f02b2d64d72e3038f3da017ebf28d7addba6a64489673a8784db9cb1f734f"


def _scene(i=0):
    """The i-th F4 tile-goal scene whose push corridor is clear (a plain
    PushTeacher solves it): slot cells cycle PUSH_CELLS."""
    n = -1
    j = 0
    while True:
        slot, goal = PUSH_CELLS[j % len(PUSH_CELLS)]
        t = bind_instruction(demo_scene4("test/pert", j, C, frozenset()),
                             slot, goal)
        tgt = t.objects[t.target_idx]
        if not auto4_corridor_blocked(
                tgt.x0, t.goal_x, [o.x0 for k, o in enumerate(t.objects)
                                   if k != t.target_idx]):
            n += 1
            if n == i:
                return t
        j += 1


def _teacher():
    return PushTeacher(C)


def test_schedule_determinism_and_golden():
    a = draw_perturb_schedule(SPEC, "x/y/0")
    assert a == draw_perturb_schedule(SPEC, "x/y/0")
    assert a != draw_perturb_schedule(SPEC, "x/y/1")
    assert len(a) == 3
    assert all(0 <= b["start"] < 60 and b["length"] == 4 for b in a)
    for b in a:
        assert abs(np.hypot(b["dx"], b["dz"]) - 0.8) < 1e-12
    assert [(b["start"], b["dir"], b["grip"]) for b in a] == GOLDEN_SCHEDULE
    assert draw_takeover_t(10, 40, "x/y/0") == draw_takeover_t(10, 40, "x/y/0")
    assert GOLDEN_TSTAR == draw_takeover_t(10, 40, "x/y/0")


def test_spec_validation_and_exclusivity():
    with pytest.raises(ValueError):
        PerturbSpec(0, 4, 0.5, 0.5, 10).validate()
    with pytest.raises(ValueError):
        rollout(_scene(), _teacher(), C, 0.1, "p", False, SPEC, None, None)


def _replay_check(scene, teacher, res):
    """exec_actions moved the world; recorded actions are the teacher's
    clean output at every visited state."""
    w = World(scene, C)
    for t in range(res.T):
        clean = np.asarray(teacher.act(w.observable_state())[0],
                           dtype=np.float32).copy()
        clean[:2] = np.clip(clean[:2], -1, 1)
        assert np.array_equal(clean, res.actions[t]), t
        np.testing.assert_array_equal(w.priv_state(), res.priv_state[t])
        w.step(res.exec_actions[t])
        np.testing.assert_array_equal(w.priv_state(), res.priv_state[t + 1])


def test_perturbed_actions_clean_labels_exec_moves_world():
    sc = _scene()
    res = rollout(sc, _teacher(), C, 0.0, sc.seed_path, False, SPEC, None, None)
    _replay_check(sc, _teacher(), res)
    sched = res.perturb_schedule
    covered = set()
    for b in sched:
        covered |= set(range(b["start"], b["start"] + b["length"]))
    diff = {t for t in range(res.T)
            if not np.array_equal(res.actions[t], res.exec_actions[t])}
    assert diff and diff <= covered
    assert res.exec_actions.shape == res.actions.shape
    assert res.exec_actions.dtype == np.float32
    # the unperturbed rollout is a different trajectory
    base = rollout(sc, _teacher(), C, 0.0, sc.seed_path, False, None, None, None)
    assert base.exec_actions is None and base.perturb_schedule is None
    assert np.array_equal(base.actions[:min(diff)], res.actions[:min(diff)])


def test_grip_burst_flips_executed_grip_and_proprio():
    sc = bind_instruction(demo_scene4("test/pert3", 0, C, frozenset()),
                          0, "ped")
    spec = PerturbSpec(bursts=1, length=6, motion=0.0, grip_prob=1.0,
                       window=1)
    tea = PickPlaceTeacher(C, C.ground_z + C.ped_height)
    res = rollout(sc, tea, C, 0.0, sc.seed_path, False, spec, None, None)
    assert res.perturb_schedule[0]["grip"] and res.perturb_schedule[0]["start"] == 0
    clean_g = res.actions[:, 2] > 0.5
    exec_g = res.exec_actions[:, 2] > 0.5
    assert np.array_equal(exec_g[:6], ~clean_g[:6])
    assert np.array_equal(exec_g[6:], clean_g[6:])
    assert set(np.unique(res.exec_actions[:, 2])) <= {0.0, 1.0}
    # grip_cmd_prev after step t reflects the EXECUTED command
    np.testing.assert_array_equal(res.proprio[1:, 2],
                                  exec_g.astype(np.float32))


def test_no_perturbation_byte_identical_to_head(tmp_path):
    h = hashlib.sha256()
    for ns, n, bands, pol, noise, task in [
            ("hashchk/cmd", 3, ["all"], "teacher:auto4_v2", 0.0,
             "commanded"),
            ("hashchk/noise", 2, ["trained"], "teacher:auto4_v2", 0.1,
             "commanded"),
            ("hashchk/cmd2", 2, ["all"], "teacher:auto4x2_v2",
             0.0, "commanded2"),
            ("hashchk/rec", 2, ["all"], "teacher:auto4_v2", 0.0,
             "commanded_rec")]:
        out = str(tmp_path / ns.replace("/", "_"))
        run_collection("demos", "", n, ns, bands, pol, noise, out, "", task,
                       None, None, None, None)
        eps = sorted((read_episode(p) for p in glob.glob(out + "/*.npz")),
                     key=lambda x: x[1]["seed_path"])
        for arr, meta in eps:
            assert set(arr) == {"obs", "proprio", "actions", "phase",
                                "stage", "priv_state"}
            assert "perturb" not in meta and "takeover_t" not in meta
            for k in ("obs", "proprio", "actions", "phase", "stage",
                      "priv_state"):
                h.update(k.encode())
                h.update(arr[k].tobytes())
            m = {k: v for k, v in meta.items()
                 if k not in ("created_at", "content_hash", "code_git_sha",
                              "versions")}
            h.update(json.dumps(m, sort_keys=True).encode())
    assert h.hexdigest() == HEAD_GOLDEN


def test_collect_with_perturb_writes_exec_and_meta(tmp_path):
    out = str(tmp_path / "p")
    idx = run_collection("demos", "", 2, "test/pertc", TILE_BANDS,
                         "teacher:auto4_v2", 0.0, out, "", "commanded",
                         SPEC, None, None, None)
    assert idx["perturb"]["bursts"] == 3
    for p in glob.glob(out + "/*.npz"):
        arr, meta = read_episode(p)
        assert arr["exec_actions"].shape == arr["actions"].shape
        assert meta["perturb"]["spec"] == SPEC.to_dict()
        assert len(meta["perturb"]["schedule"]) == 3


def _drive_to(scene, driver, t_star):
    w = World(scene, C)
    for _ in range(t_star):
        w.step(np.asarray(driver.act(w.observable_state())[0]))
    return w


def test_takeover_starts_at_driver_state(tmp_path):
    sc = _scene(1)
    t_star = draw_takeover_t(5, 5, sc.seed_path)
    assert t_star == 5
    out = rollout_takeover(sc, _teacher(), _teacher(), C, sc.seed_path,
                           True, 5, 5, None, None)
    assert not out.driver_solved and out.t_star == 5
    w = _drive_to(sc, _teacher(), 5)
    r = out.res
    np.testing.assert_array_equal(r.priv_state[0], w.priv_state())
    np.testing.assert_array_equal(r.proprio[0], w.proprio())
    np.testing.assert_array_equal(r.obs[0], w.render_obs())
    assert r.obs.shape[0] == r.T + 1 and r.exec_actions is None
    # teacher segment == teacher from that state: replay it
    w2 = _drive_to(sc, _teacher(), 5)
    for t in range(r.T):
        a = np.asarray(_teacher().act(w2.observable_state())[0])
        a[:2] = np.clip(a[:2], -1, 1)
        assert np.array_equal(a.astype(np.float32), r.actions[t])
        w2.step(r.actions[t])
    # initial_dist is measured from the takeover state
    from toy_wm.eval.truth import make_tracker
    assert r.initial_dist == pytest.approx(
        max(make_tracker(C, sc).dists(w.priv_state())))


def test_driver_solved_yields_no_episode(tmp_path):
    sc = _scene(0)
    full = rollout(sc, _teacher(), C, 0.0, sc.seed_path, False, None, None, None)
    assert full.success
    hi = full.t_success + 5
    out = rollout_takeover(sc, _teacher(), _teacher(), C, sc.seed_path,
                           False, hi, hi, None, None)
    assert out.driver_solved and out.res is None
    ep, sh, res = collect_scene(sc, "teacher:auto4_v2", 0.0, str(tmp_path),
                                True, "", None,
                                TakeoverSpec("teacher:auto4_v2", hi, hi), None, None)
    assert ep is None and res is None
    assert glob.glob(str(tmp_path / "*.npz")) == []


def test_takeover_collection_skips_and_counts(tmp_path):
    out = str(tmp_path / "t")
    idx = run_collection("demos", "", 4, "test/takeover", TILE_BANDS,
                         "teacher:auto4_v2", 0.0, out, "", "commanded",
                         None,
                         TakeoverSpec("teacher:auto4_v2", 30, 100), None, None)
    assert idx["counts"]["total"] == 4
    assert idx["counts"]["driver_solved"] >= 1
    for p in glob.glob(out + "/*.npz"):
        arr, meta = read_episode(p)
        assert "exec_actions" not in arr
        assert meta["driver_policy_id"] == "teacher:auto4_v2"
        assert 30 <= meta["takeover_t"] <= 100
        assert meta["scene"]
    with pytest.raises(ValueError):
        run_collection("suite", "x", 0, "", [], "teacher:auto4_v2", 0.0,
                       out, "", "commanded", None,
                       TakeoverSpec("teacher:auto4_v2", 1, 2), None, None)


def test_takeover_with_perturb_perturbs_driver_only():
    sc = _scene(2)
    spec = PerturbSpec(bursts=2, length=5, motion=1.0, grip_prob=0.0,
                       window=20)
    out = rollout_takeover(sc, _teacher(), _teacher(), C, sc.seed_path,
                           False, 25, 25, spec, None)
    assert not out.driver_solved and out.res.exec_actions is None
    assert out.driver_perturb == draw_perturb_schedule(spec, sc.seed_path)
    # driver phase state == perturbed full rollout's state at t_star
    ref = rollout(sc, _teacher(), C, 0.0, sc.seed_path, False, spec, None, None)
    np.testing.assert_array_equal(out.res.priv_state[0], ref.priv_state[25])
    clean = rollout_takeover(sc, _teacher(), _teacher(), C, sc.seed_path,
                             False, 25, 25, None, None)
    assert not np.array_equal(out.res.priv_state[0],
                              clean.res.priv_state[0])
    # the segment itself is the unperturbed teacher from that state
    assert out.res.actions.shape[1] == 3


GOLDEN_SCHEDULE = [(37, 4, True), (31, 7, True), (17, 2, False)]
GOLDEN_TSTAR = 25


SHAKE = ShakeSpec(count=2, speed=10.0, window=30)


def test_shake_schedule_determinism_and_golden():
    a = draw_shake_schedule(SHAKE, "x/y/0", 2)
    assert a == draw_shake_schedule(SHAKE, "x/y/0", 2)
    assert a != draw_shake_schedule(SHAKE, "x/y/1", 2)
    assert len(a) == 2 and all(0 <= e["t"] < 30 for e in a)
    for e in a:
        for kx, kz in e["impulses"]:
            assert abs(kx) <= 10.0 and 0.0 <= kz <= 10.0
            assert (kx * 4 / 10.0) == round(kx * 4 / 10.0)
    assert [(e["t"], e["impulses"]) for e in a] == GOLDEN_SHAKE
    with pytest.raises(ValueError):
        rollout(_scene(), _teacher(), C, 0.1, "p", False, None, SHAKE, None)


def test_shake_moves_free_body_and_skips_latched():
    sc = _scene()
    base = rollout(sc, _teacher(), C, 0.0, sc.seed_path, False, None, None, None)
    big = ShakeSpec(count=6, speed=10.0, window=30)
    res = rollout(sc, _teacher(), C, 0.0, sc.seed_path, False, None, big, None)
    assert res.exec_actions is None
    t0 = min(e["t"] for e in res.shake_schedule)
    # identical until the first shake, different after it
    np.testing.assert_array_equal(res.priv_state[:t0 + 1],
                                  base.priv_state[:t0 + 1])
    n = min(res.T, base.T)
    assert not np.array_equal(res.priv_state[t0 + 1:n],
                              base.priv_state[t0 + 1:n])
    # latched body is untouched at the shake step
    w = World(sc, C)
    w.engine.latched_idx = 0
    before = [(b.vx, b.vz) for b in w.engine.bodies]
    from toy_wm.data.rollout import _apply_shake
    ev = [{"t": 0, "impulses": [[3.0, 2.0]] * len(w.engine.bodies)}]
    _apply_shake(w, ev, 0)
    assert (w.engine.bodies[0].vx, w.engine.bodies[0].vz) == before[0]
    for b, (vx, vz) in list(zip(w.engine.bodies, before))[1:]:
        assert (b.vx, b.vz) == (vx + 3.0, vz + 2.0)


def test_shake_meta_and_takeover_driver_only(tmp_path):
    out = str(tmp_path / "s")
    run_collection("demos", "", 2, "test/shake", TILE_BANDS,
                   "teacher:auto4_v2", 0.0, out, "", "commanded", None, None, SHAKE, None)
    for p in glob.glob(out + "/*.npz"):
        arr, meta = read_episode(p)
        assert "exec_actions" not in arr
        assert meta["shake"]["spec"] == SHAKE.to_dict()
        assert len(meta["shake"]["schedule"]) == 2
    sc = _scene(2)
    o = rollout_takeover(sc, _teacher(), _teacher(), C, sc.seed_path, False,
                         25, 25, None, SHAKE)
    assert o.driver_shake and o.res.shake_schedule is None
    ref = rollout(sc, _teacher(), C, 0.0, sc.seed_path, False, None, SHAKE, None)
    np.testing.assert_array_equal(o.res.priv_state[0], ref.priv_state[25])

GOLDEN_SHAKE = [(14, [[-2.5, 7.5], [-2.5, 7.5]]),
                (13, [[10.0, 7.5], [-10.0, 10.0]])]
