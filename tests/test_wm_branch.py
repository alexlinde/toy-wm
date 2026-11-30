"""The counterfactual set (toy_wm/wm/branch.py): replay equality on freshly collected
teacher episodes (with bursts and shakes), b0 = the recorded
continuation, deep-copy branches = fresh replays, hold / mirror / grip
flip semantics, and the seeded anchor draw."""

import os

import numpy as np
import pytest

from toy_wm.data.collect import collect_scene
from toy_wm.data.rollout import PerturbSpec, ShakeSpec
from toy_wm.data.schema import read_episode
from toy_wm.wm import branch as B
from toy_wm.wm.windows import REGIME_ID
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes4 import bind_instruction, demo_scene4

L = 16


@pytest.fixture(scope="module")
def episodes(tmp_path_factory):
    """Two pick-and-place teacher episodes (carry phases): one clean, one
    with action bursts and scene shakes."""
    out = str(tmp_path_factory.mktemp("wm_branch"))
    sc = bind_instruction(demo_scene4("test/wm_branch", 0, C, frozenset()),
                          0, "ped")
    eps = []
    for perturb, shake in [
            (None, None),
            (PerturbSpec(bursts=2, length=4, motion=0.8, grip_prob=0.5,
                         window=40),
             ShakeSpec(count=3, speed=8.0, window=40))]:
        ep, _sh, _res = collect_scene(sc, "teacher:auto4_v2", 0.0, out,
                                      True, "", perturb, None, shake, None)
        eps.append(read_episode(os.path.join(out, ep + ".npz")))
    return eps


def _shake(meta):
    return meta["shake"]["schedule"] if "shake" in meta else None


def test_replay_reproduces_stored_rows(episodes):
    for arrays, meta in episodes:
        B.check_episode(meta, "test")
        T = int(meta["T"])
        assert T > L + 8
        ex = B.exec_actions_of(arrays)
        _w, priv, prop = B.replay_to(meta["scene"], ex, _shake(meta), T)
        np.testing.assert_array_equal(priv, arrays["priv_state"])
        np.testing.assert_array_equal(prop, arrays["proprio"])
    arrays, meta = episodes[1]
    assert "exec_actions" in arrays and "shake" in meta
    assert not np.array_equal(arrays["exec_actions"], arrays["actions"])
    # dropping the shakes or the executed actions breaks the replay
    T = int(meta["T"])
    _w, priv, _p = B.replay_to(meta["scene"], B.exec_actions_of(arrays),
                               None, T)
    assert np.abs(priv - arrays["priv_state"]).max() > 1e-3
    _w, priv, _p = B.replay_to(meta["scene"], arrays["actions"],
                               _shake(meta), T)
    assert np.abs(priv - arrays["priv_state"]).max() > 1e-3


def test_b0_is_recorded_and_copy_equals_fresh_replay(episodes):
    for arrays, meta in episodes:
        ex = B.exec_actions_of(arrays)
        ts, _regs = B.episode_candidates(arrays, meta, L)
        assert ts.size
        for t in (int(ts[0]), int(ts[ts.size // 2]), int(ts[-1])):
            w, _priv, _prop = B.replay_to(meta["scene"], ex, _shake(meta), t)
            priv, prop = B.run_branch(w, ex[t:t + L])
            np.testing.assert_array_equal(
                priv, arrays["priv_state"][t:t + L + 1])
            np.testing.assert_array_equal(
                prop, arrays["proprio"][t:t + L + 1])
            # an arbitrary sequence: the deep copy equals a fresh replay
            acts = B.branch_actions(ex[t:t + L], float(w.grip_cmd_prev),
                                    ex[t:t + L][::-1].copy())[3]
            p_copy, _ = B.run_branch(w, acts)
            w2, _a, _b = B.replay_to(meta["scene"], ex, _shake(meta), t)
            fresh = [w2.priv_state()]
            for a in acts:
                w2.step(a)
                fresh.append(w2.priv_state())
            np.testing.assert_array_equal(p_copy, np.stack(fresh))
            # the copy did not touch the anchor world
            np.testing.assert_array_equal(w.priv_state(),
                                          arrays["priv_state"][t])


def test_candidates_skip_shakes_and_t0(episodes):
    arrays, meta = episodes[1]
    ts, regs = B.episode_candidates(arrays, meta, L)
    shakes = [ev["t"] for ev in meta["shake"]["schedule"]]
    assert ts.min() >= 1 and ts.max() + L <= meta["T"]
    for t in ts:
        assert not any(t <= s < t + L for s in shakes)
    # carry anchors exist in a pick-and-place episode, and match the latch
    assert np.any(regs == REGIME_ID["carry"])
    for t, g in zip(ts, regs):
        assert (g == REGIME_ID["carry"]) == (arrays["proprio"][t, 3] > 0.5)


def test_branch_actions_semantics(episodes):
    arrays, meta = episodes[0]
    ex = B.exec_actions_of(arrays)
    ts, regs = B.episode_candidates(arrays, meta, L)
    carry = [int(t) for t, g in zip(ts, regs) if g == REGIME_ID["carry"]]
    free = [int(t) for t, g in zip(ts, regs) if g == REGIME_ID["free"]]
    assert carry and free
    for t in (carry[0], free[0]):
        w, _p, _q = B.replay_to(meta["scene"], ex, None, t)
        g = float(w.grip_cmd_prev)
        assert g == arrays["proprio"][t, 2]
        acts = B.branch_actions(ex[t:t + L], g, ex[:L])
        rec, hold, flip, mirror, trans = acts
        np.testing.assert_array_equal(rec, ex[t:t + L])
        assert np.all(hold[:, :2] == 0.0) and np.all(hold[:, 2] == g)
        np.testing.assert_array_equal(flip[:, :2], rec[:, :2])
        assert np.all((flip[:, 2] > 0.5) != (rec[:, 2] > 0.5))
        np.testing.assert_array_equal(mirror[:, 0], -rec[:, 0])
        np.testing.assert_array_equal(mirror[:, 1:], rec[:, 1:])
        np.testing.assert_array_equal(trans, ex[:L])
        # hold: the effector does not move and the latch is kept
        priv, prop = B.run_branch(w, hold)
        assert np.all(prop[:, 0] == prop[0, 0]) and np.all(
            prop[:, 1] == prop[0, 1])
        assert np.all(prop[:, 3] == prop[0, 3])
        # mirror: the effector's x steps are negated while it stays clear
        # of the walls (first step)
        pm, qm = B.run_branch(w, mirror)
        pr, qr = B.run_branch(w, rec)
        assert qm[1, 0] - qm[0, 0] == pytest.approx(-(qr[1, 0] - qr[0, 0]),
                                                    abs=1e-5)
        assert qm[1, 1] == pytest.approx(qr[1, 1], abs=1e-6)
    # grip flip during a carry releases the object at the first step
    t = carry[0]
    w, _p, _q = B.replay_to(meta["scene"], ex, None, t)
    flip = B.branch_actions(ex[t:t + L], float(w.grip_cmd_prev), ex[:L])[2]
    _priv, prop = B.run_branch(w, flip)
    assert prop[0, 3] == 1.0 and prop[1, 3] == 0.0


def _fake_cands(n_eps, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_eps):
        k = int(rng.integers(0, 30))
        ts = np.arange(1, k + 1, dtype=np.int64)
        regs = rng.integers(0, 3, size=k).astype(np.int64)
        if rng.random() < 0.5:
            regs[:] = REGIME_ID["free"]
        out.append((ts, regs))
    return out


def test_draw_anchors_deterministic_and_stratified():
    sets = [("a", _fake_cands(200, 0)), ("b", _fake_cands(200, 1)),
            ("c", _fake_cands(200, 2))]
    d1 = B.draw_anchors(sets, 60, 50, "suite/test/branch")
    d2 = B.draw_anchors(sets, 60, 50, "suite/test/branch")
    assert d1 == d2
    assert d1 != B.draw_anchors(sets, 60, 50, "suite/test/branch2")
    assert len(d1) == 180
    for si in range(3):
        eps = [e for s, e, _t, _g in d1 if s == si]
        assert len(eps) == 60 and len(set(eps)) == 60    # one per episode
    for g in range(3):
        assert sum(1 for x in d1 if x[3] == g) >= 50
    for si, e, t, g in d1:
        ts, regs = sets[si][1][e]
        k = int(np.flatnonzero(ts == t)[0])
        assert regs[k] == g
    with pytest.raises(RuntimeError, match="regime quota"):
        B.draw_anchors(sets, 60, 70, "suite/test/branch")
    with pytest.raises(RuntimeError, match="has only"):
        B.draw_anchors(sets, 250, 0, "suite/test/branch")


def test_derangement():
    from toy_wm.world.rng import rng_for
    for n in (2, 3, 17, 500):
        p = B.derangement(n, rng_for(f"x/{n}"))
        assert sorted(p) == list(range(n))
        assert all(p[i] != i for i in range(n))
    assert B.derangement(50, rng_for("y")) == B.derangement(50, rng_for("y"))
    with pytest.raises(ValueError):
        B.derangement(1, rng_for("z"))
