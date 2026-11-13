"""R6 RL machinery: unit-level fixtures (TD target, OTF argmax, grip,
reward/truncation semantics, anchor, priv_state lint, demo windows)."""

import ast
import math
import os

import numpy as np
import pytest
import torch

from toy_wm.data.rollout import replay_obs, rollout
from toy_wm.rl import nets
from toy_wm.rl.env import EnvSlot, VecEnv
from toy_wm.rl.learner import Learner, cache_anchor_targets
from toy_wm.rl.nets import (Agent, candidates, exec_window, exec_window_st,
                            min2, otf_value, td_target)
from toy_wm.rl.replay import (Replay, demo_windows, memory_composition,
                              memory_last_n_per_family)
from toy_wm.rl.trainer import Timers, parse_mix, pick_family
from toy_wm.teachers.push import STOP_FRAC_V1, PushTeacher
from toy_wm.world import families
from toy_wm.world.constants import CONSTANTS as C

RL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "toy_wm", "rl")


def tiny_agent(beta: float) -> Agent:
    torch.manual_seed(7)
    return Agent(32, 128, 4, 16, 2, beta, 0.01)


def rand_obs(B: int, seed: int) -> tuple:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand((B, 3, 64, 64), generator=g),
            torch.rand((B, 3, 64, 64), generator=g),
            torch.rand((B, 4), generator=g))


# ------------------------------------------------------------ TD target

def test_td_target_terminal_truncation_midwindow():
    g = 0.99
    v = torch.tensor([0.7, 0.7, 0.7, 0.7])
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])
    k = torch.tensor([3.0, 6.0, 8.0, 8.0])
    term = torch.tensor([1.0, 0.0, 0.0, 0.0])
    y = td_target(r, k, term, g, v)
    assert y[0].item() == pytest.approx(1.0)                 # mid-window success
    assert y[1].item() == pytest.approx(g ** 6 * 0.7)        # truncation bootstraps
    assert y[2].item() == pytest.approx(g ** 8 * 0.7)        # nominal window
    assert y[3].item() == pytest.approx(y[2].item())


def test_backup_uses_cached_draws_and_terminal_masks():
    ag = tiny_agent(0.0)
    timers = Timers("cpu", True)
    L = Learner(ag, "cpu", 3e-4, 4, 1, 0.99, 5e-3, -12.0,
                torch.Generator().manual_seed(0), 1.0, None, None, timers)
    o_t, o_tm1, p = rand_obs(2, 1)
    draws = torch.rand((2, 3, 8, 3)) * 2 - 1
    b = {"obs_n": o_t, "obs_nm1": o_tm1, "prop_n": p, "draws_n": draws,
         "r": torch.tensor([1.0, 0.0]), "k": torch.tensor([2.0, 8.0]),
         "terminal": torch.tensor([1.0, 0.0])}
    gen_state = L.gen.get_state()
    y = L.target_value(b)
    assert y[0].item() == pytest.approx(1.0)
    # recompute V(s') by hand with the same head pair
    L.gen.set_state(gen_state)
    pair = torch.randperm(4, generator=L.gen)[:2]
    with torch.no_grad():
        e, pf = ag.critic_target.encode(o_t, o_tm1, p)
        q = ag.critic_target.q_values(e, pf, exec_window(draws))
        v = torch.minimum(q[pair[0]], q[pair[1]]).max(1).values
    assert y[1].item() == pytest.approx(0.99 ** 8 * v[1].item(), rel=1e-6)


# ------------------------------------------------------------ OTF

def test_otf_argmax_picks_max_of_min2_target():
    ag = tiny_agent(0.0)
    q_all = torch.tensor([[[0.1, 0.9, 0.5]],
                          [[0.8, 0.2, 0.6]],
                          [[0.0, 0.0, 0.0]],
                          [[0.9, 0.9, 0.9]]])          # [H=4, B=1, C=3]
    ag.critic_target.q_values = lambda e, p, w: q_all
    idx, val, qm = otf_value(ag, None, None, torch.zeros((1, 3, 8, 3)),
                             torch.tensor([[0, 1]]))
    # min over heads 0,1 = [0.1, 0.2, 0.5] -> argmax 2 (not head-0's 1)
    assert idx.item() == 2 and val.item() == pytest.approx(0.5)
    assert torch.allclose(min2(q_all, torch.tensor([[0, 1]])),
                          torch.tensor([[0.1, 0.2, 0.5]]))


def test_beta0_candidates_are_only_base_windows():
    draws = torch.rand((2, 5, 8, 3)) * 2 - 1
    ag0 = tiny_agent(0.0)
    assert ag0.actor is None
    assert torch.equal(candidates(ag0, None, None, draws, None, 1.0), draws)
    ag = tiny_agent(0.1)
    e = torch.randn(2, 128)
    pf = torch.randn(2, 32)
    c = candidates(ag, e, pf, draws, torch.randn(2, 5, 24), 1.0)
    assert c.shape == (2, 10, 8, 3)
    assert torch.equal(c[:, :5], draws)
    assert (c[:, 5:] - draws).abs().max() <= 0.1 + 1e-6
    assert c.abs().max() <= 1.0


# ------------------------------------------------------------ grip

def test_grip_scored_binarized_consistently():
    w = torch.zeros((1, 2, 8, 3))
    w[0, 0, :, 2] = 0.6
    w[0, 1, :, 2] = 0.95
    w[0, :, 0, 0] = 1.7                         # out-of-range dx is clipped
    ex = exec_window(w)
    assert torch.equal(ex[0, 0], ex[0, 1])
    assert ex[0, 0, 0, 0].item() == 1.0 and ex[0, 0, 0, 2].item() == 1.0
    # straight-through form: same forward value, nonzero grip gradient
    ws = w.clone().requires_grad_(True)
    st = exec_window_st(ws)
    assert torch.allclose(st, ex)
    st[..., 2].sum().backward()
    assert ws.grad[..., 2].abs().sum() > 0
    # critic: identical Q for both (acting and backup share exec_window)
    ag = tiny_agent(0.0)
    e, pf = torch.randn(1, 128), torch.randn(1, 32)
    q = ag.critic_target.q_values(e, pf, exec_window(w))
    assert torch.equal(q[:, 0, 0], q[:, 0, 1])
    # matches CheckpointPolicy's execution rule (a[2] > 0.5)
    assert exec_window(torch.tensor([[0.0, 0.0, 0.5]]))[0, 2].item() == 0.0


# ------------------------------------------------------------ env

def _teacher_episode(family: str, idx: int):
    scene = families.rl_scene(family, "test/rl_env", idx, C, 0.0)
    res = rollout(scene, PushTeacher(C, STOP_FRAC_V1), C, 0.0, scene.seed_path, False)
    return scene, res


def test_reward_fires_exactly_on_tracker_success_step():
    scene, res = _teacher_episode("f1", 0)
    assert res.success and res.t_success > 8
    slot = EnvSlot()
    slot.reset("f1", scene, C)
    t, outs = 0, []
    while True:
        out = slot.step_window(res.actions[t:t + 8])
        outs.append((t, out))
        t += out["k"]
        if out["success"] or out["truncated"]:
            break
    assert outs[-1][1]["success"] and not outs[-1][1]["truncated"]
    assert t == res.t_success + 1                  # ends ON the success step
    assert outs[-1][1]["k"] == res.t_success + 1 - outs[-1][0]
    assert all(not o["success"] and o["k"] == 8 for _t, o in outs[:-1])
    # returned frames are the true frames at t+k and t+k-1
    frames = replay_obs(scene, res.actions, C)
    o0 = outs[0][1]
    assert np.array_equal(o0["frame"], frames[8])
    assert np.array_equal(o0["frame_prev"], frames[7])


def test_timeout_is_truncation_not_terminal():
    scene = families.rl_scene("f1", "test/rl_env", 1, C, 0.0)
    slot = EnvSlot()
    slot.reset("f1", scene, C)
    idle = np.zeros((8, 3), dtype=np.float32)
    ks = []
    while True:
        out = slot.step_window(idle)
        ks.append(out["k"])
        if out["success"] or out["truncated"]:
            break
    tm = families.t_max("f1", C)
    assert sum(ks) == tm and ks[-1] == tm - 8 * (len(ks) - 1)
    assert out["truncated"] and not out["success"]
    w = idle_frames(scene, tm)
    assert np.array_equal(out["frame"], w[-1])
    assert np.array_equal(out["frame_prev"], w[-2])


def idle_frames(scene, n):
    return replay_obs(scene, np.zeros((n, 3), dtype=np.float32), C)


def test_vecenv_workers_match_inprocess():
    scenes = [families.rl_scene(f, "test/rl_vec", 0, C, 0.0) for f in ("f1", "f3")]
    outs = []
    for workers in (0, 2):
        v = VecEnv(2, workers, C)
        try:
            r0 = v.reset([(0, "f1", scenes[0]), (1, "f3", scenes[1])])
            w = np.tile(np.array([0.5, -0.3, 0.0], dtype=np.float32), (8, 1))
            r1 = v.step([(1, w), (0, -w)])
            outs.append((r0, r1))
        finally:
            v.close()
    (a0, a1), (b0, b1) = outs
    for x, y in zip(a0 + a1, b0 + b1):
        assert np.array_equal(x["frame"], y["frame"])
        assert np.array_equal(x["proprio"], y["proprio"])


# ------------------------------------------------------------ anchor

def synth_arrays(M: int, N: int, seed: int, k: int, marker: float) -> dict:
    """Exported-memory-format transitions. `k` and prop_t[:, 0] = marker
    tag the source; draws_t / window / draws_n are disjoint value ranges:
    draws_t in [-0.9, -0.5], window = +0.7 everywhere, draws_n in [0, 0.3]."""
    g = np.random.default_rng(seed)
    px = lambda: g.integers(0, 255, (M, 64, 64, 3), dtype=np.uint8)  # noqa
    prop = g.uniform(5, 50, (M, 4)).astype(np.float32)
    prop[:, 0] = marker
    return {"obs_t": px(), "obs_tm1": px(), "obs_n": px(), "obs_nm1": px(),
            "prop_t": prop, "prop_n": prop.copy(),
            "window": np.full((M, 8, 3), 0.7, np.float32),
            "r": np.zeros(M, np.float32), "k": np.full(M, k, np.int64),
            "terminal": np.zeros(M, bool), "truncated": np.zeros(M, bool),
            "draws_t": g.uniform(-0.9, -0.5, (M, N, 8, 3)).astype(np.float32),
            "draws_n": g.uniform(0, 0.3, (M, N, 8, 3)).astype(np.float32),
            "family": np.arange(M) % 3, "replan": np.zeros(M, np.int64),
            "episode": np.arange(M) % 3}


def test_anchor_zero_when_current_equals_previous():
    ag = tiny_agent(0.2)
    M, N = 6, 3
    mem = Replay.from_arrays(synth_arrays(M, N, 0, 8, 10.0), "mem")
    tg = cache_anchor_targets(ag, mem, "cpu", M, 0.2)
    assert tg.shape == (M, N, 24)
    L = Learner(ag, "cpu", 3e-4, 4, 1, 0.99, 5e-3, -12.0,
                torch.Generator().manual_seed(0), 1.0, mem, tg, Timers("cpu", True))
    idx = np.arange(M)
    mb = mem.batch(idx, "cpu")
    for j in range(N):
        jj = torch.full((M,), j, dtype=torch.long)
        assert L.anchor_loss(mb, idx, jj).item() < 1e-10
    with torch.no_grad():
        ag.actor.head.bias.add_(0.5)
    assert L.anchor_loss(mb, idx, torch.zeros(M, dtype=torch.long)).item() > 0
    # last-N-per-family selection on the exported memory format
    a = memory_last_n_per_family(synth_arrays(M, N, 0, 8, 10.0), 1)
    assert a["r"].shape[0] == 6
    assert sorted(memory_composition(a)) == ["f1", "f2", "f3"]


def test_actor_input_is_a_base_draw_at_s():
    """The actor trains on one of the N cached BASE windows at s (draws_t),
    never on the executed/demo window."""
    ag = tiny_agent(0.1)
    rep = Replay.from_arrays(synth_arrays(8, 4, 1, 8, 10.0), "on")
    L = Learner(ag, "cpu", 3e-4, 8, 1, 0.99, 5e-3, -12.0,
                torch.Generator().manual_seed(0), 1.0, None, None, Timers("cpu", True))
    seen = []
    orig = ag.actor.sample

    def spy(enc, pf, w_flat, eps, beta):
        seen.append(w_flat.detach().clone())
        return orig(enc, pf, w_flat, eps, beta)

    ag.actor.sample = spy
    b, n_cur = L.sample(rep, None)
    assert n_cur == 8
    L.actor_alpha_step(b)
    w = seen[0].reshape(-1, 8, 3)
    for row in range(w.shape[0]):
        hits = (b["draws_t"][row] == w[row]).all(-1).all(-1)
        assert hits.sum() == 1                       # exactly one base draw
        assert not torch.equal(w[row], b["window"][row])
    js = torch.stack([(b["draws_t"][r] == w[r]).all(-1).all(-1).nonzero()[0, 0]
                      for r in range(w.shape[0])])
    assert len(set(js.tolist())) > 1                 # uniform pick varies


def test_carry_critic_batches_are_one_to_one_with_memory():
    ag = tiny_agent(0.1)
    on = Replay.from_arrays(synth_arrays(10, 3, 2, 8, 10.0), "online")
    mem = Replay.from_arrays(synth_arrays(7, 3, 3, 5, 20.0), "mem")
    tg = cache_anchor_targets(ag, mem, "cpu", 7, 0.1)
    L = Learner(ag, "cpu", 3e-4, 16, 2, 0.99, 5e-3, -12.0,
                torch.Generator().manual_seed(0), 1.0, mem, tg, Timers("cpu", True))
    b, n_cur = L.sample(on, None)
    assert n_cur == 8 and b["k"].shape[0] == 16
    assert (b["k"][:8] == 8).all() and (b["k"][8:] == 5).all()
    # memory rows enter the TD loss with their own cached draws_n
    out = L.update_call(on, None)
    assert np.isfinite(out["critic_loss"]) and "anchor" in out
    # without memory: no memory rows
    L0 = Learner(ag, "cpu", 3e-4, 16, 1, 0.99, 5e-3, -12.0,
                 torch.Generator().manual_seed(0), 1.0, None, None,
                 Timers("cpu", True))
    b0, n0 = L0.sample(on, None)
    assert n0 == 16 and (b0["k"] == 8).all()


# ------------------------------------------------------------ priv_state

def test_no_priv_state_reaches_any_network_input():
    """By construction: in toy_wm/rl, priv_state is referenced ONLY as the
    argument of the truth tracker's update inside the env worker."""
    hits = []
    for fn in sorted(os.listdir(RL_DIR)):
        if not fn.endswith(".py"):
            continue
        src = open(os.path.join(RL_DIR, fn)).read()
        tree = ast.parse(src)
        parents = {}
        for node in ast.walk(tree):
            for ch in ast.iter_child_nodes(node):
                parents[ch] = node
        for node in ast.walk(tree):
            name = node.attr if isinstance(node, ast.Attribute) else \
                node.id if isinstance(node, ast.Name) else \
                node.value if isinstance(node, ast.Constant) and \
                isinstance(node.value, str) else None
            if name is None or "priv" not in name:
                continue
            if isinstance(node, ast.Constant) and \
                    isinstance(parents.get(node), ast.Expr):
                continue                               # docstrings
            call = parents.get(node)                   # priv_state()
            outer = parents.get(call)                  # tracker.update(...)
            ok = (fn == "env.py" and isinstance(call, ast.Call)
                  and isinstance(outer, ast.Call)
                  and isinstance(outer.func, ast.Attribute)
                  and outer.func.attr == "update"
                  and "tracker" in ast.unparse(outer.func.value))
            if not ok:
                hits.append(f"{fn}:{node.lineno}")
    assert not hits, f"priv_state referenced outside the tracker tap: {hits}"
    from toy_wm.rl.policy import RLPolicy
    from toy_wm.teachers.base import PixelPolicy
    assert issubclass(RLPolicy, PixelPolicy)


# ------------------------------------------------------------ misc

def test_demo_windows_decomposition():
    acts = np.arange(19 * 3, dtype=np.float32).reshape(19, 3)
    w = demo_windows(acts, 19, True, False)
    assert [(t, k) for t, k, *_ in w] == [(0, 8), (8, 8), (16, 3)]
    assert [x[3] for x in w] == [0.0, 0.0, 1.0] and w[-1][4] and not w[-1][5]
    assert np.array_equal(w[-1][2][3:], np.tile(acts[18], (5, 1)))
    wf = demo_windows(acts, 19, False, False)
    assert wf[-1][3] == 0.0 and not wf[-1][4] and wf[-1][5]


def test_family_mixture_seeded():
    mix = parse_mix("f2:0.5,f1:0.25,f3:0.25")
    a = [pick_family(mix, "t", n) for n in range(400)]
    assert a == [pick_family(mix, "t", n) for n in range(400)]
    frac = a.count("f2") / len(a)
    assert 0.4 < frac < 0.6 and set(a) == {"f1", "f2", "f3"}
    with pytest.raises(ValueError):
        parse_mix("f2:0.5,f1:0.25")
    with pytest.raises(ValueError):
        parse_mix("zz:1.0")


def test_head_pair_and_noise_deterministic():
    assert nets.head_pair_from_path("redq/x/1", 10) == \
        nets.head_pair_from_path("redq/x/1", 10)
    a, b = nets.head_pair_from_path("redq/x/2", 10)
    assert a != b
    assert torch.equal(nets.noise_from_path("e/1", (3, 24)),
                       nets.noise_from_path("e/1", (3, 24)))
    assert math.isfinite(float(nets.noise_from_path("e/2", (2,)).sum()))
