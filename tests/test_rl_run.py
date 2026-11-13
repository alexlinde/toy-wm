"""R6 RL machinery: tiny end-to-end runs on CPU (determinism, frozen-base
draw cache validity, carry mode, deploy policy)."""

import json
import os

import numpy as np
import pytest
import torch

from rl_helpers import make_tiny_base, make_tiny_corpus, run_tiny, tiny_cfg
from toy_wm.rl.act import act_batch
from toy_wm.rl.base import draw_prefix
from toy_wm.rl.trainer import memory_path_of
from toy_wm.world import families
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.world import World

MIX = (("f1", 0.5), ("f3", 0.5))


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    d = tmp_path_factory.mktemp("rl")
    base = make_tiny_base(str(d / "base.pt"), "ssm")
    corpus = make_tiny_corpus(str(d / "corpus"), 1)
    runs = {}

    def get(name):
        if name not in runs:
            if name in ("A", "A2"):
                cfg = tiny_cfg(base, str(d / name), "tA", 0.1,
                               (("f1", corpus),), 112, 0, "", 1, MIX)
            elif name == "N":          # no learning: acting is frozen
                cfg = tiny_cfg(base, str(d / name), "tN", 0.1, (), 304,
                               10 ** 6, "", 1, MIX)
            elif name == "S":          # arm A1 SELECT (beta = 0)
                cfg = tiny_cfg(base, str(d / name), "tS", 0.0,
                               (("f1", corpus),), 64, 0, "", 1, MIX)
            else:                      # carry from N
                cfg = tiny_cfg(base, str(d / name), "tC", 0.2, (), 96, 0,
                               str(d / "N" / "ckpt_final.pt"), 1,
                               (("f1", 1.0),))
                get("N")
            runs[name] = (cfg,) + run_tiny(cfg)
        return runs[name]

    return get


def _arrays(rep):
    return {k: getattr(rep, k).view() for k in
            ("f_t", "f_tm1", "f_n", "f_nm1", "prop_t", "prop_n", "window",
             "r", "k", "terminal", "truncated", "draws_t", "draws_n", "family",
             "replan", "sp_id")}


def test_two_runs_identical_transitions_and_parameters(fx):
    _c1, s1, h1 = fx("A")
    _c2, s2, h2 = fx("A2")
    assert s1["updates"] > 0 and s1["actor_steps"] > 0
    a1, a2 = _arrays(h1["online"]), _arrays(h2["online"])
    for k in a1:
        assert np.array_equal(a1[k], a2[k]), k
    assert np.array_equal(h1["online"].frames.view(), h2["online"].frames.view())
    sd1, sd2 = h1["agent"].state_dict(), h2["agent"].state_dict()
    assert sd1.keys() == sd2.keys()
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), k
    # learning moved the critic (it is not a no-op)
    assert not torch.equal(sd1["critic.q.out.w"], sd1["critic_target.q.out.w"])
    # composition: demo transitions seeded, 50/50 rule logged
    log = [json.loads(ln) for ln in open(os.path.join(_c1.out, "log.jsonl"))]
    comp = [r for r in log if r["kind"] == "composition"][0]
    assert comp["prior_transitions"] == len(h1["demo"]) > 0


def test_draw_cache_equals_next_replan_draws(fx):
    """Cached draws at s' == the draws the actor computes at the next
    replan (recomputed independently from the pinned seeds), and with
    frozen acting the next executed window is reproduced from them."""
    cfg, _s, h = fx("N")
    rep, base, agent = h["online"], h["base"], h["agent"]
    fr = rep.frames.view()
    a = _arrays(rep)
    checked = 0
    for j in range(len(rep) - 1):
        nxt = [i for i in range(j + 1, len(rep))
               if a["sp_id"][i] == a["sp_id"][j]
               and a["replan"][i] == a["replan"][j] + 1]
        if a["terminal"][j] or a["truncated"][j] or not nxt:
            continue
        i = nxt[0]
        assert a["f_t"][i] == a["f_n"][j] and a["f_tm1"][i] == a["f_nm1"][j]
        sp = rep.seed_paths[a["sp_id"][j]]
        d = base.draws(fr[[a["f_n"][j]]], fr[[a["f_nm1"][j]]],
                       a["prop_n"][[j]],
                       [draw_prefix(cfg.run_tag, sp, int(a["replan"][i]))])
        assert torch.allclose(d[0], torch.from_numpy(a["draws_n"][j]),
                              atol=1e-5)
        # draws at s of the next transition ARE the cached s'-draws
        assert np.array_equal(a["draws_t"][i], a["draws_n"][j])
        ch, _idx, _q, _n = act_batch(agent, fr[[a["f_t"][i]]],
                                     fr[[a["f_tm1"][i]]], a["prop_t"][[i]],
                                     d, cfg.run_tag, [sp],
                                     [int(a["replan"][i])], True, "cpu", 1.0)
        assert torch.allclose(ch[0], torch.from_numpy(a["window"][i]),
                              atol=1e-5)
        checked += 1
        if checked >= 4:
            break
    assert checked >= 2
    # truncation transitions carry real (non-zero) draws at s'
    tr = np.where(a["truncated"])[0]
    assert len(tr) >= 1 and np.abs(a["draws_n"][tr]).sum() > 0


def test_demo_transitions_have_cached_draws(fx):
    cfg, _s, h = fx("A")
    demo, base = h["demo"], h["base"]
    a = _arrays(demo)
    fr = demo.frames.view()
    assert a["terminal"][-1] and a["r"][-1] == 1.0 and a["r"][:-1].sum() == 0
    j = 0
    sp = demo.seed_paths[a["sp_id"][j]]
    d = base.draws(fr[[a["f_n"][j]]], fr[[a["f_nm1"][j]]], a["prop_n"][[j]],
                   [draw_prefix(cfg.run_tag, sp, 1)])
    assert torch.allclose(d[0], torch.from_numpy(a["draws_n"][j]), atol=1e-5)
    # draws at s for demo windows: replan j at t = 8j, chained with s'
    d0 = base.draws(fr[[a["f_t"][0]]], fr[[a["f_tm1"][0]]], a["prop_t"][[0]],
                    [draw_prefix(cfg.run_tag, sp, 0)])
    # (batch-of-1 vs the seeding batch: fp-only differences)
    assert torch.allclose(d0[0], torch.from_numpy(a["draws_t"][0]), atol=1e-4)
    assert np.array_equal(a["draws_t"][1], a["draws_n"][0])


def test_select_arm_beta0_runs(fx):
    _c, s, h = fx("S")
    assert h["agent"].actor is None and s["updates"] > 0
    assert s["actor_steps"] == 0


def test_checkpoint_memory_and_carry(fx):
    cfgN, sN, _hN = fx("N")
    ck = torch.load(os.path.join(cfgN.out, "ckpt_final.pt"),
                    map_location="cpu", weights_only=False)
    assert ck["kind"] == "r6_rl" and ck["env_steps"] == sN["env_steps"]
    assert ck["git_sha"] and ck["actor"] is not None
    assert os.path.isfile(memory_path_of(os.path.join(cfgN.out,
                                                      "ckpt_final.pt")))
    cfgC, sC, hC = fx("C")
    log = [json.loads(ln) for ln in open(os.path.join(cfgC.out, "log.jsonl"))]
    comp = [r for r in log if r["kind"] == "composition"][0]
    assert comp["anchor"]["prev_beta"] == 0.1
    assert sum(v["episodes"] for v in comp["anchor"]["memory"].values()) >= 1
    mem = hC["learner"].memory
    assert mem is not None and len(mem) > 0 and sC["actor_steps"] > 0
    assert hC["learner"].anchor_targets.shape == (len(mem), 3, 24)
    assert "memory" in comp["critic_data"]
    assert all(f == "f1" for f in sC["per_family"])


def test_rl_policy_deploys_deterministically(fx):
    from toy_wm.data import collect
    from toy_wm.rl.policy import RLPolicy
    cfg, _s, h = fx("N")
    path = os.path.join(cfg.out, "ckpt_final.pt")
    scene = families.rl_scene("f1", "test/rl_deploy", 0, C, 0.0)
    w = World(scene, C)
    frame, prop = w.render_obs(), w.proprio()
    p1 = RLPolicy.from_file(path, "cpu", scene.seed_path, "", None)
    p2 = RLPolicy.from_file(path, "cpu", scene.seed_path, "", None)
    a1 = [p1.act_pixels(frame, prop)[0] for _ in range(3)]
    a2 = [p2.act_pixels(frame, prop)[0] for _ in range(3)]
    assert all(np.array_equal(x, y) for x, y in zip(a1, a2))
    assert all(x[2] in (0.0, 1.0) and abs(x[0]) <= 1 for x in a1)
    # identical to the train-time rule with the MEAN edit
    d = h["base"].draws(frame[None], frame[None], prop[None],
                        [draw_prefix("eval", scene.seed_path, 0)])
    ch, _i, _q, _n = act_batch(h["agent"], frame[None], frame[None],
                               prop[None], d, "eval", [scene.seed_path], [0],
                               False, "cpu", 1.0)
    ex = ch[0].numpy().copy()
    ex[:, 2] = (ex[:, 2] > 0.5).astype(np.float32)
    assert np.allclose(np.clip(ex, -1, 1)[:3], np.stack(a1), atol=1e-6)
    # collect.py refuses ddpm100 for rl: policies
    collect._POLICY_SCENE["sampler"] = "ddpm100"
    collect._POLICY_SCENE["noise_salt"] = ""
    with pytest.raises(ValueError, match="ddim10"):
        collect.make_policy(f"rl:{path}", scene.seed_path, "cpu")


def test_six_family_pool_smoke_on_ssm_aux_base(tmp_path):
    """R7 amendment #2 mixture: F1,F2,F3,F4,TF1,TF2 coexist in ONE env
    pool. Tag 'mix6' draws the six families for episodes 0..5, so the
    first lockstep reset of 6 envs starts every family at once. The base
    is an ssm_aux dp (R7 B*/B*4 form): the critic encoder copies the trunk
    only, and the saved checkpoint embeds the FULL base state (aux head
    included) so RLPolicy reloads it strictly."""
    import dataclasses
    from toy_wm.rl.policy import RLPolicy
    from toy_wm.rl.trainer import parse_mix, pick_family
    mix = parse_mix("f2:0.25,f4:0.2,f1:0.075,f3:0.075,tf1:0.2,tf2:0.2")
    assert sorted(pick_family(mix, "mix6", n) for n in range(6)) == \
        sorted(families.FAMILIES)
    base = make_tiny_base(str(tmp_path / "base.pt"), "ssm_aux")
    cfg = dataclasses.replace(
        tiny_cfg(base, str(tmp_path / "run"), "mix6", 0.1, (), 60, 10 ** 6,
                 "", 1, mix), n_envs=6)
    s, h = run_tiny(cfg)
    assert s["env_steps"] >= 60                 # 2 lockstep ticks
    comp = h["online"].composition()
    assert sorted(comp) == sorted(families.FAMILIES)
    assert all(v["transitions"] >= 1 for v in comp.values())
    # encoder init = base trunk (untouched by learning: no updates ran)
    trunk = h["base"].model.trunk.state_dict()
    for enc in (h["agent"].critic.encoder, h["agent"].critic_target.encoder):
        sd = enc.state_dict()
        assert sd.keys() == trunk.keys()
        assert all(torch.equal(sd[k], trunk[k]) for k in sd)
    path = os.path.join(cfg.out, "ckpt_final.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["base"]["config"]["trunk"] == "ssm_aux"
    assert any(k.startswith("aux_head.") for k in ck["base"]["state"])
    pol = RLPolicy.from_file(path, "cpu", "test/aux_deploy", "", None)
    assert pol.base.model.aux_head is not None
    for k, v in pol.base.model.state_dict().items():
        assert torch.equal(v, ck["base"]["state"][k]), k
    scene = families.rl_scene("f4", "test/aux_deploy", 0, C, 0.0)
    w = World(scene, C)
    a, _ = pol.act_pixels(w.render_obs(), w.proprio())
    assert a.shape == (3,) and a[2] in (0.0, 1.0)
