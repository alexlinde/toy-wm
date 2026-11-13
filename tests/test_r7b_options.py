"""R7b opt-in RL options: deploy edit scale, timeout-as-terminal, near-miss
RL starts, and the two-corpora-per-family prior report."""

import dataclasses
import json
import os
import shutil

import numpy as np
import pytest
import torch

from rl_helpers import make_tiny_base, make_tiny_corpus, run_tiny, tiny_cfg
from test_rl_core import tiny_agent
from toy_wm.data.collect import parse_rl_spec
from toy_wm.rl.nets import clip_window, candidates, td_target
from toy_wm.rl.replay import Replay, demo_windows, load_prior
from toy_wm.world import families
from toy_wm.world.constants import CONSTANTS as C

MIX = (("f1", 0.5), ("f3", 0.5))


# ------------------------------------------------------------ option 1

def test_candidates_edit_scale():
    draws = torch.rand((2, 5, 8, 3)) * 2 - 1
    ag = tiny_agent(0.3)
    e, pf = torch.randn(2, 128), torch.randn(2, 32)
    N = 5
    w = draws.reshape(2 * N, 24)
    edit = ag.actor.mean_edit(e.unsqueeze(1).expand(2, N, -1).reshape(2 * N, -1),
                              pf.unsqueeze(1).expand(2, N, -1).reshape(2 * N, -1),
                              w, ag.beta)
    old = torch.cat([draws, clip_window((w + edit).reshape(2, N, 8, 3))], 1)
    assert torch.equal(candidates(ag, e, pf, draws, None, 1.0), old)
    c5 = candidates(ag, e, pf, draws, None, 0.5)
    assert torch.equal(c5[:, :N], draws)
    assert torch.equal(c5[:, N:], clip_window((w + 0.5 * edit).reshape(2, N, 8, 3)))
    c0 = candidates(ag, e, pf, draws, torch.randn(2, N, 24), 0.0)
    assert torch.equal(c0[:, N:], clip_window(draws))


def test_rl_spec_parser():
    assert parse_rl_spec("rl:/a/b.pt") == ("/a/b.pt", None)
    assert parse_rl_spec("rl:/a/b.pt@0.5") == ("/a/b.pt", 0.5)
    assert parse_rl_spec("rl:/a/b.pt@1") == ("/a/b.pt", 1.0)
    assert parse_rl_spec("rl:/a@b/c.pt") == ("/a@b/c.pt", None)
    assert parse_rl_spec("rl:/a@b/c.pt@0.25") == ("/a@b/c.pt", 0.25)
    assert parse_rl_spec("rl:/a/b@x.pt@") == ("/a/b@x.pt@", None)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("r7b")
    base = make_tiny_base(str(d / "base.pt"), "ssm")
    corpus = make_tiny_corpus(str(d / "corpus"), 1)
    return d, base, corpus


def test_deploy_edit_scale_checkpoint_roundtrip(tiny):
    from toy_wm.rl.policy import RLPolicy
    d, base, _corpus = tiny
    cfg = dataclasses.replace(
        tiny_cfg(base, str(d / "scale"), "tScale", 0.1, (), 20, 10 ** 6,
                 MIX), deploy_edit_scale=0.5)
    run_tiny(cfg)
    path = os.path.join(cfg.out, "ckpt_final.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["agent_meta"]["deploy_edit_scale"] == 0.5
    assert RLPolicy.from_file(path, "cpu", "test/s", "", None).edit_scale == 0.5
    assert RLPolicy.from_file(path, "cpu", "test/s", "", 0.25).edit_scale == 0.25
    assert RLPolicy.from_file(path, "cpu", "test/s", "", 1.0).edit_scale == 1.0
    del ck["agent_meta"]["deploy_edit_scale"]    # no stored deploy scale
    old = str(d / "old.pt")
    torch.save(ck, old)
    with pytest.raises(KeyError, match="deploy_edit_scale"):
        RLPolicy.from_file(old, "cpu", "test/s", "", None)
    assert RLPolicy.from_file(old, "cpu", "test/s", "", 0.75).edit_scale == 0.75


# ------------------------------------------------------------ option 2

def test_demo_windows_timeout_terminal():
    acts = np.arange(19 * 3, dtype=np.float32).reshape(19, 3)
    wf = demo_windows(acts, 19, False, True)
    assert wf[-1][3] == 0.0 and wf[-1][4] and not wf[-1][5]
    assert not any(x[4] or x[5] for x in wf[:-1])
    ws = demo_windows(acts, 19, True, True)
    assert all(np.array_equal(a[2], b[2]) and a[:2] == b[:2] and a[3:] == b[3:]
               for a, b in zip(ws, demo_windows(acts, 19, True, False)))
    z = torch.zeros(1)
    y = td_target(z, torch.tensor([3]), torch.ones(1), 0.99, torch.tensor([7.0]))
    assert y.item() == 0.0


def test_timeout_terminal_online_and_prior(tiny):
    d, base, corpus = tiny
    off = dataclasses.replace(tiny_cfg(base, str(d / "to0"), "tTO", 0.1, (),
                                       304, 10 ** 6, MIX))
    on = dataclasses.replace(off, out=str(d / "to1"), timeout_terminal=True)
    _s0, h0 = run_tiny(off)
    _s1, h1 = run_tiny(on)
    a0, a1 = h0["online"], h1["online"]
    n_tr = int(np.sum(a0.truncated.view()))
    assert n_tr >= 1
    assert int(np.sum(a1.truncated.view())) == 0
    assert int(np.sum(a1.terminal.view())) == \
        int(np.sum(a0.terminal.view())) + n_tr
    tt = np.where(a1.terminal.view() & (a1.r.view() == 0.0))[0]
    assert len(tt) == n_tr
    # every other stored array is unchanged
    assert np.array_equal(a0.window.view(), a1.window.view())
    assert np.array_equal(a0.r.view(), a1.r.view())
    # episodes.jsonl is unchanged apart from the new key set (same rows)
    r0 = [json.loads(x) for x in open(os.path.join(off.out, "episodes.jsonl"))]
    r1 = [json.loads(x) for x in open(os.path.join(on.out, "episodes.jsonl"))]
    assert r0 == r1 and all(r["recovery"] is False for r in r0)
    # prior data: a FAILED corpus episode's last window is terminal r=0
    fail = str(d / "fail_corpus")
    shutil.copytree(corpus, fail)
    idx = json.load(open(os.path.join(fail, "index.json")))
    for row in idx["episodes"]:
        p = os.path.join(fail, f"{row['episode_id']}.npz")
        with np.load(p, allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}
        meta = json.loads(str(arrs["meta"]))
        meta["success"] = False
        arrs["meta"] = np.array(json.dumps(meta, sort_keys=True))
        np.savez_compressed(p, **arrs)
    bp = h0["base"]
    for flag in (False, True):
        rep = Replay(3, "demo")
        rpt = load_prior(rep, [("f1", fail)], -1, bp, "tP", flag)
        assert rpt["f1"]["failed_episodes_kept"] == 1
        term, trunc, r = rep.terminal.view(), rep.truncated.view(), rep.r.view()
        assert r.sum() == 0.0
        assert bool(term[-1]) is flag and bool(trunc[-1]) is (not flag)
        assert term.sum() == int(flag) and trunc.sum() == int(not flag)
        if flag:
            assert not np.any(rep.draws_n.view()[-1])
        else:
            assert np.any(rep.draws_n.view()[-1])


def test_prior_report_keeps_both_corpora(tiny):
    d, base, corpus = tiny
    from toy_wm.rl.base import BaseProposer, load_base_model
    model, _c, _s = load_base_model(base, "cpu")
    bp = BaseProposer(model, "cpu", 3)
    c2 = make_tiny_corpus(str(d / "corpus2"), 1)
    rep = Replay(3, "demo")
    rpt = load_prior(rep, [("f1", corpus), ("f3", c2), ("f1", c2),
                           ("f1", corpus)], -1, bp, "tR", False)
    assert list(rpt) == ["f1", "f3", "f1#2", "f1#3"]
    assert rpt["f1"]["dir"] == corpus and rpt["f1#2"]["dir"] == c2
    assert rpt["f1#3"]["dir"] == corpus
    assert sum(v["transitions"] for v in rpt.values()) == len(rep)


# ------------------------------------------------------------ option 3

def _is_rec(s):
    return families.is_recovery_scene(s)


def test_recovery_frac_zero_is_todays_scenes():
    from toy_wm.world.scenes2 import demo_scene2
    from toy_wm.world.scenes4 import bind_instruction, demo_scene4
    for i in range(6):
        h = families.committed_suite_hashes()
        a = families.rl_scene("f2", "rl6/f2/z", i, C, 0.0)
        band = families.rl_band("f2", "rl6/f2/z", i)
        assert a == demo_scene2("rl6/f2/z", i, band, C, h)
        o, g = families.rl_cell("rl6/f4/z", i)
        b = families.rl_scene("f4", "rl6/f4/z", i, C, 0.0)
        assert b == bind_instruction(demo_scene4("rl6/f4/z", i, C, h),
                                     o, g, True)
        assert not _is_rec(a) and not _is_rec(b)


def test_recovery_frac_one_and_other_families():
    from toy_wm.world.scenes4 import RecoveryInfeasible, recovery_scene4
    n_rec4 = n_fb = 0
    for i in range(40):
        s4 = families.rl_scene("f4", "rl6/f4/o", i, C, 1.0)
        o, g = families.rl_cell("rl6/f4/o", i)
        try:
            recovery_scene4(f"rl6/f4/o/{i}", o, g, C)
            feasible = True
        except RecoveryInfeasible:
            feasible = False
        assert _is_rec(s4) is feasible
        assert (s4.obj_slot, s4.goal_slot) == (o, g) and s4.marker is True
        n_rec4 += feasible
        n_fb += not feasible
        assert _is_rec(families.rl_scene("f2", "rl6/f2/o", i, C, 1.0))
    assert n_rec4 > 30
    for fam in ("f1", "f3", "tf1", "tf2"):
        for i in range(8):
            a = families.rl_scene(fam, f"rl6/{fam}/o", i, C, 1.0)
            assert a == families.rl_scene(fam, f"rl6/{fam}/o", i, C, 0.0)
            assert not _is_rec(a)
    with pytest.raises(ValueError):
        families.rl_scene("f2", "rl6/f2/o", 0, C, 1.5)


def test_recovery_frac_share_and_determinism():
    for fam in ("f4", "f2"):
        flags = [_is_rec(families.rl_scene(fam, f"rl6/{fam}/q", i, C, 0.25))
                 for i in range(400)]
        assert 0.15 < sum(flags) / 400 < 0.35, (fam, sum(flags))
        a = families.rl_scene(fam, f"rl6/{fam}/q", 7, C, 0.25)
        assert a == families.rl_scene(fam, f"rl6/{fam}/q", 7, C, 0.25)
        from toy_wm.world.scenes4 import scene4_hash
        if fam == "f4":
            assert scene4_hash(a) == scene4_hash(
                families.rl_scene(fam, f"rl6/{fam}/q", 7, C, 0.25))
