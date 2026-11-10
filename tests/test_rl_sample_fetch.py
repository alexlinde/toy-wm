"""R6/R7 learner batch fetch: the device-resident replay mirror
(replay.fetch_batch) is BIT-IDENTICAL to the pre-2026-11-10 host path
(replay.batch_reference): same sampled indices (same generator draws in the
same order), same batch tensors at every critic/actor step, same learned
state. Tiny chunk sizes force the multi-chunk + regrouping + incremental
mirror-growth paths that full-size runs hit only past 65k rows."""

import copy
import dataclasses
import os

import numpy as np
import pytest
import torch

from rl_helpers import make_tiny_base, make_tiny_corpus, run_tiny, tiny_cfg
from toy_wm.rl import replay as R
from toy_wm.rl.learner import Learner, cache_anchor_targets
from toy_wm.rl.nets import Agent
from toy_wm.rl.trainer import Timers


def synth(M: int, N: int, seed: int) -> dict:
    g = np.random.default_rng(seed)
    px = lambda: g.integers(0, 256, (M, 64, 64, 3), dtype=np.uint8)  # noqa
    term = g.random(M) < 0.3
    return {"obs_t": px(), "obs_tm1": px(), "obs_n": px(), "obs_nm1": px(),
            "prop_t": g.uniform(0, 64, (M, 4)).astype(np.float32),
            "prop_n": g.uniform(0, 64, (M, 4)).astype(np.float32),
            "window": g.uniform(-1, 1, (M, 8, 3)).astype(np.float32),
            "r": term.astype(np.float32), "k": g.integers(1, 9, M),
            "terminal": term, "truncated": np.zeros(M, bool),
            "draws_t": g.uniform(-1, 1, (M, N, 8, 3)).astype(np.float32),
            "draws_n": g.uniform(-1, 1, (M, N, 8, 3)).astype(np.float32),
            "family": np.arange(M) % 3, "replan": np.zeros(M, np.int64),
            "episode": np.arange(M)}


def assert_same_batch(a: dict, b: dict) -> None:
    assert list(a) == list(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, k
        assert torch.equal(a[k], b[k]), k


def reference_sample(self, online, demo):
    """Learner.sample as it was before the device mirror (verbatim logic)."""
    def current(n):
        has_on = online is not None and len(online) > 0
        has_demo = demo is not None and len(demo) > 0
        if has_on and has_demo:
            h = n // 2
            b_on = R.batch_reference(online, online.sample_idx(n - h, self.gen),
                                     self.device)
            b_d = R.batch_reference(demo, demo.sample_idx(h, self.gen),
                                    self.device)
            return R.cat_batches(b_on, b_d)
        src = online if has_on else demo
        return R.batch_reference(src, src.sample_idx(n, self.gen), self.device)
    if self.memory is None:
        return current(self.batch), self.batch
    n_mem = self.batch // 2
    n_cur = self.batch - n_mem
    b_cur = current(n_cur)
    b_mem = R.batch_reference(self.memory,
                              self.memory.sample_idx(n_mem, self.gen),
                              self.device)
    return R.cat_batches(b_cur, b_mem), n_cur


def use_reference(mp) -> None:
    mp.setattr(Learner, "sample", reference_sample)
    mp.setattr(R.Replay, "batch",
               lambda self, idx, device: R.batch_reference(self, idx, device))


def record(mp, rec: dict) -> None:
    """Capture every critic/actor minibatch and update-call output."""
    oc, oa, ou = Learner.critic_step, Learner.actor_alpha_step, \
        Learner.update_call

    def cs(self, b):
        rec["critic"].append({k: v.clone() for k, v in b.items()})
        return oc(self, b)

    def aa(self, b):
        rec["actor"].append({k: v.clone() for k, v in b.items()})
        return oa(self, b)

    def uc(self, online, demo):
        out = ou(self, online, demo)
        rec["upd"].append(dict(out))
        return out

    mp.setattr(Learner, "critic_step", cs)
    mp.setattr(Learner, "actor_alpha_step", aa)
    mp.setattr(Learner, "update_call", uc)


def assert_same_records(r1: dict, r2: dict) -> None:
    assert r1["upd"] == r2["upd"] and len(r1["upd"]) > 0
    assert len(r1["critic"]) == len(r2["critic"]) > 0
    assert len(r1["actor"]) == len(r2["actor"]) > 0
    for a, b in zip(r1["critic"] + r1["actor"], r2["critic"] + r2["actor"]):
        assert_same_batch(a, b)


def assert_same_state(m1: torch.nn.Module, m2: torch.nn.Module) -> None:
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert s1.keys() == s2.keys()
    for k in s1:
        assert torch.equal(s1[k], s2[k]), k


def test_fetch_multichunk_growth_and_parts(monkeypatch):
    monkeypatch.setattr(R, "FRAME_CHUNK_ROWS", 8)
    monkeypatch.setattr(R, "TRANS_CHUNK_ROWS", 4)
    on = R.Replay.from_arrays(synth(10, 3, 0), "online")     # 40 frames
    demo = R.Replay.from_arrays(synth(5, 3, 1), "demo")
    mem = R.Replay.from_arrays(synth(3, 3, 2), "mem")
    g = np.random.default_rng(9)
    idx = g.integers(0, 10, 13)                              # repeats
    assert_same_batch(on.batch(idx, "cpu"), R.batch_reference(on, idx, "cpu"))
    assert len(on._dev["frames"].chunks) == 5 and len(on._dev["trans"].chunks) == 3
    # append (incremental mirror sync, last chunks grow / new chunks open)
    a = synth(7, 3, 3)
    for j in range(7):
        f = [on.add_frame(a[k][j])
             for k in ("obs_t", "obs_tm1", "obs_n", "obs_nm1")]
        on.add(f[0], f[1], a["prop_t"][j], a["window"][j], float(a["r"][j]),
               int(a["k"][j]), bool(a["terminal"][j]), False, f[2], f[3],
               a["prop_n"][j], a["draws_t"][j], a["draws_n"][j], "f2", 0,
               f"x/{j}")
        idx = np.concatenate([g.integers(0, len(on), 5), [len(on) - 1]])
        assert_same_batch(on.batch(idx, "cpu"),
                          R.batch_reference(on, idx, "cpu"))
    assert on._dev["frames"].n == on.frames.n and on._dev["trans"].n == len(on)
    # one gather over several replays == cat of per-replay references
    i1, i2, i3 = g.integers(0, 17, 6), g.integers(0, 5, 3), g.integers(0, 3, 4)
    got = R.fetch_batch([(on, i1), (demo, i2), (mem, i3)], "cpu")
    ref = R.cat_batches(R.cat_batches(R.batch_reference(on, i1, "cpu"),
                                      R.batch_reference(demo, i2, "cpu")),
                        R.batch_reference(mem, i3, "cpu"))
    assert_same_batch(got, ref)
    with pytest.raises(ValueError, match="mirrored on"):
        on.batch(i1, "meta")


def test_learner_carry_updates_identical(monkeypatch):
    """Carry mode exercises every fetch: online+demo+memory critic batches,
    the actor slice, the anchor memory batch and the cached anchor
    targets."""
    monkeypatch.setattr(R, "FRAME_CHUNK_ROWS", 16)
    monkeypatch.setattr(R, "TRANS_CHUNK_ROWS", 4)
    torch.manual_seed(7)
    agent0 = Agent(32, 128, 4, 16, 2, 0.1, 0.01)
    arrays = (synth(9, 3, 4), synth(6, 3, 5), synth(5, 3, 6))
    recs, finals = [], []
    for ref in (True, False):
        with monkeypatch.context() as mp:
            if ref:
                use_reference(mp)
            rec = {"critic": [], "actor": [], "upd": []}
            record(mp, rec)
            on, demo, mem = (R.Replay.from_arrays(a, n) for a, n in
                             zip(arrays, ("online", "demo", "mem")))
            ag = copy.deepcopy(agent0)
            tg = cache_anchor_targets(ag, mem, "cpu", 2, 0.1)
            L = Learner(ag, "cpu", 3e-4, 8, 2, 0.99, 5e-3, -12.0,
                        torch.Generator().manual_seed(3), 1.0, mem, tg,
                        Timers("cpu", True))
            for _ in range(2):
                L.update_call(on, demo)
            recs.append(rec)
            finals.append((ag, tg, L))
    assert_same_records(*recs)
    (a1, t1, l1), (a2, t2, l2) = finals
    assert torch.equal(t1, t2)
    assert_same_state(a1, a2)
    assert torch.equal(l1.gen.get_state(), l2.gen.get_state())
    o1, o2 = l1.opt_critic.state_dict(), l2.opt_critic.state_dict()
    for k in o1["state"]:
        for kk in o1["state"][k]:
            assert torch.equal(o1["state"][k][kk], o2["state"][k][kk])


def test_tiny_run_identical_old_vs_new_fetch(monkeypatch, tmp_path):
    base = make_tiny_base(str(tmp_path / "base.pt"), "ssm")
    corpus = make_tiny_corpus(str(tmp_path / "corpus"), 1)
    out = []
    for name in ("old", "new"):
        with monkeypatch.context() as mp:
            if name == "old":
                use_reference(mp)
            else:
                mp.setattr(R, "FRAME_CHUNK_ROWS", 8)
                mp.setattr(R, "TRANS_CHUNK_ROWS", 4)
            rec = {"critic": [], "actor": [], "upd": []}
            record(mp, rec)
            cfg = dataclasses.replace(
                tiny_cfg(base, str(tmp_path / name), "tF", 0.1,
                         (("f1", corpus),), 32, 0, "", 1,
                         (("f1", 0.5), ("f3", 0.5))), update_every=2)
            s, h = run_tiny(cfg)
            out.append((s, h, rec))
    (s1, h1, r1), (s2, h2, r2) = out
    assert s1["updates"] >= 2 and s1["critic_steps"] == s2["critic_steps"]
    assert_same_records(r1, r2)
    assert_same_state(h1["agent"], h2["agent"])
    for k in ("opt_critic", "opt_actor", "opt_alpha"):
        st1 = getattr(h1["learner"], k).state_dict()["state"]
        st2 = getattr(h2["learner"], k).state_dict()["state"]
        for p in st1:
            for kk in st1[p]:
                assert torch.equal(st1[p][kk], st2[p][kk]), (k, p, kk)
    assert os.path.isfile(str(tmp_path / "new" / "ckpt_final.pt"))
