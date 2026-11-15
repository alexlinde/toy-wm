"""Chunk labels after an in-chunk disturbance (burst / shake) are not
supervised and never reach the network: sup[t0, k] needs no disturbed step
in [t0, t0+k-1]; cut labels repeat the last legitimate action; tail
padding stays supervised; DPHead.loss actually reads the mask."""

import json

import numpy as np

import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection
from toy_wm.data.rollout import PerturbSpec, ShakeSpec
from toy_wm.data.schema import read_episode
from toy_wm.train.dataset import (_episode_samples, disturbed_steps,
                                  load_corpus)
from toy_wm.world.raster import OBS_PX
from toy_wm.world.scenes4 import PAIR_LABELS

T, H = 30, 16
BURST = {"start": 5, "length": 4, "dir": 0, "dx": 0.8, "dz": 0.0,
         "grip": False}
META = {"perturb": {"schedule": [BURST], "spec": {}},
        "shake": {"schedule": [{"t": 12, "impulses": [[4.0, 4.0]]}],
                  "spec": {}}}


def _arrays(T):
    return {"actions": np.zeros((T, 3), np.float32),
            "obs": np.zeros((T + 1, 2, 2, 3), np.uint8),
            "proprio": np.zeros((T, 4), np.float32)}


def _row(n_true):
    r = np.zeros(H, dtype=bool)
    r[:n_true] = True
    return r


def test_disturbed_steps():
    d = disturbed_steps(META, T)
    assert list(np.flatnonzero(d)) == [5, 6, 7, 8, 12]


def test_exact_sup_rows():
    sup = _episode_samples(_arrays(T), H, META)[5]
    # first disturbed step d >= t0 -> positions 0..d-t0 stay supervised
    expect = {0: _row(6),    # d=5
              4: _row(2),    # d=5
              5: _row(1),    # d=5
              8: _row(1),    # d=8
              9: _row(4),    # d=12
              12: _row(1),   # d=12
              13: _row(16)}  # nothing disturbed ahead
    for t0, row in expect.items():
        np.testing.assert_array_equal(sup[t0], row, err_msg=f"t0={t0}")
    nm = _episode_samples(_arrays(T), H, META)[6]
    dist = disturbed_steps(META, T)
    brute = sum(1 for t0 in range(T) for k in range(1, min(H, T - t0))
                if dist[t0:t0 + k].any())
    assert nm == brute > 0
    # tail padding is supervised: the last sample is all True
    assert sup[T - 1].all()


def test_driver_phase_and_undisturbed_unchanged():
    drv = {k: dict(v, phase="driver") for k, v in META.items()}
    assert not disturbed_steps(drv, T).any()
    ref = np.ones((T, H), dtype=bool)
    for meta in ({}, drv, {"perturb": {"schedule": [], "spec": {}}}):
        out = _episode_samples(_arrays(T), H, meta)
        np.testing.assert_array_equal(out[5], ref)
        assert out[6] == 0


def test_bad_schedule_fails_loudly():
    for bad in ({"perturb": {"schedule": [{"start": 1}]}},
                {"shake": {"schedule": [{"x": 1}]}},
                {"perturb": {"spec": {}}},
                {"shake": {"schedule": [], "phase": "other"}}):
        try:
            disturbed_steps(bad, T)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_end_to_end_report_count(tmp_path):
    out = str(tmp_path / "c")
    tile_bands = [lab for lab in PAIR_LABELS if not lab.endswith("-ped")]
    run_collection("demos", "", 5, "test/mask", tile_bands,
                   "teacher:push_v1", 0.0, out, "", "commanded", PerturbSpec(bursts=2, length=4, motion=0.8,
                                   grip_prob=0.5, window=20),
                   None, ShakeSpec(count=2, speed=16.0, window=20))
    with open(out + "/index.json") as f:
        rows = json.load(f)["episodes"]
    kept = [r for r in rows if r["success"]]
    assert len(kept) >= 3
    expect = 0
    for r in kept:
        arr, meta = read_episode(f"{out}/{r['episode_id']}.npz")
        n = arr["actions"].shape[0]
        bursts = meta["perturb"]["schedule"]
        shakes = {e["t"] for e in meta["shake"]["schedule"]}
        dist = [any(b["start"] <= t < b["start"] + b["length"]
                    for b in bursts) or t in shakes for t in range(n)]
        for t0 in range(n):
            for k in range(1, min(H, n - t0)):
                if any(dist[t0:t0 + k]):
                    expect += 1
    assert expect > 0
    train, val, rep = load_corpus([(0, out)], H, 1, "cpu")
    assert rep["chunk_disturbance_masked"] == {out: expect}
    n_cut = int((~train.sup).sum()) + int((~val.sup).sum())
    assert n_cut >= expect      # real positions, plus any cut tail padding


# ------------------------------------------------- the mask reaches the loss

def _head():
    from toy_wm.train.heads.dp import DPHead
    torch.manual_seed(0)
    return DPHead(3, H, 32, 100, 5, 16)


def _head_batch(B=6):
    g = torch.Generator().manual_seed(1)
    cond = torch.randn(B, 32, generator=g)
    chunks = torch.rand(B, H, 3, generator=g) * 2 - 1
    sup = torch.ones(B, H, dtype=torch.bool)
    sup[1, 4:] = False
    sup[3, 9:] = False
    return cond, chunks, sup


def _loss(head, cond, chunks, sup):
    return head.loss(cond, chunks, sup, torch.Generator().manual_seed(7))


def test_head_loss_reads_mask():
    head = _head()
    cond, chunks, sup = _head_batch()
    full = _loss(head, cond, chunks, torch.ones_like(sup))
    part = _loss(head, cond, chunks, sup)
    assert float(full.detach()) != float(part.detach())


def test_head_gradient_zero_at_masked_positions():
    head = _head()
    cond, chunks, sup = _head_batch()
    cap = {}

    def hook(_m, _i, out):
        out.retain_grad()
        cap["out"] = out
    head.net.register_forward_hook(hook)
    _loss(head, cond, chunks, sup).backward()
    g = cap["out"].grad                                  # [B, 3, H]
    masked = ~sup[:, None, :].expand_as(g)
    assert masked.any() and (g[masked] == 0).all()
    assert (g[~masked] != 0).any()


def _disturbed_arrays(actions, T=30):
    rng = np.random.default_rng(0)
    return {"actions": actions.astype(np.float32),
            "obs": rng.integers(0, 255, (T + 1, OBS_PX, OBS_PX, 3),
                                dtype=np.uint8),
            "proprio": np.zeros((T, 4), np.float32)}


def test_post_cut_actions_do_not_leak_into_chunks():
    rng = np.random.default_rng(3)
    a1 = rng.uniform(-1, 1, (T, 3))
    a2 = a1.copy()
    a2[6:] = rng.uniform(-1, 1, (T - 6, 3))   # differ after the burst starts
    o1 = _episode_samples(_disturbed_arrays(a1), H, META)
    o2 = _episode_samples(_disturbed_arrays(a2), H, META)
    # chunks starting at t0 <= 5 span the burst start d=5: labels 0..5-t0
    # (steps t0..5) are legitimate and identical; everything after is cut
    for t0 in range(0, 6):
        np.testing.assert_array_equal(o1[4][t0], o2[4][t0])
        np.testing.assert_array_equal(o1[5][t0], o2[5][t0])
        assert not o1[5][t0, 5 - t0 + 1]
        np.testing.assert_array_equal(
            o1[4][t0, 5 - t0 + 1:], np.tile(a1[5].astype(np.float32), (H - (5 - t0 + 1), 1)))


def test_model_loss_reads_mask():
    from toy_wm.train.dataset import AUX_DIM_GROUND, AUX_DIM_INSTR
    from toy_wm.train.model import PolicyModel, config_for
    torch.manual_seed(0)
    m = PolicyModel(config_for(H, "joint"))
    ar = _disturbed_arrays(np.random.default_rng(4).uniform(-1, 1, (T, 3)))
    obs, ft, ftm1, prop, ch, sup, _ = _episode_samples(ar, H, META)
    assert not sup.all()
    n = 8
    idx = np.arange(n)
    batch = {"obs_t": torch.from_numpy(obs[ft[idx]]).permute(0, 3, 1, 2).float() / 255,
             "obs_tm1": torch.from_numpy(obs[ftm1[idx]]).permute(0, 3, 1, 2).float() / 255,
             "proprio": torch.from_numpy(prop[idx]),
             "chunks": torch.from_numpy(ch[idx]),
             "sup": torch.from_numpy(sup[idx]),
             "instr": torch.tensor([[0, 0]] * n),
             # aux targets all absent: the aux terms are zero
             "aux_instr": torch.zeros(n, AUX_DIM_INSTR),
             "aux_ground": torch.zeros(n, AUX_DIM_GROUND)}
    assert not batch["sup"].all()
    masked = m.loss(batch, torch.Generator().manual_seed(1))
    batch["sup"] = torch.ones_like(batch["sup"])
    full = m.loss(batch, torch.Generator().manual_seed(1))
    assert float(masked.detach()) != float(full.detach())
