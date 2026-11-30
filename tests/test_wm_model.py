"""R9 world model (toy_wm/wm/model.py, dataset.py): the roll,
stop-gradient, masking of invalid points, labels, the batch's inputs
(priv_state never among them), config and checkpoint strictness. The
structured step's own tests are in test_wm_slots.py."""

import dataclasses
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection  # noqa: E402
from toy_wm.data.schema import read_episode  # noqa: E402
from toy_wm.wm.dataset import WMDataset, load_wm_corpus  # noqa: E402
from toy_wm.wm.model import (HORIZON, WMConfig, WorldModel,  # noqa: E402
                             config_from_dict, config_to_dict,
                             load_checkpoint, n_sup_points, save_checkpoint,
                             wm_config)
from toy_wm.wm.slots import LATENT  # noqa: E402
from toy_wm.wm.state import CHUNK, STATE_DIM, UNROLL  # noqa: E402
from toy_wm.world.raster import OBS_PX  # noqa: E402


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("wm_corpus"))
    run_collection("demos", "", 4, "test_wm_model_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   None, None, None, None)
    return out


@pytest.fixture(scope="module")
def ds(corpus):
    return load_wm_corpus([corpus], "cpu")[0]


def _model(seed):
    torch.manual_seed(seed)
    return WorldModel(wm_config())


def _batch(ds, idx, m):
    return ds.batch(idx, m.cfg.sup_every)


def _loud(m):
    """Make the step non-trivial (its residual is small at init)."""
    with torch.no_grad():
        for q in m.rounds.parameters():
            q.mul_(1.5)
    return m


def test_pinned_config():
    c = wm_config()
    assert (c.variant, c.pred_step, c.pred_hidden, c.pred_layers,
            c.sup_every, c.readout_hidden) == ("slots", 1, 256, 2, 8, 64)
    assert c.chunk == CHUNK and c.unroll == UNROLL
    assert n_sup_points(c) == HORIZON // CHUNK == UNROLL


def test_batch_and_roll_shapes(ds):
    m = _model(0)
    npt = n_sup_points(m.cfg)
    b = _batch(ds, torch.arange(3), m)
    assert b["inputs"]["obs_t"].shape == (3, npt + 1, 3, OBS_PX, OBS_PX)
    assert b["inputs"]["actions"].shape == (3, HORIZON, 3)
    assert b["valid"].shape == (3, npt)
    z = torch.randn(3, LATENT, generator=torch.Generator().manual_seed(0))
    acts = b["inputs"]["actions"]
    assert m.rollout(z, acts).shape == (3, UNROLL, LATENT)
    assert m.rollout(z, acts[:, :2 * CHUNK]).shape == (3, 2, LATENT)
    with pytest.raises(ValueError):
        m.predict(z, acts[:, :CHUNK - 1])
    with pytest.raises(ValueError):
        m.rollout(z, acts[:, :CHUNK + 1])
    with pytest.raises(ValueError):            # a batch of another spacing
        m.loss(ds.batch(torch.arange(3), 4))


def test_rollout_is_repeated_predict_is_eight_single_steps():
    """rollout = predict chunk by chunk; predict = 8 single steps, the k-th
    fed executed action k; the order of the actions matters."""
    m = _loud(_model(1))
    g = torch.Generator().manual_seed(1)
    z = torch.randn(2, LATENT, generator=g)
    acts = torch.rand(2, HORIZON, 3, generator=g) * 2 - 1
    roll = m.rollout(z, acts)
    assert bool(torch.isfinite(roll).all())
    zz = zs = z
    for j in range(UNROLL):
        zz = m.predict(zz, acts[:, j * CHUNK:(j + 1) * CHUNK])
        for k in range(CHUNK):
            zs = m.step_once(zs, acts[:, j * CHUNK + k:j * CHUNK + k + 1])
        assert torch.allclose(roll[:, j], zz, atol=1e-6)
        assert torch.allclose(roll[:, j], zs, atol=1e-6)
    pts = m.roll_points(z, acts, 4)
    assert torch.allclose(pts[:, 1::2], roll, atol=1e-6)
    assert not torch.allclose(m.predict(z, acts[:, :CHUNK].flip(1)),
                              roll[:, 0], atol=1e-4)


def test_forecast_targets_are_stop_gradient(ds):
    """Gradients of the two forecast terms reach the frame at t (the roll's
    start) but never the later frames (the target branch); the read-out
    term does reach them."""
    m = _model(2)
    full = torch.nonzero(ds.anchor_free == HORIZON).flatten()[:2]
    b = _batch(ds, full, m)
    assert bool((b["valid"] == 1).all())
    for k in ("obs_t", "obs_tm1"):
        b["inputs"][k] = b["inputs"][k].clone().requires_grad_(True)
    _, parts = m.loss(b)
    (parts["forecast"] + parts["latent"]).backward()
    for k in ("obs_t", "obs_tm1"):
        g = b["inputs"][k].grad
        assert float(g[:, 0].abs().sum()) > 0
        assert float(g[:, 1:].abs().sum()) == 0.0
    # the read-out term, by contrast, does reach the later frames
    for k in ("obs_t", "obs_tm1"):
        b["inputs"][k].grad = None
    _, parts = m.loss(b)
    parts["read"].backward()
    assert float(b["inputs"]["obs_t"].grad[:, 1:].abs().sum()) > 0


def test_invalid_points_do_not_change_loss(ds):
    m = _model(3)
    d, npt = m.cfg.sup_every, n_sup_points(m.cfg)
    jd = torch.clamp(ds.anchor_free // d, max=npt)
    j_min = CHUNK // d                 # every anchor has t + CHUNK valid
    assert int(jd.min()) == j_min
    idx = torch.cat([torch.nonzero(jd == j).flatten()[:1]
                     for j in range(j_min, npt + 1)])
    assert idx.numel() == npt - j_min + 1
    b = _batch(ds, idx, m)
    v = b["valid"]
    assert v.tolist() == [[1] * j + [0] * (npt - j)
                          for j in range(j_min, npt + 1)]
    ref, rp = m.loss(b)
    g = torch.Generator().manual_seed(5)
    bad = {"inputs": {k: t.clone() for k, t in b["inputs"].items()},
           "labels": {k: t.clone() for k, t in b["labels"].items()},
           "valid": v}
    inval = v == 0                                        # [B, U]
    for k in ("obs_t", "obs_tm1", "proprio"):
        t = bad["inputs"][k]
        noise = torch.rand(t.shape, generator=g)
        t[:, 1:][inval] = noise[:, 1:][inval]
    for k in ("state", "state_mask"):
        t = bad["labels"][k]
        t[:, 1:][inval] = torch.rand(t[:, 1:][inval].shape, generator=g)
    a_inval = inval.repeat_interleave(d, dim=1)           # [B, 32]
    acts = bad["inputs"]["actions"]
    acts[a_inval] = torch.rand(acts[a_inval].shape, generator=g)
    # the dataset already zero-pads invalid actions and repeats the last
    # valid frame
    assert float(b["inputs"]["actions"][a_inval].abs().sum()) == 0.0
    j_last = v.sum(1).long()
    for i in range(len(idx)):
        for j in range(int(j_last[i]) + 1, npt + 1):
            assert torch.equal(b["inputs"]["obs_t"][i, j],
                               b["inputs"]["obs_t"][i, j_last[i]])
    out, op = m.loss(bad)
    assert torch.allclose(out, ref, rtol=1e-6, atol=1e-7)
    for k in rp:
        assert torch.allclose(op[k], rp[k], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("every", [CHUNK, CHUNK // 2])
def test_labels_from_state_targets_at_the_right_frames(corpus, ds, every):
    """Hand-checked: anchor (episode 0, t = 3); label of point j is object
    (x, z) / 32 - 1 of frame 3 + every*j at its colour's slot, effector
    from proprio, latched flag; absent colours masked. every = 4 is a
    denser spacing: frames 3, 7, 11, ..., 35."""
    import json
    with open(os.path.join(corpus, "index.json")) as f:
        ep_id = json.load(f)["episodes"][0]["episode_id"]
    arrays, meta = read_episode(os.path.join(corpus, f"{ep_id}.npz"))
    T = meta["T"]
    assert T >= 3 + HORIZON            # the fixture episode is long enough
    a = int(torch.nonzero((ds.anchor_ep == 0) & (ds.anchor_t == 3))[0, 0])
    jv = int(ds.anchor_jvalid[a])
    assert jv == UNROLL and int(ds.anchor_free[a]) == HORIZON
    b = ds.batch(torch.tensor([a]), every)
    want_frames = {8: [3, 11, 19, 27, 35],
                   4: [3, 7, 11, 15, 19, 23, 27, 31, 35]}[every]
    assert b["valid"][0].tolist() == [1.0] * (len(want_frames) - 1)
    ps, pr = arrays["priv_state"], arrays["proprio"]
    cols = [o["color_idx"] for o in meta["scene"]["objects"]]
    assert b["labels"]["state"].shape[1] == len(want_frames)
    for j, fr in enumerate(want_frames):
        lab = b["labels"]["state"][0, j].numpy()
        msk = b["labels"]["state_mask"][0, j].numpy()
        want_mask = np.zeros(STATE_DIM)
        for i, c in enumerate(cols):
            assert lab[2 * c] == pytest.approx(ps[fr, 2 + 5 * i] / 32 - 1)
            assert lab[2 * c + 1] == pytest.approx(
                ps[fr, 2 + 5 * i + 1] / 32 - 1)
            want_mask[2 * c:2 * c + 2] = 1
        assert lab[8] == pytest.approx(pr[fr, 0] / 32 - 1)
        assert lab[9] == pytest.approx(pr[fr, 1] / 32 - 1)
        assert lab[10] == pr[fr, 3]
        want_mask[8:] = 1
        assert msk.tolist() == want_mask.tolist()
        # the frame inputs are of the same frame
        px = torch.from_numpy(arrays["obs"][fr]).float().permute(2, 0, 1) / 255
        assert torch.equal(b["inputs"]["obs_t"][0, j], px)
        pm1 = torch.from_numpy(arrays["obs"][fr - 1]).float().permute(
            2, 0, 1) / 255
        assert torch.equal(b["inputs"]["obs_tm1"][0, j], pm1)
    # actions: steps 3 .. 3 + 32 - 1
    acts = b["inputs"]["actions"][0].numpy()
    assert np.array_equal(acts, arrays["actions"][3:3 + HORIZON])
    # an anchor near the episode end: valid prefix, frames repeat the last
    # valid point, actions zero past it (hand-computed for t = T - 13:
    # free 13 steps -> every 8: 1 point (t+8); every 4: 3 points (t+12))
    t = T - 13
    a = int(torch.nonzero((ds.anchor_ep == 0) & (ds.anchor_t == t))[0, 0])
    assert int(ds.anchor_free[a]) == 13
    b = ds.batch(torch.tensor([a]), every)
    n_ok = {8: 1, 4: 3}[every]
    assert b["valid"][0].tolist() == [1.0] * n_ok + [0.0] * (
        HORIZON // every - n_ok)
    for j in range(HORIZON // every + 1):
        fr = t + every * min(j, n_ok)
        px = torch.from_numpy(arrays["obs"][fr]).float().permute(2, 0, 1) / 255
        assert torch.equal(b["inputs"]["obs_t"][0, j], px)
    acts = b["inputs"]["actions"][0].numpy()
    n = every * n_ok
    assert np.array_equal(acts[:n], arrays["actions"][t:t + n])
    assert not acts[n:].any()
    # anchor t = 0: frame t-1 is frame 0
    a0 = int(torch.nonzero((ds.anchor_ep == 0) & (ds.anchor_t == 0))[0, 0])
    b0 = ds.batch(torch.tensor([a0]), every)
    assert torch.equal(b0["inputs"]["obs_tm1"][0, 0], b0["inputs"]["obs_t"][0, 0])


def test_anchors_and_spacings_agree(corpus, ds):
    """Loading twice gives the same anchors; at the shared offsets a 4-step
    batch carries exactly the 8-step batch's frames, labels and validity."""
    ds2 = load_wm_corpus([corpus], "cpu")[0]
    for k in ("anchor_ep", "anchor_t", "anchor_frame", "anchor_jvalid",
              "anchor_free"):
        assert torch.equal(getattr(ds, k), getattr(ds2, k))
    # the anchor rule: at least 8 free steps (no anchor in the last 7)
    assert int(ds.anchor_free.min()) == CHUNK
    idx = ds.draw(16, torch.Generator().manual_seed(1234))
    b8, b4 = ds.batch(idx, 8), ds.batch(idx, 4)
    assert b8["valid"][:, 0].all()
    assert torch.equal(b4["valid"][:, 1::2], b8["valid"])
    v8 = torch.cat([torch.ones(16, 1), b8["valid"]], 1).bool()
    for grp, k in (("inputs", "obs_t"), ("inputs", "obs_tm1"),
                   ("inputs", "proprio"), ("labels", "state"),
                   ("labels", "state_mask")):
        assert torch.equal(b4[grp][k][:, ::2][v8], b8[grp][k][v8])
    a8 = b8["valid"].repeat_interleave(8, 1).bool()
    assert torch.equal(b4["inputs"]["actions"][a8],
                       b8["inputs"]["actions"][a8])


def test_no_priv_state_input(ds):
    b = ds.batch(torch.arange(2), CHUNK)
    assert set(b) == {"inputs", "labels", "valid"}
    assert set(b["inputs"]) == {"obs_t", "obs_tm1", "proprio", "actions"}
    assert set(b["labels"]) == {"state", "state_mask", "ped"}
    names = [f.name for f in dataclasses.fields(WMDataset)]
    assert not any("priv" in n for n in names + list(b["inputs"]))


def test_config_and_checkpoint_are_strict(tmp_path, ds):
    m = _model(6).eval()
    path = str(tmp_path / "ckpt.pt")
    meta = {"step": 7, "seed": 0, "corpora": ["x@3"], "corpus_report": {}}
    save_checkpoint(path, m, meta)
    m2, ck = load_checkpoint(path, "cpu")
    assert ck["step"] == 7 and ck["corpora"] == ["x@3"] and ck["seed"] == 0
    assert m2.cfg == wm_config() and ck["config"]["variant"] == "slots"
    b = _batch(ds, torch.arange(2), m)
    with torch.no_grad():
        assert torch.equal(m.loss(b)[0], m2.loss(b)[0])
    with pytest.raises(ValueError, match="lacks"):
        save_checkpoint(path, m, {"step": 1})
    with pytest.raises(ValueError, match="shadows"):
        save_checkpoint(path, m, {**meta, "kind": "x"})
    d = config_to_dict(wm_config())
    assert config_from_dict(d) == wm_config()
    with pytest.raises(TypeError):
        config_from_dict({**d, "extra": 1})
    with pytest.raises(TypeError):
        config_from_dict({k: v for k, v in d.items() if k != "chunk"})
    for bad in ({**d, "pred_hidden": 512}, {**d, "sup_every": 4},
                {**d, "pred_step": 8}, {**d, "cond_dim": 64},
                {**d, "variant": "step_wide"}, {**d, "obs_px": 64}):
        with pytest.raises(ValueError, match="pinned"):
            config_from_dict(bad)
        with pytest.raises(ValueError, match="pinned"):
            WorldModel(WMConfig(**bad))
    # a checkpoint with a doctored config, another kind or a missing
    # weight is refused
    state = dict(ck["model_state"])
    state.pop(next(iter(state)))
    for name, bad, err in (
            ("cfg", {**ck, "config": {**d, "extra": 1}}, TypeError),
            ("kind", {**ck, "kind": "dp"}, ValueError),
            ("state", {**ck, "model_state": state}, RuntimeError)):
        p = str(tmp_path / f"{name}.pt")
        torch.save(bad, p)
        with pytest.raises(err):
            load_checkpoint(p, "cpu")
