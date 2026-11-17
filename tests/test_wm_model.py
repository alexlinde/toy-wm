"""R9 world model (toy_wm/wm/model.py, dataset.py): shapes, the roll,
stop-gradient, masking of invalid points, labels, checkpoints, and the
input / label separation (priv_state never an input)."""

import dataclasses
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection  # noqa: E402
from toy_wm.data.schema import read_episode  # noqa: E402
from toy_wm.wm.dataset import WMDataset, load_wm_corpus  # noqa: E402
from toy_wm.wm.model import (N_TIMES, WMConfig, WorldModel,  # noqa: E402
                             config_from_dict, config_to_dict,
                             load_checkpoint, save_checkpoint, wm_config)
from toy_wm.wm.state import CHUNK, STATE_DIM, UNROLL  # noqa: E402
from toy_wm.world.raster import OBS_PX  # noqa: E402


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("wm_corpus"))
    run_collection("demos", "", 4, "test_wm_model_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   None, None, None)
    return out


@pytest.fixture(scope="module")
def ds(corpus):
    return load_wm_corpus([corpus], "cpu")[0]


def _model(seed):
    torch.manual_seed(seed)
    return WorldModel(wm_config())


def test_shapes(ds):
    m = _model(0)
    b = ds.batch(torch.arange(3))
    inp = b["inputs"]
    assert inp["obs_t"].shape == (3, N_TIMES, 3, OBS_PX, OBS_PX)
    assert inp["actions"].shape == (3, CHUNK * UNROLL, 3)
    z = m.encode(inp["obs_t"][:, 0], inp["obs_tm1"][:, 0],
                 inp["proprio"][:, 0])
    assert z.shape == (3, 128)
    assert m.readout(z).shape == (3, STATE_DIM)
    assert m.predict(z, inp["actions"][:, :CHUNK]).shape == (3, 128)
    assert m.rollout(z, inp["actions"]).shape == (3, UNROLL, 128)
    assert m.rollout(z, inp["actions"][:, :2 * CHUNK]).shape == (3, 2, 128)
    with pytest.raises(ValueError):
        m.predict(z, inp["actions"][:, :CHUNK - 1])
    with pytest.raises(ValueError):
        m.rollout(z, inp["actions"][:, :CHUNK + 1])
    # encode_raw = encode on the policy's normalisation of stored arrays
    f = ds.anchor_frame[:3]
    zr = m.encode_raw(ds.frames[f], ds.frames[torch.maximum(
        f - 1, ds.anchor_start[:3])], ds.proprio[f])
    assert torch.allclose(zr, z, atol=1e-6)


def test_rollout_is_repeated_predict(ds):
    m = _model(1)
    with torch.no_grad():
        # make the predictor non-trivial (its residual is small at init)
        for q in m.pred_mlp.parameters():
            q.mul_(5.0)
    b = ds.batch(torch.arange(2))
    z = torch.randn(2, 128, generator=torch.Generator().manual_seed(0))
    acts = b["inputs"]["actions"]
    roll = m.rollout(z, acts)
    zz = z
    for j in range(UNROLL):
        zz = m.predict(zz, acts[:, j * CHUNK:(j + 1) * CHUNK])
        assert torch.allclose(roll[:, j], zz, atol=1e-6)
    assert not torch.allclose(roll[:, 0], z)


def test_forecast_targets_are_stop_gradient(ds):
    """Gradients of the two forecast terms reach the frame at t (the roll's
    start) but never the later frames (the target branch); the read-out
    term does reach them."""
    m = _model(2)
    full = torch.nonzero(ds.anchor_jvalid == UNROLL).flatten()[:2]
    b = ds.batch(full)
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
    idx = torch.cat([torch.nonzero(ds.anchor_jvalid == j).flatten()[:1]
                     for j in range(1, UNROLL + 1)])
    assert idx.numel() == UNROLL
    b = ds.batch(idx)
    v = b["valid"]
    assert v.tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0],
                          [1, 1, 1, 1]]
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
    a_inval = inval.repeat_interleave(CHUNK, dim=1)       # [B, 32]
    acts = bad["inputs"]["actions"]
    acts[a_inval] = torch.rand(acts[a_inval].shape, generator=g)
    # the dataset already zero-pads invalid actions and repeats the last
    # valid frame
    assert float(b["inputs"]["actions"][a_inval].abs().sum()) == 0.0
    j_last = v.sum(1).long()
    for i in range(len(idx)):
        for j in range(int(j_last[i]) + 1, N_TIMES):
            assert torch.equal(b["inputs"]["obs_t"][i, j],
                               b["inputs"]["obs_t"][i, j_last[i]])
    out, op = m.loss(bad)
    assert torch.allclose(out, ref, rtol=1e-6, atol=1e-7)
    for k in rp:
        assert torch.allclose(op[k], rp[k], rtol=1e-6, atol=1e-7)


def test_labels_from_state_targets_at_the_right_frames(corpus, ds):
    """Hand-checked: anchor (episode 0, t = 3); label of point j is object
    (x, z) / 32 - 1 of frame 3 + 8j at its colour's slot, effector from
    proprio, latched flag; absent colours masked."""
    import json
    with open(os.path.join(corpus, "index.json")) as f:
        ep_id = json.load(f)["episodes"][0]["episode_id"]
    arrays, meta = read_episode(os.path.join(corpus, f"{ep_id}.npz"))
    T = meta["T"]
    a = int(torch.nonzero((ds.anchor_ep == 0) & (ds.anchor_t == 3))[0, 0])
    jv = int(ds.anchor_jvalid[a])
    assert jv == min(UNROLL, (T - 3) // CHUNK)
    b = ds.batch(torch.tensor([a]))
    ps, pr = arrays["priv_state"], arrays["proprio"]
    cols = [o["color_idx"] for o in meta["scene"]["objects"]]
    for j in range(N_TIMES):
        fr = 3 + CHUNK * min(j, jv)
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
    # actions: steps 3 .. 3 + 8 jv - 1, zero after
    acts = b["inputs"]["actions"][0].numpy()
    n = CHUNK * jv
    assert np.array_equal(acts[:n], arrays["actions"][3:3 + n])
    assert not acts[n:].any()
    # anchor t = 0: frame t-1 is frame 0
    a0 = int(torch.nonzero((ds.anchor_ep == 0) & (ds.anchor_t == 0))[0, 0])
    b0 = ds.batch(torch.tensor([a0]))
    assert torch.equal(b0["inputs"]["obs_tm1"][0, 0], b0["inputs"]["obs_t"][0, 0])


def test_no_priv_state_input(ds):
    b = ds.batch(torch.arange(2))
    assert set(b) == {"inputs", "labels", "valid"}
    assert set(b["inputs"]) == {"obs_t", "obs_tm1", "proprio", "actions"}
    assert set(b["labels"]) == {"state", "state_mask"}
    names = [f.name for f in dataclasses.fields(WMDataset)]
    assert not any("priv" in n for n in names + list(b["inputs"]))
    # the model's loss reads labels only for the read-out term: labels
    # replaced by garbage leave the forecast and latent terms unchanged
    m = _model(4)
    _, p1 = m.loss(b)
    b2 = {**b, "labels": {"state": torch.rand_like(b["labels"]["state"]),
                          "state_mask": b["labels"]["state_mask"]}}
    _, p2 = m.loss(b2)
    assert torch.equal(p1["forecast"], p2["forecast"])
    assert torch.equal(p1["latent"], p2["latent"])
    assert not torch.equal(p1["read"], p2["read"])


def test_film_is_frozen_and_zero():
    m = _model(5)
    for gen in (m.trunk.film_obj, m.trunk.film_dest):
        assert all(not q.requires_grad for q in gen.parameters())
        assert float(gen[2].weight.abs().sum()) == 0.0
        assert float(gen[2].bias.abs().sum()) == 0.0


def test_checkpoint_roundtrip_and_strict_config(tmp_path, ds):
    m = _model(6)
    path = str(tmp_path / "ckpt.pt")
    meta = {"step": 7, "seed": 0, "corpora": ["x@3"], "corpus_report": {}}
    save_checkpoint(path, m, meta)
    m2, ck = load_checkpoint(path, "cpu")
    assert ck["step"] == 7 and ck["corpora"] == ["x@3"] and ck["seed"] == 0
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])
    b = ds.batch(torch.arange(2))
    with torch.no_grad():
        assert torch.equal(m.eval().loss(b)[0], m2.loss(b)[0])
    with pytest.raises(ValueError, match="lacks"):
        save_checkpoint(path, m, {"step": 1})
    # strict config
    d = config_to_dict(wm_config())
    assert config_from_dict(d) == wm_config()
    with pytest.raises(TypeError):
        config_from_dict({**d, "extra": 1})
    with pytest.raises(TypeError):
        config_from_dict({k: v for k, v in d.items() if k != "chunk"})
    with pytest.raises(ValueError, match="pinned"):
        config_from_dict({**d, "pred_hidden": 512})
    with pytest.raises(ValueError, match="pinned"):
        WorldModel(WMConfig(**{**d, "obs_px": 64}))
    # a checkpoint with a doctored config or another kind is refused
    ck = torch.load(path, weights_only=False)
    for name, bad, err in (("cfg", {**ck, "config": {**d, "extra": 1}},
                            TypeError),
                           ("kind", {**ck, "kind": "dp"}, ValueError)):
        p = str(tmp_path / f"{name}.pt")
        torch.save(bad, p)
        with pytest.raises(err):
            load_checkpoint(p, "cpu")
