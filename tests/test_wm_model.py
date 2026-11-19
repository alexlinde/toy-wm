"""R9 world model (toy_wm/wm/model.py, dataset.py): shapes, the roll,
stop-gradient, masking of invalid points, labels, checkpoints, and the
input / label separation (priv_state never an input), for every pinned
predictor variant (R9 amendment #8; `slots` of amendment #28 where the
property is shared, its own tests in test_wm_slots.py)."""

import dataclasses
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection  # noqa: E402
from toy_wm.data.schema import read_episode  # noqa: E402
from toy_wm.wm.dataset import WMDataset, load_wm_corpus  # noqa: E402
from toy_wm.wm.model import (FLAT_VARIANTS, HORIZON, VARIANTS,  # noqa: E402
                             WMConfig, WorldModel, build_model,
                             config_from_dict, config_to_dict,
                             load_checkpoint, n_sup_points, save_checkpoint,
                             wm_config)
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


STEP_VARIANTS = [v for v in FLAT_VARIANTS if v.startswith("step")]
# the pinned table of amendment #8 (variant: in -> hidden ... -> out,
# control steps per application, supervision spacing)
PINNED = {"jump": ([152, 256, 256, 128], 8, 8),
          "jump_wide": ([152, 512, 512, 512, 128], 8, 8),
          "step": ([131, 256, 256, 128], 1, 8),
          "step_wide": ([131, 512, 512, 512, 128], 1, 8),
          "step_dense": ([131, 256, 256, 128], 1, 4)}


def _model(seed, variant):
    torch.manual_seed(seed)
    return build_model(wm_config(variant))


def _batch(ds, idx, m):
    return ds.batch(idx, m.cfg.sup_every)


def test_registry_matches_amendment_8():
    assert set(FLAT_VARIANTS) == set(PINNED) and len(FLAT_VARIANTS) == 5
    assert VARIANTS == FLAT_VARIANTS + ("slots",)
    for v, (dims, step, every) in PINNED.items():
        m = _model(0, v)
        lin = [q for q in m.pred_mlp if isinstance(q, torch.nn.Linear)]
        assert [q.in_features for q in lin] + [lin[-1].out_features] == dims
        assert m.cfg.pred_step == step and m.cfg.sup_every == every
        assert n_sup_points(m.cfg) == HORIZON // every
        assert m.cfg.variant == v and m.cfg.chunk == CHUNK
    with pytest.raises(ValueError, match="unknown"):
        wm_config("step_dense_wide")


@pytest.mark.parametrize("variant", FLAT_VARIANTS)
def test_shapes(ds, variant):
    m = _model(0, variant)
    npt = n_sup_points(m.cfg)
    b = _batch(ds, torch.arange(3), m)
    inp = b["inputs"]
    assert inp["obs_t"].shape == (3, npt + 1, 3, OBS_PX, OBS_PX)
    assert inp["actions"].shape == (3, CHUNK * UNROLL, 3)
    assert b["valid"].shape == (3, npt)
    z = m.encode(inp["obs_t"][:, 0], inp["obs_tm1"][:, 0],
                 inp["proprio"][:, 0])
    assert z.shape == (3, 128)
    assert m.readout(z).shape == (3, STATE_DIM)
    assert m.predict(z, inp["actions"][:, :CHUNK]).shape == (3, 128)
    assert m.rollout(z, inp["actions"]).shape == (3, UNROLL, 128)
    assert m.rollout(z, inp["actions"][:, :2 * CHUNK]).shape == (3, 2, 128)
    assert m.roll_points(z, inp["actions"], m.cfg.sup_every).shape == \
        (3, npt, 128)
    with pytest.raises(ValueError):
        m.predict(z, inp["actions"][:, :CHUNK - 1])
    with pytest.raises(ValueError):
        m.rollout(z, inp["actions"][:, :CHUNK + 1])
    with pytest.raises(ValueError):            # a batch of another spacing
        m.loss(ds.batch(torch.arange(3), 12 - m.cfg.sup_every))
    # encode_raw = encode on the policy's normalisation of stored arrays
    f = ds.anchor_frame[:3]
    zr = m.encode_raw(ds.frames[f], ds.frames[torch.maximum(
        f - 1, ds.anchor_start[:3])], ds.proprio[f])
    assert torch.allclose(zr, z, atol=1e-6)


def _loud(m):
    """Make the predictor non-trivial (its residual is small at init); a
    step variant applies it 8 times per chunk, so it is scaled less."""
    with torch.no_grad():
        for q in m.pred_mlp.parameters():
            q.mul_(5.0 if m.cfg.pred_step == CHUNK else 1.5)
    return m


@pytest.mark.parametrize("variant", FLAT_VARIANTS)
def test_rollout_is_repeated_predict(ds, variant):
    m = _loud(_model(1, variant))
    b = ds.batch(torch.arange(2), CHUNK)
    z = torch.randn(2, 128, generator=torch.Generator().manual_seed(0))
    acts = b["inputs"]["actions"]
    roll = m.rollout(z, acts)
    zz = z
    for j in range(UNROLL):
        zz = m.predict(zz, acts[:, j * CHUNK:(j + 1) * CHUNK])
        assert torch.allclose(roll[:, j], zz, atol=1e-6)
    assert bool(torch.isfinite(roll).all())
    assert not torch.allclose(roll[:, 0], z)
    # the loss roll at the 8-step spacing is the same roll
    assert torch.allclose(m.roll_points(z, acts, CHUNK), roll, atol=1e-6)


@pytest.mark.parametrize("variant", STEP_VARIANTS)
def test_step_predict_is_eight_single_steps(variant):
    """A step variant's predict = 8 applications of the per-step MLP, the
    k-th fed executed action k (hand-made: a hook on the MLP's input)."""
    m = _loud(_model(7, variant))
    g = torch.Generator().manual_seed(1)
    z = torch.randn(3, 128, generator=g)
    acts = torch.rand(3, CHUNK, 3, generator=g) * 2 - 1
    seen = []
    hook = m.pred_mlp[0].register_forward_pre_hook(
        lambda _mod, inp: seen.append(inp[0][:, 128:].clone()))
    out = m.predict(z, acts)
    hook.remove()
    assert len(seen) == CHUNK
    for k in range(CHUNK):
        assert seen[k].shape == (3, 3)
        assert torch.equal(seen[k], acts[:, k])
    zz = z
    for k in range(CHUNK):
        want = zz + m.pred_mlp(torch.cat([zz, acts[:, k]], dim=-1))
        assert torch.equal(m.step_once(zz, acts[:, k:k + 1]), want)
        zz = want
    assert torch.allclose(out, zz, atol=1e-6)
    # the order of the actions matters
    perm = acts[:, torch.tensor([7, 6, 5, 4, 3, 2, 1, 0])]
    assert not torch.allclose(m.predict(z, perm), out, atol=1e-4)
    # step_once takes exactly one action
    with pytest.raises(ValueError):
        m.step_once(z, acts[:, :2])


def test_jump_predict_is_one_application():
    m = _loud(_model(8, "jump_wide"))
    g = torch.Generator().manual_seed(2)
    z = torch.randn(2, 128, generator=g)
    acts = torch.rand(2, CHUNK, 3, generator=g)
    want = z + m.pred_mlp(torch.cat([z, acts.flatten(1)], dim=-1))
    assert torch.equal(m.predict(z, acts), want)
    assert torch.equal(m.step_once(z, acts), want)


def test_step_dense_roll_points():
    """step_dense supervises after 4, 8, ..., 32 steps: roll_points at
    every 4 = the 4-step prefixes of the per-step roll; its odd entries
    are the 8-step rollout."""
    m = _loud(_model(9, "step_dense"))
    g = torch.Generator().manual_seed(3)
    z = torch.randn(2, 128, generator=g)
    acts = torch.rand(2, HORIZON, 3, generator=g) * 2 - 1
    pts = m.roll_points(z, acts, 4)
    assert pts.shape == (2, 8, 128)
    zz, want = z, []
    for s in range(HORIZON):
        zz = m.step_once(zz, acts[:, s:s + 1])
        if (s + 1) % 4 == 0:
            want.append(zz)
    assert torch.allclose(pts, torch.stack(want, 1), atol=1e-6)
    assert torch.allclose(pts[:, 1::2], m.rollout(z, acts), atol=1e-6)
    with pytest.raises(ValueError):        # a jump cannot read every 4
        _model(0, "jump").roll_points(z, acts, 4)


@pytest.mark.parametrize("variant", VARIANTS)
def test_forecast_targets_are_stop_gradient(ds, variant):
    """Gradients of the two forecast terms reach the frame at t (the roll's
    start) but never the later frames (the target branch); the read-out
    term does reach them."""
    m = _model(2, variant)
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


@pytest.mark.parametrize("variant", VARIANTS)
def test_invalid_points_do_not_change_loss(ds, variant):
    m = _model(3, variant)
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
    from proprio, latched flag; absent colours masked. every = 4 is the
    step_dense spacing: frames 3, 7, 11, ..., 35."""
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


def test_same_anchors_and_draws_for_every_variant(corpus, ds):
    """The anchor set is variant-independent (the loader takes no variant)
    and the draw does not depend on the variant: from the same generator
    seed every variant gets the same indices; at the shared offsets the
    4-step batch carries exactly the 8-step batch's frames, labels and
    validity."""
    ds2 = load_wm_corpus([corpus], "cpu")[0]
    for k in ("anchor_ep", "anchor_t", "anchor_frame", "anchor_jvalid",
              "anchor_free"):
        assert torch.equal(getattr(ds, k), getattr(ds2, k))
    # the anchor rule: at least 8 free steps (no anchor in the last 7)
    assert int(ds.anchor_free.min()) == CHUNK
    draws = {}
    for v in VARIANTS:
        g = torch.Generator().manual_seed(1234)
        draws[v] = [ds.draw(16, g) for _ in range(3)]
        cfg = wm_config(v)
        b = ds.batch(draws[v][0], cfg.sup_every)
        assert b["valid"][:, :CHUNK // cfg.sup_every].all()
    for v in VARIANTS:
        assert all(torch.equal(x, y) for x, y in zip(draws[v],
                                                     draws["jump"]))
    idx = draws["jump"][0]
    b8, b4 = ds.batch(idx, 8), ds.batch(idx, 4)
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
    # the model's loss reads labels only for the read-out term: labels
    # replaced by garbage leave the forecast and latent terms unchanged
    m = _model(4, "jump")
    _, p1 = m.loss(b)
    b2 = {**b, "labels": {"state": torch.rand_like(b["labels"]["state"]),
                          "state_mask": b["labels"]["state_mask"],
                          "ped": b["labels"]["ped"]}}
    _, p2 = m.loss(b2)
    assert torch.equal(p1["forecast"], p2["forecast"])
    assert torch.equal(p1["latent"], p2["latent"])
    assert not torch.equal(p1["read"], p2["read"])


@pytest.mark.parametrize("variant", VARIANTS)
def test_film_is_frozen_and_zero(variant):
    m = _model(5, variant)
    for gen in (m.trunk.film_obj, m.trunk.film_dest):
        assert all(not q.requires_grad for q in gen.parameters())
        assert float(gen[2].weight.abs().sum()) == 0.0
        assert float(gen[2].bias.abs().sum()) == 0.0


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoint_roundtrip(tmp_path, ds, variant):
    m = _model(6, variant)
    path = str(tmp_path / "ckpt.pt")
    save_checkpoint(path, m, {"step": 7, "seed": 0, "corpora": ["x@3"],
                              "corpus_report": {}})
    m2, ck = load_checkpoint(path, "cpu")
    assert m2.cfg == wm_config(variant)
    assert ck["config"]["variant"] == variant
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])
    b = _batch(ds, torch.arange(2), m)
    with torch.no_grad():
        assert torch.equal(m.eval().loss(b)[0], m2.loss(b)[0])


def test_checkpoint_predating_the_registry_is_refused(tmp_path):
    """A step-1/1b checkpoint (config without the amendment-#8 fields) does
    not load, with a message saying why; no fallback."""
    path = str(tmp_path / "ckpt.pt")
    save_checkpoint(path, _model(0, "jump"), {
        "step": 1, "seed": 0, "corpora": ["x"], "corpus_report": {}})
    ck = torch.load(path, weights_only=False)
    old = {k: v for k, v in ck["config"].items()
           if k not in ("variant", "pred_step", "pred_layers", "sup_every")}
    p = str(tmp_path / "old.pt")
    torch.save({**ck, "config": old}, p)
    with pytest.raises(ValueError, match="predates .*amendment #8"):
        load_checkpoint(p, "cpu")
    with pytest.raises(TypeError):
        config_from_dict(old)


def test_checkpoint_meta_and_strict_config(tmp_path):
    m = _model(6, "jump")
    path = str(tmp_path / "ckpt.pt")
    meta = {"step": 7, "seed": 0, "corpora": ["x@3"], "corpus_report": {}}
    save_checkpoint(path, m, meta)
    _m2, ck = load_checkpoint(path, "cpu")
    assert ck["step"] == 7 and ck["corpora"] == ["x@3"] and ck["seed"] == 0
    with pytest.raises(ValueError, match="lacks"):
        save_checkpoint(path, m, {"step": 1})
    # strict config
    d = config_to_dict(wm_config("jump"))
    assert config_from_dict(d) == wm_config("jump")
    for v in VARIANTS:
        assert config_from_dict(config_to_dict(wm_config(v))) == wm_config(v)
    with pytest.raises(TypeError):
        config_from_dict({**d, "extra": 1})
    with pytest.raises(TypeError):
        config_from_dict({k: v for k, v in d.items() if k != "chunk"})
    with pytest.raises(ValueError, match="pinned"):
        config_from_dict({**d, "pred_hidden": 512})
    with pytest.raises(ValueError, match="pinned"):
        WorldModel(WMConfig(**{**d, "obs_px": 64}))
    # a combination that is not one of the five (a dense-supervised wide
    # step; a 2-layer 512 step; a per-step jump) is refused
    ds_ = config_to_dict(wm_config("step_dense"))
    sw = config_to_dict(wm_config("step_wide"))
    for bad in ({**ds_, "pred_hidden": 512, "pred_layers": 3},
                {**sw, "pred_layers": 2},
                {**d, "pred_step": 1},
                {**d, "variant": "step"}):
        with pytest.raises(ValueError, match="pinned"):
            config_from_dict(bad)
        with pytest.raises(ValueError, match="pinned"):
            WorldModel(WMConfig(**bad))
    with pytest.raises(ValueError, match="pinned"):
        config_from_dict({**d, "variant": "medium"})
    # a checkpoint with a doctored config or another kind is refused
    ck = torch.load(path, weights_only=False)
    for name, bad, err in (("cfg", {**ck, "config": {**d, "extra": 1}},
                            TypeError),
                           ("kind", {**ck, "kind": "dp"}, ValueError)):
        p = str(tmp_path / f"{name}.pt")
        torch.save(bad, p)
        with pytest.raises(err):
            load_checkpoint(p, "cpu")
