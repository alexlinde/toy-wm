"""R9 pixel world model (amendment #28; toy_wm/wm/model.py,
toy_wm/wm/slots.py): shapes and latent layout, presence
masking, the label / input separation, a few optimisation
steps, and the chooser's pixel forecast."""

import dataclasses
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection  # noqa: E402
from toy_wm.wm import chooser as H  # noqa: E402
from toy_wm.wm import slots as SL  # noqa: E402
from toy_wm.wm.dataset import load_wm_corpus  # noqa: E402
from toy_wm.wm.model import (LOSS_PARTS, WorldModel,  # noqa: E402
                             predictor_params, wm_config)
from toy_wm.wm.state import CHUNK, STATE_DIM, UNROLL, norm_pos  # noqa: E402


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("wm_slots_corpus"))
    run_collection("demos", "", 3, "test_wm_slots_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   None, None, None, None)
    return out


@pytest.fixture(scope="module")
def ds(corpus):
    return load_wm_corpus([corpus], "cpu")[0]


def _model(seed):
    torch.manual_seed(seed)
    return WorldModel(wm_config())


def _loud(m):
    """Make the step non-trivial (its residual is small at init)."""
    with torch.no_grad():
        for q in m.rounds.parameters():
            q.mul_(1.5)
    return m


def test_build_and_sizes():
    m = _model(0)
    assert SL.LATENT == 391 and SL.N_ENT == 6 and SL.TOK == 64
    assert len(m.rounds) == SL.ROUNDS == 2
    lin = [q for q in m.ent_head if isinstance(q, torch.nn.Linear)]
    assert [q.in_features for q in lin] + [lin[-1].out_features] == \
        [128, 256, 6 * 64 + 4 + 1]
    edge = [q for q in m.rounds[0].edge if isinstance(q, torch.nn.Linear)]
    node = [q for q in m.rounds[0].node if isinstance(q, torch.nn.Linear)]
    assert [q.in_features for q in edge] + [edge[-1].out_features] == \
        [128, 256, 256, 128]
    assert [q.in_features for q in node] + [node[-1].out_features] == \
        [64 + 128 + 3, 256, 256, 64]
    assert predictor_params(m) == sum(q.numel()
                                      for q in m.rounds.parameters())
    assert m.loss_parts == LOSS_PARTS
    # the FiLM generators are frozen and zero
    for gen in (m.trunk.film_obj, m.trunk.film_dest):
        assert all(not q.requires_grad for q in gen.parameters())
        assert float(gen[2].weight.abs().sum()) == 0.0


def test_shapes_and_latent_layout(ds):
    m = _model(1)
    b = ds.batch(torch.arange(3), CHUNK)
    inp = b["inputs"]
    z, logits, ped = m.encode_parts(inp["obs_t"][:, 0], inp["obs_tm1"][:, 0],
                                    inp["proprio"][:, 0])
    assert z.shape == (3, SL.LATENT) and logits.shape == (3, 4) \
        and ped.shape == (3, 1)
    pres = z[:, 6 * 64:6 * 64 + 6]
    assert torch.equal(pres[:, 0], torch.ones(3))
    assert torch.equal(pres[:, 5], torch.ones(3))
    assert torch.equal(pres[:, 1:5], torch.sigmoid(logits))
    assert torch.equal(z[:, -1:], ped)
    assert torch.equal(m.encode(inp["obs_t"][:, 0], inp["obs_tm1"][:, 0],
                                inp["proprio"][:, 0]), z)
    assert m.readout(z).shape == (3, STATE_DIM)
    assert m.predict(z, inp["actions"][:, :CHUNK]).shape == (3, SL.LATENT)
    roll = m.rollout(z, inp["actions"])
    assert roll.shape == (3, UNROLL, SL.LATENT)
    # a step leaves presence and pedestal x unchanged
    assert torch.equal(roll[:, :, -SL.SIDE:],
                       z[:, None, -SL.SIDE:].expand(-1, UNROLL, -1))
    with pytest.raises(ValueError):
        m.rollout(z, inp["actions"][:, :CHUNK + 1])
    with pytest.raises(ValueError):
        m.step_once(z, inp["actions"][:, :2])
    with pytest.raises(ValueError):
        m.readout(z[:, :128])
    # encode_raw = encode on the policy's normalisation of stored arrays
    f = ds.anchor_frame[:3]
    zr = m.encode_raw(ds.frames[f], ds.frames[torch.maximum(
        f - 1, ds.anchor_start[:3])], ds.proprio[f])
    assert torch.allclose(zr, z, atol=1e-6)


def test_tokens_are_scaled_by_own_soft_presence(ds):
    """Tokens = raw entity-head tokens x sigmoid(own logit); gripper and
    pedestal x 1. No label enters."""
    m = _model(2)
    b = ds.batch(torch.arange(2), CHUNK)
    inp = b["inputs"]
    cond = m.trunk(inp["obs_t"][:, 0], inp["obs_tm1"][:, 0],
                   inp["proprio"][:, 0],
                   torch.zeros(2, m.cfg.film_dim))["cond"]
    h = m.ent_head(cond)
    raw = h[:, :6 * 64].reshape(2, 6, 64)
    sig = torch.sigmoid(h[:, 6 * 64:6 * 64 + 4])
    z = m.encode(inp["obs_t"][:, 0], inp["obs_tm1"][:, 0],
                 inp["proprio"][:, 0])
    tok = z[:, :6 * 64].reshape(2, 6, 64)
    assert torch.allclose(tok[:, 0], raw[:, 0])
    assert torch.allclose(tok[:, 5], raw[:, 5])
    assert torch.allclose(tok[:, 1:5], raw[:, 1:5] * sig[..., None])


def test_absent_entity_neither_sends_nor_receives():
    """With presence 0 an entity's token stays zero through the step and
    whatever its token holds does not reach the others."""
    m = _loud(_model(3))
    g = torch.Generator().manual_seed(0)
    tok = torch.randn(2, 6, 64, generator=g)
    pres = torch.ones(2, 6)
    pres[:, 2] = 0.0                       # colour slot 1 absent
    ped = torch.randn(2, 1, generator=g)
    z = SL.assemble_latent(tok, pres, ped)
    assert float(z[:, 2 * 64:3 * 64].abs().sum()) == 0.0
    acts = torch.rand(2, 1, 3, generator=g) * 2 - 1
    z1 = m.step_once(z, acts)
    assert float(z1[:, 2 * 64:3 * 64].abs().sum()) == 0.0
    # put garbage in the absent token: the others' update is unchanged
    zg = z.clone()
    zg[:, 2 * 64:3 * 64] = torch.randn(2, 64, generator=g)
    z2 = m.step_once(zg, acts)
    keep = torch.ones(SL.LATENT, dtype=torch.bool)
    keep[2 * 64:3 * 64] = False
    assert torch.allclose(z1[:, keep], z2[:, keep], atol=1e-6)
    # a present entity does change the others
    pres2 = torch.ones(2, 6)
    z3 = m.step_once(SL.assemble_latent(tok, pres2, ped), acts)
    assert not torch.allclose(z3[:, :64], z1[:, :64], atol=1e-4)


def test_permuting_colour_slots_permutes_readout():
    m = _loud(_model(4))
    g = torch.Generator().manual_seed(1)
    tok = torch.randn(2, 6, 64, generator=g)
    pres = torch.ones(2, 6)
    ped = torch.randn(2, 1, generator=g)
    acts = torch.rand(2, 8, 3, generator=g) * 2 - 1
    perm = [0, 3, 1, 4, 2, 5]              # entities: colour order 2, 0, 3, 1
    r = m.readout(m.rollout(SL.assemble_latent(tok, pres, ped), acts))[:, 0]
    rp = m.readout(m.rollout(SL.assemble_latent(tok[:, perm], pres, ped),
                             acts))[:, 0]
    for new_c, old_c in enumerate([2, 0, 3, 1]):
        assert torch.allclose(rp[:, 2 * new_c:2 * new_c + 2],
                              r[:, 2 * old_c:2 * old_c + 2], atol=1e-5)
    assert torch.allclose(rp[:, 8:], r[:, 8:], atol=1e-5)


def test_labels_never_reach_the_model(ds):
    """encode / rollout read inputs only: labels (state, mask, pedestal)
    replaced by garbage change nothing but the label terms; a changed frame
    changes the encoding."""
    m = _loud(_model(5))
    b = ds.batch(torch.arange(4), CHUNK)
    g = torch.Generator().manual_seed(2)
    # (the mask also selects the forecast entries:
    # it is kept here and changed below, where only presence may move)
    bad = {**b, "labels": {
        "state": torch.rand(b["labels"]["state"].shape, generator=g),
        "state_mask": b["labels"]["state_mask"],
        "ped": torch.rand(b["labels"]["ped"].shape, generator=g)}}
    _, p1 = m.loss(b)
    _, p2 = m.loss(bad)
    for k in ("forecast", "latent", "presence"):
        assert torch.equal(p1[k], p2[k])
    for k in ("read", "ped"):
        assert not torch.equal(p1[k], p2[k])
    flip = {**b, "labels": {**b["labels"],
                            "state_mask": 1.0 - b["labels"]["state_mask"]}}
    _, p3 = m.loss(flip)
    assert torch.equal(p1["latent"], p3["latent"])
    assert torch.equal(p1["ped"], p3["ped"])
    assert not torch.equal(p1["presence"], p3["presence"])
    # the dataset with every label array replaced gives the same inputs
    ds_bad = dataclasses.replace(
        ds, state=torch.rand(ds.state.shape, generator=g),
        state_mask=torch.zeros_like(ds.state_mask),
        ped=torch.rand(ds.ped.shape, generator=g))
    b2 = ds_bad.batch(torch.arange(4), CHUNK)
    for k in b["inputs"]:
        assert torch.equal(b["inputs"][k], b2["inputs"][k])
    inp = b["inputs"]
    with torch.no_grad():
        z = m.encode(inp["obs_t"][:, 0], inp["obs_tm1"][:, 0],
                     inp["proprio"][:, 0])
        z2 = m.encode(b2["inputs"]["obs_t"][:, 0], b2["inputs"]["obs_tm1"][:, 0],
                      b2["inputs"]["proprio"][:, 0])
        assert torch.equal(z, z2)
        assert torch.equal(m.rollout(z, inp["actions"]),
                           m.rollout(z2, b2["inputs"]["actions"]))
        f = inp["obs_t"][:, 0].clone()
        f[:, :, 40:60, 40:60] = 1.0 - f[:, :, 40:60, 40:60]
        z3 = m.encode(f, inp["obs_tm1"][:, 0], inp["proprio"][:, 0])
        assert not torch.allclose(z3, z, atol=1e-5)


def test_pedestal_and_presence_labels(corpus, ds):
    """Labels: ped = the scene's ped_x normalised on every frame; presence
    = the colour entries of state_mask (one per scene object)."""
    import json
    from toy_wm.data.schema import read_episode
    with open(os.path.join(corpus, "index.json")) as f:
        rows = json.load(f)["episodes"]
    off = 0
    for r in rows:
        _arr, meta = read_episode(os.path.join(corpus, f"{r['episode_id']}.npz"))
        T = meta["T"]
        sc = meta["scene"]
        want = norm_pos(float(sc["ped_x"]))
        assert torch.allclose(ds.ped[off:off + T + 1],
                              torch.full((T + 1,), want))
        cols = sorted(o["color_idx"] for o in sc["objects"])
        pres = ds.state_mask[off, 0:8:2]
        assert [c for c in range(4) if pres[c] == 1] == cols
        off += T + 1


def test_loss_terms_and_masks(ds):
    m = _model(6)
    full = torch.nonzero(ds.anchor_free == CHUNK).flatten()[:2]
    b = ds.batch(full, CHUNK)                        # one valid point each
    assert b["valid"][:, 0].all() and not b["valid"][:, 1:].any()
    total, parts = m.loss(b)
    assert set(parts) == set(LOSS_PARTS)
    assert torch.allclose(total, parts["read"] + parts["forecast"]
                          + 0.1 * parts["latent"] + parts["presence"]
                          + parts["ped"])
    # invalid points' labels do not count
    lab = {k: v.clone() for k, v in b["labels"].items()}
    lab["ped"][:, 2:] = 5.0
    lab["state_mask"][:, 2:] = 1.0 - lab["state_mask"][:, 2:]
    _, p2 = m.loss({**b, "labels": lab})
    for k in ("presence", "ped"):
        assert torch.allclose(p2[k], parts[k])


def test_a_few_steps_lower_the_loss(ds):
    m = _model(7)
    opt = torch.optim.Adam([q for q in m.parameters() if q.requires_grad],
                           lr=1e-3)
    b = ds.batch(torch.arange(0, ds.n_anchors, max(1, ds.n_anchors // 8))[:8],
                 CHUNK)
    first = None
    for _ in range(30):
        loss, parts = m.loss(b)
        if first is None:
            first = {k: float(v) for k, v in parts.items()}
            first["total"] = float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    loss, parts = m.loss(b)
    assert float(loss) < 0.7 * first["total"]
    for k in ("read", "presence", "ped"):
        assert float(parts[k]) < first[k]


def test_chooser_wm_forecast_is_the_evaluators_roll(ds):
    """The chooser's wm forecast = encode_raw of (frame t, frame t-1,
    proprio) rolled with each binarised plan, read at the instructed
    colour's slot, the effector and the other object's slot (#44)."""
    import types
    assert H.parse_forecast("wm:a/ckpt.pt") == ("wm", "a/ckpt.pt")
    assert H.parse_forecast("sim") == ("sim", None)
    for bad in ("kin", "wm:", "oracle:x.pt"):
        with pytest.raises(SystemExit):
            H.parse_forecast(bad)
    m = _loud(_model(9)).eval()
    f = int(ds.anchor_frame[5])
    frame = ds.frames[f].numpy()
    prev = ds.frames[f - 1].numpy()
    prop = ds.proprio[f].numpy()
    g = np.random.RandomState(0)
    plans = g.uniform(-1, 1, (3, 8, 3)).astype(np.float32)
    scene = types.SimpleNamespace(target_idx=1, objects=[
        types.SimpleNamespace(color_idx=0), types.SimpleNamespace(color_idx=2)])
    pos = H.wm_positions(m, frame, prev, prop, scene, plans, "cpu")
    assert pos.shape == (3, 6)
    with torch.no_grad():
        z = m.encode_raw(torch.from_numpy(frame[None]),
                         torch.from_numpy(prev[None]),
                         torch.from_numpy(prop[None]))
        bp = plans.copy()
        bp[:, :, 2] = (bp[:, :, 2] > 0.5).astype(np.float32)
        r = m.readout(m.rollout(z.expand(3, -1), torch.from_numpy(bp)))[:, -1]
    want = (r[:, [4, 5, 8, 9, 0, 1]].numpy().astype(np.float64) + 1.0) * 32.0
    np.testing.assert_allclose(pos, want, atol=1e-4)
    # the candidates differ (the plan matters)
    assert np.abs(pos[0] - pos[1]).max() > 1e-4
