"""Instruction conditioning (ModelConfig.instr = filmg): instr_ids /
aux targets, FiLM behaviour, strict config load, the pre-v4
checkpoint refusal, and a commanded corpus -> train -> checkpoint -> collect
round-trip."""

import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import (_POLICY_SCENE, any_scene_from_dict,  # noqa: E402
                                 collect_scene, make_policy, run_collection,
                                 scene_dict_of)
from toy_wm.train.dataset import (ALT_INSTRUCTIONS, NULL_INSTR,  # noqa: E402
                                  alt_instr_tables,
                                  aux_targets_ground, aux_targets_instr,
                                  frame_object_labels, instr_ids,
                                  load_corpus, object_x_frames)
from toy_wm.train.model import (INSTR_EMB, PolicyModel, config_for,  # noqa: E402
                                config_from_dict, config_to_dict)
from toy_wm.train.policy import CheckpointPolicy  # noqa: E402
from toy_wm.world.constants import CONSTANTS as C  # noqa: E402
from toy_wm.world.raster import OBS_PX  # noqa: E402
from toy_wm.world.scenes4 import (DEST_PED, INSTRUCTIONS4,  # noqa: E402
                                  INSTRUCTIONS4_STACK, bind_instruction,
                                  generate_scene4, scene4_to_dict,
                                  stack_legal)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# the deployed R7c Phase 0b checkpoint (filmg, ssm_aux, 64 px, world v3);
# runs/ is not in git, so this one skips when the file is absent.
P0B_CKPT = os.path.join(REPO, "runs/r7c/p0b/filmg_j_s0/ckpt_285000.pt")


@pytest.mark.skipif(not os.path.exists(P0B_CKPT), reason="P0b ckpt absent")
def test_pre_v4_deployed_checkpoint_refused():
    with pytest.raises(ValueError, match="predates world v4"):
        CheckpointPolicy.from_file(P0B_CKPT, "cpu", "x",
                                   np.array([0, 0], dtype=np.int64))


def test_config_instr_key():
    cfg = config_for(16)
    assert config_to_dict(cfg)["instr"] == "filmg"
    assert config_from_dict(config_to_dict(cfg)) == cfg
    d = config_to_dict(cfg)
    with pytest.raises(TypeError):         # a missing instr key is refused
        config_from_dict({k: v for k, v in d.items() if k != "instr"})
    for dead in ("none", "late", "early", "film"):
        with pytest.raises(ValueError):
            config_from_dict({**d, "instr": dead})
    with pytest.raises(TypeError):         # still strict otherwise
        config_from_dict({**d, "stage_token": False})
    assert d["obs_px"] == OBS_PX
    with pytest.raises(ValueError, match="predates world v4"):
        config_from_dict({k: v for k, v in d.items() if k != "obs_px"})
    with pytest.raises(ValueError, match="made for 64 px"):
        config_from_dict({**d, "obs_px": 64})


# ------------------------------------------------------------ instr_ids

def _f4(o, g):
    return scene4_to_dict(bind_instruction(
        generate_scene4("test/instr/f4", C), o, g))


# a hand-built v5 scene: slot 0 = blue block, slot 1 = pink ball; tile_a
# is brown, tile_b yellow
HAND = {"scene_id": "hand", "seed_path": "hand",
        "objects": [{"shape": "block", "color_idx": 2, "x0": 16.0},
                    {"shape": "ball", "color_idx": 3, "x0": 48.0}],
        "tile_xa": 8.0, "tile_xb": 40.0, "tile_colors": [3, 0],
        "ped_x": 56.0, "obj_slot": 1, "goal_slot": "tile_a"}


def test_instr_ids_hand_built():
    """[object colour id, destination id]: objects 0-3 (+ NULL 4),
    destinations = tile colour 0-3, pedestal 4 or stack 5 (+ NULL 6)."""
    assert NULL_INSTR == (4, 6)
    want = {(0, "tile_a"): [2, 3], (0, "tile_b"): [2, 0], (0, "ped"): [2, 4],
            (1, "tile_a"): [3, 3], (1, "tile_b"): [3, 0], (1, "ped"): [3, 4]}
    assert set(want) == set(INSTRUCTIONS4)
    for (o, g), ids in want.items():
        out = instr_ids({**HAND, "obj_slot": o, "goal_slot": g})
        assert out.dtype == np.int64 and out.shape == (2,)
        assert out.tolist() == ids


def test_instr_ids_follow_scene_colours():
    s = generate_scene4("test/instr/f4", C)
    for o, g in INSTRUCTIONS4:
        t = bind_instruction(s, o, g)
        assert tuple(instr_ids(scene4_to_dict(t)).tolist()) == t.pair


def test_instr_ids_unbound_scene_raises():
    s = generate_scene4("test/instr/f4u", C)               # unbound F4
    with pytest.raises(ValueError, match="no instruction"):
        instr_ids(scene_dict_of(s))


def test_instr_ids_malformed_raises():
    good = _f4(0, "ped")
    for bad in ({k: v for k, v in good.items() if k != "objects"},
                {k: v for k, v in good.items() if k != "goal_slot"},
                {k: v for k, v in good.items() if k != "obj_slot"},
                {**good, "obj_slot": 2}, {**good, "obj_slot": True},
                {**good, "goal_slot": "floor"}, "not a dict",
                {**good, "tile_colors": [1, 1]},
                {**good, "tile_colors": [0, 4]},
                {**good, "objects": [{**o, "color_idx": 0}
                                     for o in good["objects"]]}):
        with pytest.raises(ValueError):
            instr_ids(bad)


def test_aux_targets_instr_values():
    """22-d per colour: 4 object colours x (present, xn, is_block), 4 tile
    colours x (present, xn), pedestal (present, xn); absent = zeros."""
    want = np.zeros(22, np.float32)
    want[6:9] = [1, -0.5, 1]                 # blue block at x 16
    want[9:12] = [1, 0.5, 0]                 # pink ball at x 48
    want[12:14] = [1, 0.25]                  # yellow tile (tile_b) at 40
    want[18:20] = [1, -0.75]                 # brown tile (tile_a) at 8
    want[20:22] = [1, 0.75]                  # pedestal at 56
    np.testing.assert_allclose(aux_targets_instr(HAND), want)
    # instruction-independent
    np.testing.assert_array_equal(aux_targets_instr(HAND), aux_targets_instr(
        {**HAND, "obj_slot": 0, "goal_slot": "ped"}))
    with pytest.raises(ValueError):
        aux_targets_instr({"ped_x": 3.0})
    with pytest.raises(ValueError):           # repeated tile colour
        aux_targets_instr({**HAND, "tile_colors": [3, 3]})
    with pytest.raises(KeyError):             # no tile colours
        aux_targets_instr({k: v for k, v in HAND.items()
                           if k != "tile_colors"})


# ------------------------------------------------------------------ film

def _batch(n, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[0, 0], [1, 4], [2, 1], [3, 3]]
                       * ((n + 3) // 4))[:n]
    return {"obs_t": torch.rand(n, 3, OBS_PX, OBS_PX, generator=g),
            "obs_tm1": torch.rand(n, 3, OBS_PX, OBS_PX, generator=g),
            "proprio": torch.rand(n, 4, generator=g) * 2 - 1,
            "chunks": torch.rand(n, 16, 3, generator=g) * 2 - 1,
            "sup": torch.ones(n, 16, dtype=torch.bool),
            "aux_instr": torch.from_numpy(np.tile(aux_targets_instr(
                _f4(0, "ped")), (n, 1))),
            "instr": ids}


def test_instr_loss_backprops_and_none_raises():
    torch.manual_seed(0)
    m = PolicyModel(config_for(16))
    assert m.aux_head[2].out_features == 25
    b = _batch(4, 1)
    b["aux_ground"] = torch.zeros(4, 3)
    loss = m.loss(b, torch.Generator().manual_seed(2))
    assert torch.isfinite(loss)
    loss.backward()
    emb = m.instr_enc.obj_emb.weight.grad
    assert emb is not None and float(emb.abs().sum()) > 0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters()
               if p.grad is not None)
    with pytest.raises(ValueError, match="requires instruction ids"):
        m.sample_chunk(b["obs_t"], b["obs_tm1"], b["proprio"], None,
                       torch.Generator())
    with pytest.raises(ValueError, match="requires instruction ids"):
        m.loss({**b, "instr": None}, torch.Generator())


def test_film_trunk_blind_at_init_then_instruction_dependent():
    torch.manual_seed(0)
    film = PolicyModel(config_for(16)).eval()
    b = _batch(4, 3)

    def cond(ids):
        with torch.no_grad():
            return film.encode(b["obs_t"][:1], b["obs_tm1"][:1],
                               b["proprio"][:1], ids)
    i1 = torch.tensor([[0, 0]])
    i2 = torch.tensor([[1, 4]])
    assert torch.equal(cond(i1)["cond"], cond(i2)["cond"])  # zero-init FiLM
    # the head's cond carries the instruction regardless
    h = [cond(i)["head_cond"] for i in (i1, i2)]
    assert h[0].shape[-1] == 128 + 64 and not torch.equal(h[0], h[1])
    with torch.no_grad():
        film.trunk.film_obj[2].weight.normal_(0, 0.1)
        film.trunk.film_dest[2].weight.normal_(0, 0.1)
    assert not torch.allclose(cond(i1)["cond"], cond(i2)["cond"])


# ------------------------------------------------------------ round trip

@pytest.fixture(scope="module")
def instr_corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("instr_corpus"))
    run_collection("demos", "", 3, "test/instr_corpus",
                   ["all"], "teacher:auto4_v2",
                   0.0, out, "", "commanded", None, None, None, None)
    return out


def test_corpus_carries_instr(instr_corpus):
    train_ds, val_ds, _ = load_corpus([(0, instr_corpus)], 16, 1,
                                      "cpu")
    b = train_ds.batch(torch.arange(train_ds.n_samples))
    assert b["instr"].dtype == torch.int64 and b["instr"].shape[1] == 2
    with open(os.path.join(instr_corpus, "index.json")) as f:
        rows = json.load(f)["episodes"]
    from toy_wm.data.schema import read_episode
    ids = [tuple(instr_ids(read_episode(os.path.join(
        instr_corpus, f"{r['episode_id']}.npz"))[1]["scene"]).tolist())
        for r in rows]
    assert {tuple(r) for r in b["instr"].tolist()} == set(ids[:2])
    assert b["aux_instr"].shape[1] == 22 and b["aux_ground"].shape[1] == 3
    assert val_ds.instr.tolist() == [list(ids[2])] * val_ds.n_samples


def test_train_save_reload_rollout(instr_corpus, tmp_path, monkeypatch):
    from toy_wm.train import train as train_mod
    monkeypatch.setattr(train_mod, "eval_model_bundle",
                        lambda *args: {"suite": "stub", "successes": 0,
                                       "n": 0})
    out = str(tmp_path / "t")
    argv = ["train.py", "--demos", f"0:{instr_corpus}",
            "--steps", "30", "--batch", "4", "--seed", "0", "--lr", "1e-4",
            "--device", "cpu", "--out", out, "--dev-suite",
            os.path.join(REPO, "suites", "suite_f5_dev_small_v1.json"),
            "--val-episodes", "1", "--warmup", "5", "--horizon", "16"]
    monkeypatch.setattr(sys, "argv", argv)
    train_mod.main()
    path = os.path.join(out, "ckpt_000030.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["config"]["instr"] == "filmg"
    assert ck["config"]["obs_px"] == OBS_PX
    rows = [json.loads(ln) for ln in open(os.path.join(out, "log.jsonl"))]
    assert rows[0]["run"]["config"]["instr"] == "filmg"

    with open(os.path.join(REPO, "suites", "suite_f5_heldout_v1.json")) as f:
        rec = json.load(f)["scenes"][0]
    scene = any_scene_from_dict(rec["scene"])
    pol = CheckpointPolicy.from_file(path, "cpu", scene.seed_path,
                                     instr_ids(rec["scene"]))
    assert pol.instr.tolist() == [instr_ids(rec["scene"]).tolist()]
    with pytest.raises(ValueError, match="needs the scene's instruction"):
        CheckpointPolicy.from_file(path, "cpu", "x", None)
    # the collect --mode suite path (make_policy reads the bound scene)
    os.makedirs(tmp_path / "ev")
    ep, sh, res = collect_scene(scene, f"ckpt:{path}", 0.0,
                                str(tmp_path / "ev"), False, "cpu", None,
                                None, None, None)
    assert res.T > 0 and sh == rec["scene_hash"]
    # an instruction model on a scene with no instruction fails loudly
    monkeypatch.setitem(_POLICY_SCENE, "scene",
                        generate_scene4("test/instr/f4x", C))
    with pytest.raises(ValueError, match="no instruction"):
        make_policy(f"ckpt:{path}", "x", "cpu")
    monkeypatch.delitem(_POLICY_SCENE, "scene")
    with pytest.raises(ValueError, match="needs the scene's instruction"):
        make_policy(f"ckpt:{path}", "x", "cpu")


def test_aux_targets_ground_single_and_two_pair_refused():
    from toy_wm.train.dataset import aux_targets_ground
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.scenes4 import (bind_instruction, bind_instructions2,
                                      generate_scene4, scene4_to_dict)
    base = generate_scene4("test/ground/0", CONSTANTS)
    n = lambda x: x / 32.0 - 1.0
    one = aux_targets_ground(scene4_to_dict(
        bind_instruction(base, 1, "tile_a")))
    assert one.tolist() == pytest.approx(
        [1.0, n(base.objects[1].x0), n(base.tile_xa)])
    assert aux_targets_ground(HAND).tolist() == pytest.approx(
        [1.0, 0.5, -0.75])
    with pytest.raises(ValueError, match="one instruction"):
        aux_targets_ground(scene4_to_dict(
            bind_instructions2(base, ((0, "ped"), (1, "tile_a")))))


def test_trainer_refuses_two_instruction_corpus(tmp_path):
    """The policy is single-instruction: a commanded2 corpus fails loudly
    at load."""
    out = str(tmp_path / "x2")
    run_collection("demos", "", 3, "test/instr_x2", ["all"],
                   "teacher:auto4x2_v2", 0.0, out, "", "commanded2",
                   None, None, None, None)
    with pytest.raises(ValueError, match="one instruction"):
        load_corpus([(0, out)], 16, 1, "cpu")


def test_filmg_loss_uses_grounded_targets():
    from toy_wm.train.dataset import AUX_DIM_GROUND, AUX_DIM_INSTR
    cfg = config_for(16)
    m = PolicyModel(cfg)
    assert m.aux_head[-1].out_features == AUX_DIM_INSTR + AUX_DIM_GROUND
    g = torch.Generator().manual_seed(0)
    B = 4
    batch = {"obs_t": torch.rand(B, 3, OBS_PX, OBS_PX),
             "obs_tm1": torch.rand(B, 3, OBS_PX, OBS_PX),
             "proprio": torch.rand(B, 4), "chunks": torch.rand(B, 16, 3),
             "sup": torch.ones(B, 16, dtype=torch.bool),
             "aux_instr": torch.zeros(B, AUX_DIM_INSTR),
             "aux_ground": torch.zeros(B, AUX_DIM_GROUND),
             "instr": torch.tensor([[0, 0]] * B)}
    a = m.loss(batch, torch.Generator().manual_seed(1))
    batch["aux_ground"] = torch.tensor([[1.0, 0.9, -0.9]] * B)
    b = m.loss(batch, torch.Generator().manual_seed(1))
    assert float(b) > float(a)          # the grounded term is live
    b.backward()


def test_film_generators_are_additive_and_both_get_gradient():
    torch.manual_seed(0)
    m = PolicyModel(config_for(16)).eval()
    tr = m.trunk
    keys = {k for k in m.state_dict() if k.startswith("trunk.film")}
    assert {k.split(".")[1] for k in keys} == {"film_obj", "film_dest"}
    assert m.state_dict()["trunk.film_obj.0.weight"].shape == \
        (128, INSTR_EMB)
    assert m.state_dict()["trunk.film_dest.0.weight"].shape == \
        (128, INSTR_EMB)
    # zero-init last layers: identity modulation for any instruction
    ids = torch.tensor([[0, 0], [2, DEST_PED]])
    with torch.no_grad():
        assert float(tr.film_params(m.instr_enc(ids)).abs().max()) == 0.0
        tr.film_obj[2].weight.normal_(0, 0.1)
        tr.film_dest[2].weight.normal_(0, 0.1)
        h = INSTR_EMB
        a = m.instr_enc(torch.tensor([[0, DEST_PED]]))
        b = m.instr_enc(torch.tensor([[2, DEST_PED]]))   # object differs
        for v in (a, b):
            assert torch.allclose(tr.film_params(v), tr.film_obj(v[:, :h])
                                  + tr.film_dest(v[:, h:]))
        # changing only the object id leaves the destination term alone
        assert torch.equal(tr.film_dest(a[:, h:]), tr.film_dest(b[:, h:]))
        assert not torch.allclose(tr.film_obj(a[:, :h]),
                                  tr.film_obj(b[:, :h]))
    # gradient reaches both generators (first layers too, once the last
    # layers are non-zero)
    m.train()
    bb = _batch(4, 5)
    bb["aux_ground"] = torch.zeros(4, 3)
    loss = m.loss(bb, torch.Generator().manual_seed(0))
    loss.backward()
    for g in ("film_obj", "film_dest"):
        for layer in (0, 2):
            w = getattr(tr, g)[layer].weight
            assert w.grad is not None and float(w.grad.abs().sum()) > 0


# ------------------------------------------- R8 #38 grounding co-training

def test_alt_instr_tables_match_the_real_binder():
    for sp in ("test/alt/0", "test/alt/1", "test/alt/2"):
        sc = generate_scene4(sp, C)
        own = scene4_to_dict(bind_instruction(sc, 1, "ped"))
        ids, gr, legal = alt_instr_tables(own)
        assert ids.dtype == np.int64 and ids.shape == (8, 2)
        assert gr.dtype == np.float32 and gr.shape == (8, 3)
        assert legal.dtype == bool and legal.shape == (8,)
        assert legal[:6].all()
        for k, (o, g) in enumerate(INSTRUCTIONS4):
            d = scene4_to_dict(bind_instruction(sc, o, g))
            assert ids[k].tolist() == instr_ids(d).tolist()
            assert np.array_equal(gr[k], aux_targets_ground(d))
        for k, (o, g) in enumerate(INSTRUCTIONS4_STACK, start=6):
            assert bool(legal[k]) == stack_legal(sc, o)
            if legal[k]:
                d = scene4_to_dict(bind_instruction(sc, o, g))
                assert ids[k].tolist() == instr_ids(d).tolist()
                assert np.array_equal(gr[k], aux_targets_ground(d))
            else:
                assert tuple(ids[k]) == NULL_INSTR and not gr[k].any()
        assert len({tuple(r) for r in ids[legal].tolist()}) == legal.sum()
        k_own = INSTRUCTIONS4.index((1, "ped"))
        assert ids[k_own].tolist() == instr_ids(own).tolist()
        assert np.array_equal(gr[k_own], aux_targets_ground(own))


def test_frame_object_labels_per_frame_x():
    sc = generate_scene4("test/alt/0", C)
    for slot, goal in ((0, "ped"), (1, "tile_a")):
        d = scene4_to_dict(bind_instruction(sc, slot, goal))
        T = 5
        x = np.zeros((T, 2), dtype=np.float32)
        x[:, 0] = np.linspace(3.0, 20.0, T)        # object 0 moves
        x[:, 1] = 11.0                             # object 1 does not
        ai, ag, ali, alg, alL = frame_object_labels(d, x)
        assert ai.shape == (T, 22) and ag.shape == (T, 3)
        assert ali.shape == (T, 8, 2) and alg.shape == (T, 8, 3)
        assert alL.shape == (8,)
        xn = x / 32.0 - 1.0
        oc = [o["color_idx"] for o in d["objects"]]
        static_i = aux_targets_instr(d)
        static_g = aux_targets_ground(d)
        st_ids, st_gr, st_l = alt_instr_tables(d)
        assert np.array_equal(alL, st_l)
        obj_cols = {3 * c + 1 for c in oc}
        for t in range(T):
            for i, c in enumerate(oc):
                assert ai[t, 3 * c + 1] == xn[t, i]
            for j in range(22):
                if j not in obj_cols:
                    assert ai[t, j] == static_i[j]
            assert ag[t, 1] == xn[t, slot]
            assert ag[t, 0] == static_g[0] and ag[t, 2] == static_g[2]
            assert np.array_equal(ali[t], st_ids)
            for k, (o, g) in enumerate(ALT_INSTRUCTIONS):
                if not alL[k]:
                    assert np.array_equal(alg[t, k], st_gr[k])
                    continue
                assert alg[t, k, 1] == xn[t, o]
                assert alg[t, k, 0] == st_gr[k, 0]
                if g == "obj":      # the base is the OTHER object, per frame
                    assert alg[t, k, 2] == xn[t, 1 - o]
                else:
                    assert alg[t, k, 2] == st_gr[k, 2]


def test_object_x_frames_reads_and_refuses():
    ps = np.arange(4 * 12, dtype=np.float32).reshape(4, 12)
    x = object_x_frames({"priv_state": ps}, 2, 3)
    assert x.dtype == np.float32 and x.shape == (3, 2)
    assert np.array_equal(x, ps[:3][:, [2, 7]])
    with pytest.raises(ValueError, match="priv_state"):
        object_x_frames({}, 2, 3)
    with pytest.raises(ValueError, match="shape"):
        object_x_frames({"priv_state": ps[:, :11]}, 2, 3)
    with pytest.raises(ValueError, match="rows"):
        object_x_frames({"priv_state": ps}, 2, 5)


def test_alt_tables_in_dataset_own_row_matches(instr_corpus):
    train_ds, _, _ = load_corpus([(0, instr_corpus)], 16, 1, "cpu")
    assert train_ds.alt_instr.shape == (train_ds.n_samples, 8, 2)
    assert train_ds.alt_ground.shape == (train_ds.n_samples, 8, 3)
    assert train_ds.alt_legal.shape == (train_ds.n_samples, 8)
    assert train_ds.alt_legal[:, :6].all()
    own = (train_ds.alt_instr == train_ds.instr[:, None, :]).all(-1)
    own &= train_ds.alt_legal
    assert own.any(-1).all()
    k = own.int().argmax(-1)
    ar = torch.arange(train_ds.n_samples)
    assert torch.equal(train_ds.alt_ground[ar, k], train_ds.aux_ground)
    b = train_ds.batch(torch.arange(3))
    assert b["alt_instr"].shape == (3, 8, 2) and b["alt_ground"].shape == (3, 8, 3)
    assert b["alt_legal"].shape == (3, 8)


def test_corpus_object_x_labels_are_per_frame(instr_corpus):
    from toy_wm.data.schema import read_episode
    train_ds, _, _ = load_corpus([(0, instr_corpus)], 16, 1, "cpu")
    with open(os.path.join(instr_corpus, "index.json")) as f:
        rows = json.load(f)["episodes"]
    # train episodes are the first two rows (the third is validation)
    pos, moved = 0, False
    for r in rows[:2]:
        arrays, meta = read_episode(os.path.join(
            instr_corpus, f"{r['episode_id']}.npz"))
        T = arrays["actions"].shape[0]
        seg = train_ds.aux_ground[pos:pos + T, 1]
        assert seg[0].item() == pytest.approx(
            float(aux_targets_ground(meta["scene"])[1]), abs=1e-6)
        moved = moved or bool((seg != seg[0]).any())
        pos += T
    assert moved
    assert pos == train_ds.n_samples


def test_cotrain_ground_loss_gradients():
    torch.manual_seed(0)
    m = PolicyModel(config_for(16))
    with torch.no_grad():
        m.trunk.film_obj[2].weight.normal_(0, 0.1)
        m.trunk.film_dest[2].weight.normal_(0, 0.1)
    B = 4
    loss = m.cotrain_ground_loss(
        torch.rand(B, 3, OBS_PX, OBS_PX), torch.rand(B, 3, OBS_PX, OBS_PX),
        torch.rand(B, 4), torch.tensor([[0, 1], [1, DEST_PED], [2, 3], [3, 0]]),
        torch.tensor([[1.0, 0.5, -0.5]] * B))
    assert torch.isfinite(loss)
    loss.backward()
    for name, prm in m.named_parameters():
        has = prm.grad is not None and float(prm.grad.abs().sum()) > 0
        if name.startswith("head."):
            assert not has, name
    for pre in ("trunk.film_obj", "trunk.film_dest", "instr_enc", "aux_head"):
        assert any(prm.grad is not None and float(prm.grad.abs().sum()) > 0
                   for n, prm in m.named_parameters() if n.startswith(pre)), pre
