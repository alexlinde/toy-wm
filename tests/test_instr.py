"""Instruction conditioning (ModelConfig.instr film | filmg): instr_ids /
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
from toy_wm.train.dataset import (NULL_INSTR, aux_targets_instr,  # noqa: E402
                                  instr_ids, load_corpus)
from toy_wm.train.model import (PolicyModel, config_for,  # noqa: E402
                                config_from_dict, config_to_dict)
from toy_wm.train.policy import CheckpointPolicy  # noqa: E402
from toy_wm.world.constants import CONSTANTS as C  # noqa: E402
from toy_wm.world.raster import OBS_PX  # noqa: E402
from toy_wm.world.scenes4 import (INSTRUCTIONS4, bind_instruction,  # noqa: E402
                                  generate_scene4, scene4_to_dict)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# the deployed R7c Phase 0b checkpoint (filmg, ssm_aux, 64 px, world v3);
# runs/ is not in git, so this one skips when the file is absent.
P0B_CKPT = os.path.join(REPO, "runs/r7c/p0b/filmg_j_s0/ckpt_285000.pt")


@pytest.mark.skipif(not os.path.exists(P0B_CKPT), reason="P0b ckpt absent")
def test_pre_v4_deployed_checkpoint_refused():
    with pytest.raises(ValueError, match="predates world v4"):
        CheckpointPolicy.from_file(P0B_CKPT, "cpu", "x", "ddim10", "",
                                   np.array([0, 0], dtype=np.int64),
                                   8, 1)


def test_config_instr_key():
    for mode in ("film", "filmg"):
        cfg = config_for("dp", 16, "ssm_aux", mode)
        assert config_to_dict(cfg)["instr"] == mode
        assert config_from_dict(config_to_dict(cfg)) == cfg
    d = config_to_dict(config_for("dp", 16, "ssm", "film"))
    with pytest.raises(TypeError):         # a missing instr key is refused
        config_from_dict({k: v for k, v in d.items() if k != "instr"})
    for dead in ("none", "late", "early"):
        with pytest.raises(ValueError):
            config_from_dict({**d, "instr": dead})
        with pytest.raises(ValueError):
            config_for("dp", 16, "ssm", dead)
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
    destinations = tile colour 0-3 or pedestal 4 (+ NULL 5)."""
    assert NULL_INSTR == (4, 5)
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


@pytest.mark.parametrize("mode", ["film", "filmg"])
def test_instr_loss_backprops_and_none_raises(mode):
    torch.manual_seed(0)
    m = PolicyModel(config_for("dp", 16, "ssm_aux", mode))
    assert m.aux_head[2].out_features == (22 if mode == "film" else 25)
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
                       torch.Generator(), "ddim10")
    with pytest.raises(ValueError, match="requires instruction ids"):
        m.loss({**b, "instr": None}, torch.Generator())


def test_film_trunk_blind_at_init_then_instruction_dependent():
    torch.manual_seed(0)
    film = PolicyModel(config_for("dp", 16, "ssm_aux", "film")).eval()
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
        film.trunk.film[2].weight.normal_(0, 0.1)
    assert not torch.allclose(cond(i1)["cond"], cond(i2)["cond"])


# ------------------------------------------------------------ round trip

@pytest.fixture(scope="module")
def instr_corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("instr_corpus"))
    run_collection("demos", "", 3, "test/instr_corpus",
                   ["all"], "teacher:auto4_v2",
                   0.0, out, "", "commanded", "ddpm100", "", 8, 1, None, None,
                   None)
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


@pytest.mark.parametrize("mode", ["film", "filmg"])
def test_train_save_reload_rollout(mode, instr_corpus, tmp_path,
                                   monkeypatch):
    from toy_wm.train import train as train_mod
    monkeypatch.setattr(train_mod, "eval_model_bundle",
                        lambda *args: {"suite": "stub", "successes": 0,
                                       "n": 0})
    out = str(tmp_path / mode)
    argv = ["train.py", "--arm", "dp", "--demos", f"0:{instr_corpus}",
            "--steps", "30", "--batch", "4", "--seed", "0", "--lr", "1e-4",
            "--device", "cpu", "--out", out, "--dev-suite",
            os.path.join(REPO, "suites", "suite_f5_dev_small_v1.json"),
            "--val-episodes", "1", "--warmup", "5", "--horizon", "16",
            "--trunk", "ssm_aux", "--instr", mode]
    monkeypatch.setattr(sys, "argv", argv)
    train_mod.main()
    path = os.path.join(out, "ckpt_000030.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["config"]["instr"] == mode
    assert ck["config"]["obs_px"] == OBS_PX
    rows = [json.loads(ln) for ln in open(os.path.join(out, "log.jsonl"))]
    assert rows[0]["run"]["config"]["instr"] == mode

    with open(os.path.join(REPO, "suites", "suite_f5_heldout_v1.json")) as f:
        rec = json.load(f)["scenes"][0]
    scene = any_scene_from_dict(rec["scene"])
    pol = CheckpointPolicy.from_file(path, "cpu", scene.seed_path, "ddim10",
                                     "", instr_ids(rec["scene"]), 8, 1)
    assert pol.instr.tolist() == [instr_ids(rec["scene"]).tolist()]
    with pytest.raises(ValueError, match="needs the scene's instruction"):
        CheckpointPolicy.from_file(path, "cpu", "x", "ddim10", "", None, 8, 1)
    # the collect --mode suite path (make_policy reads the bound scene)
    monkeypatch.setitem(_POLICY_SCENE, "sampler", "ddim10")
    monkeypatch.setitem(_POLICY_SCENE, "noise_salt", "")
    monkeypatch.setitem(_POLICY_SCENE, "exec_horizon", 8)
    monkeypatch.setitem(_POLICY_SCENE, "coherent_k", 1)
    os.makedirs(tmp_path / "ev")
    ep, sh, res = collect_scene(scene, f"ckpt:{path}", 0.0,
                                str(tmp_path / "ev"), False, "cpu", None,
                                None, None)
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
                   "ddpm100", "", 8, 1, None, None, None)
    with pytest.raises(ValueError, match="one instruction"):
        load_corpus([(0, out)], 16, 1, "cpu")


def test_filmg_loss_uses_grounded_targets():
    from toy_wm.train.dataset import AUX_DIM_GROUND, AUX_DIM_INSTR
    cfg = config_for("dp", 16, "ssm_aux", "filmg")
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
