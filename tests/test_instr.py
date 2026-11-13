"""Instruction tokens (ModelConfig.instr none | late | film, 2026-11-13):
instr_ids / aux_targets_instr, none-mode identity with the pre-instruction
model (pinned before the change), late/film behaviour, and a marker-free
commanded corpus -> train -> checkpoint -> collect round-trip."""

import hashlib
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
from toy_wm.world.scenes import BANDS, generate_scene  # noqa: E402
from toy_wm.world.scenes2 import BANDS2, generate_scene2  # noqa: E402
from toy_wm.world.scenes3 import BANDS3, generate_scene3  # noqa: E402
from toy_wm.world.scenes4 import (INSTRUCTIONS4, bind_instruction,  # noqa: E402
                                  generate_scene4, scene4_to_dict)
from toy_wm.world.scenes6 import generate_scene6  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- none-mode pins, computed on HEAD fdb2f17 BEFORE the instr change ---
# sha256 of json.dumps(sorted(state_dict keys)) per trunk
KEYS_SHA = {
    "ssm": "7c4a91275970224f7dbe91a03866f8ffe0cc7d7fd0c1d9e393ced05588b8dc0e",
    "ssm_aux": "6bab46343988c3c46977bc0aeab652b313cd5a196beb81dc4196acf5cfe92e18",
}
# torch.manual_seed(1234) model; inputs from Generator seed 99; sample
# Generator seed 7 (see _synth_out)
SYNTH_SHA = {
    "ssm/ddim10": "c0b658439f8211d107b58982a299116470f7b2a874c230778032cb8f41c0ecf8",
    "ssm/ddpm100": "15e61943005d74a14b2c01570793074b5d822b6adb9bcfdea650bb1998223a11",
    "ssm_aux/ddim10": "93cb1ef813ed7158ed70c9c7ab0093effb12a433c7e808a79ae02fe5d4e40eec",
    "ssm_aux/ddpm100": "eaa4af0f29940f82cf6ff4d85701eaf2eb534fb999d409c4abfc662b37914d81",
}
# the deployed R3 seed-2 checkpoint (config has no `instr` key); runs/ is
# not in git, so this one skips when the file is absent
R3_CKPT = os.path.join(REPO, "runs/r7b/p1/r3_s2/ckpt_207000.pt")
R3_SHA = {
    "ddim10": "cc31f5181c79328f2d3c7838dc03e739219db399fffe0ff24e3e67c9a3df0fcf",
    "ddpm100": "5aad1934db49196fb2cef84d2f1bbbcc106cca758eec0301c39d2c753a0730a0",
}


def _sha(x: torch.Tensor) -> str:
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


@pytest.mark.parametrize("trunk", ["ssm", "ssm_aux"])
def test_none_mode_identical_to_pre_instr(trunk):
    torch.manual_seed(1234)
    m = PolicyModel(config_for("dp", 16, trunk, "none")).eval()
    keys = sorted(m.state_dict().keys())
    assert hashlib.sha256(json.dumps(keys).encode()).hexdigest() == \
        KEYS_SHA[trunk]
    g = torch.Generator().manual_seed(99)
    obs_t = torch.rand(2, 3, 64, 64, generator=g)
    obs_tm1 = torch.rand(2, 3, 64, 64, generator=g)
    prop = torch.rand(2, 4, generator=g) * 2 - 1
    # (ddpm100 on one trunk only: the 60 s test budget)
    for s in ("ddim10",) + (("ddpm100",) if trunk == "ssm_aux" else ()):
        with torch.no_grad():
            x = m.sample_chunk(obs_t, obs_tm1, prop, None,
                               torch.Generator().manual_seed(7), s)
        assert _sha(x) == SYNTH_SHA[f"{trunk}/{s}"], s
    with pytest.raises(ValueError, match="none"):
        m.sample_chunk(obs_t, obs_tm1, prop,
                       torch.zeros(2, 4, dtype=torch.long),
                       torch.Generator(), "ddim10")


@pytest.mark.skipif(not os.path.exists(R3_CKPT), reason="R3 ckpt absent")
def test_r3_checkpoint_loads_and_samples_identically():
    ck = torch.load(R3_CKPT, map_location="cpu", weights_only=False)
    assert "instr" not in ck["config"]
    cfg = config_from_dict(ck["config"])
    assert cfg.instr == "none"
    m = PolicyModel(cfg)
    m.load_state_dict(ck["ema_state"])
    m.eval()
    g = torch.Generator().manual_seed(1234)
    obs_t = torch.rand(3, 3, 64, 64, generator=g)
    obs_tm1 = torch.rand(3, 3, 64, 64, generator=g)
    prop = torch.rand(3, 4, generator=g)
    for s in ("ddim10",):     # ddpm100 also matched R3_SHA (verified once)
        with torch.no_grad():
            x = m.sample_chunk(obs_t, obs_tm1, prop, None,
                               torch.Generator().manual_seed(42), s)
        assert _sha(x) == R3_SHA[s], s


def test_config_instr_key():
    for mode in ("none", "late", "film"):
        cfg = config_for("dp", 16, "ssm_aux", mode)
        assert config_to_dict(cfg)["instr"] == mode
        assert config_from_dict(config_to_dict(cfg)) == cfg
    d = config_to_dict(config_for("dp", 16, "ssm", "none"))
    del d["instr"]                         # pre-2026-11-13 checkpoints
    assert config_from_dict(d).instr == "none"
    with pytest.raises(ValueError):
        config_from_dict({**d, "instr": "early"})
    with pytest.raises(ValueError):
        config_for("dp", 16, "ssm", "early")
    with pytest.raises(TypeError):         # still strict otherwise
        config_from_dict({**d, "stage_token": False})


# ------------------------------------------------------------ instr_ids

def _f4(o, g):
    return scene4_to_dict(bind_instruction(
        generate_scene4("test/instr/f4", C), o, g, False))


def test_instr_ids_six_instructions():
    want = {(0, "tile_a"): [0, 0], (0, "tile_b"): [0, 1], (0, "ped"): [0, 2],
            (1, "tile_a"): [1, 0], (1, "tile_b"): [1, 1], (1, "ped"): [1, 2]}
    assert set(want) == set(INSTRUCTIONS4)
    for (o, g), ids in want.items():
        out = instr_ids(_f4(o, g))
        assert out.dtype == np.int64 and out.shape == (4,)
        assert out.tolist() == ids + [2, 3]


def test_instr_ids_no_instruction_all_null():
    b1, b2, b3 = next(iter(BANDS)), next(iter(BANDS2)), next(iter(BANDS3))
    scenes = [generate_scene("test/instr/f1", b1, C),
              generate_scene2("test/instr/f2", b2, C),
              generate_scene3("test/instr/f3", b3, C),
              generate_scene6("tf1", "test/instr/tf1", C),
              generate_scene6("tf2", "test/instr/tf2", C),
              generate_scene4("test/instr/f4u", C)]       # unbound F4
    for s in scenes:
        assert tuple(instr_ids(scene_dict_of(s))) == NULL_INSTR


def test_instr_ids_malformed_raises():
    good = _f4(0, "ped")
    for bad in ({k: v for k, v in good.items() if k != "objects"},
                {k: v for k, v in good.items() if k != "goal_slot"},
                {k: v for k, v in good.items() if k != "obj_slot"},
                {**good, "obj_slot": 2}, {**good, "obj_slot": True},
                {**good, "goal_slot": "floor"}, "not a dict"):
        with pytest.raises(ValueError):
            instr_ids(bad)


def test_aux_targets_instr_values():
    sc = {"objects": [{"shape": "block", "x0": 16.0},
                      {"shape": "ball", "x0": 48.0}],
          "tile_xa": 8.0, "tile_xb": 40.0, "ped_x": 56.0,
          "obj_slot": 1, "goal_slot": "tile_a"}
    np.testing.assert_allclose(aux_targets_instr(sc), np.array(
        [1, -0.5, 1, 1, 0.5, 0, 1, -0.75, 1, 0.25, 1, 0.75], np.float32))
    # instruction-independent
    np.testing.assert_array_equal(aux_targets_instr(sc), aux_targets_instr(
        {**sc, "obj_slot": 0, "goal_slot": "ped"}))
    # F3-like: pedestal only; F1-like: no landmarks; one object
    f3 = {"objects": [{"shape": "ball", "x0": 32.0}], "ped_x": 24.0}
    np.testing.assert_allclose(aux_targets_instr(f3), np.array(
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -0.25], np.float32))
    with pytest.raises(ValueError):
        aux_targets_instr({"ped_x": 3.0})
    with pytest.raises(ValueError):           # half a tile pair
        aux_targets_instr({k: v for k, v in sc.items() if k != "tile_xb"})


# ------------------------------------------------------------ late / film

def _batch(n, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[0, 0, 2, 3], [1, 2, 2, 3], [0, 1, 2, 3],
                        [1, 0, 2, 3]] * ((n + 3) // 4))[:n]
    return {"obs_t": torch.rand(n, 3, 64, 64, generator=g),
            "obs_tm1": torch.rand(n, 3, 64, 64, generator=g),
            "proprio": torch.rand(n, 4, generator=g) * 2 - 1,
            "chunks": torch.rand(n, 16, 3, generator=g) * 2 - 1,
            "valid": torch.ones(n, 16, dtype=torch.bool),
            "aux": torch.zeros(n, 8),
            "aux_instr": torch.from_numpy(np.tile(aux_targets_instr(
                _f4(0, "ped")), (n, 1))),
            "instr": ids}


@pytest.mark.parametrize("mode", ["late", "film"])
def test_instr_loss_backprops_and_none_raises(mode):
    torch.manual_seed(0)
    m = PolicyModel(config_for("dp", 16, "ssm_aux", mode))
    assert m.aux_head[2].out_features == 12
    b = _batch(4, 1)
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


def test_film_equals_late_at_init_then_diverges():
    torch.manual_seed(0)
    late = PolicyModel(config_for("dp", 16, "ssm_aux", "late")).eval()
    film = PolicyModel(config_for("dp", 16, "ssm_aux", "film")).eval()
    missing, unexpected = film.load_state_dict(late.state_dict(),
                                               strict=False)
    assert not unexpected and missing and \
        all(k.startswith("trunk.film.") for k in missing)
    b = _batch(4, 3)
    with torch.no_grad():
        la = late.loss(b, torch.Generator().manual_seed(5))
        fi = film.loss(b, torch.Generator().manual_seed(5))
        assert torch.equal(la, fi)
        xs = [mm.sample_chunk(b["obs_t"], b["obs_tm1"], b["proprio"],
                              b["instr"], torch.Generator().manual_seed(6),
                              "ddim10") for mm in (late, film)]
        assert torch.equal(xs[0], xs[1])

    def cond(mm, ids):
        with torch.no_grad():
            return mm.encode(b["obs_t"][:1], b["obs_tm1"][:1],
                             b["proprio"][:1], ids)["cond"]
    i1 = torch.tensor([[0, 0, 2, 3]])
    i2 = torch.tensor([[1, 2, 2, 3]])
    assert torch.equal(cond(film, i1), cond(film, i2))    # zero-init FiLM
    with torch.no_grad():
        film.trunk.film[2].weight.normal_(0, 0.1)
    assert not torch.allclose(cond(film, i1), cond(film, i2))
    assert torch.equal(cond(late, i1), cond(late, i2))    # trunk blind
    # ... but late's head cond does carry it
    with torch.no_grad():
        h = [late.encode(b["obs_t"][:1], b["obs_tm1"][:1], b["proprio"][:1],
                         i)["head_cond"] for i in (i1, i2)]
    assert h[0].shape[-1] == 128 + 64 and not torch.equal(h[0], h[1])


# ------------------------------------------------------------ round trip

@pytest.fixture(scope="module")
def marker_free_corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("instr_corpus"))
    run_collection("demos", "", 3, "test/instr_corpus",
                   ["o0_tile_a", "o1_ped", "o0_tile_b"], "teacher:auto4_v2",
                   0.0, out, "", "commanded", 0, "ddpm100", "", None, None,
                   None)
    return out


def test_corpus_carries_instr(marker_free_corpus):
    train_ds, val_ds, _ = load_corpus([(0, marker_free_corpus)], 16, 1,
                                      "cpu")
    b = train_ds.batch(torch.arange(train_ds.n_samples))
    assert b["instr"].dtype == torch.int64 and b["instr"].shape[1] == 4
    assert {tuple(r) for r in b["instr"].tolist()} == \
        {(0, 0, 2, 3), (1, 2, 2, 3)}
    assert b["aux_instr"].shape[1] == 12
    assert val_ds.instr.tolist() == [[0, 1, 2, 3]] * val_ds.n_samples


@pytest.mark.parametrize("mode", ["late", "film"])
def test_train_save_reload_rollout(mode, marker_free_corpus, tmp_path,
                                   monkeypatch):
    from toy_wm.train import train as train_mod
    monkeypatch.setattr(train_mod, "eval_model_bundle",
                        lambda *args: {"suite": "stub", "successes": 0,
                                       "n": 0})
    out = str(tmp_path / mode)
    argv = ["train.py", "--arm", "dp", "--demos", f"0:{marker_free_corpus}",
            "--steps", "30", "--batch", "4", "--seed", "0", "--lr", "1e-4",
            "--device", "cpu", "--out", out, "--dev-suite",
            os.path.join(REPO, "suites", "suite_f4_dev_small_v1.json"),
            "--val-episodes", "1", "--warmup", "5", "--horizon", "16",
            "--trunk", "ssm_aux", "--instr", mode]
    if mode == "late":     # an instruction-less dev suite refuses up front
        bad = list(argv)
        bad[bad.index("--dev-suite") + 1] = os.path.join(
            REPO, "suites", "suite_dev_v1.json")
        monkeypatch.setattr(sys, "argv", bad)
        with pytest.raises(SystemExit, match="no instruction"):
            train_mod.main()
    monkeypatch.setattr(sys, "argv", argv)
    train_mod.main()
    path = os.path.join(out, "ckpt_000030.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["config"]["instr"] == mode
    rows = [json.loads(ln) for ln in open(os.path.join(out, "log.jsonl"))]
    assert rows[0]["run"]["config"]["instr"] == mode

    with open(os.path.join(REPO, "suites", "suite_f4_heldout_v1.json")) as f:
        rec = json.load(f)["scenes"][0]
    scene = any_scene_from_dict(rec["scene"])
    assert scene.marker is False
    pol = CheckpointPolicy.from_file(path, "cpu", scene.seed_path, "ddim10",
                                     "", instr_ids(rec["scene"]))
    assert pol.instr.tolist() == [instr_ids(rec["scene"]).tolist()]
    with pytest.raises(ValueError, match="needs the scene's instruction"):
        CheckpointPolicy.from_file(path, "cpu", "x", "ddim10", "", None)
    # the collect --mode suite path (make_policy reads the bound scene)
    monkeypatch.setitem(_POLICY_SCENE, "sampler", "ddim10")
    monkeypatch.setitem(_POLICY_SCENE, "noise_salt", "")
    os.makedirs(tmp_path / "ev")
    ep, sh, res = collect_scene(scene, f"ckpt:{path}", 0.0,
                                str(tmp_path / "ev"), False, "cpu", None,
                                None, None)
    assert res.T > 0 and sh == rec["scene_hash"]
    # an instruction model on a scene with no instruction fails loudly
    monkeypatch.setitem(_POLICY_SCENE, "scene", generate_scene(
        "test/instr/f1x", next(iter(BANDS)), C))
    with pytest.raises(ValueError, match="no instruction"):
        make_policy(f"ckpt:{path}", "x", "cpu")
    monkeypatch.delitem(_POLICY_SCENE, "scene")
    with pytest.raises(ValueError, match="needs the scene's instruction"):
        make_policy(f"ckpt:{path}", "x", "cpu")


def test_rl_base_refuses_instr_models():
    from toy_wm.rl.base import model_from_state
    m = PolicyModel(config_for("dp", 16, "ssm", "late"))
    with pytest.raises(ValueError, match="not supported here yet"):
        model_from_state(config_to_dict(m.cfg), m.state_dict(), "cpu")


def test_aux_targets_ground_single_and_double():
    from toy_wm.train.dataset import aux_targets_ground
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.scenes4 import (bind_instruction, bind_instructions2,
                                      generate_scene4, scene4_to_dict)
    base = generate_scene4("test/ground/0", CONSTANTS)
    n = lambda x: x / 32.0 - 1.0
    one = aux_targets_ground(scene4_to_dict(
        bind_instruction(base, 1, "tile_a", False)))
    assert one.tolist() == pytest.approx(
        [1.0, n(base.objects[1].x0), n(base.tile_xa), 0.0, 0.0, 0.0])
    two = aux_targets_ground(scene4_to_dict(
        bind_instructions2(base, ((0, "ped"), (1, "tile_a")), False)))
    assert two.tolist() == pytest.approx(
        [1.0, n(base.objects[0].x0), n(base.ped_x),
         1.0, n(base.objects[1].x0), n(base.tile_xa)])


def test_filmg_loss_uses_grounded_targets():
    from toy_wm.train.dataset import AUX_DIM_GROUND, AUX_DIM_INSTR
    cfg = config_for("dp", 16, "ssm_aux", "filmg")
    m = PolicyModel(cfg)
    assert m.aux_head[-1].out_features == AUX_DIM_INSTR + AUX_DIM_GROUND
    g = torch.Generator().manual_seed(0)
    B = 4
    batch = {"obs_t": torch.rand(B, 3, 64, 64), "obs_tm1": torch.rand(B, 3, 64, 64),
             "proprio": torch.rand(B, 4), "chunks": torch.rand(B, 16, 3),
             "valid": torch.ones(B, 16, dtype=torch.bool),
             "aux_instr": torch.zeros(B, AUX_DIM_INSTR),
             "aux_ground": torch.zeros(B, AUX_DIM_GROUND),
             "instr": torch.tensor([[0, 0, 2, 3]] * B)}
    a = m.loss(batch, torch.Generator().manual_seed(1))
    batch["aux_ground"] = torch.tensor([[1.0, 0.9, -0.9, 0.0, 0.0, 0.0]] * B)
    b = m.loss(batch, torch.Generator().manual_seed(1))
    assert float(b) > float(a)          # the grounded term is live
    b.backward()
