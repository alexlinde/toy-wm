"""R1 trainer tests (design §9). Skip cleanly when the train dependency
group is absent so the R0 gate stays valid without torch."""

import glob
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection, scene_dict_of  # noqa: E402
from toy_wm.data.rollout import rollout  # noqa: E402
from toy_wm.data.schema import read_episode  # noqa: E402
from toy_wm.train.dataset import (instr_ids, load_corpus,  # noqa: E402
                                  load_corpus_ext, norm_pixels, norm_proprio)
from toy_wm.train.model import EXEC_HORIZON, PolicyModel, config_for  # noqa: E402
from toy_wm.train.policy import CheckpointPolicy  # noqa: E402
from toy_wm.world.constants import CONSTANTS  # noqa: E402
from toy_wm.world.raster import OBS_PX  # noqa: E402
from toy_wm.world.scenes4 import (bind_instruction,  # noqa: E402
                                  bind_instructions2, generate_scene4)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("corpus"))
    run_collection("demos", "", 6, "test_train_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   "ddpm100", "", 8, 1, None, None, None)
    return out


def test_dataset_shapes_padding_mask(corpus):
    train_ds, val_ds, report = load_corpus([(0, corpus)], 16, 2, "cpu")
    assert report["train_episodes"] == 4 and report["val_episodes"] == 2
    assert report["success_only_filter"]["excluded"] == 0
    idx = torch.arange(min(8, train_ds.n_samples))
    b = train_ds.batch(idx)
    assert b["obs_t"].shape[1:] == (3, OBS_PX, OBS_PX)
    assert b["chunks"].shape[1:] == (16, 3)
    assert b["sup"].dtype == torch.bool
    # tail sample: padding repeats last action and stays supervised
    last = train_ds.n_samples - 1
    b2 = train_ds.batch(torch.tensor([last]))
    assert bool(b2["sup"].all())
    assert torch.allclose(b2["chunks"][0, -1], b2["chunks"][0, 0])


def test_norms():
    px = norm_pixels(torch.full((2, OBS_PX, OBS_PX, 3), 255, dtype=torch.uint8))
    assert px.shape == (2, 3, OBS_PX, OBS_PX) and float(px.max()) == 1.0
    pr = norm_proprio(torch.tensor([[32.0, 64.0, 1.0, 0.0]]))
    assert torch.allclose(pr, torch.tensor([[0.0, 1.0, 1.0, 0.0]]))


@pytest.mark.parametrize("trunk", ["ssm", "ssm_aux"])
def test_head_forward_backward(trunk, corpus):
    train_ds, _, _ = load_corpus([(0, corpus)], 16, 2, "cpu")
    torch.manual_seed(0)
    model = PolicyModel(config_for("dp", 16, trunk, "film"))
    gen = torch.Generator().manual_seed(1)
    b = train_ds.batch(torch.arange(4))
    loss = model.loss(b, gen)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    chunk = model.sample_chunk(b["obs_t"][:2], b["obs_tm1"][:2],
                               b["proprio"][:2], b["instr"][:2], gen, "ddpm100")
    assert chunk.shape == (2, 16, 3)
    assert float(chunk.abs().max()) <= 1.0


def test_checkpoint_roundtrip_and_rollout(tmp_path):
    torch.manual_seed(0)
    model = PolicyModel(config_for("dp", 16, "ssm", "film"))
    from toy_wm.train.model import config_to_dict
    path = str(tmp_path / "ckpt.pt")
    torch.save({"arm": "dp", "config": config_to_dict(model.cfg),
                "model_state": model.state_dict(), "ema_state": None},
               path)
    scene = bind_instruction(generate_scene4("test/ckpt_rollout/0", CONSTANTS),
                             0, "tile_a")
    policy = CheckpointPolicy.from_file(path, "cpu", "test/ckpt", "ddim10",
                                        "", instr_ids(scene_dict_of(scene)),
                                        8, 1)
    res = rollout(scene, policy, CONSTANTS, 0.0, scene.seed_path, False,
                  None, None)
    assert res.T > 0 and res.actions.shape[1] == 3
    # replan cadence: T steps should need ceil(T/8) replans
    assert policy.replan_count == (res.T + EXEC_HORIZON - 1) // EXEC_HORIZON
    # a two-instruction scene runs only with an externally supplied single
    # instruction (one pair at a time; the language layer's job) ...
    two = bind_instructions2(generate_scene4("test/ckpt_rollout/1",
                                             CONSTANTS),
                             ((0, "tile_a"), (1, "ped")))
    with pytest.raises(ValueError, match="one instruction"):
        instr_ids(scene_dict_of(two))
    pair1 = np.array(two.pairings[0], dtype=np.int64)
    p2 = CheckpointPolicy.from_file(path, "cpu", "test/ckpt2", "ddim10", "",
                                    pair1, 8, 1)
    from toy_wm.world.world import World
    w = World(two, CONSTANTS)
    a, _ph = p2.act_pixels(w.render_obs(), w.proprio())
    assert a.shape == (3,) and p2.instr.tolist() == [pair1.tolist()]
    # ... and never without one
    with pytest.raises(ValueError, match="needs the scene's instruction"):
        CheckpointPolicy.from_file(path, "cpu", "x", "ddim10", "", None, 8, 1)


def test_loader_refuses_pre_v4_frames(corpus, tmp_path):
    """A corpus recorded at 64 px (before world v4) fails loudly at load."""
    import shutil
    old = str(tmp_path / "v3")
    shutil.copytree(corpus, old)
    for p in glob.glob(os.path.join(old, "*.npz")):
        arrays, meta = read_episode(p)
        arrays["obs"] = np.ascontiguousarray(arrays["obs"][:, ::2, ::2])
        meta["world_version"] = 3
        np.savez_compressed(p, meta=np.array(json.dumps(meta, sort_keys=True)),
                            **arrays)
    with pytest.raises(ValueError, match="re-collected"):
        load_corpus([(0, old)], 16, 2, "cpu")


def test_checkpoint_guard_refuses_pre_v4(tmp_path):
    """No obs_px in the saved config (pre-v4) or another resolution: the
    deploy loader refuses; no compatibility path."""
    from toy_wm.train.model import config_to_dict
    model = PolicyModel(config_for("dp", 16, "ssm", "film"))
    d = config_to_dict(model.cfg)
    assert d["obs_px"] == OBS_PX
    ids = instr_ids(scene_dict_of(bind_instruction(
        generate_scene4("test/ckpt_guard/0", CONSTANTS), 0, "tile_a")))
    for name, cfg, msg in (
            ("v3", {k: v for k, v in d.items() if k != "obs_px"},
             "predates world v4"),
            ("px64", {**d, "obs_px": 64}, "made for 64 px")):
        path = str(tmp_path / f"{name}.pt")
        torch.save({"arm": "dp", "config": cfg,
                    "model_state": model.state_dict(), "ema_state": None},
                   path)
        with pytest.raises(ValueError, match=msg):
            CheckpointPolicy.from_file(path, "cpu", "x", "ddim10", "", ids,
                                       8, 1)


def test_config_dict_roundtrip_strict():
    from toy_wm.train.model import config_from_dict, config_to_dict
    for trunk in ("ssm", "ssm_aux"):
        cfg = config_for("dp", 16, trunk, "film")
        assert config_from_dict(config_to_dict(cfg)) == cfg
    d = config_to_dict(config_for("dp", 16, "ssm", "film"))
    with pytest.raises(TypeError):
        config_from_dict({**d, "stage_token": False})     # unknown field
    with pytest.raises(TypeError):
        config_from_dict({k: v for k, v in d.items() if k != "trunk"})
    with pytest.raises(ValueError):
        config_from_dict({**d, "arm": "act"})
    with pytest.raises(ValueError):
        config_from_dict({**d, "trunk": "ssm_feat"})


def test_train_only_corpus_enters_train_never_val(corpus):
    """load_corpus_ext (the distil path): train-only successes go entirely
    to train; val is exactly the demo-corpus rule."""
    t0, v0, r0 = load_corpus_ext([(0, corpus)], [], 16, 2, "cpu")
    t1, v1, r1 = load_corpus_ext([(0, corpus)], [("instr", corpus)], 16, 2,
                                 "cpu")
    assert r1["val_episodes"] == r0["val_episodes"] == 2
    assert v1.n_samples == v0.n_samples
    n_ok = r1["train_only"][corpus]["kept"]
    assert r1["train_only"][corpus]["family"] == "instr"
    assert r1["train_episodes"] == r0["train_episodes"] + n_ok
    assert t1.n_samples > t0.n_samples
    assert "train_only" not in r0


def _train(corpus, dev, out, extra, steps=1, horizon=16, lr="1e-4",
           instr="film"):
    from toy_wm.train import train
    argv = ["train.py", "--arm", "dp", "--demos", f"0:{corpus}",
            "--steps", str(steps), "--batch", "4", "--seed", "0", "--lr", lr,
            "--device", "cpu", "--out", out, "--dev-suite", dev,
            "--val-episodes", "2", "--warmup", "1",
            "--horizon", str(horizon), "--trunk", "ssm_aux",
            "--instr", instr] + extra
    old = sys.argv
    sys.argv = argv
    try:
        train.main()
    finally:
        sys.argv = old
    return os.path.join(out, f"ckpt_{steps:06d}.pt")


def _psum(ck):
    return sum(float(v.double().sum()) for v in ck["model_state"].values()
               if v.dtype.is_floating_point)


# one-step ssm_aux trainings on the "test_selfsft_corpus" F4 corpus (batch
# 4, seed 0); re-pinned at world v4 (2026-11-14: 128 px obs, four-block
# trunk); re-pinned at world v5 (2026-11-15: v5 corpus scenes and
# --bands all, single-instruction ids with 5x32 / 6x32 tables, 22-d and
# 3-d aux heads)
GOLDEN_STEP = {"loss": 1.3275686502456665, "psum": 1722.9974605909676}
GOLDEN_STEP_FILMG = {"loss": 1.442759394645691, "psum": 1728.8311934864093}


@pytest.fixture(scope="module")
def golden_corpus(tmp_path_factory):
    # the golden step values are pinned to this exact corpus namespace
    out = str(tmp_path_factory.mktemp("golden_corpus"))
    run_collection("demos", "", 6, "test_selfsft_corpus", ["all"],
                   "teacher:auto4_v2", 0.0, out, "", "commanded",
                   "ddpm100", "", 8, 1, None, None, None)
    return out


def test_default_step_unchanged_and_init_roundtrip(golden_corpus, tmp_path,
                                                   monkeypatch):
    corpus = golden_corpus
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "suites", "suite_f5_dev_small_v1.json")) as f:
        suite = json.load(f)
    suite["scenes"] = suite["scenes"][:1]
    dev = str(tmp_path / "dev1.json")
    with open(dev, "w") as f:
        json.dump(suite, f)
    # explicit --lr-schedule cosine == the (golden) default path
    a = torch.load(_train(corpus, dev, str(tmp_path / "a"),
                          ["--lr-schedule", "cosine"]),
                   map_location="cpu", weights_only=False)
    rows = [json.loads(ln) for ln in open(tmp_path / "a" / "log.jsonl")]
    loss = [r for r in rows if "train_loss" in r][-1]["train_loss"]
    assert loss == pytest.approx(GOLDEN_STEP["loss"], rel=1e-3)
    assert _psum(a) == pytest.approx(GOLDEN_STEP["psum"], rel=1e-5)
    assert a["dev_result"]["n"] == 1        # the dev-eval path ran (once)
    # --init-ckpt at lr 0: weights round-trip bit-exactly (dev rollout
    # stubbed; it reads EMA weights only and cannot affect model_state)
    from toy_wm.train import train as train_mod
    monkeypatch.setattr(train_mod, "eval_model_bundle",
                        lambda *args: {"suite": "stub", "successes": 0,
                                       "n": 0})
    p = str(tmp_path / "a" / "ckpt_000001.pt")
    c = torch.load(_train(corpus, dev, str(tmp_path / "c"),
                          ["--init-ckpt", p, "--lr-schedule", "constant"],
                          lr="0.0"), map_location="cpu", weights_only=False)
    for k in a["model_state"]:
        assert torch.equal(a["model_state"][k], c["model_state"][k])
    # arch mismatch refuses loudly
    with pytest.raises(SystemExit, match="mismatch"):
        _train(corpus, dev, str(tmp_path / "d"), ["--init-ckpt", p],
               horizon=8)


def test_filmg_step_unchanged(golden_corpus, tmp_path, monkeypatch):
    from toy_wm.train import train as train_mod
    monkeypatch.setattr(train_mod, "eval_model_bundle",
                        lambda *args: {"suite": "stub", "successes": 0,
                                       "n": 0})
    dev = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "suites", "suite_f5_dev_small_v1.json")
    ck = torch.load(_train(golden_corpus, dev, str(tmp_path / "g"), [],
                           instr="filmg"),
                    map_location="cpu", weights_only=False)
    rows = [json.loads(ln) for ln in open(tmp_path / "g" / "log.jsonl")]
    loss = [r for r in rows if "train_loss" in r][-1]["train_loss"]
    assert loss == pytest.approx(GOLDEN_STEP_FILMG["loss"], rel=1e-3)
    assert _psum(ck) == pytest.approx(GOLDEN_STEP_FILMG["psum"], rel=1e-5)


def test_dev_eval_uses_the_deploy_sampler(tmp_path, monkeypatch):
    """The in-training dev check samples with DDIM-10 (the deploy sampler),
    not DDPM-100."""
    from toy_wm.train import train as train_mod
    from toy_wm.train.train import EMA, eval_model_bundle
    dev = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "suites", "suite_f5_dev_small_v1.json")
    with open(dev) as f:
        suite = json.load(f)
    suite["scenes"] = suite["scenes"][:1]
    one = str(tmp_path / "dev1.json")
    with open(one, "w") as f:
        json.dump(suite, f)
    seen = []
    orig = train_mod.CheckpointPolicy

    def spy(*args):
        seen.append(args[4])
        return orig(*args)
    monkeypatch.setattr(train_mod, "CheckpointPolicy", spy)
    torch.manual_seed(0)
    model = PolicyModel(config_for("dp", 16, "ssm", "film"))
    out = eval_model_bundle(model, EMA(model), "cpu", one, "t")
    assert out["n"] == 1 and seen == ["ddim10"]
