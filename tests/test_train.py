"""R1 trainer tests (design §9). Skip cleanly when the train dependency
group is absent so the R0 gate stays valid without torch."""

import glob
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import run_collection  # noqa: E402
from toy_wm.data.rollout import rollout  # noqa: E402
from toy_wm.train.dataset import load_corpus, norm_pixels, norm_proprio  # noqa: E402
from toy_wm.train.model import EXEC_HORIZON, PolicyModel, config_for  # noqa: E402
from toy_wm.train.policy import CheckpointPolicy  # noqa: E402
from toy_wm.world.constants import CONSTANTS  # noqa: E402
from toy_wm.world.scenes import generate_scene  # noqa: E402


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("corpus"))
    run_collection("demos", "", 6, "test_train_corpus", ["A", "B", "C"],
                   "teacher:push_v1", 0.0, out, "", "push", 0,
                   "ddpm100", "")
    return out


def test_dataset_shapes_padding_mask(corpus):
    train_ds, val_ds, report = load_corpus([(0, corpus)], 16, 2, "cpu")
    assert report["train_episodes"] == 4 and report["val_episodes"] == 2
    assert report["success_only_filter"]["excluded"] == 0
    idx = torch.arange(min(8, train_ds.n_samples))
    b = train_ds.batch(idx)
    assert b["obs_t"].shape[1:] == (3, 64, 64)
    assert b["chunks"].shape[1:] == (16, 3)
    assert b["valid"].dtype == torch.bool
    # tail sample: padding repeats last action, valid mask marks the tail
    last = train_ds.n_samples - 1
    b2 = train_ds.batch(torch.tensor([last]))
    assert bool(b2["valid"][0, 0]) and not bool(b2["valid"][0, -1])
    a_last_valid = b2["chunks"][0][b2["valid"][0]][-1]
    assert torch.allclose(b2["chunks"][0, -1], a_last_valid)


def test_norms():
    px = norm_pixels(torch.full((2, 64, 64, 3), 255, dtype=torch.uint8))
    assert px.shape == (2, 3, 64, 64) and float(px.max()) == 1.0
    pr = norm_proprio(torch.tensor([[32.0, 64.0, 1.0, 0.0]]))
    assert torch.allclose(pr, torch.tensor([[0.0, 1.0, 1.0, 0.0]]))


@pytest.mark.parametrize("arm", ["dp", "act", "l1"])
def test_head_forward_backward(arm, corpus):
    train_ds, _, _ = load_corpus([(0, corpus)], 16, 2, "cpu")
    torch.manual_seed(0)
    model = PolicyModel(config_for(arm, False, 0.0, 16, False, "none", 0.0, "ssm"))
    gen = torch.Generator().manual_seed(1)
    b = train_ds.batch(torch.arange(4))
    loss = model.loss(b, gen)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    chunk = model.sample_chunk(b["obs_t"][:2], b["obs_tm1"][:2],
                               b["proprio"][:2], gen, None, None, None, "ddpm100")
    assert chunk.shape == (2, 16, 3)
    assert float(chunk.abs().max()) <= 1.0


def test_checkpoint_roundtrip_and_rollout(tmp_path):
    torch.manual_seed(0)
    model = PolicyModel(config_for("l1", False, 0.0, 16, False, "none", 0.0, "ssm"))
    from toy_wm.train.model import config_to_dict
    path = str(tmp_path / "ckpt.pt")
    torch.save({"arm": "l1", "config": config_to_dict(model.cfg),
                "model_state": model.state_dict(), "ema_state": None},
               path)
    policy = CheckpointPolicy.from_file(path, "cpu", "test/ckpt", "null", 3, None, None,
                                        "ddpm100", "")
    scene = generate_scene("test/ckpt_rollout/A/0", "A", CONSTANTS)
    res = rollout(scene, policy, CONSTANTS, 0.0, scene.seed_path, False)
    assert res.T > 0 and res.actions.shape[1] == 3
    # replan cadence: T steps should need ceil(T/8) replans
    assert policy.replan_count == (res.T + EXEC_HORIZON - 1) // EXEC_HORIZON
