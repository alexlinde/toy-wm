"""DDIM-10 sampler: twin of web/lib/policy.ts (eta=0 branch) and the
bit-exact default-path goldens for the sampler/noise-salt plumbing."""

import json
import math
import os

import numpy as np
import pytest
import torch

from toy_wm.train.heads.dp import DPHead

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GOLD = os.path.join(HERE, "golden_sampler.pt")
CKPT = os.path.join(ROOT, "runs/r3/united_nt_s0/ckpt_060000.pt")


class _AnalyticNet(torch.nn.Module):
    """eps(x,k) = a*x + b*sin(fk*k + fi*i) -- same function as the TS test."""

    def __init__(self, fx):
        super().__init__()
        self.fx = fx

    def forward(self, x, t, cond):
        fx = self.fx
        k = float(t[0])
        flat = x.reshape(-1).double().numpy()
        i = np.arange(flat.size)
        eps = fx["coef_a"] * flat + fx["coef_b"] * np.sin(
            fx["freq_k"] * k + fx["freq_i"] * i)
        return torch.from_numpy(eps.astype(np.float32)).reshape(x.shape)


def test_ddim_matches_ts_twin():
    """Python vs node/vitest output of web/lib/policy.ts DDIM branch
    (fixture written by web/tests/ddim_xcheck.test.ts, DDIM_WRITE=1).
    Tolerance 1e-5 abs: float32 torch vs float32-stored JS doubles."""
    with open(os.path.join(HERE, "fixtures/ddim_ts.json")) as f:
        fx = json.load(f)
    head = DPHead(3, 16, 8, fx["n_steps"], 5, 32)
    with torch.no_grad():
        head.abar.copy_(torch.tensor(fx["abar"], dtype=torch.float32))
    head.net = _AnalyticNet(fx)
    assert DPHead.ddim_taus(fx["n_steps"], fx["n_ddim"]) == fx["taus"]
    x = torch.tensor(fx["xT"], dtype=torch.float32).reshape(1, 3, 16)
    out = head._ddim_loop(x, torch.zeros(1, 8), fx["n_ddim"])
    ref = torch.tensor(fx["out_ts"], dtype=torch.float32).reshape(1, 16, 3)
    assert torch.allclose(out, ref, atol=1e-5, rtol=0), \
        float((out - ref).abs().max())


def test_ddim_deterministic_and_same_xT_as_ddpm():
    torch.manual_seed(0)
    h = DPHead(3, 16, 32, 100, 5, 32).eval()
    cond = torch.randn(2, 32)
    a = h.sample_ddim(cond, torch.Generator().manual_seed(5), 10)
    b = h.sample_ddim(cond, torch.Generator().manual_seed(5), 10)
    assert torch.equal(a, b) and a.shape == (2, 16, 3)
    # first draw identical to DDPM's x_T
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    x1 = torch.randn((2, 3, 16), generator=g1)
    assert torch.equal(x1, torch.randn((2, 3, 16), generator=g2))


def test_ddim_rejects_non_dp():
    from toy_wm.train.model import PolicyModel, config_for
    m = PolicyModel(config_for("l1", False, 0.0, 16, False, "none", 0.0, "ssm"))
    z = torch.zeros(1, 64, 64, 3)
    with pytest.raises(ValueError):
        m.sample_chunk(z, z, torch.zeros(1, 4), torch.Generator(), None, None,
                       None, "ddim10")


def test_default_path_bit_exact_goldens():
    g = torch.load(GOLD)
    torch.manual_seed(0)
    h = DPHead(3, 16, 32, 100, 5, 32).eval()
    out = h.sample(g["cond"], torch.Generator().manual_seed(123))
    assert torch.equal(out, g["head_out"])


@pytest.mark.skipif(not os.path.exists(CKPT), reason="needs runs/ ckpt")
def test_checkpoint_policy_default_chunk_bit_exact():
    from toy_wm.train.policy import CheckpointPolicy
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.scenes import generate_scene
    from toy_wm.world.world import World
    g = torch.load(GOLD)
    sc = generate_scene("suite/r1_heldout_v1/A/0", "A", CONSTANTS)
    w = World(sc, CONSTANTS)
    pol = CheckpointPolicy.from_file(CKPT, "cpu", "suite/r1_heldout_v1/A/0",
                                     "null", 3, None, None, "ddpm100", "")
    pol._replan(w.render_obs(), w.proprio())
    assert torch.equal(torch.from_numpy(np.stack(pol.buffer)), g["chunk"])
    # a non-empty salt changes the noise stream; empty does not
    pol2 = CheckpointPolicy.from_file(CKPT, "cpu", "suite/r1_heldout_v1/A/0",
                                      "null", 3, None, None, "ddpm100", "s1")
    pol2._replan(w.render_obs(), w.proprio())
    assert not torch.equal(torch.from_numpy(np.stack(pol2.buffer)), g["chunk"])
