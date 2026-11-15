"""CheckpointPolicy eval-time options: exec_horizon and coherent_k
(backward-coherence candidate selection). K=1 / E=8 must reproduce the
original single-sample behaviour exactly."""

import pytest

torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402

from toy_wm.data.collect import scene_dict_of  # noqa: E402
from toy_wm.train.dataset import (instr_ids, norm_pixels,  # noqa: E402
                                  norm_proprio)
from toy_wm.train.model import PolicyModel, config_for  # noqa: E402
from toy_wm.train.policy import MASK63, CheckpointPolicy  # noqa: E402
from toy_wm.world.constants import CONSTANTS  # noqa: E402
from toy_wm.world.raster import OBS_PX  # noqa: E402
from toy_wm.world.rng import seed_from_path  # noqa: E402
from toy_wm.world.scenes4 import (bind_instruction,  # noqa: E402
                                  generate_scene4)


class _Cfg:
    horizon = 16
    instr = "film"


class StubModel(torch.nn.Module):
    """sample_chunk returns scripted candidates [K, 16, 3] per call."""

    def __init__(self, scripts):
        super().__init__()
        self.cfg = _Cfg()
        self.scripts = list(scripts)
        self.calls = 0
        self.batch_sizes = []

    def sample_chunk(self, obs_t, obs_tm1, prop, instr, gen, sampler):
        self.batch_sizes.append(obs_t.shape[0])
        assert prop.shape[0] == instr.shape[0] == obs_t.shape[0]
        out = self.scripts[self.calls]
        self.calls += 1
        return out


def _instr():
    sc = bind_instruction(generate_scene4("test/coh/0", CONSTANTS), 0,
                          "tile_a")
    return instr_ids(scene_dict_of(sc))


FRAME = np.zeros((OBS_PX, OBS_PX, 3), dtype=np.uint8)
PROP = np.array([32.0, 32.0, 0.0, 0.0], dtype=np.float32)


def _pol(model, e, k):
    return CheckpointPolicy(model, "cpu", "test/coh", e, "ddim10", "",
                            _instr(), k)


def test_k1_matches_old_path():
    torch.manual_seed(0)
    model = PolicyModel(config_for("dp", 16, "ssm", "film"))
    pol = _pol(model, 8, 1)
    got = [pol.act_pixels(FRAME, PROP)[0] for _ in range(24)]
    instr = torch.from_numpy(_instr().copy())[None]
    ref = []
    for r in range(3):
        o = norm_pixels(torch.from_numpy(FRAME[None]))
        p = norm_proprio(torch.from_numpy(PROP[None]))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed_from_path(f"sample/test/coh/{r}") & MASK63)
        with torch.no_grad():
            ch = model.sample_chunk(o, o, p, instr, gen, "ddim10")
        for i in range(8):
            a = ch[0, i].numpy().astype(np.float32).copy()
            a[2] = 1.0 if a[2] > 0.5 else 0.0
            ref.append(a)
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        assert np.array_equal(g, r)


@pytest.mark.parametrize("e", [8, 4])
def test_k_gt1_picks_argmin_overlap(e):
    n = 16 - e
    base = torch.zeros(16, 3)
    base[:, 0] = torch.arange(16, dtype=torch.float32) / 100.0
    first = torch.stack([base, base + 1.0, base + 2.0])
    prev = first[0]
    c = torch.zeros(3, 16, 3)
    c[0, :n] = prev[e:] + 0.5
    c[1, :n] = prev[e:] + 0.1
    c[2, :n] = prev[e:]
    c[2, n:] = 9.0          # wild outside the overlap: must not matter
    c[0, :n, 0] = prev[:n, 0] + 0.3   # decoy: matches the wrong slice
    third = c.flip(0)
    model = StubModel([first, c, third])
    pol = _pol(model, e, 3)
    acts = [pol.act_pixels(FRAME, PROP)[0] for _ in range(3 * e)]
    assert model.batch_sizes == [3, 3, 3]
    # first re-plan keeps candidate 0
    assert np.allclose([a[0] for a in acts[:e]], first[0, :e, 0].numpy())
    # second keeps candidate 2 (exact overlap match)
    assert np.allclose([a[0] for a in acts[e:2 * e]], c[2, :e, 0].numpy(),
                       atol=1e-6)
    # third compares against the CHOSEN full chunk c[2]
    err = ((third[:, :n] - c[2, e:]) ** 2).mean(dim=(1, 2))
    assert torch.equal(pol.prev_chunk, third[int(torch.argmin(err))])


def test_tie_goes_to_lowest_index():
    first = torch.zeros(2, 16, 3)
    second = torch.ones(2, 16, 3)
    second[1] += 0.0
    pol = _pol(StubModel([first, second]), 8, 2)
    for _ in range(16):
        pol.act_pixels(FRAME, PROP)
    assert torch.equal(pol.prev_chunk, second[0])


@pytest.mark.parametrize("e,calls", [(4, 4), (8, 2), (16, 1)])
def test_replan_cadence(e, calls):
    model = StubModel([torch.zeros(1, 16, 3)] * 8)
    pol = _pol(model, e, 1)
    for _ in range(16):
        pol.act_pixels(FRAME, PROP)
    assert model.calls == calls == pol.replan_count


def test_bad_args():
    m = StubModel([])
    for e in (0, 17, -1):
        with pytest.raises(ValueError):
            _pol(m, e, 1)
    with pytest.raises(ValueError):
        _pol(m, 8, 0)
