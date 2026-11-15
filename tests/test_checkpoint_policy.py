"""CheckpointPolicy deploy protocol: one DDIM-10 draw per re-plan from the
noise stream seeded by sample/<seed path>/<re-plan count>, EXEC_HORIZON
actions executed per plan, gripper thresholded."""

import pytest

torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402

from toy_wm.data.collect import scene_dict_of  # noqa: E402
from toy_wm.train.dataset import (instr_ids, norm_pixels,  # noqa: E402
                                  norm_proprio)
from toy_wm.train.model import (EXEC_HORIZON, PolicyModel,  # noqa: E402
                                config_for)
from toy_wm.train.policy import MASK63, CheckpointPolicy  # noqa: E402
from toy_wm.world.constants import CONSTANTS  # noqa: E402
from toy_wm.world.raster import OBS_PX  # noqa: E402
from toy_wm.world.rng import seed_from_path  # noqa: E402
from toy_wm.world.scenes4 import (bind_instruction,  # noqa: E402
                                  generate_scene4)


class _Cfg:
    def __init__(self, horizon):
        self.horizon = horizon


class StubModel(torch.nn.Module):
    """sample_chunk returns scripted chunks [1, 16, 3] per call."""

    def __init__(self, scripts, horizon):
        super().__init__()
        self.cfg = _Cfg(horizon)
        self.scripts = list(scripts)
        self.calls = 0

    def sample_chunk(self, obs_t, obs_tm1, prop, instr, gen):
        assert prop.shape[0] == instr.shape[0] == obs_t.shape[0] == 1
        out = self.scripts[self.calls]
        self.calls += 1
        return out


def _instr():
    sc = bind_instruction(generate_scene4("test/coh/0", CONSTANTS), 0,
                          "tile_a")
    return instr_ids(scene_dict_of(sc))


FRAME = np.zeros((OBS_PX, OBS_PX, 3), dtype=np.uint8)
PROP = np.array([32.0, 32.0, 0.0, 0.0], dtype=np.float32)


def test_actions_are_the_seeded_ddim_draws():
    torch.manual_seed(0)
    model = PolicyModel(config_for(16, "joint"))
    pol = CheckpointPolicy(model, "cpu", "test/coh", _instr())
    got = [pol.act_pixels(FRAME, PROP)[0] for _ in range(3 * EXEC_HORIZON)]
    instr = torch.from_numpy(_instr().copy())[None]
    ref = []
    for r in range(3):
        o = norm_pixels(torch.from_numpy(FRAME[None]))
        p = norm_proprio(torch.from_numpy(PROP[None]))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed_from_path(f"sample/test/coh/{r}") & MASK63)
        with torch.no_grad():
            ch = model.sample_chunk(o, o, p, instr, gen)
        for i in range(EXEC_HORIZON):
            a = ch[0, i].numpy().astype(np.float32).copy()
            a[2] = 1.0 if a[2] > 0.5 else 0.0
            ref.append(a)
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        assert np.array_equal(g, r)


def test_replan_cadence():
    model = StubModel([torch.zeros(1, 16, 3)] * 8, 16)
    pol = CheckpointPolicy(model, "cpu", "test/coh", _instr())
    for _ in range(16):
        pol.act_pixels(FRAME, PROP)
    assert model.calls == 16 // EXEC_HORIZON == pol.replan_count


def test_bad_args():
    with pytest.raises(ValueError, match="execution horizon"):
        CheckpointPolicy(StubModel([], EXEC_HORIZON - 1), "cpu", "x",
                         _instr())
    m = StubModel([], 16)
    with pytest.raises(ValueError, match="needs the scene's instruction"):
        CheckpointPolicy(m, "cpu", "x", None)
    with pytest.raises(ValueError, match="all-NULL"):
        from toy_wm.train.dataset import NULL_INSTR
        CheckpointPolicy(m, "cpu", "x", np.array(NULL_INSTR, dtype=np.int64))
    with pytest.raises(ValueError, match="int64"):
        CheckpointPolicy(m, "cpu", "x", np.array([0, 0], dtype=np.int32))
