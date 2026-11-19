"""scripts/export_wm_web.py's pure parts (R9 #31): the two export graphs
are the lab's own calls (encode_raw + read-out; rollout over one CHUNK +
read-out, the evaluator's roll), the grip is binarised as r9h_chooser
does, and the --sets parser refuses malformed entries. On a seeded
random-init `slots` model; no ONNX here (the exporter gates ORT parity)."""

import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

from toy_wm.wm import evaluate as EV
from toy_wm.wm.model import build_model, wm_config
from toy_wm.world.raster import OBS_PX

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _exporter():
    spec = importlib.util.spec_from_file_location(
        "export_wm_web_t", os.path.join(ROOT, "scripts", "export_wm_web.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def X():
    saved = list(sys.path)
    try:
        yield _exporter()
    finally:
        sys.path[:] = saved


def test_graphs_are_the_lab_calls(X):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    m = build_model(wm_config("slots")).eval()
    g = np.random.RandomState(0)
    ft = g.randint(0, 256, (1, OBS_PX, OBS_PX, 3)).astype(np.uint8)
    fm = g.randint(0, 256, (1, OBS_PX, OBS_PX, 3)).astype(np.uint8)
    pr = np.array([[20.0, 30.5, 1.0, 0.0]], np.float32)
    plans = g.uniform(-1, 1, (3, 16, 3)).astype(np.float32)
    acts = X.binarise(plans, 8)
    assert acts.shape == (3, 8, 3)
    assert set(np.unique(acts[:, :, 2])) <= {0.0, 1.0}
    np.testing.assert_array_equal(acts[:, :, :2], plans[:, :8, :2])
    np.testing.assert_array_equal(acts[:, :, 2], (plans[:, :8, 2] > 0.5).astype(np.float32))
    enc, roll = X.EncodeGraph(m).eval(), X.RollGraph(m).eval()
    with torch.no_grad():
        z, read = enc(torch.from_numpy(ft.astype(np.float32)),
                      torch.from_numpy(fm.astype(np.float32)), torch.from_numpy(pr))
        z_lab = EV.encode_np(m, ft, fm, pr, "cpu", 1)
        assert torch.allclose(z, z_lab, atol=1e-6, rtol=0)
        assert torch.allclose(read, m.readout(z_lab), atol=1e-6, rtol=0)
        zb = z.expand(3, -1).contiguous()
        z8, read8 = roll(zb, torch.from_numpy(acts))
        want = EV.roll_readout(m, zb, acts, "cpu", 3)[:, -1]
    np.testing.assert_allclose(read8.numpy(), want, atol=1e-6)
    assert z8.shape == (3, 391)


def test_parse_sets(X):
    assert X.parse_sets("pol:a/b,arr:c") == [("pol", "a/b"), ("arr", "c")]
    for bad in ("pol", ":a", "pol:"):
        with pytest.raises(SystemExit):
            X.parse_sets(bad)
