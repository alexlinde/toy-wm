"""r7_idec: pure-verdict fixture matrix (incl. MIXED, CONTROL_WEAK) and
label/metric helpers. No runs/."""
import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parent.parent / "scripts" / "r7_idec.py"
_spec = importlib.util.spec_from_file_location("r7_idec", _p)
ri = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ri)

CTRL = [0.2, 0.25, 0.3]          # median 0.25


def test_verdict_live():
    v = ri.verdict([0.6, 0.7, 0.9], [0.5, 0.55, 2.0], CTRL)
    assert v["label"] == "H1_LIVE" and not v["CONTROL_WEAK"]
    assert abs(v["ratio_a"] - 2.8) < 1e-9 and abs(v["ratio_b"] - 2.2) < 1e-9


def test_verdict_dead():
    v = ri.verdict([0.3, 0.4, 0.45], [0.4, 0.45, 0.2], CTRL)
    assert v["label"] == "H1_DEAD"


def test_verdict_mixed_both_directions():
    assert ri.verdict([0.6, 0.7, 0.9], [0.3, 0.3, 0.3], CTRL)["label"] == "MIXED"
    assert ri.verdict([0.3, 0.3, 0.3], [0.6, 0.7, 0.9], CTRL)["label"] == "MIXED"


def test_verdict_boundary_is_inclusive_and_median_not_mean():
    # ratio exactly 2.0 -> LIVE; one outlier seed must not move the median
    v = ri.verdict([0.5, 0.5, 99.0], [0.5, 0.5, 0.0], [0.25, 0.25, 0.25])
    assert v["ratio_a"] == 2.0 and v["ratio_b"] == 2.0
    assert v["label"] == "H1_LIVE"


def test_control_weak_flag():
    v = ri.verdict([2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [1.1, 1.2, 1.3])
    assert v["CONTROL_WEAK"] and v["label"] == "H1_DEAD"
    assert not ri.verdict([1, 1, 1], [1, 1, 1], [1.0, 1.0, 1.0])["CONTROL_WEAK"]


def test_split_deterministic_and_roughly_quarter():
    ids = [f"s{i}" for i in range(400)]
    a = [ri.scene_is_val(i, 0, 25) for i in ids]
    assert a == [ri.scene_is_val(i, 0, 25) for i in ids]
    assert 60 < sum(a) < 140
    assert a != [ri.scene_is_val(i, 1, 25) for i in ids]


def test_metrics_band_and_balacc():
    err = np.array([0.5, 2.5, 2.9, 3.1, 4.0, -3.5, -2.2])
    m = ri.metrics(err.copy(), err, 3.0)
    assert m["mae_all"] == 0.0 and m["n_band"] == 6 and m["balacc_band"] == 1.0
    m2 = ri.metrics(err + 1.0, err, 3.0)
    assert abs(m2["mae_band"] - 1.0) < 1e-9


def test_endgame_labels_final_target():
    # two objects (idx 0,1); obj0 reaches its goal first, obj1 never does.
    T = 40
    priv = np.zeros((T + 1, 12), np.float32)
    priv[:, 2] = np.linspace(20, 10.0, T + 1)      # obj0 -> goal 10 (ends at)
    priv[15:, 2] = 10.0
    priv[:, 7] = np.linspace(50, 36.0, T + 1)      # obj1, goal 30, err +6 at end
    out = ri.endgame_labels(priv, [[0, 10.0], [1, 30.0]], 8.0)
    assert out is not None
    idx, err = out
    assert idx.min() > 15 and np.all(np.abs(err) <= 8.0)
    assert abs(err[-1] - 6.0) < 1e-4               # label is obj1's error
    assert ri.endgame_labels(np.full((T + 1, 12), 99.0, np.float32),
                             [[0, 10.0], [1, 30.0]], 8.0) is None
