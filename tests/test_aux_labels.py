"""ssm_aux target construction (toy_wm.train.dataset.aux_targets): per-family
fixtures, fail-loud on unknown forms, and byte-identity vs the pre-R7 inline
implementation on the corpora whose labels must not change."""

import glob
import json
import os

import numpy as np
import pytest

from toy_wm.train.dataset import aux_targets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _o(shape, x0, ci=0):
    return {"shape": shape, "color_idx": ci, "x0": x0}


def _a(*v):
    return np.array(v, dtype=np.float32)


def test_f1_push():
    sc = {"objects": [_o("ball", 16.0), _o("block", 48.0, 1)],
          "target_idx": 1, "goal_x": 32.0 + 8.0, "band": "A"}
    np.testing.assert_allclose(
        aux_targets(sc), _a(1, -0.5, 0, 0, 1, 0.5, 0.25, 1))


def test_f1_single_object_slot2_absent():
    sc = {"objects": [_o("block", 32.0)], "target_idx": 0, "goal_x": 16.0}
    np.testing.assert_allclose(aux_targets(sc), _a(1, 0, -0.5, 1, 0, 0, 0, 0))


def test_f2_goals():
    sc = {"objects": [_o("ball", 16.0), _o("block", 48.0, 1)],
          "goals": [[0, 32.0], [1, 16.0]], "v": 2}
    np.testing.assert_allclose(
        aux_targets(sc), _a(1, -0.5, 0, 0, 1, 0.5, -0.5, 1))


def test_f3_pick_place():
    sc = {"objects": [_o("block", 16.0), _o("ball", 40.0, 1)],
          "target_idx": 0, "ped_x": 48.0, "v": 3}
    np.testing.assert_allclose(
        aux_targets(sc), _a(1, -0.5, 0.5, 1, 1, 0.25, 0, 0))


def test_f4_task4spec():
    sc = {"objects": [_o("ball", 16.0), _o("block", 48.0, 1)],
          "obj_slot": 1, "goal_slot": "tile_b", "tile_xa": 8.0,
          "tile_xb": 24.0, "ped_x": 56.0, "marker": False, "v": 4}
    np.testing.assert_allclose(
        aux_targets(sc), _a(1, -0.5, 0, 0, 1, 0.5, -0.25, 1))


def test_tf1_tf2_goalless():
    objs = [_o("block", 16.0), _o("ball", 40.0, 1), _o("ball", 8.0, 2),
            _o("block", 56.0, 0)]
    for kind in ("tf1", "tf2"):
        sc = {"objects": objs, "kind": kind, "v": 6, "ped_x": 40.0,
              "marker_x": 20.0, "ped_obj": 0}
        out = aux_targets(sc)
        assert out.shape == (8,)
        np.testing.assert_allclose(out, _a(1, -0.5, 0, 1, 1, 0.25, 0, 0))


def test_unknown_form_raises():
    with pytest.raises(ValueError):
        aux_targets({"objects": [_o("ball", 16.0)], "band": "A"})
    with pytest.raises(ValueError):
        aux_targets({"band": "A"})


def _old_aux(sc):
    """Verbatim pre-R7 inline implementation (zeros for F1/F3/TF)."""
    aux = np.zeros(8, dtype=np.float32)
    if "objects" in sc and "obj_slot" in sc and "goals" not in sc:
        gx = {"tile_a": sc.get("tile_xa"), "tile_b": sc.get("tile_xb"),
              "ped": sc.get("ped_x")}[sc["goal_slot"]]
        sc = dict(sc)
        sc["goals"] = [[sc["obj_slot"], gx]]
    if "objects" in sc and "goals" in sc:
        goals = {g[0]: g[1] for g in sc["goals"]} \
            if isinstance(sc["goals"][0], list) else {}
        for slot, ospec in enumerate(sc["objects"][:2]):
            b = slot * 4
            aux[b] = 1.0
            aux[b + 1] = ospec["x0"] / 32.0 - 1.0
            gx = goals.get(slot)
            aux[b + 2] = (gx / 32.0 - 1.0) if gx is not None else 0.0
            aux[b + 3] = 1.0 if ospec["shape"] == "block" else 0.0
    return aux


INVARIANT = ["r45_corpus_t1", "r45_corpus_t1rec", "r45_corpus_t2",
             "r45_corpus_t2rec", "r4_corpus_marker_xl", "r3_corpus_push2",
             "r2_corpus_primary"]


@pytest.mark.parametrize("name", INVARIANT)
def test_invariant_corpora_byte_identical(name):
    d = os.path.join(ROOT, "runs", name)
    if not os.path.exists(os.path.join(d, "index.json")):
        pytest.skip(f"{d} not present")
    from toy_wm.data.schema import read_episode
    rows = json.load(open(os.path.join(d, "index.json")))["episodes"][:25]
    for r in rows:
        _, meta = read_episode(os.path.join(d, f"{r['episode_id']}.npz"))
        assert aux_targets(meta["scene"]).tobytes() == \
            _old_aux(meta["scene"]).tobytes()
