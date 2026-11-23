"""R9 #44 (stacking, destination `obj`) through the world-model pipeline:
stack episodes through the predictor's dataset, loss, E-branch and
evaluator; the chooser's score for a stack instruction on synthetic
forecasts (the resting point on top of the FORECAST base, the same
Euclidean norm and 0.25 u rounding as the tile and pedestal scores); and
placement scores bit-identical to the code before #44 on frozen cases."""

import importlib.util
import json
import math
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toy_wm.data.collect import any_scene_from_dict, run_collection  # noqa: E402
from toy_wm.wm import evaluate as EV  # noqa: E402
from toy_wm.wm import branch as BR  # noqa: E402
from toy_wm.wm.dataset import load_wm_corpus  # noqa: E402
from toy_wm.wm.model import build_model, save_checkpoint, wm_config  # noqa: E402
from toy_wm.wm.state import denorm_pos  # noqa: E402
from toy_wm.world.constants import CONSTANTS as C  # noqa: E402
from toy_wm.world.scenes import object_half_width  # noqa: E402
from toy_wm.world.scenes4 import DEST_OBJ  # noqa: E402
from toy_wm.world.world import World  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STACK_SUITE = os.path.join(ROOT, "suites", "suite_f5_stack_v1.json")
HELDOUT_SUITE = os.path.join(ROOT, "suites", "suite_f5_heldout_v1.json")


@pytest.fixture(scope="module")
def H():
    sys.path.insert(0, os.path.join(ROOT, "research", "artifacts"))
    try:
        spec = importlib.util.spec_from_file_location(
            "r9h_chooser_stack_t",
            os.path.join(ROOT, "research", "artifacts", "r9h_chooser.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


def _suite_scene(path, pred):
    with open(path) as f:
        rows = json.load(f)["scenes"]
    for r in rows:
        sc = any_scene_from_dict(r["scene"])
        if pred(sc):
            return sc
    raise AssertionError("no such scene in the suite")


def _stack_scene(target_shape):
    return _suite_scene(STACK_SUITE, lambda s: s.goal_kind == "obj"
                        and s.objects[s.target_idx].shape == target_shape)


# ------------------------------------------------------------ the chooser

def test_stack_score_measures_to_the_top_of_the_forecast_base(H):
    for shape in ("ball", "block"):
        sc = _stack_scene(shape)
        assert sc.pair[1] == DEST_OBJ
        assert sc.objects[sc.base_idx].shape == "block"
        ht = object_half_width(shape, C)
        hb = C.block_half
        bx, bz = 33.25, C.ground_z + hb + 0.4   # the base, moved off its start
        assert bx != sc.goal_x
        top = bz + hb + ht
        eff = (bx + 1.0, top + 5.0)
        # resting on the forecast base: 0
        s_on = H.score_of((bx, top, *eff, bx, bz), sc, C)
        assert s_on[0] == 0.0
        assert H.goal_at((0, 0, 0, 0, bx, bz), sc, C) == (bx, top)
        # hovering 3 u above it: 3; beside it at ground level, 8 u away
        s_hov = H.score_of((bx, top + 3.0, *eff, bx, bz), sc, C)
        assert s_hov[0] == 3.0
        gz = C.ground_z + ht
        s_side = H.score_of((bx + 8.0, gz, *eff, bx, bz), sc, C)
        assert s_side[0] == round(math.hypot(8.0, gz - top) / 0.25) * 0.25
        assert s_on < s_hov < s_side
        # the goal follows the base of THIS forecast, never the scene's
        # static goal_x (the base's start x)
        moved = H.score_of((bx, top, *eff, bx + 5.0, bz), sc, C)
        assert moved[0] == 5.0
        static = H.score_of((sc.goal_x, top, *eff, bx, bz), sc, C)
        assert static[0] == round(abs(sc.goal_x - bx) / 0.25) * 0.25
        # the tie is the gripper-to-target distance, as for placement
        assert s_on[1] == math.hypot(1.0, 5.0)
        # the exact arithmetic of the note (research/artifacts/r9t_wm_stack.md)
        p = (21.3, 17.9, 20.0, 25.0, 23.1, C.ground_z + hb)
        d = math.hypot(p[0] - p[4], p[1] - (p[5] + hb + ht))
        assert H.score_of(p, sc, C) == (round(d / 0.25) * 0.25,
                                         math.hypot(p[2] - p[0], p[3] - p[1]))


def test_stack_refusals(H):
    sc = _stack_scene("ball")
    with pytest.raises(ValueError, match="moves with the base"):
        H.goal_of(sc, C)
    with pytest.raises(ValueError, match="positions"):
        H.score_of((1.0, 2.0, 3.0, 4.0), sc, C)
    w = World(sc, C)
    with pytest.raises(ValueError, match="KIN"):
        H.kin_positions(w, sc, np.zeros((8, 3), np.float32), C)
    # a base that is not a block refuses (scenes4 cannot bind one; a
    # stand-in scene checks the chooser's own guard)
    fake = types.SimpleNamespace(goal_kind="obj", target_idx=0, base_idx=1,
                                 objects=[types.SimpleNamespace(shape="block"),
                                          types.SimpleNamespace(shape="ball")])
    with pytest.raises(ValueError, match="not a block"):
        H.score_of((0, 0, 0, 0, 10.0, 10.0), fake, C)


# score_of on frozen cases, computed with the code BEFORE #44 (positions
# then had four numbers): (heldout-suite scene index, pos, d hex, g hex)
OLD_CASES = [
    (0, (22.135, 12.448, 40.452, 8.056), '0x1.e000000000000p+3', '0x1.2d610b8767054p+4'),
    (0, (34.009, 24.479, 7.248, 32.416), '0x1.d800000000000p+3', '0x1.be9c7e490dd80p+4'),
    (0, (6.1, 28.284, 7.912, 9.08), '0x1.2000000000000p+5', '0x1.34a0f5619eb34p+4'),
    (2, (27.773, 50.304, 10.933, 16.501), '0x1.2800000000000p+5', '0x1.2e1f9ea9f2c4bp+5'),
    (2, (39.136, 57.072, 36.318, 26.214), '0x1.8200000000000p+5', '0x1.efc8507e6ada3p+4'),
    (2, (58.67, 6.609, 52.074, 20.218), '0x1.6e00000000000p+5', '0x1.e3f180d440187p+3'),
    (9, (12.078, 10.596, 21.275, 49.703), '0x1.0000000000000p-1', '0x1.416425caf23aep+5'),
    (9, (14.121, 36.57, 39.779, 24.854), '0x1.ac00000000000p+4', '0x1.c34d2b3e180fbp+4'),
    (9, (34.674, 7.516, 7.338, 15.534), '0x1.6c00000000000p+4', '0x1.c7cd58010688fp+4'),
    (11, (42.102, 27.945, 21.592, 36.791), '0x1.c800000000000p+3', '0x1.65619fbf4bc45p+4'),
    (11, (29.378, 20.787, 48.485, 43.144), '0x1.5000000000000p+4', '0x1.d68ce89cc85f4p+4'),
    (11, (17.669, 36.168, 33.411, 53.008), '0x1.3000000000000p+5', '0x1.70d51f2865298p+4'),
]


def test_placement_scores_bit_identical_to_before(H):
    with open(HELDOUT_SUITE) as f:
        rows = json.load(f)["scenes"]
    kinds = set()
    for i, pos, dh, gh in OLD_CASES:
        sc = any_scene_from_dict(rows[i]["scene"])
        kinds.add((sc.goal_kind, sc.objects[sc.target_idx].shape))
        # the base entries are not read for a placement instruction
        for base in ((0.0, 0.0), (float("nan"), float("nan")), (50.0, 9.0)):
            d, g = H.score_of(pos + base, sc, C)
            assert d.hex() == dh and g.hex() == gh
        assert H.goal_at(pos + (0.0, 0.0), sc, C) == H.goal_of(sc, C)
    assert kinds == {("tile", "block"), ("tile", "ball"), ("ped", "block"),
                     ("ped", "ball")}


def test_sim_positions_carry_the_base(H):
    sc = _stack_scene("ball")
    w = World(sc, C)
    plan = np.zeros((8, 3), np.float32)
    pos = H.sim_positions(w, sc, plan)
    assert len(pos) == H.N_POS == 6
    w2 = World(sc, C)
    for a in plan:
        w2.step(a)
    t, b = w2.engine.bodies[sc.target_idx], w2.engine.bodies[sc.base_idx]
    assert pos == (t.x, t.z, w2.engine.eff_x, w2.engine.eff_z, b.x, b.z)
    assert abs(pos[4] - sc.goal_x) < 1e-6      # a resting base stays put


def test_wm_forecast_reads_the_base_slot(H):
    torch.manual_seed(3)
    m = build_model(wm_config("slots")).eval()
    sc = _stack_scene("block")
    w = World(sc, C)
    frame = w.render_obs()
    prop = np.asarray(w.proprio(), np.float32)
    g = np.random.RandomState(1)
    plans = g.uniform(-1, 1, (4, 8, 3)).astype(np.float32)
    pos = np.asarray(H.wm_positions(m, frame, frame, prop, sc, plans, "cpu"))
    assert pos.shape == (4, 6)
    tc = sc.objects[sc.target_idx].color_idx
    bc = sc.objects[sc.base_idx].color_idx
    assert H.read_columns(sc) == [2 * tc, 2 * tc + 1, 8, 9, 2 * bc, 2 * bc + 1]
    with torch.no_grad():
        z = EV.encode_np(m, frame[None], frame[None], prop[None], "cpu", 1)
        r = EV.roll_readout(m, z.expand(4, -1).contiguous(),
                            np.stack([H.binarised(p) for p in plans]),
                            "cpu", 4)[:, -1]
    np.testing.assert_allclose(pos, denorm_pos(r[:, H.read_columns(sc)]),
                               atol=1e-6)
    sc_ = [H.score_of(tuple(p), sc, C) for p in pos]
    assert all(math.isfinite(s[0]) and math.isfinite(s[1]) for s in sc_)


# ------------------------------------------- stack episodes, predictor side

@pytest.fixture(scope="module")
def stack_set(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("wm_stack_set"))
    run_collection("demos", "", 3, "test_wm_stack_set", ["stack"],
                   "teacher:auto4_v3", 0.0, out, "", "commanded",
                   None, None, None, None)
    return out


def test_stack_episodes_through_the_dataset(stack_set):
    with open(os.path.join(stack_set, "index.json")) as f:
        idx = json.load(f)["episodes"]
    assert len(idx) == 3 and all(e["band"].endswith("-obj") for e in idx)
    assert all(e["success"] for e in idx)
    ds, rep = load_wm_corpus([stack_set], "cpu")
    assert rep["episodes"] == 3 and rep["anchors"] > 0
    # the last frame of each episode: the target's label rests on the
    # base's (state.py layout: colour c at [2c, 2c+1], normalised)
    start = 0
    for e in idx:
        from toy_wm.data.schema import read_episode
        _arr, meta = read_episode(os.path.join(stack_set, e["episode_id"] + ".npz"))
        sc = any_scene_from_dict(meta["scene"])
        last = start + int(meta["T"])
        tc = sc.objects[sc.target_idx].color_idx
        bc = sc.objects[sc.base_idx].color_idx
        st = denorm_pos(ds.state[last].numpy().astype(np.float64))
        ht = object_half_width(sc.objects[sc.target_idx].shape, C)
        assert abs(st[2 * tc] - st[2 * bc]) <= C.block_half
        assert abs(st[2 * tc + 1] - (st[2 * bc + 1] + C.block_half + ht)) <= 0.5
        assert float(ds.state_mask[last, 2 * tc]) == 1.0
        assert float(ds.state_mask[last, 2 * bc]) == 1.0
        start = last + 1
    assert start == rep["frames"]
    torch.manual_seed(0)
    m = build_model(wm_config("slots"))
    gen = torch.Generator().manual_seed(0)
    total, parts = m.loss(ds.batch(ds.draw(4, gen), m.cfg.sup_every))
    assert torch.isfinite(total) and set(parts) == set(m.loss_parts)
    total.backward()


def test_stack_episodes_through_branch_and_evaluate(stack_set, tmp_path):
    A, rep = BR.build([("stack", stack_set)], 3, 0, 16, "suite/test_wm_stack/branch")
    assert rep["n_anchors"] == 3 and rep["max_b0_continuation_diff"] == 0.0
    bdir = tmp_path / "branch"
    bdir.mkdir()
    np.savez_compressed(bdir / "branch.npz", **A)
    with open(bdir / "branch.json", "w") as f:
        json.dump(rep, f)
    torch.manual_seed(0)
    ck = str(tmp_path / "ckpt.pt")
    save_checkpoint(ck, build_model(wm_config("slots")),
                    {"step": 0, "seed": 0, "corpora": ["x"], "corpus_report": {}})
    out = str(tmp_path / "eval")
    old = sys.argv
    sys.argv = ["evaluate", "--ckpt", ck, "--sets", f"stack:{stack_set}",
                "--branch", str(bdir), "--device", "cpu", "--batch", "32",
                "--max-episodes-per-set", "0", "--out", out]
    try:
        EV.main()
    finally:
        sys.argv = old
    with open(os.path.join(out, "eval.json")) as f:
        ev = json.load(f)
    assert ev["sets"]["stack"]["cases"] > 0
