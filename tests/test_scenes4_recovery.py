"""R7 amendment #12: F4 near-miss recovery starts (recovery_scene4), the
World pedestal-spawn rule, and the collect `commanded_rec` task."""

import glob
import json
import os

import numpy as np

from toy_wm.data.collect import CELLS4, run_collection
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.rng import rng_for
from toy_wm.world.scenes import object_half_width, rest_z
from toy_wm.world.scenes4 import (GOALS4, INSTRUCTIONS4, REC4_OFFSET,
                                  REC4_PED_MODES, RecoveryInfeasible,
                                  bind_instruction,
                                  generate_scene4, recovery_scene4)
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (seed_path, obj_slot, goal_slot, ped mode, pinned target x0)
GOLDEN = [
    ("testrec/g0", 0, "tile_a", "on", 36.25),
    ("testrec/g0", 0, "ped", "on", 19.25),
    ("testrec/g4", 0, "ped", "beside", 26.5),
]


def _mode(sp):
    return rng_for(sp + "/recovery").choice(REC4_PED_MODES)


def test_golden_and_base_unchanged():
    for sp, slot, goal, mode, x0 in GOLDEN:
        assert _mode(sp) == mode
        s = recovery_scene4(sp, slot, goal, C)
        assert s == recovery_scene4(sp, slot, goal, C)
        assert s.objects[slot].x0 == x0
        b = generate_scene4(sp, C)
        assert s.objects[1 - slot] == b.objects[1 - slot]
        assert s.objects[slot].shape == b.objects[slot].shape
        assert (s.tile_xa, s.tile_xb, s.ped_x, s.eff_x0, s.eff_z0) == \
            (b.tile_xa, b.tile_xb, b.ped_x, b.eff_x0, b.eff_z0)
        assert s.scene_id == b.scene_id + "_rec"
        assert s.seed_path == sp


def test_properties():
    tried = failed = 0
    for k in range(40):
        sp = f"testrec/p{k}"
        mode = _mode(sp)
        for (o, g) in INSTRUCTIONS4:
            tried += 1
            try:
                s = recovery_scene4(sp, o, g, C)
            except RecoveryInfeasible:  # 50 rejected tries (by contract)
                failed += 1
                continue
            t = bind_instruction(s, o, g, False)
            tgt, oth = s.objects[o], s.objects[1 - o]
            w = object_half_width(tgt.shape, C)
            wo = object_half_width(oth.shape, C)
            x = tgt.x0
            assert C.wall_x_lo + w + 1.0 <= x <= C.wall_x_hi - w - 1.0
            assert abs(x - oth.x0) >= w + wo + 1.0
            d = abs(x - t.goal_x)
            if g != "ped" or mode == "on":
                assert REC4_OFFSET[0] <= d <= REC4_OFFSET[1]
                assert d > C.tol_success
            else:
                assert abs(x - s.ped_x) >= C.ped_half_w + w
            if g != "ped":
                assert abs(x - s.ped_x) >= C.ped_half_w + w
    # rare, deterministic dead-ends (mostly ped "beside" blocked by the
    # other object / wall) raise by contract; they must stay rare
    assert failed <= 0.05 * tried


def test_world_spawn():
    sp = "testrec/g0"
    s = recovery_scene4(sp, 0, "ped", C)          # mode "on"
    t = bind_instruction(s, 0, "ped", False)
    w = World(t, C)
    b = w.engine.bodies[0]
    rz = rest_z(t.objects[0].shape, C)
    assert b.z == rz + C.ped_height
    x0, z0 = b.x, b.z
    for _ in range(20):
        w.step(np.array([0.0, 0.0, 0.0]))
    b = w.engine.bodies[0]
    assert abs(b.x - x0) < 0.05 and abs(b.z - z0) < 0.05
    s = recovery_scene4(sp, 0, "tile_a", C)
    w = World(bind_instruction(s, 0, "tile_a", False), C)
    assert w.engine.bodies[0].z == rz


def test_no_op_on_committed_suites():
    n = 0
    for path in sorted(glob.glob(os.path.join(REPO, "suites", "*.json"))):
        with open(path) as f:
            suite = json.load(f)
        for rec in suite["scenes"]:
            sc = rec["scene"]
            if sc.get("ped_x") is None:
                continue
            for o in sc["objects"]:
                hw = object_half_width(o["shape"], C)
                assert abs(o["x0"] - sc["ped_x"]) >= C.ped_half_w + hw, path
                n += 1
    assert n > 0


def test_collect_smoke(tmp_path):
    out = str(tmp_path / "rec")
    idx = run_collection("demos", "", 6, "testrec/smoke", list(CELLS4),
                         "teacher:auto4", 0.0, out, "", "commanded_rec", 1,
                         "ddpm100", "")
    assert idx["counts"]["total"] == 6
    assert len(idx["episodes"]) == 6
    assert [e["band"] for e in idx["episodes"]] == list(CELLS4)
