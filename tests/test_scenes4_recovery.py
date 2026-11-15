"""R7 amendment #12 (v5: R8 amendment #5): F4 near-miss recovery starts
(recovery_scene4) and the collect `commanded_rec` task."""

import glob
import json
import os

from toy_wm.data.collect import run_collection
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes import object_half_width, rest_z
from toy_wm.world.scenes4 import (INSTRUCTIONS4, REC4_OFFSET,
                                  RecoveryInfeasible, bind_instruction,
                                  build_suite4_rec, scene4_from_dict,
                                  scene4_hash, generate_scene4,
                                  recovery_scene4)
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (seed_path, obj_slot, goal_slot, pinned target x0); re-pinned at world
# v5 (offsets 7-12 u, no pedestal mode draw, v5 base geometry)
GOLDEN = [
    ("testrec/g0", 0, "tile_a", 55.25),
    ("testrec/g0", 0, "ped", 27.25),
    ("testrec/g4", 0, "ped", 38.0),
]


def test_golden_and_base_unchanged():
    for sp, slot, goal, x0 in GOLDEN:
        s = recovery_scene4(sp, slot, goal, C)
        assert s == recovery_scene4(sp, slot, goal, C)
        assert s.objects[slot].x0 == x0
        b = generate_scene4(sp, C)
        assert s.objects[1 - slot] == b.objects[1 - slot]
        assert s.objects[slot].shape == b.objects[slot].shape
        assert s.objects[slot].color_idx == b.objects[slot].color_idx
        assert (s.tile_xa, s.tile_xb, s.tile_colors, s.ped_x, s.eff_x0,
                s.eff_z0) == (b.tile_xa, b.tile_xb, b.tile_colors, b.ped_x,
                              b.eff_x0, b.eff_z0)
        assert s.scene_id == b.scene_id + "_rec"
        assert s.seed_path == sp


def test_properties():
    """Every near-miss start: at least REC4_OFFSET[0] = 7 u (> tol_success
    + 2) from its goal, inside the walls, clear of the other object, and
    never on (over) the pedestal; a tile goal's offset is in REC4_OFFSET,
    a pedestal goal's start is beside it on its open side."""
    tried = failed = 0
    assert REC4_OFFSET[0] >= C.tol_success + 2.0
    for k in range(40):
        sp = f"testrec/p{k}"
        for (o, g) in INSTRUCTIONS4:
            tried += 1
            try:
                s = recovery_scene4(sp, o, g, C)
            except RecoveryInfeasible:  # 50 rejected tries (by contract)
                failed += 1
                continue
            t = bind_instruction(s, o, g)
            tgt, oth = s.objects[o], s.objects[1 - o]
            w = object_half_width(tgt.shape, C)
            wo = object_half_width(oth.shape, C)
            x = tgt.x0
            assert C.wall_x_lo + w + 1.0 <= x <= C.wall_x_hi - w - 1.0
            assert abs(x - oth.x0) >= w + wo + 1.0
            assert abs(x - s.ped_x) >= C.ped_half_w + w      # never on it
            d = abs(x - t.goal_x)
            assert d >= REC4_OFFSET[0] > C.tol_success
            if g != "ped":
                assert d <= REC4_OFFSET[1]
            else:
                assert (x - s.ped_x) * (32.0 - s.ped_x) > 0  # open side
            assert World(t, C).engine.bodies[o].z == rest_z(tgt.shape, C)
    # deterministic dead-ends (wall / pedestal / other object block all 50
    # draws) raise by contract. v5's wider offsets make them commoner
    # than v4's ~4% (measured 2026-11-15: ~18% of the census rows)
    assert failed <= 0.25 * tried


def test_no_start_over_the_pedestal_in_committed_suites():
    """No committed scene starts an object over the pedestal footprint
    (World spawns every body at ground rest height; world v5 retired the
    on-the-pedestal near-miss start and its spawn rule)."""
    n = 0
    for path in sorted(glob.glob(os.path.join(REPO, "suites", "*.json"))):
        with open(path) as f:
            suite = json.load(f)
        for rec in suite["scenes"]:
            sc = rec["scene"]
            for o in sc["objects"]:
                hw = object_half_width(o["shape"], C)
                assert abs(o["x0"] - sc["ped_x"]) >= C.ped_half_w + hw, path
                n += 1
    assert n > 0


REC_SUITE = os.path.join(REPO, "suites", "suite_f5_recovery_v1.json")


def test_recovery_suite():
    with open(REC_SUITE) as f:
        suite = json.load(f)
    assert suite["recovery"] is True
    assert suite["n_rows"] == len(suite["scenes"])
    reb = build_suite4_rec("f5_recovery_v1", 44, C)
    assert reb["suite_hash"] == suite["suite_hash"]
    cells = {}
    for rec in suite["scenes"]:
        t = scene4_from_dict(rec["scene"])
        assert scene4_hash(t) == rec["scene_hash"]
        cells[(t.obj_slot, t.goal_slot)] = \
            cells.get((t.obj_slot, t.goal_slot), 0) + 1
        tgt = t.objects[t.obj_slot]
        hw = object_half_width(tgt.shape, C)
        assert abs(tgt.x0 - t.ped_x) >= C.ped_half_w + hw
        assert abs(tgt.x0 - t.goal_x) >= REC4_OFFSET[0]
        assert rec["scene"]["heldout"] is t.heldout
    assert set(cells) == set(INSTRUCTIONS4)
    own = {r["scene_hash"] for r in suite["scenes"]}
    for path in glob.glob(os.path.join(REPO, "suites", "*.json")):
        if path == REC_SUITE:
            continue
        with open(path) as f:
            other = json.load(f)
        assert not own & {r["scene_hash"] for r in other["scenes"]}, path
    # v5: 218 of 264 (scene, instruction) pairs are feasible (44 base scenes)
    assert suite["n_rows"] == 218
    assert all(n >= 30 for n in cells.values()), cells


def test_collect_smoke(tmp_path):
    out = str(tmp_path / "rec")
    idx = run_collection("demos", "", 6, "testrec/smoke", ["all"],
                         "teacher:auto4", 0.0, out, "", "commanded_rec",
                         "ddpm100", "", 8, 1, None, None, None)
    assert idx["counts"]["total"] == 6
    assert len(idx["episodes"]) == 6
    sk = idx["counts"]["skipped_indices"]
    assert sk["no_allowed"] == 0
    # episode i is scene <ns>/<i>: skipped indices leave gaps, counted
    last = max(int(e["seed_path"].rsplit("/", 1)[1]) for e in idx["episodes"])
    assert last + 1 == 6 + sk["infeasible"]
