"""R6 families: scenes6 golden vectors, trackers, dispatch regression,
suites, family registry, feasibility witnesses (design §5)."""

import ast
import glob
import hashlib
import json
import os

import numpy as np
import pytest

from witness_tf import CraneWitness
from toy_wm.data.collect import (any_scene_from_dict, scene_dict_of,
                                 scene_hash_of, task_family_of)
from toy_wm.data.rollout import rollout
from toy_wm.eval.truth import (ConjunctiveTracker, PlaceTracker,
                               SuccessTracker, TF1Tracker, TF2Tracker,
                               make_tracker)
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.engine import Engine
from toy_wm.world.families import FAMILIES, rl_scene, t_max
from toy_wm.world.raster import draw_scene_256
from toy_wm.world.scenes import ObjectSpec
from toy_wm.world.scenes6 import (Scene6TF1, Scene6TF2, generate_tf1,
                                  generate_tf2, scene6_from_dict,
                                  scene6_hash, scene6_to_dict)
from toy_wm.world.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# sha256 of every pre-R6 suite file: R6 must not change any of them.
EXISTING_SUITE_SHA = {
    "suite_dev_v1.json": "07bd5329685a2b6dcdaca7d9f4cdb26cd43b8e5ae982f0398a593fd505daea6d",
    "suite_f3_dev_v1.json": "2c3b09f9cbd4c9ac224464c4d008375d437967c652a3298ca89715e19c51ae1b",
    "suite_f3_heldout_v1.json": "ea8812396f41f0ef2187df4af7c852f1d0822d15004cf0b3f8b27bbadeaf62b0",
    "suite_f4_dev_marker_v1.json": "8411f35cdef0f891d7392b1bbfe66d3a610da6d4b328bebae985f5bda5ee108a",
    "suite_f4_dev_small_marker_v1.json": "be6086392807b299a75f006ac900ddfcb2535ee9704fc973dc6553f9325b29a6",
    "suite_f4_dev_small_v1.json": "22347ee03b625af0d4bbe3b97f4299a8ccf937bb24668b48fce1774b4be4e463",
    "suite_f4_dev_v1.json": "e52098079dfcc5d2b12ce7026c0ea9abd0346c3d7ec0dbfd0b9483bc284ef271",
    "suite_f4_heldout_marker_v1.json": "a52231fb70dce71f172cdf7bb97f16bedac7243b351cc563bb065fbc4ad0f856",
    "suite_f4_heldout_v1.json": "e94b9f89933b7caaf8929ab823219a96b55bb057a65c2c000453490107f851ad",
    "suite_r1_heldout_v1.json": "eb0daeeca1550c479163217665f2445ed57bb68ed72c5fcb80b8b29f6849f96a",
    "suite_r2_dev_v1.json": "f1b462ceb781ee518d5471b8f85514ace5b9055901e6c6530379a99d5d9766e6",
    "suite_r2_heldout_v1.json": "711097a728d7f7b3409ac44850a81174dd07af8b6fe1ece8b0d21d0ee81cd4ae",
    "suite_t1_dev_v1.json": "0087c0fac02313ee5782996fa234c4538dca2f707e158d9d33edc0a07991b2e6",
    "suite_t1_heldout_v1.json": "e2a5e37a4613499e3867d028ab28c0ce119b6d371d84637cc06860a7b740cbfa",
    "suite_t2_dev_v1.json": "a5a47fece9a61b0893880079e646620c67b84c9fa5c9f7eb2401cb77474f30b5",
    "suite_t2_heldout_v1.json": "f390d2c5d553801348ac18c9634cd18e5a953cef0eb8e390a2065661077bccde",
}
NEW_SUITES = {
    "suite_tf1_heldout_v1.json": 36, "suite_tf1_dev_v1.json": 24,
    "suite_tf2_heldout_v1.json": 36, "suite_tf2_dev_v1.json": 24,
    "suite_rl6dev_f1_v1.json": 24, "suite_rl6dev_f2_v1.json": 24,
    "suite_rl6dev_f3_v1.json": 24, "suite_rl6dev_tf1_v1.json": 24,
    "suite_rl6dev_tf2_v1.json": 24,
    "suite_rl6dev_f4_v1.json": 24,           # R7 amendment #2
}


def _suite(fn):
    with open(os.path.join(REPO, "suites", fn)) as f:
        return json.load(f)


# ------------------------------------------------------------ golden vectors

GOLDEN_TF1 = {
    "test/golden/tf1/0": {"band": "T", "eff_x0": 21.25, "eff_z0": 29.75,
                          "marker_x": 18.25, "ped_obj": 0, "ped_x": 49.25,
                          "xs": [10.0, 31.0], "shapes": ["ball", "block"]},
    "test/golden/tf1/1": {"band": "T", "eff_x0": 32.0, "eff_z0": 42.0,
                          "marker_x": 48.75, "ped_obj": 1, "ped_x": 24.25,
                          "xs": [9.0, 38.75], "shapes": ["block", "ball"]},
}
GOLDEN_TF2 = {
    "test/golden/tf2/0": {"eff_x0": 18.25, "eff_z0": 40.5,
                          "xs": [43.25, 27.75]},
    "test/golden/tf2/1": {"eff_x0": 39.0, "eff_z0": 28.5,
                          "xs": [47.0, 15.5]},
}


def test_golden_draw_order_tf1():
    for path, g in GOLDEN_TF1.items():
        s = generate_tf1(path, C)
        assert (s.band, s.eff_x0, s.eff_z0, s.marker_x, s.ped_obj,
                s.ped_x) == (g["band"], g["eff_x0"], g["eff_z0"],
                             g["marker_x"], g["ped_obj"], g["ped_x"])
        assert [o.x0 for o in s.objects] == g["xs"]
        assert [o.shape for o in s.objects] == g["shapes"]


def test_golden_draw_order_tf2():
    for path, g in GOLDEN_TF2.items():
        s = generate_tf2(path, C)
        assert (s.eff_x0, s.eff_z0) == (g["eff_x0"], g["eff_z0"])
        assert [o.x0 for o in s.objects] == g["xs"]
        assert all(o.shape == "block" for o in s.objects)


def test_golden_hashes():
    assert scene6_hash(generate_tf1("test/golden/tf1/0", C)) == \
        "33907c7d40deb8e3b442bcf008cd638462853d45375e62ef1f7bb43dd33cca94"
    assert scene6_hash(generate_tf2("test/golden/tf2/0", C)) == \
        "d4cd6d26aac9c56411c2df1ebe9aae235a2cd383221da09b8f87e046577a8751"


def test_grid_and_layout_constraints():
    for i in range(150):
        s1 = generate_tf1(f"test/constraints/tf1/{i}", C)
        s2 = generate_tf2(f"test/constraints/tf2/{i}", C)
        for v in (s1.ped_x, s1.marker_x, s1.eff_x0, s1.eff_z0,
                  *[o.x0 for o in s1.objects + s2.objects]):
            assert v * 4 == int(v * 4)          # 0.25-u grid
        assert {o.shape for o in s1.objects} == {"block", "ball"}
        assert abs(s1.marker_x - s1.ped_x) >= 16.0
        for o in s1.objects:
            assert abs(o.x0 - s1.ped_x) >= C.ped_half_w + 4.0 + 3.0
            assert abs(o.x0 - s1.marker_x) >= 8.0
            assert 9.0 <= o.x0 <= 55.0
        assert abs(s1.objects[0].x0 - s1.objects[1].x0) >= 12.0
        assert abs(s2.objects[0].x0 - s2.objects[1].x0) >= 14.0
        assert s1.goals[0][0] != s1.goals[1][0]


def test_roundtrip_and_collect_dispatch():
    for gen, fam in ((generate_tf1, "tf1"), (generate_tf2, "tf2")):
        s = gen(f"test/rt/{fam}/0", C)
        d = scene_dict_of(s)
        assert d == scene6_to_dict(s) and d["v"] == 6 and d["kind"] == fam
        back = any_scene_from_dict(json.loads(json.dumps(d)))
        assert back == s and scene_hash_of(back) == scene_hash_of(s)
        assert task_family_of(s) == fam
    with pytest.raises(ValueError):
        scene6_from_dict({"kind": "tf9", "objects": []})


def test_tf2_has_no_goal_cue():
    s = generate_tf2("test/cue/tf2/0", C)
    w = World(s, C)
    assert w.observable_state().goals == ()
    ref = draw_scene_256(
        C, (s.eff_x0, s.eff_z0), False,
        [{"shape": "block", "color_idx": i, "x": o.x0, "z": C.ground_z + 4.0,
          "angle": 0.0} for i, o in enumerate(s.objects)], [], None, None)
    assert np.array_equal(w.render256(), ref)      # no marker, no pedestal


def test_tf1_renders_pedestal_and_two_markers():
    s = generate_tf1("test/cue/tf1/0", C)
    w = World(s, C)
    assert len(w.observable_state().goals) == 2
    assert w.observable_state().ped_x == s.ped_x


# ----------------------------------------------------------------- trackers

def _priv(*objs):
    """objs: (x, z, vx, vz) per object."""
    out = [0.0, 0.0]
    for x, z, vx, vz in objs:
        out += [x, z, 0.0, vx, vz]
    return np.array(out, dtype=np.float32)


def _hold(tr, priv, n=None):
    n = C.hold_steps if n is None else n
    fired = False
    for _ in range(n):
        fired = tr.update(priv)
    return fired


def test_tf1_symmetric_predicate():
    ped_z = C.ground_z + C.ped_height + 4.0
    gnd_z = C.ground_z + 4.0
    for a_on_ped in (True, False):
        tr = TF1Tracker(C, ("block", "ball"), 20.0, 44.0)
        pa = (20.5, ped_z, 0, 0)
        gb = (43.0, gnd_z, 0, 0)
        pb = (20.5, ped_z, 0, 0)
        ga = (43.0, gnd_z, 0, 0)
        priv = _priv(pa, gb) if a_on_ped else _priv(ga, pb)
        assert not _hold(tr, priv, C.hold_steps - 1)
        assert tr.update(priv)
        assert tr.dist(priv) <= C.tol_success
    # both on the ground at the marker / both at the pedestal: no
    tr = TF1Tracker(C, ("block", "ball"), 20.0, 44.0)
    assert not _hold(tr, _priv((44.0, gnd_z, 0, 0), (44.0, gnd_z, 0, 0)), 30)
    tr = TF1Tracker(C, ("block", "ball"), 20.0, 44.0)
    assert not _hold(tr, _priv((20.0, ped_z, 0, 0), (20.0, ped_z, 0, 0)), 30)
    # carried (airborne) at the marker: not on the ground
    tr = TF1Tracker(C, ("block", "ball"), 20.0, 44.0)
    assert not _hold(tr, _priv((20.0, ped_z, 0, 0), (44.0, 30.0, 0, 0)), 30)
    # moving: resets
    tr = TF1Tracker(C, ("block", "ball"), 20.0, 44.0)
    assert not _hold(tr, _priv((20.0, ped_z, 0, 0), (44.0, gnd_z, 3.0, 0)), 30)
    # on the pedestal's x but on the ground (leaning): not placed
    tr = TF1Tracker(C, ("block", "ball"), 20.0, 44.0)
    assert not _hold(tr, _priv((20.0, gnd_z, 0, 0), (44.0, gnd_z, 0, 0)), 30)


def test_tf2_symmetric_predicate_and_displacement_settle():
    g = C.ground_z + C.block_half
    for lo, hi in ((0, 1), (1, 0)):
        tr = TF2Tracker(C)
        pos = [None, None]
        pos[lo] = (30.0, g, 0.0, -1.0)           # vz ~ -g*dt: resting stack
        pos[hi] = (31.5, g + 8.0 - 0.01, 0.0, -1.0)
        priv = _priv(*pos)
        assert not _hold(tr, priv, C.hold_steps)  # 1st update never settled
        assert tr.update(priv)
    # tolerance edges
    tr = TF2Tracker(C)
    assert not _hold(tr, _priv((30.0, g, 0, 0), (32.5, g + 8.0, 0, 0)), 30)
    tr = TF2Tracker(C)
    assert not _hold(tr, _priv((30.0, g, 0, 0), (30.0, g + 7.0, 0, 0)), 30)
    # bottom not on the ground (both in the air)
    tr = TF2Tracker(C)
    assert not _hold(tr, _priv((30.0, g + 5, 0, 0), (30.0, g + 13, 0, 0)), 30)
    # moving blocks: displacement exceeds limit
    tr = TF2Tracker(C)
    for k in range(30):
        assert not tr.update(_priv((30.0 + 0.5 * k, g, 0, 0),
                                   (30.0 + 0.5 * k, g + 8.0, 0, 0)))


def test_resting_stack_velocity_is_unsettleable_by_speed():
    """The measured fact behind TF2's displacement-based 'settled': a
    resting block stack in the frozen engine reports |v| ~ g*dt > v_settle."""
    e = Engine(C, [("block", 4.0, C.block_mass, 30.0, 10.0),
                   ("block", 4.0, C.block_mass, 30.5, 18.5)], 10.0, 40.0,
               None)
    for _ in range(30):
        e.control_step(0.0, 0.0, False)
    assert abs(e.bodies[1].vz) > C.v_settle
    assert abs(e.bodies[1].z - 18.0) < 0.1 and e.bodies[0].z == 10.0


def test_make_tracker_unknown_kind_fails_loudly():
    class Weird:
        tf_kind = "tf9"
    with pytest.raises(ValueError):
        make_tracker(C, Weird())


def test_make_tracker_kind_dispatch():
    assert isinstance(make_tracker(C, generate_tf1("t/d/1", C)), TF1Tracker)
    assert isinstance(make_tracker(C, generate_tf2("t/d/2", C)), TF2Tracker)


def _legacy_tracker_name(scene):
    """Verbatim pre-R6 make_tracker dispatch (class names only)."""
    from toy_wm.world.scenes2 import goals_of
    goals = goals_of(scene)
    kind = getattr(scene, "goal_kind", None)
    if kind == "tile":
        return "ConjunctiveTracker" if len(goals) > 1 else "SuccessTracker"
    if kind == "ped":
        return "PlaceTracker"
    if getattr(scene, "ped_x", None) is not None:
        return "PlaceTracker"
    return "SuccessTracker" if len(goals) == 1 else "ConjunctiveTracker"


def test_existing_suites_resolve_to_same_tracker_classes():
    seen = set()
    for fn in EXISTING_SUITE_SHA:
        for rec in _suite(fn)["scenes"]:
            sc = any_scene_from_dict(rec["scene"])
            name = type(make_tracker(C, sc)).__name__
            assert name == _legacy_tracker_name(sc), (fn, sc.seed_path)
            seen.add(name)
    assert seen == {"SuccessTracker", "PlaceTracker", "ConjunctiveTracker"}


# ------------------------------------------------------------------- suites

def test_existing_suite_files_byte_identical():
    for fn, sha in EXISTING_SUITE_SHA.items():
        with open(os.path.join(REPO, "suites", fn), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == sha, fn


def test_new_suites_reproduce_sizes_and_namespaces():
    from toy_wm.world.scenes import build_suite
    from toy_wm.world.scenes2 import build_suite2
    from toy_wm.world.scenes3 import build_suite3
    from toy_wm.world.scenes6 import build_suite6
    for fn, n in NEW_SUITES.items():
        suite = _suite(fn)
        assert len(suite["scenes"]) == n, fn
        name = suite["suite_name"]
        assert fn == f"suite_{name}.json"
        for rec in suite["scenes"]:
            assert any_scene_from_dict(rec["scene"]).seed_path.startswith(
                f"suite/{name}/")
    for name, kind, n in (("tf1_heldout_v1", "tf1", 36),
                          ("tf1_dev_v1", "tf1", 24),
                          ("tf2_heldout_v1", "tf2", 36),
                          ("tf2_dev_v1", "tf2", 24),
                          ("rl6dev_tf1_v1", "tf1", 24),
                          ("rl6dev_tf2_v1", "tf2", 24)):
        assert build_suite6(name, kind, n, C)["suite_hash"] == \
            _suite(f"suite_{name}.json")["suite_hash"]
    for name, b, per in (("rl6dev_f1_v1", build_suite, 8),
                         ("rl6dev_f2_v1", build_suite2, 8),
                         ("rl6dev_f3_v1", build_suite3, 8)):
        assert b(name, per, C)["suite_hash"] == \
            _suite(f"suite_{name}.json")["suite_hash"]
    from toy_wm.world.scenes4 import build_suite4
    f4 = _suite("suite_rl6dev_f4_v1.json")
    assert f4["marker"] is True and f4["n_scenes"] == 4
    assert build_suite4("rl6dev_f4_v1", 4, True, C)["suite_hash"] == \
        f4["suite_hash"]


def test_all_suites_scene_hashes_disjoint():
    owner = {}
    for fp in sorted(glob.glob(os.path.join(REPO, "suites", "*.json"))):
        fn = os.path.basename(fp)
        suite = _suite(fn)
        for rec in suite["scenes"]:
            h = rec["scene_hash"]
            # f4 marker/no-marker twins are IDENTICAL scenes by design
            # (same suite_name, different marker flag -> different hash)
            assert h not in owner or owner[h][0] == suite["suite_name"], \
                (fn, owner.get(h))
            owner[h] = (suite["suite_name"], fn)
    # the 9 new suites do not overlap any other suite at all
    new_names = {_suite(fn)["suite_name"] for fn in NEW_SUITES}
    for fn in NEW_SUITES:
        for rec in _suite(fn)["scenes"]:
            assert owner[rec["scene_hash"]][0] == _suite(fn)["suite_name"]
    assert len(new_names) == len(NEW_SUITES)


# ----------------------------------------------------------------- families

def test_family_registry_t_max():
    # append-only (replay/memory store FAMILIES.index)
    assert FAMILIES == ("f1", "f2", "f3", "tf1", "tf2", "f4")
    assert [t_max(f, C) for f in FAMILIES] == [150, 300, 150, 300, 150, 150]
    with pytest.raises(ValueError):
        t_max("f9", C)


def test_rl_scene_deterministic_disjoint_and_generators():
    from toy_wm.world.scenes import SceneSpec
    from toy_wm.world.scenes2 import Scene2Spec
    from toy_wm.world.scenes3 import Scene3Spec
    from toy_wm.world.families import RL_CELLS4
    from toy_wm.world.scenes4 import Task4Spec
    types = {"f1": SceneSpec, "f2": Scene2Spec, "f3": Scene3Spec,
             "tf1": Scene6TF1, "tf2": Scene6TF2, "f4": Task4Spec}
    cells4 = {f"o{o}_{g}" for o, g in RL_CELLS4}
    suite_hashes = set()
    for fp in glob.glob(os.path.join(REPO, "suites", "*.json")):
        suite_hashes |= {r["scene_hash"] for r in
                         json.load(open(fp))["scenes"]}
    for fam in FAMILIES:
        bands = set()
        for i in range(30):
            a = rl_scene(fam, f"rl6/{fam}", i, C, 0.0)
            b = rl_scene(fam, f"rl6/{fam}", i, C, 0.0)
            assert isinstance(a, types[fam]) and a == b
            assert scene_hash_of(a) not in suite_hashes
            assert a.seed_path.startswith(f"rl6/{fam}/")
            bands.add(a.band)
        if fam == "f4":
            assert bands == cells4 and a.marker is True
        else:
            assert bands == ({"T"} if fam.startswith("tf")
                             else {"A", "B", "C"})
        with pytest.raises(ValueError):
            rl_scene(fam, "suite/rl6dev_x", 0, C, 0.0)
    with pytest.raises(ValueError):
        rl_scene("f9", "rl6/x", 0, C, 0.0)


GOLDEN_BANDS_F2 = ['C', 'A', 'B', 'B', 'C', 'C', 'C', 'C']


def test_rl_band_draw_pinned():
    from toy_wm.world.families import rl_band, rl_cell
    assert [rl_band("f2", "rl6/f2", i) for i in range(8)] == \
        GOLDEN_BANDS_F2
    assert [rl_cell("rl6/f4", i) for i in range(8)] == GOLDEN_CELLS_F4


GOLDEN_CELLS_F4 = [(1, "tile_a"), (0, "ped"), (1, "tile_a"),
                   (1, "tile_a"), (1, "ped"), (0, "ped"), (0, "ped"),
                   (0, "tile_b")]


def test_rl_cells4_are_the_trained_cells():
    """RL/bootstrap/distil F4 cells = INSTRUCTIONS4 minus R4's held-out
    combination (no F4 demo corpus has it); 200 draws cover all 5 and
    never the held-out cell."""
    from toy_wm.world.families import RL_CELLS4, rl_cell
    from toy_wm.world.scenes4 import HELDOUT_COMBO, INSTRUCTIONS4
    assert HELDOUT_COMBO == (1, "tile_b")
    assert RL_CELLS4 == tuple(c for c in INSTRUCTIONS4 if c != HELDOUT_COMBO)
    assert {rl_cell("rl6/f4/x", i) for i in range(200)} == set(RL_CELLS4)


def test_rl_scene_f4_renders_like_the_marker_suite():
    """The RL env sees the suite's pixels: an rl6 F4 scene is exactly the
    collect demos-mode construction (demo_scene4 + bind marker=1), and a
    suite_f4_*_marker_v1 scene reset through EnvSlot renders byte-equal to
    World(scene).render_obs with the marker drawn (differs from its
    marker=0 twin)."""
    import dataclasses
    from toy_wm.rl.env import EnvSlot
    from toy_wm.world.families import rl_cell
    from toy_wm.world.scenes4 import bind_instruction, demo_scene4
    t = rl_scene("f4", "rl6/f4/t", 3, C, 0.0)
    o, g = rl_cell("rl6/f4/t", 3)
    assert t == bind_instruction(demo_scene4("rl6/f4/t", 3, C, frozenset()),
                                 o, g, True)
    rec = _suite("suite_f4_heldout_marker_v1.json")["scenes"][5]
    sc = any_scene_from_dict(rec["scene"])
    f0 = EnvSlot().reset("f4", sc, C)["frame"]
    assert np.array_equal(f0, World(sc, C).render_obs())
    assert not np.array_equal(
        f0, World(dataclasses.replace(sc, marker=False), C).render_obs())





# ---------------------------------------------------------------- witnesses

@pytest.mark.parametrize("kind", ["tf1", "tf2"])
def test_feasibility_witness_solves_dev_scenes(kind):
    scenes = _suite(f"suite_{kind}_dev_v1.json")["scenes"][:10]
    ok = 0
    for rec in scenes:
        sc = any_scene_from_dict(rec["scene"])
        res = rollout(sc, CraneWitness(C, kind), C, 0.0, sc.seed_path, False)
        ok += bool(res.success)
        assert res.T <= t_max(kind, C)
    assert ok >= 8, f"{kind}: witness solved {ok}/10"


def test_witness_never_imported_by_library_or_scripts():
    bad = []
    for sub in ("toy_wm", "scripts"):
        for dirpath, _d, files in os.walk(os.path.join(REPO, sub)):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                tree = ast.parse(open(path).read(), filename=path)
                for node in ast.walk(tree):
                    mods = []
                    if isinstance(node, ast.Import):
                        mods = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        mods = [node.module or ""] + \
                            [a.name for a in node.names]
                    if any("witness_tf" in m or "CraneWitness" in m
                           for m in mods):
                        bad.append(path)
    assert not bad, bad
