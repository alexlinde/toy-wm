"""R6 family registry, suite census sizes, tracker dispatch regression."""

import glob
import hashlib
import json
import os

import numpy as np
import pytest

from toy_wm.data.collect import (any_scene_from_dict, scene_dict_of,
                                 scene_hash_of, task_family_of)
from toy_wm.eval.truth import make_tracker
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.families import FAMILIES, rl_scene, t_max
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
}
NEW_SUITES = {
    "suite_rl6dev_f1_v1.json": 24, "suite_rl6dev_f2_v1.json": 24,
    "suite_rl6dev_f3_v1.json": 24,
    "suite_rl6dev_f4_v1.json": 24,           # R7 amendment #2
}


def _suite(fn):
    with open(os.path.join(REPO, "suites", fn)) as f:
        return json.load(f)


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
    for fn, n in NEW_SUITES.items():
        suite = _suite(fn)
        assert len(suite["scenes"]) == n, fn
        name = suite["suite_name"]
        assert fn == f"suite_{name}.json"
        for rec in suite["scenes"]:
            assert any_scene_from_dict(rec["scene"]).seed_path.startswith(
                f"suite/{name}/")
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
    assert FAMILIES == ("f1", "f2", "f3", "f4")
    assert [t_max(f, C) for f in FAMILIES] == [150, 300, 150, 150]
    with pytest.raises(ValueError):
        t_max("f9", C)


def test_rl_scene_deterministic_disjoint_and_generators():
    from toy_wm.world.scenes import SceneSpec
    from toy_wm.world.scenes2 import Scene2Spec
    from toy_wm.world.scenes3 import Scene3Spec
    from toy_wm.world.families import RL_CELLS4
    from toy_wm.world.scenes4 import Task4Spec
    types = {"f1": SceneSpec, "f2": Scene2Spec, "f3": Scene3Spec,
             "f4": Task4Spec}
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
            assert bands == {"A", "B", "C"}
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
    """RL/footholds/distil F4 cells = INSTRUCTIONS4 minus R4's held-out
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
