import json
import os

import pytest

from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes4 import (build_suite4, scene4_from_dict,
                                  scene4_hash, scene4_to_dict)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_build_suite_deterministic():
    a = build_suite4("f5_dev_small_v1", 2, CONSTANTS)
    b = build_suite4("f5_dev_small_v1", 2, CONSTANTS)
    assert a["suite_hash"] == b["suite_hash"]


# ---- the committed world-v5 suites: stored results are keyed to these
# files. Pinned at world v5 (2026-11-15, R8 amendment #5): new scenes
# (colour draws, OBJ_TILE_CLEAR 7, near-miss offsets 7-12 u), scene dicts
# v=5 with tile_colors / band (pairing label) / heldout, 180-scene
# held-out census; the F4 suites were deleted. Re-pinned 2026-11-15 when
# the retired `marker` key left scene dicts and suite headers (scenes,
# ids, order and every other field unchanged; scene hashes move).
# Re-pinned 2026-11-23 at world v6 (R9 design #44): suite headers carry
# the world version and constants hash (every row and scene hash
# unchanged); the stacking census suite_f5_stack_v1 added.
KEPT_SUITE_SHA = {
    "suite_f5_dev_small_v1.json": "14c5e829370e8f9488607bb2c0ff3fdbb1154c44c52c532e607cc6dc7105049c",
    "suite_f5_dev_v1.json": "3c046dd8d28aa28bff81e28e6158b12cf80cc975189e35279d76d5dfe21f01bf",
    "suite_f5_heldout_v1.json": "e6a4024e0fd4d12cf165cf75a9719de502119a193f5029de805059f8887f7abb",
    "suite_f5_recovery_v1.json": "46a94a1a3c5359a39ed135f38ee9f16378c1ada5deccfb9c3d7ec189080012c2",
    "suite_f5_stack_v1.json": "8ea510c8c88bada0b6396f6b0991f05ce5fcf7dd0c5730cb67390c5518e4b906",
    "suite_f5x2_dev_v1.json": "6eb799a1066d3fd73703d6d27dce87fb3602359b9d35bca474115046675495a9",
    "suite_f5x2_heldout_v1.json": "a7e05a2b5d560880246c7dd69220d7d70ba95f3d76e49839b797b8eb1a8529ea",
}


def test_kept_suite_files_byte_identical():
    import hashlib
    for fn, sha in KEPT_SUITE_SHA.items():
        with open(os.path.join(REPO, "suites", fn), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == sha, fn


def test_make_suites_reproduces_kept_suites(tmp_path):
    """scripts/make_suites.py regenerates every committed suite byte for
    byte (stored evaluation results are keyed to scene ids and hashes)."""
    import subprocess
    import sys
    subprocess.run([sys.executable,
                    os.path.join(REPO, "scripts", "make_suites.py"),
                    "--out-dir", str(tmp_path)], check=True,
                   capture_output=True)
    for fn in sorted(os.listdir(os.path.join(REPO, "suites"))):
        with open(os.path.join(REPO, "suites", fn), "rb") as a, \
                open(tmp_path / fn, "rb") as b:
            assert a.read() == b.read(), fn
    assert sorted(os.listdir(tmp_path)) == \
        sorted(os.listdir(os.path.join(REPO, "suites")))


def test_kept_suites_scene_hashes_disjoint():
    owner = {}
    for fn in KEPT_SUITE_SHA:
        with open(os.path.join(REPO, "suites", fn)) as f:
            suite = json.load(f)
        for rec in suite["scenes"]:
            h = rec["scene_hash"]
            assert owner.get(h, suite["suite_name"]) == suite["suite_name"], fn
            owner[h] = suite["suite_name"]


def test_kept_suites_resolve_to_expected_trackers():
    from toy_wm.data.collect import any_scene_from_dict
    from toy_wm.eval.truth import make_tracker
    want = {"suite_f5_dev_v1.json": {"SuccessTracker", "PlaceTracker"},
            "suite_f5_recovery_v1.json": {"SuccessTracker", "PlaceTracker"},
            "suite_f5x2_dev_v1.json": {"Commanded2Tracker"},
            "suite_f5_stack_v1.json": {"StackTracker"}}
    for fn, names in want.items():
        with open(os.path.join(REPO, "suites", fn)) as f:
            suite = json.load(f)
        seen = {type(make_tracker(CONSTANTS,
                                  any_scene_from_dict(r["scene"]))).__name__
                for r in suite["scenes"]}
        assert seen == names, fn


def test_scene_dicts_roundtrip_exactly():
    """Serialization (key order included) and hashes of every kept-suite
    scene survive load -> dump. The retired goal-marker flag is gone from
    scene dicts and suite headers (dropped with the web twin's v5 update)."""
    for fn in KEPT_SUITE_SHA:
        with open(os.path.join(REPO, "suites", fn)) as f:
            suite = json.load(f)
        for rec in suite["scenes"][::7]:
            sc = scene4_from_dict(rec["scene"])
            assert json.dumps(scene4_to_dict(sc)) == json.dumps(rec["scene"])
            assert scene4_hash(sc) == rec["scene_hash"]
            assert "marker" not in rec["scene"]


def test_strict_scene_dicts():
    """Scene dicts are v=5 and carry every field: a missing colour / label
    field raises, an older format or inconsistent colours or labels are
    refused."""
    with open(os.path.join(REPO, "suites", "suite_f5_dev_small_v1.json")) as f:
        d = json.load(f)["scenes"][0]["scene"]
    for k in ("tile_colors", "band", "heldout", "v"):
        with pytest.raises(KeyError):
            scene4_from_dict({kk: v for kk, v in d.items() if kk != k})
    bad_objs = [dict(o, color_idx=d["objects"][0]["color_idx"])
                for o in d["objects"]]
    for bad in ({**d, "v": 4}, {**d, "tile_colors": [2, 2]},
                {**d, "tile_colors": [0, 4]}, {**d, "objects": bad_objs},
                {**d, "band": "red-ped" if d["band"] != "red-ped"
                 else "red-cyan"},
                {**d, "heldout": not d["heldout"]}):
        with pytest.raises(ValueError):
            scene4_from_dict(bad)


def test_suite_rows_carry_pairing_and_heldout():
    from toy_wm.world.scenes4 import NEVER_TRAINED, is_heldout, pair_label
    with open(os.path.join(REPO, "suites", "suite_f5_heldout_v1.json")) as f:
        suite = json.load(f)
    assert suite["n_scenes"] == 180 and len(suite["scenes"]) == 1080
    assert suite["never_trained"] == [pair_label(p) for p in NEVER_TRAINED]
    per = {}
    for rec in suite["scenes"]:
        t = scene4_from_dict(rec["scene"])
        assert rec["scene"]["band"] == pair_label(t.pair)
        assert rec["scene"]["heldout"] is is_heldout(t.pair)
        per[t.pair] = per.get(t.pair, 0) + 1
    assert len(per) == 20 and min(per.values()) >= 25
    assert sum(n for p, n in per.items() if is_heldout(p)) == 230


@pytest.mark.parametrize("name", ["r4_corpus_channel_xl",
                                  "r7c_corpus_f4x2"])
def test_pre_v5_demo_corpora_refused(name):
    """Corpora under runs/ (not in git) recorded before world v5 store v=4
    scene dicts: they are refused, not converted."""
    d = os.path.join(REPO, "runs", name)
    if not os.path.exists(os.path.join(d, "index.json")):
        pytest.skip(f"{d} not present")
    from toy_wm.data.schema import read_episode
    with open(os.path.join(d, "index.json")) as f:
        r = json.load(f)["episodes"][0]
    _, meta = read_episode(os.path.join(d, f"{r['episode_id']}.npz"))
    with pytest.raises(ValueError, match="world-v5"):
        scene4_from_dict(meta["scene"])
