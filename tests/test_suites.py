import json
import os

import pytest

from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes4 import (build_suite4, scene4_from_dict,
                                  scene4_hash, scene4_to_dict)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_build_suite_deterministic():
    a = build_suite4("f4_dev_small_v1", 2, CONSTANTS)
    b = build_suite4("f4_dev_small_v1", 2, CONSTANTS)
    assert a["suite_hash"] == b["suite_hash"]


# ---- the kept F4 / F4x2 suites: stored results are keyed to these files.
# Re-pinned at world v4 (2026-11-14): only world_version / constants_hash
# changed; scenes, scene ids, order and suite_hash are as at v3.
KEPT_SUITE_SHA = {
    "suite_f4_dev_v1.json": "fec9fdaae8a503c94a89e4a2705c43ff0f1d4cbb2e9e47698dfe0705fa598e1a",
    "suite_f4_dev_small_v1.json": "988d48a52ba43600e67703acc6f583301f59880d0219e8aee0a2221c48ac02ce",
    "suite_f4_heldout_v1.json": "3b8ad6b38e0210885d96f35a1f97c5c855c13cefdcfa6165302b62ebc91d99d3",
    "suite_f4_recovery_v1.json": "1a8a7ed6819be169fbd1c915df1013ac3806e9daa67648b5be08468761fee262",
    "suite_f4x2_dev_v1.json": "cbd26b1d4c8f650e44141497d4fca1371ff8a6edd31b76a2f963d00c0c8c3ce3",
    "suite_f4x2_heldout_v1.json": "4495425be625c63dd8941db3d5edac24b4dfd0367ff1a574170928de32285c45",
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
    want = {"suite_f4_dev_v1.json": {"SuccessTracker", "PlaceTracker"},
            "suite_f4_recovery_v1.json": {"SuccessTracker", "PlaceTracker"},
            "suite_f4x2_dev_v1.json": {"Commanded2Tracker"}}
    for fn, names in want.items():
        with open(os.path.join(REPO, "suites", fn)) as f:
            suite = json.load(f)
        seen = {type(make_tracker(CONSTANTS,
                                  any_scene_from_dict(r["scene"]))).__name__
                for r in suite["scenes"]}
        assert seen == names, fn


def test_scene_dicts_roundtrip_exactly():
    """Serialization (key order included) and hashes of every kept-suite
    scene survive load -> dump: the retired `marker` key stays, as false."""
    for fn in KEPT_SUITE_SHA:
        with open(os.path.join(REPO, "suites", fn)) as f:
            suite = json.load(f)
        for rec in suite["scenes"][::7]:
            sc = scene4_from_dict(rec["scene"])
            assert json.dumps(scene4_to_dict(sc)) == json.dumps(rec["scene"])
            assert scene4_hash(sc) == rec["scene_hash"]
            assert rec["scene"]["marker"] is False


def test_marker_scenes_fail_loudly():
    for fn in ("suite_f4_dev_small_v1.json", "suite_f4x2_dev_v1.json"):
        with open(os.path.join(REPO, "suites", fn)) as f:
            d = json.load(f)["scenes"][0]["scene"]
        scene4_from_dict(d)
        with pytest.raises(ValueError, match="marker scenes are retired"):
            scene4_from_dict({**d, "marker": True})
        with pytest.raises(KeyError):
            scene4_from_dict({k: v for k, v in d.items() if k != "marker"})


@pytest.mark.parametrize("name", ["r4_corpus_channel_xl",
                                  "r7c_corpus_f4x2"])
def test_existing_demo_corpora_scene_dicts_load(name):
    """Corpora under runs/ (not in git) store scene dicts with
    "marker": false; they must keep loading and re-serialize exactly."""
    d = os.path.join(REPO, "runs", name)
    if not os.path.exists(os.path.join(d, "index.json")):
        pytest.skip(f"{d} not present")
    from toy_wm.data.schema import read_episode
    with open(os.path.join(d, "index.json")) as f:
        rows = json.load(f)["episodes"][:10]
    for r in rows:
        _, meta = read_episode(os.path.join(d, f"{r['episode_id']}.npz"))
        assert meta["scene"]["marker"] is False
        sc = scene4_from_dict(meta["scene"])
        assert scene4_to_dict(sc) == meta["scene"]
        assert scene4_hash(sc) == meta["scene_hash"]


def test_existing_marker_corpus_refused():
    d = os.path.join(REPO, "runs", "r4_corpus_marker_xl")
    if not os.path.exists(os.path.join(d, "index.json")):
        pytest.skip(f"{d} not present")
    from toy_wm.data.schema import read_episode
    with open(os.path.join(d, "index.json")) as f:
        r = json.load(f)["episodes"][0]
    _, meta = read_episode(os.path.join(d, f"{r['episode_id']}.npz"))
    assert meta["scene"]["marker"] is True
    with pytest.raises(ValueError, match="marker scenes are retired"):
        scene4_from_dict(meta["scene"])
