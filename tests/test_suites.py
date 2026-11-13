import json
import os

from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import BANDS, build_suite, generate_scene, scene_hash

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_build_suite_deterministic():
    a = build_suite("dev_v1", 2, CONSTANTS)
    b = build_suite("dev_v1", 2, CONSTANTS)
    assert a["suite_hash"] == b["suite_hash"]


def test_committed_suites_reproduce():
    """Golden-hash pin: regenerating each committed suite reproduces it."""
    for name, per_band in (("dev_v1", 8), ("r1_heldout_v1", 12)):
        path = os.path.join(REPO, "suites", f"suite_{name}.json")
        assert os.path.exists(path), f"{path} missing - run scripts/make_suites.py"
        with open(path) as f:
            committed = json.load(f)
        rebuilt = build_suite(name, per_band, CONSTANTS)
        assert rebuilt["suite_hash"] == committed["suite_hash"]


def test_scene_constraints():
    for band, (d_lo, d_hi) in BANDS.items():
        for i in range(6):
            s = generate_scene(f"test/constraints/{band}/{i}", band, CONSTANTS)
            d = abs(s.goal_x - s.objects[s.target_idx].x0)
            assert d_lo <= d <= d_hi + 1e-6
            from toy_wm.world.scenes import CORRIDOR_CLEAR
            corridor_lo = min(s.objects[s.target_idx].x0, s.goal_x) - CORRIDOR_CLEAR
            corridor_hi = max(s.objects[s.target_idx].x0, s.goal_x) + CORRIDOR_CLEAR
            for j, o in enumerate(s.objects):
                if j != s.target_idx:
                    assert not (corridor_lo <= o.x0 <= corridor_hi)
            assert scene_hash(s) == scene_hash(s)


# ---- the kept F4 / F4x2 suites: stored results are keyed to these files
KEPT_SUITE_SHA = {
    "suite_f4_dev_v1.json": "e52098079dfcc5d2b12ce7026c0ea9abd0346c3d7ec0dbfd0b9483bc284ef271",
    "suite_f4_dev_small_v1.json": "22347ee03b625af0d4bbe3b97f4299a8ccf937bb24668b48fce1774b4be4e463",
    "suite_f4_heldout_v1.json": "e94b9f89933b7caaf8929ab823219a96b55bb057a65c2c000453490107f851ad",
    "suite_f4_recovery_v1.json": "9f77ba7c5860bc646a32d7ba6d64824daf2e446ccbd41fa6e02c0609927f0329",
    "suite_f4x2_dev_v1.json": "4e0553a813cb94e9206ddc86a73e496347cea2a231d90fb9a571c77f1506b8ac",
    "suite_f4x2_heldout_v1.json": "894df0fecd7ce0c6d2ade76528c10b228337cc6542299d293bdc2751f73035eb",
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
