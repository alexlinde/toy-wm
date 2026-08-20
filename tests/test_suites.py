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
