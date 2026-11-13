"""Generate ALL committed suites (R0 design §6; extended per rung).
Deterministic; gates and the test suite verify regeneration reproduces
committed hashes. World v3 (R4): every suite re-stamped under the v3
constants hash (scene content invariant — tile constants do not enter
scenes1-3 generation); F4 suites added, in marker=0 (channel arms) and
marker=1 (marker ceiling arm) variants over IDENTICAL scenes."""

import argparse
import json
import os

from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import build_suite
from toy_wm.world.scenes2 import build_suite2
from toy_wm.world.scenes3 import build_suite3
from toy_wm.world.scenes4 import (build_suite4, build_suite4_rec,
                                  build_suite4x2)
from toy_wm.world.scenes6 import build_suite6


def main():
    p = argparse.ArgumentParser(description="build committed suites")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    builds = [
        ("dev_v1", lambda: build_suite("dev_v1", 8, CONSTANTS)),
        ("r1_heldout_v1", lambda: build_suite("r1_heldout_v1", 12,
                                              CONSTANTS)),
        ("r2_dev_v1", lambda: build_suite2("r2_dev_v1", 8, CONSTANTS)),
        ("r2_heldout_v1", lambda: build_suite2("r2_heldout_v1", 12,
                                               CONSTANTS)),
        ("f3_dev_v1", lambda: build_suite3("f3_dev_v1", 8, CONSTANTS)),
        ("f3_heldout_v1", lambda: build_suite3("f3_heldout_v1", 12,
                                               CONSTANTS)),
        ("f4_dev_v1", lambda: build_suite4("f4_dev_v1", 24, False,
                                           CONSTANTS)),
        ("f4_heldout_v1", lambda: build_suite4("f4_heldout_v1", 36, False,
                                               CONSTANTS)),
        ("f4_dev_marker_v1", lambda: build_suite4("f4_dev_v1", 24, True,
                                                  CONSTANTS)),
        ("f4_heldout_marker_v1", lambda: build_suite4("f4_heldout_v1", 36,
                                                      True, CONSTANTS)),
        # small dev censuses (R4 amendment #3): dp training monitors 3
        # checkpoints; a 144-cell DDPM dev eval would cost ~50 min/run
        ("f4_dev_small_v1", lambda: build_suite4("f4_dev_small_v1", 4,
                                                 False, CONSTANTS)),
        ("f4_dev_small_marker_v1", lambda: build_suite4("f4_dev_small_v1",
                                                        4, True, CONSTANTS)),
        # R6 (design §5, §2.3): teacher-free heldout/dev censuses and the
        # learning-curve dev suites (distinct names => distinct suite/...
        # namespaces; RL training uses rl6/... namespaces)
        ("tf1_heldout_v1", lambda: build_suite6("tf1_heldout_v1", "tf1", 36,
                                                CONSTANTS)),
        ("tf1_dev_v1", lambda: build_suite6("tf1_dev_v1", "tf1", 24,
                                            CONSTANTS)),
        ("tf2_heldout_v1", lambda: build_suite6("tf2_heldout_v1", "tf2", 36,
                                                CONSTANTS)),
        ("tf2_dev_v1", lambda: build_suite6("tf2_dev_v1", "tf2", 24,
                                            CONSTANTS)),
        ("rl6dev_f1_v1", lambda: build_suite("rl6dev_f1_v1", 8, CONSTANTS)),
        ("rl6dev_f2_v1", lambda: build_suite2("rl6dev_f2_v1", 8, CONSTANTS)),
        ("rl6dev_f3_v1", lambda: build_suite3("rl6dev_f3_v1", 8, CONSTANTS)),
        ("rl6dev_tf1_v1", lambda: build_suite6("rl6dev_tf1_v1", "tf1", 24,
                                               CONSTANTS)),
        ("rl6dev_tf2_v1", lambda: build_suite6("rl6dev_tf2_v1", "tf2", 24,
                                               CONSTANTS)),
        # R7 amendment #2: F4 learning-curve dev census, marker in pixels
        # (the RL env's rendering): 4 scenes x 6 cells = 24
        ("rl6dev_f4_v1", lambda: build_suite4("rl6dev_f4_v1", 4, True,
                                              CONSTANTS)),
        # R7b design §3: F4 near-miss recovery census (marker in pixels)
        ("f4_recovery_marker_v1", lambda: build_suite4_rec(
            "f4_recovery_v1", 36, True, CONSTANTS)),
        # 2026-11-13 instruction tokens: the marker-FREE twin (identical
        # scenes and seed paths, marker False) for instr-token policies
        ("f4_recovery_v1", lambda: build_suite4_rec(
            "f4_recovery_v1", 36, False, CONSTANTS)),
        # F4x2 two-instruction censuses (marker-free): base scene x all 12
        # ordered cells; the held-out pairing (o1 -> tile_b) cells are
        # present and distinguishable by band
        ("f4x2_dev_v1", lambda: build_suite4x2("f4x2_dev_v1", 12,
                                               CONSTANTS)),
        ("f4x2_heldout_v1", lambda: build_suite4x2("f4x2_heldout_v1", 36,
                                                   CONSTANTS)),
    ]
    for fname, fn in builds:
        suite = fn()
        path = os.path.join(a.out_dir, f"suite_{fname}.json")
        with open(path, "w") as f:
            json.dump(suite, f, indent=1)
        print(f"{path}: {len(suite['scenes'])} scenes, "
              f"hash {suite['suite_hash'][:16]}")


if __name__ == "__main__":
    main()
