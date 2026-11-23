"""Generate ALL committed suites (the F4 / F4x2 censuses, named
suite_f5*; world v6 since R9 design #44, which adds the stacking census).
Deterministic; gates and the test suite verify regeneration reproduces
the committed files byte for byte."""

import argparse
import json
import os

from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes4 import (build_suite4, build_suite4_rec,
                                  build_suite4_stack, build_suite4x2)


def main():
    p = argparse.ArgumentParser(description="build committed suites")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    builds = [
        ("f5_dev_v1", lambda: build_suite4("f5_dev_v1", 24, CONSTANTS)),
        # world v5 held-out census (R8 amendment #5): 180 scenes x 6
        # instructions; never-trained pairings are told apart by each
        # row's heldout flag
        ("f5_heldout_v1", lambda: build_suite4("f5_heldout_v1", 180,
                                               CONSTANTS)),
        # small dev census (R4 amendment #3): the trainer monitors 3
        # checkpoints; a 144-cell DDPM dev eval would cost ~50 min/run
        ("f5_dev_small_v1", lambda: build_suite4("f5_dev_small_v1", 4,
                                                 CONSTANTS)),
        # near-miss recovery census (R7b design §3; v5 offsets 7-12 u)
        ("f5_recovery_v1", lambda: build_suite4_rec(
            "f5_recovery_v1", 44, CONSTANTS)),
        # two-instruction censuses: base scene x all 12 ordered cells; a
        # cell is held out iff either of its pairings is never-trained
        ("f5x2_dev_v1", lambda: build_suite4x2("f5x2_dev_v1", 12,
                                               CONSTANTS)),
        ("f5x2_heldout_v1", lambda: build_suite4x2("f5x2_heldout_v1", 36,
                                                   CONSTANTS)),
        # stacking census (R9 design #44, world v6): 600 fresh scenes,
        # one legal stack instruction each, balanced over <colour>-obj
        ("f5_stack_v1", lambda: build_suite4_stack("f5_stack_v1", 600,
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
