"""Generate ALL committed suites (the F4 / F4x2 censuses).
Deterministic; gates and the test suite verify regeneration reproduces
the committed files byte for byte."""

import argparse
import json
import os

from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes4 import (build_suite4, build_suite4_rec,
                                  build_suite4x2)


def main():
    p = argparse.ArgumentParser(description="build committed suites")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    builds = [
        ("f4_dev_v1", lambda: build_suite4("f4_dev_v1", 24, CONSTANTS)),
        ("f4_heldout_v1", lambda: build_suite4("f4_heldout_v1", 36,
                                               CONSTANTS)),
        # small dev census (R4 amendment #3): the trainer monitors 3
        # checkpoints; a 144-cell DDPM dev eval would cost ~50 min/run
        ("f4_dev_small_v1", lambda: build_suite4("f4_dev_small_v1", 4,
                                                 CONSTANTS)),
        # R7b design §3: F4 near-miss recovery census
        ("f4_recovery_v1", lambda: build_suite4_rec(
            "f4_recovery_v1", 36, CONSTANTS)),
        # F4x2 two-instruction censuses: base scene x all 12 ordered cells;
        # the held-out pairing (o1 -> tile_b) cells are present and
        # distinguishable by band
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
