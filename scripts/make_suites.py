"""Generate the committed R0 suites (design §6). Deterministic; the gate
(G3) and the test suite verify regeneration reproduces committed hashes."""

import argparse
import json
import os

from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import build_suite

SUITES = (("dev_v1", 8), ("r1_heldout_v1", 12))


def main():
    p = argparse.ArgumentParser(description="build committed suites")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for name, per_band in SUITES:
        suite = build_suite(name, per_band, CONSTANTS)
        path = os.path.join(a.out_dir, f"suite_{name}.json")
        with open(path, "w") as f:
            json.dump(suite, f, indent=1)
        print(f"{path}: {len(suite['scenes'])} scenes, "
              f"hash {suite['suite_hash'][:16]}")


if __name__ == "__main__":
    main()
