"""Truth evaluator CLI (design §8): rolls an arm over a suite census,
writes truth_table.json (per-scene rows + per-band/overall aggregates)."""

import argparse
import json
import os
import sys

from toy_wm.data.rollout import rollout
from toy_wm.eval.truth import aggregate, scene_row
from toy_wm.util import dep_versions, git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH
from toy_wm.world.scenes import load_suite, scene_from_dict
from toy_wm.world.scenes2 import scene2_from_dict


def evaluate_suite(suite_path: str, policy_name: str, device: str) -> dict:
    from toy_wm.data.collect import make_policy
    suite = load_suite(suite_path)
    rows = []
    for rec in suite["scenes"]:
        d = rec["scene"]
        scene = scene2_from_dict(d) if d.get("v") == 2 else scene_from_dict(d)
        policy = make_policy(policy_name, scene.seed_path, device)
        res = rollout(scene, policy, CONSTANTS, 0.0, scene.seed_path, False)
        rows.append(scene_row(rec["scene"], rec["scene_hash"], res))
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    return {
        "suite_name": suite["suite_name"],
        "suite_hash": suite["suite_hash"],
        "arm_id": policy_name,
        "code_git_sha": git_sha(repo_root),
        "constants_hash": CONSTANTS_HASH,
        "versions": dep_versions(),
        "rows": rows,
        "aggregate": aggregate(rows),
    }


def main():
    p = argparse.ArgumentParser(description="toy-wm suite truth evaluator")
    p.add_argument("--suite", required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--out", required=True, help="output truth_table JSON path")
    p.add_argument("--device", default="",
                   help="required for ckpt: policies (e.g. cpu, cuda:0)")
    a = p.parse_args()

    table = evaluate_suite(a.suite, a.policy, a.device)
    table["argv"] = sys.argv
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(table, f, indent=1)

    agg = table["aggregate"]
    print(f"{table['suite_name']} x {a.policy}: "
          f"{agg['overall']['successes']}/{agg['overall']['n']} "
          f"({agg['overall']['rate']})")
    for b, r in agg["per_band"].items():
        print(f"  band {b}: {r['successes']}/{r['n']} ({r['rate']}) "
              f"mean_progress={r['mean_progress']}")
    fails = [r["scene_id"] for r in table["rows"] if not r["success"]]
    if fails:
        print("  failures:", ", ".join(fails))


if __name__ == "__main__":
    main()
