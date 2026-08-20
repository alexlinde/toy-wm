"""R1 read: aggregate the 9 heldout truth tables into the rung verdict
(design §1, §8). Bar: >=29/36 on EACH of 3 seeds for at least one arm.
Arm-vs-arm: exact McNemar (binomial sign test on discordant scene pairs,
paired at (scene, seed-rank), pooled over the 3 seed pairs)."""

import argparse
import itertools
import json
import math
import os

ARMS = ("dp", "act", "l1")
SEEDS = (0, 1, 2)
BAR = 29
N_SCENES = 36


def load_run(runs_dir: str, arm: str, seed: int) -> dict:
    with open(os.path.join(runs_dir, f"{arm}_s{seed}", "heldout",
                           "index.json")) as f:
        idx = json.load(f)
    rows = idx["truth"]["rows"]
    if len(rows) != N_SCENES:
        raise ValueError(f"{arm}_s{seed}: {len(rows)} rows != {N_SCENES}")
    return {
        "successes": sum(1 for r in rows if r["success"]),
        "per_scene": {r["scene_id"]: bool(r["success"]) for r in rows},
        "per_band": idx["truth"]["aggregate"]["per_band"],
        "mean_progress": idx["truth"]["aggregate"]["overall"]["mean_progress"],
        "rows": rows,
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial test on discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def main():
    p = argparse.ArgumentParser(description="R1 rung read")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            runs[(arm, seed)] = load_run(a.runs_dir, arm, seed)

    arm_table = {}
    for arm in ARMS:
        per_seed = [runs[(arm, s)]["successes"] for s in SEEDS]
        arm_table[arm] = {
            "per_seed_successes": per_seed,
            "per_seed_rate": [round(x / N_SCENES, 4) for x in per_seed],
            "min_seed": min(per_seed),
            "median_seed": sorted(per_seed)[1],
            "bar_pass_each_seed": all(x >= BAR for x in per_seed),
            "mean_progress": [runs[(arm, s)]["mean_progress"] for s in SEEDS],
            "per_band": {s: runs[(arm, s)]["per_band"] for s in SEEDS},
        }

    pairs = {}
    for a1, a2 in itertools.combinations(ARMS, 2):
        b = c = both = neither = 0
        for s in SEEDS:
            p1 = runs[(a1, s)]["per_scene"]
            p2 = runs[(a2, s)]["per_scene"]
            for scene in p1:
                x, y = p1[scene], p2[scene]
                if x and not y:
                    b += 1
                elif y and not x:
                    c += 1
                elif x and y:
                    both += 1
                else:
                    neither += 1
        pairs[f"{a1}_vs_{a2}"] = {
            f"{a1}_only": b, f"{a2}_only": c, "both": both,
            "neither": neither, "p_mcnemar_exact": round(mcnemar_exact(b, c), 5),
        }

    passing = [arm for arm in ARMS if arm_table[arm]["bar_pass_each_seed"]]
    verdict = {
        "bar": f">= {BAR}/{N_SCENES} on each of 3 seeds",
        "arms_passing": passing,
        "rung_pass": bool(passing),
    }
    out = {"verdict": verdict, "arms": arm_table, "paired": pairs}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    print(json.dumps(verdict))
    for arm in ARMS:
        t = arm_table[arm]
        print(f"{arm:4s} seeds={t['per_seed_successes']} "
              f"min={t['min_seed']} pass={t['bar_pass_each_seed']}")
    for k, v in pairs.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
