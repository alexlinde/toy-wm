"""R2 rung read: aggregate both waves' heldout truth tables (design §5-§6).
Cells: {l1,dp} x {primary,secondary}; l1_st (null + oracle rows) x both;
l1_h32 x primary. Bar >=25/36 each seed. Paired exact McNemar for the
pre-registered contrasts; stage-1 completion for boundary localization."""

import argparse
import itertools
import json
import math
import os

SEEDS = (0, 1, 2)
BAR = 25
N = 36

CELLS = [
    ("l1_primary", "heldout"), ("l1_secondary", "heldout"),
    ("dp_primary", "heldout"), ("dp_secondary", "heldout"),
    ("l1_st_primary", "heldout"), ("l1_st_primary", "heldout_oracle"),
    ("l1_st_secondary", "heldout"), ("l1_st_secondary", "heldout_oracle"),
    ("l1_h32_primary", "heldout"),
]

CONTRASTS = [
    ("dp_primary/heldout", "l1_primary/heldout"),
    ("dp_secondary/heldout", "l1_secondary/heldout"),
    ("l1_secondary/heldout", "l1_primary/heldout"),
    ("l1_st_primary/heldout", "l1_primary/heldout"),
    ("l1_st_primary/heldout_oracle", "l1_st_primary/heldout"),
    ("l1_st_secondary/heldout_oracle", "l1_st_secondary/heldout"),
    ("l1_h32_primary/heldout", "l1_primary/heldout"),
]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def main():
    p = argparse.ArgumentParser(description="R2 rung read")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    data = {}
    for cell, kind in CELLS:
        key = f"{cell}/{kind}"
        per_seed, scenes = [], {}
        for s in SEEDS:
            path = os.path.join(a.runs_dir, f"{cell}_s{s}", kind, "index.json")
            idx = json.load(open(path))
            rows = idx["truth"]["rows"]
            per_seed.append({
                "successes": sum(1 for r in rows if r["success"]),
                "stage1": sum(1 for r in rows if r["t_stage1"] >= 0),
                "mean_progress":
                    idx["truth"]["aggregate"]["overall"]["mean_progress"],
            })
            scenes[s] = {r["scene_id"]: bool(r["success"]) for r in rows}
        succ = [x["successes"] for x in per_seed]
        data[key] = {
            "per_seed": per_seed,
            "successes": succ,
            "median": sorted(succ)[1],
            "bar_pass_each_seed": all(x >= BAR for x in succ),
            "scenes": scenes,
        }

    paired = {}
    for a1, a2 in CONTRASTS:
        b = c = 0
        for s in SEEDS:
            p1, p2 = data[a1]["scenes"][s], data[a2]["scenes"][s]
            for sc in p1:
                if p1[sc] and not p2[sc]:
                    b += 1
                elif p2[sc] and not p1[sc]:
                    c += 1
        paired[f"{a1} vs {a2}"] = {
            "first_only": b, "second_only": c,
            "p_mcnemar_exact": round(mcnemar_exact(b, c), 5),
        }

    passing = [k for k, v in data.items() if v["bar_pass_each_seed"]]
    best_median = max(data.items(), key=lambda kv: kv[1]["median"])
    verdict = {
        "bar": f">= {BAR}/{N} each of 3 seeds",
        "cells_passing": passing,
        "rung_bar_pass": bool(passing),
        "best_median_cell": [best_median[0], best_median[1]["median"]],
        "kill_check_any_median_ge_18": any(v["median"] >= N / 2
                                           for v in data.values()),
    }
    out = {"verdict": verdict,
           "cells": {k: {kk: vv for kk, vv in v.items() if kk != "scenes"}
                     for k, v in data.items()},
           "paired": paired}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    print(json.dumps(verdict))
    for k, v in data.items():
        s1 = [x["stage1"] for x in v["per_seed"]]
        print(f"{k:38s} succ={v['successes']} med={v['median']} stage1={s1}")
    for k, v in paired.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
