"""R4.5 rung read (design §5): trunk contrasts per task (paired exact
McNemar pooled over 3 seeds), floors, B10 verdict inputs. The
decodability correlation is computed separately from the probe driver's
output (research/artifacts/r45_probes.json)."""

import argparse
import json
import math
import os

SEEDS = (0, 1, 2)
TASKS = ("t1", "t2", "t3")
TRUNKS = ("ssm", "ssm_feat", "ssm_aux")


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    t = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) * 0.5 ** n
    return min(1.0, 2.0 * t)


def main():
    p = argparse.ArgumentParser(description="R4.5 rung read")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    cells = {}
    for tr in TRUNKS:
        for t in TASKS:
            succ, scenes = [], {}
            for s in SEEDS:
                path = os.path.join(a.runs_dir, f"{t}_{tr}_s{s}",
                                    "heldout", "index.json")
                rows = json.load(open(path))["truth"]["rows"]
                succ.append(sum(1 for r in rows if r["success"]))
                scenes[s] = {r["scene_id"]: bool(r["success"])
                             for r in rows}
            cells[f"{t}/{tr}"] = {"successes": succ,
                                  "median": sorted(succ)[1],
                                  "scenes": scenes}

    def paired(t, tr1, tr2):
        b = c = 0
        for s in SEEDS:
            s1 = cells[f"{t}/{tr1}"]["scenes"][s]
            s2 = cells[f"{t}/{tr2}"]["scenes"][s]
            for sid in s1:
                if s1[sid] and not s2[sid]:
                    b += 1
                elif s2[sid] and not s1[sid]:
                    c += 1
        return {"first_only": b, "second_only": c,
                "p": round(mcnemar(b, c), 6)}

    paired_out = {}
    for t in TASKS:
        for tr in ("ssm_feat", "ssm_aux"):
            paired_out[f"{t}: {tr} vs ssm"] = paired(t, tr, "ssm")
    paired_out["t3: ssm_aux vs ssm_feat"] = paired("t3", "ssm_aux",
                                                   "ssm_feat")

    n_of = {"t1": 36, "t2": 36, "t3": 216}
    floors = {f"{t}/{tr}": {
        "median": cells[f"{t}/{tr}"]["median"],
        "frac": round(cells[f"{t}/{tr}"]["median"] / n_of[t], 3)}
        for t in TASKS for tr in TRUNKS}

    out = {"cells": {k: {kk: vv for kk, vv in v.items() if kk != "scenes"}
                     for k, v in cells.items()},
           "paired": paired_out, "fracs": floors}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for k, v in cells.items():
        print(f"{k:16s} {v['successes']} med={v['median']}")
    for k, v in paired_out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
