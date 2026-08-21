"""R3 rung read: aggregate wave-1 (+optional wave-2) heldout truth
tables (design 2026-08-21 §5-§6). Cells: united / specialists /
united_nt / united_ihl (null + oracle) x 3 seeds, per-family censuses;
optional wave-2 l1_united + united_noise. Pre-registered contrasts as
pooled paired exact McNemar (108 trials/family); absolute floors
F1>=70% F2>=50% F3>=60% (united medians); B5 verdict rule; rung kill =
united median <40% on >=2 families. Token-confusion diagnostics
(united_s0, single-seed McNemar vs its own heldout baseline)."""

import argparse
import json
import math
import os

SEEDS = (0, 1, 2)
N = 36
FAMILIES = ("f1", "f2", "f3")
FLOORS = {"f1": 0.70, "f2": 0.50, "f3": 0.60}
KILL_FRAC = 0.40
SPEC_TAG = {"f1": "spec_push", "f2": "spec_push2", "f3": "spec_pick"}

# cell key -> (tag_prefix, outname_by_family, families, required)
ARMS = [
    ("united", "united", "heldout_{f}", FAMILIES, True),
    ("spec", None, "heldout_{f}", FAMILIES, True),  # per-family tags
    ("united_nt", "united_nt", "heldout_{f}", FAMILIES, True),
    ("united_ihl", "united_ihl", "heldout_{f}", FAMILIES, True),
    ("united_ihl_oracle", "united_ihl", "heldout_{f}_oracle", FAMILIES, True),
    ("l1_united", "l1_united", "heldout_{f}", FAMILIES, False),
    ("united_noise", "united_noise", "heldout_{f}", FAMILIES, False),
]

CONTRASTS = [  # (label, first_cell_fmt, second_cell_fmt) pooled over seeds
    ("Q1 united vs specialist {f}", "united/{f}", "spec/{f}"),
    ("Q3 united vs no-token {f}", "united/{f}", "united_nt/{f}"),
    ("Q2 iHL-null vs united {f}", "united_ihl/{f}", "united/{f}"),
    ("Q2 iHL-oracle vs iHL-null {f}", "united_ihl_oracle/{f}",
     "united_ihl/{f}"),
    ("W2 noise vs united {f}", "united_noise/{f}", "united/{f}"),
    ("W2 l1-united vs united {f}", "l1_united/{f}", "united/{f}"),
]

CONFUSION = [  # (family, token_mode) on united_s0
    ("f1", "tok1"), ("f1", "toknull"), ("f2", "tok2"), ("f2", "toknull"),
    ("f3", "tok0"), ("f3", "toknull"),
]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def load_rows(runs_dir: str, tag: str, outname: str):
    path = os.path.join(runs_dir, tag, outname, "index.json")
    if not os.path.isfile(path):
        return None
    return json.load(open(path))["truth"]["rows"]


def main():
    p = argparse.ArgumentParser(description="R3 rung read")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    data, absent = {}, []
    for arm, prefix, out_fmt, fams, required in ARMS:
        for f in fams:
            key = f"{arm}/{f}"
            tag_prefix = SPEC_TAG[f] if prefix is None else prefix
            per_seed, scenes, missing = [], {}, False
            for s in SEEDS:
                rows = load_rows(a.runs_dir, f"{tag_prefix}_s{s}",
                                 out_fmt.format(f=f))
                if rows is None:
                    missing = True
                    break
                per_seed.append({
                    "successes": sum(1 for r in rows if r["success"]),
                    "stage1": sum(1 for r in rows if r["t_stage1"] >= 0),
                    "mean_progress": round(
                        sum(r["progress"] for r in rows) / len(rows), 4),
                })
                scenes[s] = {r["scene_id"]: bool(r["success"]) for r in rows}
            if missing:
                if required:
                    raise SystemExit(f"required cell missing: {key}")
                absent.append(key)
                continue
            succ = [x["successes"] for x in per_seed]
            data[key] = {"per_seed": per_seed, "successes": succ,
                         "median": sorted(succ)[1], "scenes": scenes}

    paired = {}
    for label_fmt, a1_fmt, a2_fmt in CONTRASTS:
        for f in FAMILIES:
            a1, a2 = a1_fmt.format(f=f), a2_fmt.format(f=f)
            if a1 not in data or a2 not in data:
                continue
            b = c = 0
            for s in SEEDS:
                p1, p2 = data[a1]["scenes"][s], data[a2]["scenes"][s]
                for sc in p1:
                    if p1[sc] and not p2[sc]:
                        b += 1
                    elif p2[sc] and not p1[sc]:
                        c += 1
            paired[label_fmt.format(f=f)] = {
                "first_only": b, "second_only": c,
                "p_mcnemar_exact": round(mcnemar_exact(b, c), 5),
            }

    # token-confusion diagnostics: united_s0 wrong/null token vs baseline
    confusion = {}
    for f, tok in CONFUSION:
        rows = load_rows(a.runs_dir, "united_s0", f"confusion_{f}_{tok}")
        if rows is None:
            confusion[f"{f}_{tok}"] = "MISSING"
            continue
        conf = {r["scene_id"]: bool(r["success"]) for r in rows}
        base = data[f"united/{f}"]["scenes"][0]
        b = sum(1 for sc in conf if conf[sc] and not base[sc])
        c = sum(1 for sc in conf if base[sc] and not conf[sc])
        confusion[f"{f}_{tok}"] = {
            "successes": sum(1 for v in conf.values() if v),
            "baseline_s0": data[f"united/{f}"]["successes"][0],
            "first_only": b, "second_only": c,
            "p_mcnemar_exact": round(mcnemar_exact(b, c), 5),
        }

    floors = {}
    for f in FAMILIES:
        med = data[f"united/{f}"]["median"]
        floors[f] = {"median": med, "floor": FLOORS[f],
                     "pass": med / N >= FLOORS[f] - 1e-9}

    b5 = {}
    united_sup, spec_sup = [], []
    for f in FAMILIES:
        r = paired[f"Q1 united vs specialist {f}"]
        sig = r["p_mcnemar_exact"] < 0.05
        if sig and r["first_only"] > r["second_only"]:
            united_sup.append(f)
        if sig and r["second_only"] > r["first_only"]:
            spec_sup.append(f)
        b5[f] = r
    if spec_sup:
        b5_verdict = f"CHALLENGED (specialist superior on {spec_sup})"
    elif united_sup:
        b5_verdict = f"SUPPORTED (united superior on {united_sup}, " \
                     "non-inferior elsewhere)"
    else:
        b5_verdict = "PARITY (non-inferior everywhere, superior nowhere)"

    kill_fams = [f for f in FAMILIES
                 if data[f"united/{f}"]["median"] < KILL_FRAC * N]
    verdict = {
        "floors": floors,
        "floors_all_pass": all(v["pass"] for v in floors.values()),
        "b5_verdict": b5_verdict,
        "rung_kill_triggered": len(kill_fams) >= 2,
        "kill_families_below_40pct": kill_fams,
        "wave2_cells_absent": absent,
    }
    out = {"verdict": verdict,
           "cells": {k: {kk: vv for kk, vv in v.items() if kk != "scenes"}
                     for k, v in data.items()},
           "paired": paired, "confusion": confusion}
    with open(a.out, "w") as fp:
        json.dump(out, fp, indent=1)

    print(json.dumps(verdict))
    for k, v in data.items():
        s1 = [x["stage1"] for x in v["per_seed"]]
        print(f"{k:28s} succ={v['successes']} med={v['median']} stage1={s1}")
    for k, v in paired.items():
        print(k, json.dumps(v))
    for k, v in confusion.items():
        print("confusion", k, json.dumps(v))


if __name__ == "__main__":
    main()
