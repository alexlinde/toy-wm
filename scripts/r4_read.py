"""R4 wave-1' read (design §6 + amendment #3): floors on TRAINED cells,
Q1 price-of-channel (paired vs marker on trained cells), Q2 held-out
cell (tape vs tokens), Q3 compositional (comp vs flat), Q4 null rows,
rung kill. Held-out cell = o1_tile_b (design §2)."""

import argparse
import json
import math
import os

SEEDS = (0, 1, 2)
HELD_CELL = "o1_tile_b"
N_ALL, N_TRained = 216, 180
ARMS = ("marker_dp", "tok_flat_dp", "tok_comp_dp", "tape_dp")
FLOORS = {"marker_dp": 0.80, "tok_flat_dp": 0.65, "tok_comp_dp": 0.65,
          "tape_dp": 0.65}
KILL_FRAC = 0.40


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    t = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) * 0.5 ** n
    return min(1.0, 2.0 * t)


def load(runs_dir, tag, out):
    p = os.path.join(runs_dir, tag, out, "index.json")
    if not os.path.isfile(p):
        return None
    return json.load(open(p))["truth"]["rows"]


def main():
    p = argparse.ArgumentParser(description="R4 wave-1' read")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    cells = {}
    for arm in ARMS:
        per_seed_tr, per_seed_ho, scenes = [], [], {}
        for s in SEEDS:
            rows = load(a.runs_dir, f"{arm}_s{s}", "heldout")
            if rows is None:
                raise SystemExit(f"missing {arm}_s{s}")
            tr = [r for r in rows if r["band"] != HELD_CELL]
            ho = [r for r in rows if r["band"] == HELD_CELL]
            per_seed_tr.append(sum(1 for r in tr if r["success"]))
            per_seed_ho.append(sum(1 for r in ho if r["success"]))
            scenes[s] = {r["scene_id"]: bool(r["success"]) for r in rows}
        cells[arm] = {"trained": per_seed_tr,
                      "trained_median": sorted(per_seed_tr)[1],
                      "heldout": per_seed_ho,
                      "heldout_median": sorted(per_seed_ho)[1],
                      "scenes": scenes}

    guard = load(a.runs_dir, "marker_l1xl_s0", "heldout")
    guard_n = sum(1 for r in guard if r["success"]) if guard else None

    def paired(a1, a2, band_filter):
        b = c = 0
        for s in SEEDS:
            s1, s2 = cells[a1]["scenes"][s], cells[a2]["scenes"][s]
            for sid in s1:
                if band_filter(sid) is False:
                    continue
                if s1[sid] and not s2[sid]:
                    b += 1
                elif s2[sid] and not s1[sid]:
                    c += 1
        return {"first_only": b, "second_only": c,
                "p": round(mcnemar(b, c), 5)}

    # NOTE: marker scenes and channel scenes hash/id differently only by
    # the marker flag inside scene_id?? scene_id = seedpath__o_g for both
    # (bind_instruction id has no marker component) — pairs align.
    def is_trained(sid):
        return not sid.endswith("_1_tile_b")

    def is_held(sid):
        return sid.endswith("_1_tile_b")

    paired_out = {}
    for ch in ("tok_flat_dp", "tok_comp_dp", "tape_dp"):
        paired_out[f"Q1 marker vs {ch} (trained)"] = \
            paired("marker_dp", ch, is_trained)
    paired_out["Q2 tape vs flat (heldout)"] = \
        paired("tape_dp", "tok_flat_dp", is_held)
    paired_out["Q2 tape vs comp (heldout)"] = \
        paired("tape_dp", "tok_comp_dp", is_held)
    paired_out["Q3 comp vs flat (heldout)"] = \
        paired("tok_comp_dp", "tok_flat_dp", is_held)
    paired_out["Q3 comp vs flat (trained)"] = \
        paired("tok_comp_dp", "tok_flat_dp", is_trained)

    nulls = {}
    for arm in ("tok_flat_dp", "tok_comp_dp", "tape_dp"):
        rows = load(a.runs_dir, f"{arm}_s0", "heldout_null")
        nulls[arm] = sum(1 for r in rows if r["success"]) if rows else None

    floors = {}
    for arm in ARMS:
        med = cells[arm]["trained_median"]
        floors[arm] = {"median": med, "frac": round(med / N_TRained, 3),
                       "floor": FLOORS[arm],
                       "pass": med / N_TRained >= FLOORS[arm] - 1e-9}

    tape_med_ho = cells["tape_dp"]["heldout_median"]
    q2 = {
        "tape_heldout_median": tape_med_ho,
        "tape_heldout_frac": round(tape_med_ho / 36, 3),
        "bar_40pct": tape_med_ho / 36 >= 0.40,
        "beats_flat": paired_out["Q2 tape vs flat (heldout)"],
    }
    kill = all(cells[arm]["trained_median"] / N_TRained < KILL_FRAC
               for arm in ("tok_flat_dp", "tok_comp_dp", "tape_dp"))

    verdict = {"floors": floors,
               "q2_b6": q2,
               "rung_kill_all_channels_lt_40pct": kill,
               "marker_l1xl_guard": guard_n}
    out = {"verdict": verdict,
           "cells": {k: {kk: vv for kk, vv in v.items() if kk != "scenes"}
                     for k, v in cells.items()},
           "paired": paired_out, "null_rows": nulls}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(verdict, indent=1))
    for k, v in cells.items():
        print(f"{k:14s} trained={v['trained']} med={v['trained_median']} "
              f"heldout={v['heldout']}")
    for k, v in paired_out.items():
        print(k, json.dumps(v))
    print("null rows:", json.dumps(nulls))


if __name__ == "__main__":
    main()
