"""R9 Phase 0: floors and case counts from simulator truth alone (design
§6 "One permitted re-pin", §7 Phase 0). No model.

  uv run python -m toy_wm.wm.floors \
      --sets teach:runs/r9/e_teach,pol:DIR,pert:DIR --out runs/r9/floors.json

Per set and pooled, per horizon: episodes, windows, cases; moved / still;
shake-excluded; per-regime and identity-window counts; median and p90 of
the persistence and constant-velocity floor errors on moved cases
(shake-excluded windows left out, and reported separately).
"""
import argparse
import json
import os
import sys

import numpy as np

from toy_wm.data.schema import read_episode
from toy_wm.wm.windows import (CONTACT_U, HORIZONS, IDENTITY_SEP_U, MOVED_U,
                               REGIMES, STRIDE, concat_cases,
                               episode_cases, episode_paths, error_summary,
                               parse_sets, select)


def load_set_cases(d: str) -> tuple:
    """(cases dict, n_episodes) for every episode of directory d."""
    parts = []
    wid = 0
    paths = episode_paths(d)
    for i, p in enumerate(paths):
        arrays, meta = read_episode(p)
        c = episode_cases(arrays, meta, i, wid)
        if c["window_id"].size:
            wid = int(c["window_id"].max()) + 1
        parts.append(c)
    return concat_cases(parts), len(paths)


def _floor_block(c: dict) -> dict:
    mv = c["moved"]
    p = error_summary(c["err_persist"][mv])
    v = error_summary(c["err_cv"][mv])
    better = None
    if p["median"] is not None:
        better = min(p["median"], v["median"])
    return {"persist": p, "cv": v, "better_median": better}


def horizon_report(c: dict) -> dict:
    """Counts and floors for the cases of one horizon (any set mix)."""
    shk = c["shake_excluded"]
    keep = select(c, ~shk)
    out = {
        "windows": int(np.unique(c["window_id"]).size),
        "cases": int(c["t"].size),
        "moved": int(keep["moved"].sum()),
        "still": int((~keep["moved"]).sum()),
        "shake_excluded_windows": int(np.unique(c["window_id"][shk]).size),
        "shake_excluded_cases": int(shk.sum()),
        "regime_cases": {r: int((keep["regime"] == i).sum())
                         for i, r in enumerate(REGIMES)},
        "regime_moved": {r: int(((keep["regime"] == i)
                                 & keep["moved"]).sum())
                         for i, r in enumerate(REGIMES)},
        "identity_windows": int(np.unique(
            keep["window_id"][keep["identity_ok_window"]]).size),
        "heldout_cases": int(keep["heldout"].sum()),
        "floors_moved": _floor_block(keep),
        "floors_moved_by_regime": {
            r: _floor_block(select(keep, keep["regime"] == i))
            for i, r in enumerate(REGIMES)},
    }
    sh = select(c, shk)
    out["shake_windows"] = {"moved": int(sh["moved"].sum()),
                            "still": int((~sh["moved"]).sum()),
                            "floors_moved": _floor_block(sh)}
    return out


def set_report(c: dict, n_episodes: int) -> dict:
    return {"episodes": n_episodes,
            "horizons": {str(h): horizon_report(select(c, c["h"] == h))
                         for h in HORIZONS}}


def _fmt(x) -> str:
    return "   -  " if x is None else f"{x:6.2f}"


def print_table(rep: dict) -> None:
    print(f"{'set':>7} {'h':>3} {'eps':>5} {'wins':>6} {'moved':>6} "
          f"{'still':>6} {'shkW':>5} {'free':>6} {'cont':>6} {'carry':>6} "
          f"{'rel':>5} {'idW':>6} | {'pers50':>6} {'pers90':>6} "
          f"{'cv50':>6} {'cv90':>6}")
    for name, sr in rep.items():
        for h in HORIZONS:
            r = sr["horizons"][str(h)]
            f = r["floors_moved"]
            rc = r["regime_cases"]
            print(f"{name:>7} {h:>3} {sr['episodes']:>5} {r['windows']:>6} "
                  f"{r['moved']:>6} {r['still']:>6} "
                  f"{r['shake_excluded_windows']:>5} {rc['free']:>6} "
                  f"{rc['contact']:>6} {rc['carry']:>6} {rc['release']:>5} "
                  f"{r['identity_windows']:>6} | "
                  f"{_fmt(f['persist']['median'])} {_fmt(f['persist']['p90'])}"
                  f" {_fmt(f['cv']['median'])} {_fmt(f['cv']['p90'])}")


def main():
    p = argparse.ArgumentParser(description="R9 floors and case counts")
    p.add_argument("--sets", required=True, help="name:DIR[,name:DIR...]")
    p.add_argument("--out", required=True, help="output JSON")
    a = p.parse_args()
    sets = parse_sets(a.sets)
    rep = {}
    pooled = []
    n_pooled = 0
    for name, d in sets:
        c, n = load_set_cases(d)
        rep[name] = set_report(c, n)
        rep[name]["dir"] = d
        pooled.append(c)
        n_pooled += n
    # window ids are per set; offset them so pooled windows stay distinct
    off = 0
    shifted = []
    for c in pooled:
        c2 = dict(c)
        c2["window_id"] = c["window_id"] + off
        if c["window_id"].size:
            off += int(c["window_id"].max()) + 1
        shifted.append(c2)
    rep["pooled"] = set_report(concat_cases(shifted), n_pooled)
    out = {"argv": sys.argv, "definitions": {
        "moved_u": MOVED_U, "identity_sep_u": IDENTITY_SEP_U,
        "contact_u": CONTACT_U, "stride": STRIDE, "horizons": list(HORIZONS),
        "note": "counts and floors exclude shake windows; shake_windows "
                "reports them separately; regime_cases counts cases "
                "(window x object)"}, "sets": rep}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print_table(rep)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
