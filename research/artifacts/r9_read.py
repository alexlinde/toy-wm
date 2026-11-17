"""R9 step-1 read (design `research/2026-11-17_r9_design.md` §6).

  uv run python research/artifacts/r9_read.py \\
      --arm COV:RUN/cov_s0/eval,RUN/cov_s1/eval,RUN/cov_s2/eval \\
      --arm DEMO:RUN/demo_s0/eval,RUN/demo_s1/eval,RUN/demo_s2/eval \\
      --main COV --out runs/r9/read.json

--arm is repeatable, one arm per flag: NAME:DIR0,DIR1,DIR2, the DIRs being
`toy_wm.wm.evaluate` outputs of seeds 0, 1, 2 in that order. Reads only
eval.json, cases.npz and branch_cases.npz; the bars are recomputed from the
two npz files with `toy_wm.wm.evaluate.compute_bars` (the evaluator's own
arithmetic).

Per arm and seed, and pooled over seeds (informational, not a pass
condition): K-read per set, A-i, A-ii, A-iii (as defined and close-pair),
A-iv, F-i, F-ii with numerator / denominator and met. An arm meets a bar
only when EVERY seed meets it; the §6 verdict word of each arm (and, as
the result, of --main) is computed from those flags, once with the
close-pair identity bar (of record since design amendment #2) and once
with the identity bar as first written.

C-i: exact two-sided McNemar on F-i hits between --main and every other
arm, paired by (anchor, alternative, object) over the distinct cases (the
same truth in both arms, checked), per seed (seed i against seed i) and
pooled over seeds. LEVER when --main has more hits and p < 0.05, else NULL.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from toy_wm.wm.evaluate import bars_met, compute_bars, load_npz, verdict

ALPHA = 0.05
BAR_KEYS = ("k_read", "a_i", "a_ii", "a_iii", "a_iii_close", "a_iv", "f_i",
            "f_ii")


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar (binomial) p on discordant counts b, c (as
    scripts/r6_read.py, used by research/artifacts/r8_p4_pert_cmp.py)."""
    n = b + c
    if n == 0:
        return 1.0
    # exact binomial tail in log space (n can be in the thousands: the
    # integer sum times 0.5 ** n overflows a float)
    ln2 = math.log(2.0)
    t = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1)
                     - math.lgamma(n - i + 1) - n * ln2)
            for i in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * t)


def parse_arms(specs: list) -> list:
    """['NAME:D0,D1,D2', ...] -> [(name, [dirs])]; names unique."""
    out = []
    for s in specs:
        name, sep, rest = s.partition(":")
        dirs = [d for d in rest.split(",") if d]
        if not sep or not name or not dirs:
            raise ValueError(f"bad --arm {s!r} (want NAME:DIR0,DIR1,DIR2)")
        out.append((name, dirs))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate arm names {names}")
    return out


def load_seed(d: str) -> dict:
    with open(os.path.join(d, "eval.json")) as f:
        ev = json.load(f)
    return {"dir": d, "meta": ev["ckpt_meta"],
            "C": load_npz(os.path.join(d, "cases.npz")),
            "BC": load_npz(os.path.join(d, "branch_cases.npz"))}


def pool_seeds(seeds: list) -> tuple:
    """Concatenate seeds' cases / branch rows (window ids offset per seed so
    identity pairs stay within a seed). -> (C, BC)."""
    names = [list(s["C"]["set_names"]) for s in seeds]
    if any(n != names[0] for n in names):
        raise ValueError(f"seeds evaluated on different sets: {names}")
    C = {}
    off = 0
    parts = []
    for s in seeds:
        c = dict(s["C"])
        c["window_id"] = c["window_id"] + off
        if c["window_id"].size:
            off = int(c["window_id"].max()) + 1
        parts.append(c)
    for k in parts[0]:
        if k in ("set_names", "set_dirs"):
            C[k] = parts[0][k]
        else:
            C[k] = np.concatenate([p[k] for p in parts])
    BC = {}
    for k in seeds[0]["BC"]:
        if k == "branch_set_names":
            BC[k] = seeds[0]["BC"][k]
        else:
            BC[k] = np.concatenate([s["BC"][k] for s in seeds])
    return C, BC


def arm_met(per_seed_bars: list) -> dict:
    """Per bar: met by EVERY seed."""
    if not per_seed_bars:
        raise ValueError("arm_met: no seeds")
    return {k: all(bars_met(b)[k] for b in per_seed_bars) for k in BAR_KEYS}


def arm_verdicts(per_seed_bars: list) -> dict:
    m = arm_met(per_seed_bars)
    return {"met_every_seed": m,
            "as_defined": verdict(m, "a_iii"),
            "close_pair": verdict(m, "a_iii_close")}


def read_arm(name: str, dirs: list) -> dict:
    seeds = [load_seed(d) for d in dirs]
    per = [compute_bars(s["C"], s["BC"]) for s in seeds]
    C, BC = pool_seeds(seeds)
    pooled = compute_bars(C, BC)
    labels = [s["meta"]["seed"] for s in seeds]
    warn = []
    if len(set(labels)) != len(labels):
        warn.append(f"checkpoint seeds repeat: {labels}")
    if len({os.path.realpath(d) for d in dirs}) != len(dirs):
        warn.append("the same evaluation directory is listed twice")
    return {"name": name, "dirs": dirs, "ckpt_meta": [s["meta"] for s in seeds],
            "per_seed": per, "pooled_over_seeds": pooled,
            "verdict": arm_verdicts(per), "warnings": warn,
            "_seeds": seeds}


def _distinct_keys(BC: dict) -> tuple:
    m = BC["obj_distinct"].astype(bool)
    keys = np.stack([BC["anchor"][m], BC["alt"][m], BC["obj"][m]], axis=1)
    order = np.lexsort(keys.T[::-1])
    return keys[order], BC["fi_hit"][m][order], BC["true_diff"][m][order]


def mcnemar_pair(main_bc: dict, ref_bc: dict) -> dict:
    """Paired F-i hits (main vs ref) over the distinct cases."""
    ka, ha, ta = _distinct_keys(main_bc)
    kb, hb, tb = _distinct_keys(ref_bc)
    if not np.array_equal(ka, kb) or not np.allclose(ta, tb):
        raise ValueError("C-i: the two arms' E-branch truth differs")
    ha, hb = ha.astype(bool), hb.astype(bool)
    b = int((ha & ~hb).sum())
    c = int((~ha & hb).sum())
    return {"n": int(ka.shape[0]), "main_hits": int(ha.sum()),
            "ref_hits": int(hb.sum()), "main_only": b, "ref_only": c,
            "p": mcnemar_exact(b, c)}


def c_i(main: dict, ref: dict) -> dict:
    ms, rs = main["_seeds"], ref["_seeds"]
    if len(ms) != len(rs):
        raise ValueError(f"C-i: {len(ms)} vs {len(rs)} seeds")
    per = [mcnemar_pair(a["BC"], b["BC"]) for a, b in zip(ms, rs)]
    tot = {k: sum(p[k] for p in per) for k in ("n", "main_hits", "ref_hits",
                                               "main_only", "ref_only")}
    tot["p"] = mcnemar_exact(tot["main_only"], tot["ref_only"])
    lever = tot["p"] < ALPHA and tot["main_only"] > tot["ref_only"]
    return {"main": main["name"], "ref": ref["name"], "per_seed": per,
            "pooled": tot, "word": "LEVER" if lever else "NULL"}


# ------------------------------------------------------------------ table

def _cell(x: dict) -> str:
    r = "  -  " if x["rate"] is None else f"{100 * x['rate']:6.2f}%"
    return (f"{x['num']:>7}/{x['den']:<7} {r} "
            f"{'ok' if x['met'] else 'NO'}")


def bar_rows(b: dict) -> list:
    """[(label, cell)] for one bars dict."""
    rows = []
    for nm, x in b["k_read"]["per_set"].items():
        rows.append((f"K-read {nm}", _cell(x)))
    for key, lab in (("a_i", "A-i"), ("a_ii", "A-ii")):
        for cls in ("moved", "still"):
            rows.append((f"{lab} {cls} @{b[key][cls]['radius']:g}u",
                         _cell(b[key][cls])))
    rows.append(("A-iii identity", _cell(b["a_iii"]["as_defined"])))
    rows.append(("A-iii close (record)", _cell(b["a_iii"]["close_pair"])))
    for h in ("8", "16", "32"):
        x = b["a_iv"][h]
        cell = ("no moved cases NO" if x["median"] is None else
                f"{x['median']:7.3f} vs {x['better_floor']:6.3f}/2   "
                f"{'ok' if x['met'] else 'NO'}")
        rows.append((f"A-iv h{h} median", cell))
    rows.append(("F-i", _cell(b["f_i"])))
    rows.append(("F-ii", _cell(b["f_ii"])))
    return rows


def print_arm(a: dict) -> None:
    print(f"\n=== arm {a['name']} (seeds "
          f"{[m['seed'] for m in a['ckpt_meta']]})")
    for w in a["warnings"]:
        print(f"  WARNING: {w}")
    cols = [bar_rows(b) for b in a["per_seed"]] + [
        bar_rows(a["pooled_over_seeds"])]
    heads = [f"seed {i}" for i in range(len(a["per_seed"]))] + ["pooled"]
    print(f"  {'bar':<20} " + " | ".join(f"{h:<27}" for h in heads))
    for i, (lab, _c) in enumerate(cols[0]):
        print(f"  {lab:<20} " + " | ".join(f"{c[i][1]:<27}" for c in cols))
    v = a["verdict"]
    missed = [k for k, ok in v["met_every_seed"].items() if not ok]
    print(f"  missed by some seed: {missed or 'none'}")
    print(f"  verdict (close-pair identity, of record): {v['close_pair']}")
    print(f"  verdict (identity as first written): {v['as_defined']}")


def main():
    p = argparse.ArgumentParser(description="R9 step-1 read (design §6)")
    p.add_argument("--arm", action="append", required=True,
                   help="NAME:DIR0,DIR1,DIR2 (evaluate outputs of seeds "
                        "0,1,2); repeat the flag per arm")
    p.add_argument("--main", required=True, help="the arm the verdict is on")
    p.add_argument("--out", required=True, help="output JSON")
    a = p.parse_args()
    arms = parse_arms(a.arm)
    if a.main not in [n for n, _ in arms]:
        p.error(f"--main {a.main!r} is not an arm")
    reads = {n: read_arm(n, ds) for n, ds in arms}
    for r in reads.values():
        print_arm(r)
    main_r = reads[a.main]
    ci = [c_i(main_r, r) for n, r in reads.items() if n != a.main]
    for c in ci:
        po = c["pooled"]
        print(f"\nC-i {c['main']} vs {c['ref']}: F-i hits {po['main_hits']} "
              f"vs {po['ref_hits']} of {po['n']} (+{po['main_only']} / "
              f"-{po['ref_only']}, p = {po['p']:.3g}) -> {c['word']}")
        for i, s in enumerate(c["per_seed"]):
            print(f"  seed {i}: {s['main_hits']} vs {s['ref_hits']} of "
                  f"{s['n']} (+{s['main_only']} / -{s['ref_only']}, "
                  f"p = {s['p']:.3g})")
    print(f"\nRESULT ({a.main}): {main_r['verdict']['close_pair']} "
          f"(close-pair identity, of record); with identity as first "
          f"written: {main_r['verdict']['as_defined']}")
    out = {"argv": sys.argv, "main": a.main,
           "verdict": main_r["verdict"],
           "arms": {n: {k: v for k, v in r.items() if k != "_seeds"}
                    for n, r in reads.items()},
           "c_i": ci,
           "note": "an arm meets a bar only when every seed meets it; "
                   "pooled_over_seeds is informational"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
