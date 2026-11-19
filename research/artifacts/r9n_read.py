"""R9 amendment #30 (phase 2) read: the chooser with the pixel forecast on three policy seeds.

usage:
  python research/artifacts/r9n_read.py --root runs/r9n --out FILE.json [--allow-missing wm0]

Layout read (r9n_chain.sh's): ROOT/s<k>/<dist|top>_<k1|sim|wm1|wm0>/p*/ (index.json,
chooser.json), parts concatenated, k in 0, 1, 2. Every count is an integer from per-scene rows;
a missing arm is a loud error unless named in --allow-missing (only `wm0`, the reported arm, may
be left out). Words are literal #30 (quoted in RULES)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_read as M  # noqa: E402  (pair, pool, summarise, read_run, exact McNemar reused)

SEEDS = (0, 1, 2)
SETS = ("dist", "top")
ARMS = ("k1", "sim", "wm1", "wm0")
ALPHA = 0.01                 # #30: "that p < 0.01"
RULES = {
    "HOLDS": "#30: a set HOLDS if `wm1` against `k1`, gained and lost summed over the three policy "
             "seeds, exact McNemar, has p < 0.01 and `wm1` gains more scenes than it loses on each "
             "of the three policy seeds.",
    "WORD": "#30: LEARNED CHOOSER HELPS if both sets HOLD; PARTIAL if one does; NO if neither.",
}


def set_holds(per_seed: list) -> dict:
    """per_seed: one pair() dict per policy seed, wm1 against k1."""
    if len(per_seed) != len(SEEDS):
        raise SystemExit(f"the test needs {len(SEEDS)} policy seeds, got {len(per_seed)}")
    pooled = M.pool(per_seed)
    each = [x["gained"] > x["lost"] for x in per_seed]
    return {"pooled": pooled, "each_seed_higher": each,
            "holds": bool(pooled["p"] < ALPHA and pooled["gained"] > pooled["lost"] and all(each))}


def word(holds: dict) -> str:
    n = sum(1 for s in SETS if holds[s])
    return {2: "LEARNED CHOOSER HELPS", 1: "PARTIAL", 0: "NO"}[n]


def share(wm: dict, sim: dict) -> float:
    gs = sim["gained"] - sim["lost"]
    return (wm["gained"] - wm["lost"]) / gs if gs else float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--allow-missing", default="", help="comma list; only wm0 may be named")
    a = p.parse_args()
    allow = M.split_missing(a.allow_missing)
    if allow - {"wm0"}:
        raise SystemExit("--allow-missing may only name wm0 (the test needs k1, sim and wm1)")
    res = {"root": a.root, "rules": RULES, "sets": {}, "allow_missing": sorted(allow)}
    holds = {}
    for sset in SETS:
        out = {"seeds": {}, "pooled": {}}
        per = {("wm1", "k1"): [], ("sim", "k1"): [], ("wm1", "sim"): [], ("wm0", "k1"): [], ("wm0", "sim"): []}
        print(f"== scene set {sset} ==")
        for k in SEEDS:
            rows, errs = {}, {}
            for arm in ARMS:
                if arm in allow:
                    continue
                r, eps, rep = M.read_run(os.path.join(a.root, f"s{k}", f"{sset}_{arm}"))
                rows[arm] = r
                if arm.startswith("wm"):
                    sps = sorted({e["seed_path"] for e in eps})
                    errs[arm] = [e for sp in sps for x in rep[sp] for e in x["err_obj"]]
            o = {"arms": {arm: M.summarise(rows[arm]) for arm in rows}, "paired": {}, "wm_error": {}}
            print(f" policy seed {k}: " + "  ".join(
                f"{arm} {o['arms'][arm]['successes']}/{o['arms'][arm]['scenes']}" for arm in rows))
            for (x, y) in per:
                if x in rows and y in rows:
                    r = M.pair(rows[x], rows[y], f"{sset} s{k}: {x} vs {y}")
                    o["paired"][f"{x}_vs_{y}"] = r
                    per[(x, y)].append(r)
                    print(f"   {x} vs {y}: {M.fmt_pair(r)}")
            for arm, v in errs.items():
                o["wm_error"][arm] = {"n": len(v), "median": M.q_of(v, 0.5), "p95": M.q_of(v, 0.95)}
                print(f"   {arm} forecast error vs the sim copy: median {M.q_of(v, 0.5):.3f} u  "
                      f"p95 {M.q_of(v, 0.95):.3f} u (n={len(v)})")
            out["seeds"][str(k)] = o
        for (x, y), lst in per.items():
            if lst:
                out["pooled"][f"{x}_vs_{y}"] = M.pool(lst)
                q = out["pooled"][f"{x}_vs_{y}"]
                print(f" pooled {x} vs {y}: +{q['gained']}/-{q['lost']} of {q['n']}  "
                      f"{q['points']:+.2f} pts  p={q['p']:.3g}")
        t = set_holds(per[("wm1", "k1")])
        out["test"] = t
        holds[sset] = t["holds"]
        out["wm1_share_of_sim_gain"] = share(out["pooled"]["wm1_vs_k1"], out["pooled"]["sim_vs_k1"])
        if "wm0_vs_k1" in out["pooled"]:
            out["wm0_share_of_sim_gain"] = share(out["pooled"]["wm0_vs_k1"], out["pooled"]["sim_vs_k1"])
        print(f" TEST {sset}: pooled p={t['pooled']['p']:.3g}, higher on each seed {t['each_seed_higher']} "
              f"-> {'HOLDS' if t['holds'] else 'does not hold'};  wm1 share of sim's gain "
              f"{out['wm1_share_of_sim_gain']:.2f}")
        res["sets"][sset] = out
    res["holds"] = holds
    res["word"] = word(holds)
    print(f"== WORD: {res['word']} ==\n   {RULES['HOLDS']}\n   {RULES['WORD']}")
    M.write_json(a.out, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
