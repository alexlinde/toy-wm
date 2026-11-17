"""R9 step 1c read (design amendment #8): each predictor variant against the `jump` baseline, seed against seed.
usage: python r9c_read.py --wm DIR --baseline play --variants step,step_wide,step_dense,jump_wide --seeds 0,1 --out JSON
  baseline runs are <wm>/<baseline>_s<k>, variant runs <wm>/c_<variant>_s<k>; each holds eval/ and eval_play/.
P-events: held-out play (eval_play/cases.npz), h = 8, shake windows out, moved cases in the free, contact or
  release regime; hit = error <= 2 u.
P-follow: F-i hits on E-branch (eval/branch_cases.npz, distinct object cases).
Exact two-sided McNemar on the same cases, per seed and pooled over seeds: LEVER (higher, p < 0.05), REGRESS
(lower, p < 0.05), else NULL. Also prints the per-regime rates and the 32-step rate on held-out play."""
import argparse, json, math
import numpy as np

REG = ("free", "contact", "carry", "release")
EVENT = (0, 1, 3)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    ln2 = math.log(2.0)
    t = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * ln2)
            for i in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * t)


def word(a_only: int, b_only: int, p: float) -> str:
    if p < 0.05 and a_only > b_only:
        return "LEVER"
    if p < 0.05 and a_only < b_only:
        return "REGRESS"
    return "NULL"


def events(d: str) -> dict:
    z = np.load(f"{d}/eval_play/cases.npz", allow_pickle=True)
    base = (~z["shake_excluded"]) & z["moved"]
    sel = base & (z["h"] == 8) & np.isin(z["regime"], EVENT)
    key = np.stack([z["episode"][sel], z["t"][sel], z["obj"][sel]], axis=1)
    out = {"key": key, "hit": z["err"][sel] <= 2.0, "regime": z["regime"][sel]}
    out["by_regime_h8"] = {REG[r]: float((z["err"][base & (z["h"] == 8) & (z["regime"] == r)] <= 2.0).mean())
                           for r in range(4)}
    m32 = base & (z["h"] == 32)
    out["moved_h32_at3"] = float((z["err"][m32] <= 3.0).mean())
    out["moved_h8_median"] = float(np.median(z["err"][base & (z["h"] == 8)]))
    return out


def follow(d: str) -> dict:
    b = np.load(f"{d}/eval/branch_cases.npz", allow_pickle=True)
    sel = b["obj_distinct"]
    key = np.stack([b["anchor"][sel], b["alt"][sel], b["obj"][sel]], axis=1)
    same = b["anchor_same"] & (b["obj"] == 0)
    return {"key": key, "hit": b["fi_hit"][sel], "f_ii": float(b["fii_hit"][same].mean())}


def paired(a: dict, b: dict) -> dict:
    if a["key"].shape != b["key"].shape or not (a["key"] == b["key"]).all():
        raise ValueError("cases differ between the two checkpoints")
    ao = int((a["hit"] & ~b["hit"]).sum()); bo = int((~a["hit"] & b["hit"]).sum())
    return {"n": int(len(a["hit"])), "variant": int(a["hit"].sum()), "baseline": int(b["hit"].sum()),
            "variant_only": ao, "baseline_only": bo}


def main() -> None:
    p = argparse.ArgumentParser()
    for k in ("--wm", "--baseline", "--variants", "--seeds", "--out"):
        p.add_argument(k, required=True)
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    res = {"argv": vars(a), "variants": {}}
    base = {k: {"ev": events(f"{a.wm}/{a.baseline}_s{k}"), "fo": follow(f"{a.wm}/{a.baseline}_s{k}")} for k in seeds}
    print(f"baseline {a.baseline}: held-out play h8 moved@2u by regime "
          + " | ".join(str({r: round(v, 3) for r, v in base[k]['ev']['by_regime_h8'].items()}) for k in seeds))
    for v in a.variants.split(","):
        out = {}
        for name, getter in (("P-events", "ev"), ("P-follow", "fo")):
            per = []
            for k in seeds:
                d = f"{a.wm}/c_{v}_s{k}"
                x = events(d) if getter == "ev" else follow(d)
                r = paired(x, base[k][getter]); r["seed"] = k
                r["p"] = mcnemar_exact(r["variant_only"], r["baseline_only"])
                r["word"] = word(r["variant_only"], r["baseline_only"], r["p"])
                if getter == "ev":
                    r["by_regime_h8"] = x["by_regime_h8"]; r["moved_h32_at3"] = x["moved_h32_at3"]
                    r["moved_h8_median"] = x["moved_h8_median"]
                else:
                    r["f_ii"] = x["f_ii"]
                per.append(r)
            tot = {k2: sum(r[k2] for r in per) for k2 in ("n", "variant", "baseline", "variant_only", "baseline_only")}
            tot["p"] = mcnemar_exact(tot["variant_only"], tot["baseline_only"])
            tot["word"] = word(tot["variant_only"], tot["baseline_only"], tot["p"])
            out[name] = {"per_seed": per, "pooled": tot}
            print(f"{v:11s} {name}: {tot['variant']} vs {tot['baseline']} of {tot['n']} "
                  f"({100 * tot['variant'] / tot['n']:.1f}% vs {100 * tot['baseline'] / tot['n']:.1f}%; "
                  f"+{tot['variant_only']} / -{tot['baseline_only']}, p = {tot['p']:.3g}) -> {tot['word']}   "
                  + "  ".join(f"s{r['seed']}: {r['word']} (p={r['p']:.2g})" for r in per))
            if name == "P-events":
                for r in per:
                    print(f"{'':11s}   s{r['seed']} h8 moved@2u by regime {({k2: round(x2, 3) for k2, x2 in r['by_regime_h8'].items()})}"
                          f"  h32 moved@3u {r['moved_h32_at3']:.3f}  h8 median {r['moved_h8_median']:.2f} u")
            else:
                print(f"{'':11s}   F-ii " + "  ".join(f"s{r['seed']}: {100 * r['f_ii']:.1f}%" for r in per))
        res["variants"][v] = out
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
