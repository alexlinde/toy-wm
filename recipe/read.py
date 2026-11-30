"""Tables from the outputs of 6_evaluate.sh.

  uv run python recipe/read.py policy    --root runs/recipe --out policy.json
  uv run python recipe/read.py language  --root runs/recipe --out language.json
  uv run python recipe/read.py system    --root runs/recipe --policy-seed 0 --out system.json
  uv run python recipe/read.py switch    --root runs/recipe --out switch.json
  uv run python recipe/read.py predictor --root runs/recipe --out predictor.json

Scene lists are fixed, so every figure is a count over scenes and every
comparison is paired scene by scene: gained / lost (scenes only the first /
only the second solved) and the exact two-sided McNemar p. Two runs on
different scenes are refused, never compared.
"""

import argparse
import json
import math
import os

import numpy as np

SEEDS = (0, 1, 2)
CENSUSES = ("heldout", "nearmiss", "disturbed", "arr_onped", "arr_ontile",
            "arr_parked", "arr_top", "arr_under", "arr_occupied", "arr_wall",
            "stack", "stack_dist", "stack_arr_parked", "stack_arr_wall",
            "stack_arr_onped")
SWITCH_SETS = ("disturbed", "top", "stack_disturbed")
SWITCH_ARMS = ("k1", "wm", "sim")
SYSTEM_SUITES = {"f5_heldout": "heldout", "f5_recovery": "nearmiss",
                 "f5x2_heldout": None, "f5_stack": "stack"}
# the display read: object read-out within 1 u on the current frame; at 8
# steps, moved objects within 2 u and still ones within 1 u
READ_U, MOVED_U, STILL_U, HORIZON = 1.0, 2.0, 1.0, 8


# ------------------------------------------------------------ paired counts

def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1))
               / 2 ** n)


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        raise SystemExit(f"MISSING {path}")
    with open(path) as f:
        return json.load(f)


def read_rows(d: str) -> list:
    """The truth rows of one collection (one per scene and instruction)."""
    rows = load_json(os.path.join(d, "index.json"))["truth"]["rows"]
    ids = [r["scene_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate scene_id in {d}")
    return rows


def count(rows: list) -> dict:
    return {"solved": sum(1 for r in rows if r["success"]),
            "scenes": len(rows)}


def pair(a: list, b: list, label: str) -> dict:
    """a against b on the same scenes."""
    ka = sorted((r["scene_id"], r["scene_hash"]) for r in a)
    kb = sorted((r["scene_id"], r["scene_hash"]) for r in b)
    if ka != kb:
        raise SystemExit(f"SCENE LIST MISMATCH ({label}): {len(a)} and "
                         f"{len(b)} scenes")
    sb = {r["scene_id"]: r["success"] for r in b}
    g = sum(1 for r in a if r["success"] and not sb[r["scene_id"]])
    lo = sum(1 for r in a if not r["success"] and sb[r["scene_id"]])
    return paired(len(a), g, lo)


def paired(n: int, gained: int, lost: int) -> dict:
    return {"n": n, "gained": gained, "lost": lost,
            "points": 100.0 * (gained - lost) / n if n else float("nan"),
            "p": mcnemar_exact(gained, lost)}


def pool(pairs: list) -> dict:
    """Several seeds' pairs as one: their counts summed."""
    return paired(*(sum(x[k] for x in pairs)
                    for k in ("n", "gained", "lost")))


def frac(c: dict) -> str:
    return f"{c['solved']}/{c['scenes']}"


def show(x: dict) -> str:
    return (f"+{x['gained']}/-{x['lost']} ({x['points']:+.2f} points, "
            f"p = {x['p']:.2g})")


# -------------------------------------------------------------------- reads

def read_policy(root: str) -> dict:
    """Solved / scenes of every census per seed, and of the fresh scenes'
    rows split into trained and never-demonstrated pairings."""
    out = {}
    for c in CENSUSES:
        rows = {s: read_rows(os.path.join(root, "census", f"s{s}", c))
                for s in SEEDS}
        parts = {c: lambda r: True}
        if c in ("heldout", "nearmiss", "disturbed"):
            parts[c + ", trained"] = lambda r: not r["heldout"]
            parts[c + ", never demonstrated"] = lambda r: r["heldout"]
        for name, keep in parts.items():
            per = {s: count([r for r in rows[s] if keep(r)]) for s in SEEDS}
            out[name] = {"per_seed": per, "pooled": {
                k: sum(v[k] for v in per.values())
                for k in ("solved", "scenes")}}
            print(f"{name:30s} " + "  ".join(frac(v) for v in per.values())
                  + f"   pooled {frac(out[name]['pooled'])}")
    return out


def _exact(b: dict) -> dict:
    return {"solved": int(b["correct"]), "scenes": int(b["n"])}


def _done(b: dict) -> dict:
    """From `acc`, not n - false yes - false no: an answer that is neither yes
    nor no is wrong too."""
    n = int(b["n"])
    return {"solved": round(b["acc"] * n), "scenes": n}


def language_counts(place: dict, stack: dict) -> dict:
    g, sg, q = place["grounding"], stack["stack_grounding"], \
        stack["new_questions"]
    return {
        "instructions, trained phrasings": _exact(g["trained_refs"]),
        "instructions, new phrasings": _exact(g["heldout_refs"]),
        "done checks": _done(place["done"]["overall"]),
        "questions": _exact(place["questions"]["overall"]),
        "what now": _exact(place["whatnow"]["overall"]),
        "stack instructions, trained phrasings": _exact(sg["trained_refs"]),
        "stack instructions, new phrasings": _exact(sg["heldout_refs"]),
        "refusals": _exact(sg["refusals"]),
        "stack done checks": _done(stack["stack_done"]["overall"]),
        "stack what now": _exact(stack["stack_whatnow"]["overall"]),
        "where is (on the other object)": _exact(stack["where_stacked"]),
        "what is on": _exact(q["per_type"]["what_on"]),
        "is it on": _exact(q["per_type"]["is_on"])}


def read_language(root: str) -> dict:
    d = os.path.join(root, "eval", "language")
    per = {s: language_counts(load_json(os.path.join(d, f"s{s}_place.json")),
                              load_json(os.path.join(d, f"s{s}_stack.json")))
           for s in SEEDS}
    for name in per[SEEDS[0]]:
        print(f"{name:40s} " + "  ".join(frac(per[s][name]) for s in SEEDS))
    return per


def read_system(root: str, policy_seed: int) -> dict:
    """Typed words against the same policy given the instruction ids."""
    out = {}
    for refs in ("train", "heldout_refs"):
        for su, census in SYSTEM_SUITES.items():
            if refs == "heldout_refs" and census is None:
                continue
            ids = None if census is None else {
                r["scene_id"]: r for r in read_rows(os.path.join(
                    root, "census", f"s{policy_seed}", census))}
            per, pairs = {}, []
            for s in SEEDS:
                rows = [r for r in load_json(os.path.join(
                    root, "eval", "system", f"{refs}_l{s}_{su}",
                    "system.json"))["rows"] if not r.get("skipped")]
                per[s] = {**count(rows), **{
                    k: sum(1 for r in rows if r[k]) for k in
                    ("false_done", "missed_done", "wrong_pair")}}
                if ids is not None:
                    g = sum(1 for r in rows if r["success"]
                            and not ids[r["scene_id"]]["success"])
                    lo = sum(1 for r in rows if not r["success"]
                             and ids[r["scene_id"]]["success"])
                    pairs.append(paired(len(rows), g, lo))
            name = f"{su}, " + ("trained phrasings" if refs == "train"
                                else "new phrasings")
            pooled = {k: sum(v[k] for v in per.values()) for k in per[0]}
            out[name] = {"per_seed": per, "pooled": pooled,
                         "vs_ids": pool(pairs) if pairs else None}
            print(f"{name:34s} " + "  ".join(frac(v) for v in per.values())
                  + f"   pooled {frac(pooled)}, false done "
                  f"{pooled['false_done']}, missed done "
                  f"{pooled['missed_done']}, wrong pair "
                  f"{pooled['wrong_pair']}"
                  + (f"; against ids {show(out[name]['vs_ids'])}"
                     if pairs else ""))
    return out


def read_switch(root: str) -> dict:
    """The world model choosing (wm) against the policy alone (k1) and
    against the simulator choosing (sim)."""
    out = {}
    for st in SWITCH_SETS:
        rows = {(s, a): read_rows(os.path.join(root, "eval", "switch",
                                               f"s{s}", f"{st}_{a}"))
                for s in SEEDS for a in SWITCH_ARMS}
        res = {"per_seed": {s: {a: count(rows[(s, a)]) for a in SWITCH_ARMS}
                            for s in SEEDS}, "pooled": {}}
        for x, y in (("wm", "k1"), ("sim", "k1"), ("wm", "sim")):
            res["pooled"][f"{x} vs {y}"] = pool(
                [pair(rows[(s, x)], rows[(s, y)], f"{st} s{s}")
                 for s in SEEDS])
        out[st] = res
        print(f"{st}")
        for s, v in res["per_seed"].items():
            print(f"  seed {s}: " + "  ".join(f"{a} {frac(c)}"
                                              for a, c in v.items()))
        for k, x in res["pooled"].items():
            print(f"  {k}: {show(x)}")
    return out


def predictor_counts(z: dict) -> dict:
    """Hits of the display read, per evaluation set and pooled, from the
    evaluator's cases.npz."""
    case = ~z["shake_excluded"] & (z["h"] == HORIZON)

    def block(frames, cases):
        e, m = z["kread_err"][frames], z["moved"]
        mv, st = z["err"][cases & m], z["err"][cases & ~m]
        return {name: {"solved": int((x <= r).sum()), "scenes": int(x.size)}
                for name, x, r in (("current frame", e, READ_U),
                                   ("moved", mv, MOVED_U),
                                   ("still", st, STILL_U))}
    out = {"pooled": block(np.ones(z["kread_err"].size, bool), case)}
    for i, nm in enumerate(z["set_names"]):
        out[str(nm)] = block(z["kread_set_id"] == i,
                             case & (z["set_id"] == i))
    return out


def read_predictor(root: str) -> dict:
    out = {}
    for s in (0, 1):
        p = os.path.join(root, "eval", "predictor", f"s{s}", "cases.npz")
        if not os.path.exists(p):
            raise SystemExit(f"MISSING {p}")
        with np.load(p, allow_pickle=True) as z:
            out[s] = predictor_counts({k: z[k] for k in z.files})
        for name, b in out[s].items():
            print(f"seed {s} {name:8s} " + "  ".join(
                f"{k} {frac(v)}" for k, v in b.items()))
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("policy", "language", "system", "switch", "predictor"):
        q = sub.add_parser(name)
        q.add_argument("--root", required=True)
        q.add_argument("--out", required=True)
        if name == "system":
            q.add_argument("--policy-seed", type=int, required=True)
    a = p.parse_args()
    if a.cmd == "system":
        res = read_system(a.root, a.policy_seed)
    else:
        res = {"policy": read_policy, "language": read_language,
               "switch": read_switch, "predictor": read_predictor}[a.cmd](
                   a.root)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
