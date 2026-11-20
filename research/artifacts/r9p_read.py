"""R9 amendment #36 read: the words of the pre-registration, from the box session's censuses.
Written before any data of the session existed.

usage (RUN_ROOT = the pulled runs/r9p):
  python research/artifacts/r9p_read.py --root RUN_ROOT --out FILE.json --expect registered
  (--expect FILE.json: {census: scene count}, for a dry run on a trimmed suite only)

Layout read (r9p_chain.sh's): RUN_ROOT/census/<policy>/<census>/index.json (truth.rows: scene_id,
scene_hash, success, heldout, band, termination; episodes: episode_id, scene_hash, success) and,
for arr_onped, the episode files <episode_id>.npz (priv_state and meta, evaluation truth, read
only for the reported split). Policies: p4_take_s0..2 (controls), ft_ped_s0..2 (FT-PED),
ft_pt_s0..2 (FT-PT). Censuses: heldout, nearmiss, disturbed and the arranged arr_onped,
arr_ontile, arr_parked, arr_top, arr_under, arr_occupied, arr_wall (rows = the feasible scenes).

Loud failures: a missing census of any of the nine policies, a census whose scene count is not
the expected one, a policy whose scene list differs from the others' on a census (so no arm
covers different scenes from its control), a missing onped episode file. No --allow-missing:
#36 reads seed 0 for the words and all three seeds for ADOPT and the reports.

Words (literal #36, quoted in RULES), per arm, seed 0 against p4_take_s0, exact McNemar per
census; the pooled clause sums the discordant counts of the three seed pairs (r9m_read.pool)."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_read as R  # noqa: E402  (exact McNemar, pairing, pooling, row loading: reused)

ALPHA = R.ALPHA
SEEDS = (0, 1, 2)
ARMS = ("ft_ped", "ft_pt")
LABEL = {"ft_ped": "FT-PED", "ft_pt": "FT-PT"}
CONTROL = "p4_take"
POLICIES = tuple(f"{p}_s{k}" for p in (CONTROL, *ARMS) for k in SEEDS)
BASIC = ("heldout", "nearmiss", "disturbed")
ARRANGED = ("arr_onped", "arr_ontile", "arr_parked", "arr_top", "arr_under", "arr_occupied",
            "arr_wall")
CENSUSES = BASIC + ARRANGED
ONPED, TOP = "arr_onped", "arr_top"
# feasible scenes of each census on the full suites (#35 for onped / ontile / parked; the
# r9m censuses of record for the rest)
REGISTERED_SCENES = {"heldout": 1080, "nearmiss": 218, "disturbed": 1080, "arr_onped": 720,
                     "arr_ontile": 705, "arr_parked": 797, "arr_top": 1080, "arr_under": 1080,
                     "arr_occupied": 785, "arr_wall": 606}
GAIN_POINTS = 15.0           # #36: "onped higher by at least 15 points"
SPLIT_CATS = ("carried", "pushed off, tiles' side", "pushed off, wall's side", "stayed on pedestal")

RULES = {
    "GAIN": "#36 GAIN: `onped` higher by at least 15 points at p < 0.05 (seed 0 vs p4_take_s0, "
            "exact McNemar).",
    "NO HARM": "#36 NO HARM: none of the other nine censuses lower at p < 0.05.",
    "ADOPT": "#36 ADOPT = GAIN and NO HARM, and pooled over the three seeds `onped` higher at "
             "p < 0.05 with every seed higher.",
    "PARTIAL": "#36 PARTIAL = GAIN, and none of held-out, near-miss, disturbed lower at p < 0.05, "
               "but an arranged census lower: the user decides.",
    "NOT ADOPTED": "#36: otherwise NOT ADOPTED.",
    "CHOICE": "#36: if both arms read ADOPT: FT-PT when its `top` is higher than FT-PED's at "
              "p < 0.05 (seed 0), else FT-PED (the smaller change).",
}


# ---------------------------------------------------------------- loading
def load_expected(spec: str) -> dict:
    if spec == "registered":
        return dict(REGISTERED_SCENES)
    exp = R.load_json(spec)
    if set(exp) != set(CENSUSES):
        raise SystemExit(f"--expect {spec}: keys {sorted(exp)} are not the ten censuses")
    return {c: int(exp[c]) for c in CENSUSES}


def load_census(root: str, expected: dict) -> dict:
    """(policy, census) -> {"rows", "episodes", "dir"}; every loud check of the module docstring."""
    out = {}
    for pol in POLICIES:
        for c in CENSUSES:
            d = os.path.join(root, "census", pol, c)
            p = os.path.join(d, "index.json")
            if not os.path.isfile(p):
                raise SystemExit(f"MISSING census {pol}/{c}: {p}")
            idx = R.load_json(p)
            rows = R.read_rows(p)
            if len(rows) != expected[c]:
                raise SystemExit(f"WRONG SCENE COUNT {pol}/{c}: {len(rows)} scenes, expected "
                                 f"{expected[c]}")
            if len(idx["episodes"]) != len(rows):
                raise SystemExit(f"{p}: {len(idx['episodes'])} episodes but {len(rows)} truth rows")
            out[(pol, c)] = {"rows": rows, "episodes": idx["episodes"], "dir": d}
    for c in CENSUSES:
        ref = R.scene_key(out[(POLICIES[0], c)]["rows"])
        for pol in POLICIES[1:]:
            k = R.scene_key(out[(pol, c)]["rows"])
            if k != ref:
                ka, kb = set(k), set(ref)
                raise SystemExit(f"SCENE LIST MISMATCH on {c}: {pol} vs {POLICIES[0]}, "
                                 f"{len(ka - kb)} only in {pol}, {len(kb - ka)} only in {POLICIES[0]}")
    return out


# ---------------------------------------------------------------- onped split (evaluation truth)
def classify_episode(path: str, ped_half_w: float) -> tuple:
    """(how, inway) for one onped episode: carried if the instructed object rose more than 1.5 u
    above its start; else pushed off (side: the first frame off the top, toward the destination
    tile = tiles' side) if it left the top's x extent or dropped more than 2 u; else stayed. inway:
    the other object's start lies strictly between pedestal and destination tile (in x). The
    working classifier of #35's split, ported."""
    if not os.path.isfile(path):
        raise SystemExit(f"MISSING onped episode file {path}")
    with np.load(path, allow_pickle=False) as z:
        ps = z["priv_state"]
        m = json.loads(str(z["meta"]))
    sc = m["scene"]
    ti = sc["obj_slot"]
    oi = 1 - ti
    tx, tz = ps[:, 2 + 5 * ti], ps[:, 3 + 5 * ti]
    ox = ps[0, 2 + 5 * oi]
    gx = sc["tile_xa"] if sc["goal_slot"] == "tile_a" else sc["tile_xb"]
    px = sc["ped_x"]
    off = (np.abs(tx - px) > ped_half_w) | (tz < tz[0] - 2)
    if bool((tz > tz[0] + 1.5).any()):
        how = "carried"
    elif bool(off.any()):
        k = int(np.argmax(off))
        how = "pushed off, tiles' side" if (tx[k] - px) * (gx - px) > 0 else "pushed off, wall's side"
    else:
        how = "stayed on pedestal"
    inway = bool(min(px, gx) < ox < max(px, gx))
    return how, inway


def onped_split(census: dict, ped_half_w: float) -> dict:
    """policy -> {"by_how": {cat: [n, solved]}, "by_inway": {...}, "cross": {...}}"""
    res = {}
    for pol in POLICIES:
        cen = census[(pol, ONPED)]
        by_how = {k: [0, 0] for k in SPLIT_CATS}
        by_in = {"in the way": [0, 0], "not in the way": [0, 0]}
        cross = {f"{w} | {k}": [0, 0] for w in by_in for k in SPLIT_CATS}
        for e in cen["episodes"]:
            how, inway = classify_episode(os.path.join(cen["dir"], e["episode_id"] + ".npz"), ped_half_w)
            w = "in the way" if inway else "not in the way"
            s = int(bool(e["success"]))
            for tab, key in ((by_how, how), (by_in, w), (cross, f"{w} | {how}")):
                tab[key][0] += 1
                tab[key][1] += s
        res[pol] = {"by_how": by_how, "by_inway": by_in, "cross": cross}
    return res


# ---------------------------------------------------------------- words
def gain_rule(x: dict) -> bool:
    """at least +15 points (integer test, exactly +15 passes), higher, p < 0.05."""
    return (100 * (x["gained"] - x["lost"]) >= GAIN_POINTS * x["n"] and x["p"] < ALPHA
            and x["gained"] > x["lost"])


def higher_sig(x: dict) -> bool:
    return x["p"] < ALPHA and x["gained"] > x["lost"]


def arm_word(s0: dict, onped_seeds: list) -> dict:
    """s0: census -> pair(arm_s0, p4_take_s0); onped_seeds: the three seeds' onped pairs."""
    if len(onped_seeds) != len(SEEDS):
        raise SystemExit(f"need {len(SEEDS)} seed pairs on onped, got {len(onped_seeds)}")
    gain = gain_rule(s0[ONPED])
    harmed = [c for c in CENSUSES if c != ONPED and R.lower_sig(s0[c])]
    harmed_basic = [c for c in harmed if c in BASIC]
    harmed_arr = [c for c in harmed if c in ARRANGED]
    noharm = not harmed
    pooled = R.pool(onped_seeds)
    pooled_ok = higher_sig(pooled)
    seeds_higher = [x["gained"] > x["lost"] for x in onped_seeds]
    clauses = {"gain": gain, "onped_points_s0": s0[ONPED]["points"], "onped_p_s0": s0[ONPED]["p"],
               "harmed": harmed, "noharm": noharm, "pooled_onped": pooled,
               "pooled_onped_higher_p05": pooled_ok, "every_seed_onped_higher": seeds_higher}
    if gain and noharm and pooled_ok and all(seeds_higher):
        word, why = "ADOPT", "GAIN and NO HARM hold; pooled onped higher at p < 0.05 and every seed higher"
    elif gain and not harmed_basic and harmed_arr:
        word, why = "PARTIAL", (f"GAIN holds, held-out / near-miss / disturbed not lower, but "
                                f"{', '.join(harmed_arr)} lower at p < 0.05: the user decides")
    else:
        bits = []
        if not gain:
            x = s0[ONPED]
            bits.append(f"GAIN fails (onped {x['points']:+.2f} points, p={x['p']:.3g}; needs >= +15 "
                        f"and p < 0.05)")
        if harmed_basic:
            bits.append(f"{', '.join(harmed_basic)} lower at p < 0.05")
        if gain and noharm:
            bits.append("GAIN and NO HARM hold but the pooled clause fails (pooled onped "
                        f"+{pooled['gained']}/-{pooled['lost']}, p={pooled['p']:.3g}; every seed "
                        f"higher: {seeds_higher}); PARTIAL needs an arranged census lower")
        word, why = "NOT ADOPTED", "; ".join(bits)
    return {"word": word, "why": why, "clauses": clauses}


def choose(words: dict, top_pt_vs_ped: dict) -> dict:
    adopt = [a for a in ARMS if words[a]["word"] == "ADOPT"]
    partial = [a for a in ARMS if words[a]["word"] == "PARTIAL"]
    if len(adopt) == 2:
        pick = "ft_pt" if higher_sig(top_pt_vs_ped) else "ft_ped"
        why = (f"both ADOPT; FT-PT vs FT-PED on top (seed 0): +{top_pt_vs_ped['gained']}/"
               f"-{top_pt_vs_ped['lost']}, p={top_pt_vs_ped['p']:.3g} -> {LABEL[pick]}")
    elif len(adopt) == 1:
        pick, why = adopt[0], f"only {LABEL[adopt[0]]} reads ADOPT"
    else:
        pick, why = None, "no arm reads ADOPT"
    if partial:
        why += f"; PARTIAL ({', '.join(LABEL[a] for a in partial)}): the user decides"
    return {"adopted": LABEL[pick] if pick else None, "why": why,
            "top_ft_pt_vs_ft_ped_s0": top_pt_vs_ped}


# ---------------------------------------------------------------- main
def heldout_rows(rows: list) -> list:
    return [r for r in rows if r["heldout"]]


def read(root: str, expected: dict) -> dict:
    from toy_wm.world.constants import CONSTANTS
    census = load_census(root, expected)
    rows = {k: v["rows"] for k, v in census.items()}
    res = {"root": root, "expected_scenes": expected, "rules": RULES, "policies": {},
           "per_seed": {}, "pooled": {}, "never_demonstrated": {}, "words": {}}
    for pol in POLICIES:
        res["policies"][pol] = {c: R.summarise(rows[(pol, c)]) for c in CENSUSES}
    for arm in ARMS:
        per, nd = {}, {}
        for k in SEEDS:
            a_, c_ = f"{arm}_s{k}", f"{CONTROL}_s{k}"
            per[k] = {c: R.pair(rows[(a_, c)], rows[(c_, c)], f"{a_} vs {c_} on {c}") for c in CENSUSES}
            nd[k] = {c: R.pair(heldout_rows(rows[(a_, c)]), heldout_rows(rows[(c_, c)]),
                               f"{a_} vs {c_} on {c}, never-demonstrated rows") for c in CENSUSES}
        res["per_seed"][arm] = {str(k): v for k, v in per.items()}
        res["pooled"][arm] = {c: R.pool([per[k][c] for k in SEEDS]) for c in CENSUSES}
        res["never_demonstrated"][arm] = {
            "per_seed": {str(k): v for k, v in nd.items()},
            "pooled": {c: R.pool([nd[k][c] for k in SEEDS]) for c in CENSUSES}}
        res["words"][arm] = arm_word(per[0], [per[k][ONPED] for k in SEEDS])
    top = R.pair(rows[("ft_pt_s0", TOP)], rows[("ft_ped_s0", TOP)], "ft_pt_s0 vs ft_ped_s0 on arr_top")
    res["choice"] = choose(res["words"], top)
    res["occupied_per_seed"] = {pol: res["policies"][pol]["arr_occupied"] for pol in POLICIES}
    res["onped_split"] = onped_split(census, float(CONSTANTS.ped_half_w))
    for arm in ARMS:
        tot = {}
        for k in SEEDS:
            for tab, d in res["onped_split"][f"{arm}_s{k}"].items():
                t = tot.setdefault(tab, {key: [0, 0] for key in d})
                for key, (n, s) in d.items():
                    t[key][0] += n
                    t[key][1] += s
        res["onped_split"][f"{arm}_pooled"] = tot
    return res


def print_table(res: dict) -> None:
    print("== solved / feasible per policy (never-demonstrated pairings in brackets) ==")
    print(f"{'census':13s} " + " ".join(f"{p:>16s}" for p in POLICIES))
    for c in CENSUSES:
        cells = []
        for p in POLICIES:
            s = res["policies"][p][c]
            cells.append(f"{s['successes']}/{s['scenes']} [{s['heldout_successes']}/{s['heldout_scenes']}]")
        print(f"{c:13s} " + " ".join(f"{x:>16s}" for x in cells))
    for arm in ARMS:
        print(f"\n== {LABEL[arm]} vs p4_take, paired per census: +gained/-lost points p "
              f"(seeds 0, 1, 2 | pooled) ==")
        for c in CENSUSES:
            cells = [res["per_seed"][arm][str(k)][c] for k in SEEDS] + [res["pooled"][arm][c]]
            print(f"{c:13s} " + " | ".join(f"+{x['gained']}/-{x['lost']} {x['points']:+6.2f} "
                                           f"p={x['p']:.3g}" for x in cells))
    print("\n== onped: what happened to the instructed object (n solved) ==")
    for p in [*POLICIES, *(f"{a}_pooled" for a in ARMS)]:
        sp = res["onped_split"][p]
        print(f"{p:14s} " + "  ".join(f"{k}: {n} {s}" for k, (n, s) in
                                      {**sp["by_how"], **sp["by_inway"]}.items()))
    print("\n== occupied per seed ==")
    print("  ".join(f"{p} {x['successes']}/{x['scenes']}" for p, x in res["occupied_per_seed"].items()))
    for arm in ARMS:
        w = res["words"][arm]
        print(f"\nWORD {LABEL[arm]} (seed 0 vs p4_take_s0): {w['word']}\n   decided by: {w['why']}")
    ch = res["choice"]
    print(f"\nCHOICE: {ch['adopted']}   ({ch['why']})")
    for name, txt in RULES.items():
        print(f"   rule {name}: {txt}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--expect", required=True,
                   help="'registered' (the full censuses) or a JSON {census: scene count} (dry run)")
    a = p.parse_args()
    res = read(a.root, load_expected(a.expect))
    print_table(res)
    R.write_json(a.out, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
