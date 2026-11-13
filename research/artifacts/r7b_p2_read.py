"""R7b Phase 2 read (amendment #2). Run from repo root:
uv run python p2_read.py <out.json> <seeds e.g. 0,1,2>"""
import collections, json, sys
import numpy as np
sys.path.insert(0, "scripts")
import r6_read as r6
import r7_read as r
S = tuple(int(x) for x in sys.argv[2].split(","))
HF = ["f1", "f2", "f3", "f4"]; TF = ["tf1", "tf2"]; COST = HF + ["rec"]; ALL = HF + TF + ["rec"]
RULES = {"d05": "edit 0.5 (primary)", "d10": "edit 1.0", "d00": "select-only"}
def base_dir(s, f): return f"runs/r7b/p1/r3_s{s}/" + ("recsuite" if f == "rec" else f"heldout_{f}")
def rl_dir(s, rule, f): return f"runs/r7b/p2/rl_s{s}/eval_{rule}/{f}"
BASE = r.pools_for({str(s): {f: base_dir(s, f) for f in ALL} for s in S}, ALL)
RL = {k: r.pools_for({str(s): {f: rl_dir(s, k, f) for f in ALL} for s in S}, ALL) for k in RULES}
out = {"seeds": list(S), "rules": {}}
for k in RULES:
    cmp = {f: r.excl_cmp(RL[k][f], BASE[f])[0] for f in ALL}
    arm_b = {f: r6.to_bool(RL[k][f], r6.view_excl) for f in ALL}
    ref_b = {f: r6.to_bool(BASE[f], r6.view_excl) for f in ALL}
    per_seed = {f: r6.per_seed_counts(arm_b[f], ref_b[f]) for f in ALL}
    regress = {f: r6.regress_flag(cmp[f]) for f in COST}
    tfv = {f: r.tf_acquisition_verdict({s: (v[0], v[2]) for s, v in per_seed[f].items()}, cmp[f]) for f in TF}
    a_ok = not any(regress.values())
    out["rules"][k] = {"cmp": cmp, "per_seed": {f: {str(s): v for s, v in d.items()} for f, d in per_seed.items()},
                       "regress": regress, "Qg_a": a_ok, "tf_verdict": tfv,
                       "earns_place": bool(a_ok and "ACQUIRED" in tfv.values()),
                       "exploit": {f: r.exploit_stats(RL[k][f])["exploit"] for f in ALL}}
out["K2prime_fires"] = not any(v["Qg_a"] for v in out["rules"].values())
out["exploit_base"] = {f: r.exploit_stats(BASE[f])["exploit"] for f in ALL}
tol = r.tol_success()
out["f2_taxonomy"] = {"r3": r.tax(BASE["f2"], tol), **{k: r.tax(RL[k]["f2"], tol) for k in RULES}}
# F4 cells, failure terminations, recovery suite by mode, steps-to-success
suite = {x["scene_hash"]: x["scene"] for x in json.load(open("suites/suite_f4_recovery_marker_v1.json"))["scenes"]}
def mode(sc):
    if sc["goal_slot"] != "ped": return "tile"
    return "ped_on" if abs(sc["objects"][sc["obj_slot"]]["x0"] - sc["ped_x"]) < 10.0 else "ped_beside"
def eps(d): return json.load(open(d + "/index.json"))["episodes"]
cells = collections.defaultdict(lambda: [0, 0]); modes = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
term = collections.defaultdict(collections.Counter); tsucc = collections.defaultdict(list)
for arm in ("r3",) + tuple(RULES):
    for s in S:
        d = lambda f: base_dir(s, f) if arm == "r3" else rl_dir(s, arm, f)
        for e in eps(d("f4")):
            k = "heldout_cell" if e["band"] == "o1_tile_b" else "trained_cells"
            cells[(arm, k)][0] += bool(e["success"]); cells[(arm, k)][1] += 1
        for e in eps(d("rec")):
            for k in (mode(suite[e["scene_hash"]]), "ALL"):
                modes[arm][k][0] += bool(e["success"]); modes[arm][k][1] += 1
        for f in ALL:
            for e in eps(d(f)):
                if e["success"]: tsucc[(arm, f)].append(e["T"])
                else: term[(arm, f)][e["termination"]] += 1
out["f4_cells"] = {f"{a}:{k}": v for (a, k), v in sorted(cells.items())}
out["recsuite_by_mode"] = {a: {k: v for k, v in sorted(m.items())} for a, m in modes.items()}
out["failure_terminations"] = {f"{a}:{f}": dict(c) for (a, f), c in sorted(term.items())}
out["median_steps_to_success"] = {f"{a}:{f}": float(np.median(v)) for (a, f), v in sorted(tsucc.items())}
# training-side: per-family online success from summary.json + footholds
out["train"] = {}
for s in S:
    sm = json.load(open(f"runs/r7b/p2/rl_s{s}/summary.json"))
    out["train"][str(s)] = {f: [v["successes"], v["episodes"]] for f, v in sm["per_family"].items()}
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
for k, name in RULES.items():
    v = out["rules"][k]
    print(f"== {name}: Q-g'(a) {'PASS' if v['Qg_a'] else 'FAIL'} | TF {v['tf_verdict']} | earns place: {v['earns_place']}")
    print("  ", {f: f"{c['s_arm']} vs {c['s_ref']}/{c['n']} (+{c['arm_only']}/-{c['ref_only']}, p={c['p']:.3f}){' REGRESS' if v['regress'].get(f) else ''}" for f, c in v["cmp"].items()})
    print("   per-seed TF", {f: {s: f"{x[0]} vs {x[1]}" for s, x in v["per_seed"][f].items()} for f in TF}, "| exploit", v["exploit"])
print("K2' fires:", out["K2prime_fires"])
print("F4 cells", {k: f"{v[0]}/{v[1]}" for k, v in out["f4_cells"].items()})
print("rec by mode", {a: {k: f"{v[0]}/{v[1]}" for k, v in m.items()} for a, m in out["recsuite_by_mode"].items()})
print("failure terminations", out["failure_terminations"])
print("median steps to success", out["median_steps_to_success"])
print("F2 taxonomy", out["f2_taxonomy"])
print("train online", out["train"])
