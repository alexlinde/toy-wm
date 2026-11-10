"""R6 step 0: reproduction anchor. Re-evaluates the SAME final checkpoints
(ckpt_060000.pt) of R3/R4/R4.5 on this CPU-only VM and compares with the
original A100 evals.

Layers: deterministic (scene ids / scene hashes / constants_hash must be
identical -> instrument check) and statistical (DP heads draw noise from
torch.Generator(device=...), so CPU vs CUDA streams differ; the policy
layer is anchored on pooled cells and key contrasts).

Subcommands: plan | run | compare. The verdict is DERIVED by the pure
`anchor_verdict` (LEARNINGS B10); thresholds are pre-registered below.
Writes ONLY under <runs-dir>/r6_anchor/ (run) and --out (compare/plan).
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys

RUNGS = ("r3", "r4", "r45")
SEEDS = (0, 1, 2)
ORIG_ROOT = "/home/ubuntu/toy-wm"
CKPT_NAME = "ckpt_060000.pt"
HELD_CELL = "o1_tile_b"  # r4_read.py held-out cell (band name)
R4_ARMS = ("marker_dp", "tok_flat_dp", "tok_comp_dp", "tape_dp")
SPEC_TAG = {"f1": "spec_push", "f2": "spec_push2", "f3": "spec_pick"}
CORE_RUNS = (
    [("r3", t, s) for t in ("united", "united_ihl", "spec_push2",
                            "l1_united") for s in SEEDS]
    + [("r4", "marker_dp", s) for s in SEEDS]
    + [("r45", t, s) for t in ("t3_ssm_aux", "t3_ssm", "t1_ssm_aux")
       for s in SEEDS])

# pre-registered thresholds (verdict rules)
CELL_P_MIN = 0.01
CELL_DELTA_FRAC_NUM, CELL_DELTA_FRAC_DEN = 1, 10  # |dS| <= 0.10 * N
FINDING_ALPHA = 0.05

# key contrasts: label -> (rung, first run type, second run type, evaldir)
KEY_CONTRASTS = {
    "r45 t3: ssm_aux vs ssm": ("r45", "t3_ssm_aux", "t3_ssm", "heldout"),
    "r3 F2 spec vs united": ("r3", "spec_push2", "united", "heldout_f2"),
    "r3 F2 united_ihl(null) vs united": ("r3", "united_ihl", "united",
                                         "heldout_f2"),
}

SENT_DONE = "R6_ANCHOR_DONE"
SENT_FAILED = "R6_ANCHOR_FAILED"


# ---------------------------------------------------------------- stats

def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    t = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) * 0.5 ** n
    return min(1.0, 2.0 * t)


def sign(x):
    return (x > 0) - (x < 0)


# -------------------------------------------------------------- verdict

def cell_pass(p, delta_successes, n):
    """CELL_PASS iff pooled McNemar p >= 0.01 AND |re - orig| <= 0.10 N."""
    if n <= 0:
        raise ValueError("cell with no episodes")
    drift_ok = (CELL_DELTA_FRAC_DEN * abs(delta_successes)
                <= CELL_DELTA_FRAC_NUM * n)
    return bool(p >= CELL_P_MIN and drift_ok)


def finding_pass(orig, re_):
    """FINDING_PASS iff same sign (b - c) AND, where orig p < 0.05, the
    re-eval p < 0.05 too. orig/re_ = {"b":..,"c":..,"p":..}."""
    same_sign = sign(orig["b"] - orig["c"]) == sign(re_["b"] - re_["c"])
    sig_kept = (not orig["p"] < FINDING_ALPHA) or re_["p"] < FINDING_ALPHA
    return bool(same_sign and sig_kept)


def anchor_verdict(det_ok, cells, contrasts):
    """det_ok: list[bool] one per item. cells: {name: {"p","delta","n"}}
    (delta = pooled re-eval successes - original). contrasts:
    {name: {"orig": {b,c,p}, "re": {b,c,p}}}. Pure; empty inputs raise."""
    if not det_ok or not cells or not contrasts:
        raise ValueError("anchor_verdict needs items, cells and contrasts")
    det_pass = all(det_ok)
    cell_res = {k: cell_pass(v["p"], v["delta"], v["n"])
                for k, v in cells.items()}
    find_res = {k: finding_pass(v["orig"], v["re"])
                for k, v in contrasts.items()}
    if not det_pass:
        verdict = "INSTRUMENT_FAIL"
    elif all(find_res.values()) and all(cell_res.values()):
        verdict = "ANCHOR_PASS"
    elif all(find_res.values()):
        verdict = "ANCHOR_DRIFT"
    else:
        verdict = "ANCHOR_FAIL"
    return {"verdict": verdict, "det_pass": det_pass,
            "cells_pass": cell_res, "findings_pass": find_res}


# ----------------------------------------------------------------- plan

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def head_type_from_ckpt(path):
    """l1 | dp | act from the checkpoint's stored config (CPU load only)."""
    import torch
    from toy_wm.train.model import config_from_dict
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return config_from_dict(ck["config"]).arm


def rewrite_argv(argv, repo_root, out_dir, device):
    """Original argv -> this machine. Returns (new_argv, problems)."""
    probs, new = [], []
    if argv.count("--device") != 1 or argv.count("--out") != 1:
        probs.append("argv lacks exactly one --device/--out")
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--device":
            if i + 1 >= len(argv) or argv[i + 1] != "cuda:0":
                probs.append("--device is not cuda:0")
            new += ["--device", device]
            i += 2
        elif tok == "--out":
            new += ["--out", out_dir]
            i += 2
        else:
            new.append(tok.replace(ORIG_ROOT, repo_root))
            i += 1
    if repo_root != ORIG_ROOT and any(ORIG_ROOT in t for t in new):
        probs.append(f"unrewritten {ORIG_ROOT} path remains")
    return new, probs


def ckpt_of_argv(argv):
    pol = argv[argv.index("--policy") + 1]
    m = re.match(r"^(ckpt[a-z-]*):(.+)$", pol)
    if not m:
        raise ValueError(f"policy not a ckpt policy: {pol}")
    return m.group(2)


def is_core(rung, run):
    m = re.match(r"^(.*)_s(\d)$", run)
    return bool(m) and (rung, m.group(1), int(m.group(2))) in CORE_RUNS


def discover(runs_dir, tier):
    if tier not in ("core", "full"):
        raise ValueError(f"tier {tier}")
    found = []
    for rung in RUNGS:
        rdir = os.path.join(runs_dir, rung)
        if not os.path.isdir(rdir):
            raise SystemExit(f"missing {rdir}")
        for run in sorted(os.listdir(rdir)):
            if tier == "core" and not is_core(rung, run):
                continue
            for ed in sorted(os.listdir(os.path.join(rdir, run))):
                if not ed.startswith("heldout"):  # skips confusion_*
                    continue
                if os.path.isdir(os.path.join(rdir, run, ed)):
                    found.append((rung, run, ed))
    return found


def build_plan(runs_dir, repo_root, tier, device, head_fn, sha_fn):
    items, anomalies = [], []
    sha_cache, head_cache = {}, {}
    out_root = os.path.join(repo_root, "runs", "r6_anchor")
    for rung, run, ed in discover(runs_dir, tier):
        idx = os.path.join(runs_dir, rung, run, ed, "index.json")
        tag = f"{rung}/{run}/{ed}"
        if not os.path.isfile(idx):
            anomalies.append(f"{tag}: missing index.json")
            continue
        d = json.load(open(idx))
        rows = d["truth"]["rows"]
        if len(rows) != len(d["episodes"]):
            anomalies.append(f"{tag}: rows {len(rows)} != episodes "
                             f"{len(d['episodes'])}")
        out_dir = os.path.join(out_root, rung, run, ed)
        argv, probs = rewrite_argv(d["argv"][1:], repo_root, out_dir, device)
        anomalies += [f"{tag}: {p}" for p in probs]
        try:
            ckpt = ckpt_of_argv(d["argv"])
        except ValueError as e:
            anomalies.append(f"{tag}: {e}")
            continue
        ckpt_local = ckpt.replace(ORIG_ROOT, repo_root)
        if os.path.basename(ckpt_local) != CKPT_NAME:
            anomalies.append(f"{tag}: ckpt is not {CKPT_NAME}")
        if not os.path.isfile(ckpt_local):
            anomalies.append(f"{tag}: ckpt missing {ckpt_local}")
            continue
        for flag in ("--suite", "--tape-lib"):
            if flag in argv:
                pth = argv[argv.index(flag) + 1]
                if not os.path.exists(pth):
                    anomalies.append(f"{tag}: {flag} path missing {pth}")
        if ckpt_local not in sha_cache:
            sha_cache[ckpt_local] = sha_fn(ckpt_local)
            head_cache[ckpt_local] = head_fn(ckpt_local)
        items.append({
            "rung": rung, "run": run, "evaldir": ed,
            "orig_index": os.path.abspath(idx),
            "out_dir": out_dir,
            "collect_args": argv,
            "ckpt": ckpt_local, "ckpt_sha256": sha_cache[ckpt_local],
            "head_type": head_cache[ckpt_local],
            "n_rows": len(rows),
            "orig_constants_hash": d["constants_hash"],
        })
    return {"tier": tier, "repo_root": repo_root, "device": device,
            "n_items": len(items),
            "n_episodes": sum(i["n_rows"] for i in items),
            "anomalies": anomalies, "items": items}


def cmd_plan(a):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, repo_root)
    plan = build_plan(a.runs_dir, repo_root, a.tier, a.device,
                      head_type_from_ckpt, sha256_file)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(plan, f, indent=1)
    heads = {}
    for it in plan["items"]:
        heads[it["head_type"]] = heads.get(it["head_type"], 0) + 1
    print(f"tier={plan['tier']} items={plan['n_items']} "
          f"episodes={plan['n_episodes']} heads={heads} "
          f"anomalies={len(plan['anomalies'])}")
    for x in plan["anomalies"]:
        print("ANOMALY", x)
    return 3 if plan["anomalies"] else 0


# ------------------------------------------------------------------ run

def item_state(item):
    """done | todo | partial (partial = dir exists w/o a valid full index)."""
    out = item["out_dir"]
    if not os.path.exists(out):
        return "todo"
    idx = os.path.join(out, "index.json")
    if os.path.isfile(idx):
        try:
            rows = json.load(open(idx))["truth"]["rows"]
        except (ValueError, KeyError):
            return "partial"
        return "done" if len(rows) == item["n_rows"] else "partial"
    return "partial"


def stamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_item(item, repo_root, torch_threads, log_dir):
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = str(torch_threads)
    name = "__".join([item["rung"], item["run"], item["evaldir"]])
    os.makedirs(log_dir, exist_ok=True)
    cmd = [sys.executable, "-m", "toy_wm.data.collect"] + item["collect_args"]
    with open(os.path.join(log_dir, name + ".log"), "w") as lf:
        rc = subprocess.run(cmd, cwd=repo_root, env=env, stdout=lf,
                            stderr=subprocess.STDOUT).returncode
    return rc


def cmd_run(a):
    plan = json.load(open(a.plan))
    log = open(a.log, "w")  # truncate at start (B3)

    def say(msg):
        log.write(f"[{stamp()}] {msg}\n")
        log.flush()

    def finish(sentinel):
        log.write(sentinel + "\n")
        log.close()
        print(sentinel)
        return 0 if sentinel == SENT_DONE else 1

    say(f"R6 anchor start plan={a.plan} items={plan['n_items']} "
        f"workers={a.workers} threads={a.torch_threads}")
    if plan["anomalies"]:
        say("plan carries anomalies: " + "; ".join(plan["anomalies"]))
        return finish(f"{SENT_FAILED}: plan has anomalies")
    todo, partial = [], []
    for it in plan["items"]:
        st = item_state(it)
        tag = f"{it['rung']}/{it['run']}/{it['evaldir']}"
        if st == "done":
            say(f"SKIP done {tag}")
        elif st == "partial":
            say(f"ERROR partial output dir (not overwriting): {it['out_dir']}")
            partial.append(tag)
        else:
            todo.append(it)
    if partial:
        return finish(f"{SENT_FAILED}: partial output dirs {partial}")
    log_dir = os.path.join(os.path.dirname(os.path.abspath(a.log)),
                           "r6_anchor_item_logs")
    failed = []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        futs = {}
        for it in todo:
            say(f"START {it['rung']}/{it['run']}/{it['evaldir']}")
            futs[ex.submit(run_item, it, plan["repo_root"],
                           a.torch_threads, log_dir)] = it
        for fut in concurrent.futures.as_completed(futs):
            it = futs[fut]
            tag = f"{it['rung']}/{it['run']}/{it['evaldir']}"
            rc = fut.result()
            ok = rc == 0 and item_state(it) == "done"
            say(f"{'FINISH' if ok else 'FAIL rc=%d' % rc} {tag}")
            if not ok:
                failed.append(tag)
    if failed:
        return finish(f"{SENT_FAILED}: {len(failed)} items failed {failed}")
    return finish(SENT_DONE)


# -------------------------------------------------------------- compare

def cell_key(rung, run_type, evaldir, band):
    """Cell an (item, scene) belongs to, exactly as the committed reads."""
    if rung == "r3":
        fam = evaldir.split("_")[1]
        rt = run_type + ("_oracle" if evaldir.endswith("_oracle") else "")
        if SPEC_TAG.get(fam) == run_type:
            rt = "spec"
        return f"r3/{rt}/{fam}"
    if rung == "r4":
        if run_type in R4_ARMS and evaldir == "heldout":
            return f"r4/{run_type}/" + (
                "heldout" if band == HELD_CELL else "trained")
        return f"r4/{run_type}/{evaldir}"
    m = re.match(r"^(t\d)_(.+)$", run_type)
    return f"r45/{m.group(1)}/{m.group(2)}"


def split_run(run):
    m = re.match(r"^(.*)_s(\d)$", run)
    return m.group(1), int(m.group(2))


def load_rows(path):
    d = json.load(open(path))
    return d, {r["scene_id"]: r for r in d["truth"]["rows"]}


# Declared constants-hash transitions (design amendment #3, 2026-11-07):
# the R4 world-version bump v2 -> v3 added visual-only tile constants and
# kept physics bit-exact, so the hash changed by design. Accepted ONLY as
# this exact (orig, new) pair; scene hashes must still be identical.
DECLARED_HASH_TRANSITIONS = frozenset({(
    "4700f530a191ade7880d034c9da01beb8d6fc5e17193e1e117d09ed8d4cec7ca",  # world v2
    "dbd36da99bb91044899f05489e29fb4e595ad85842a4303005c22f6f58dc942d",  # world v3
)})


def constants_ok(orig_hash, new_hash):
    """Identical, or exactly one declared version transition."""
    return orig_hash == new_hash or \
        (orig_hash, new_hash) in DECLARED_HASH_TRANSITIONS


def compare_item(item):
    od, orows = load_rows(item["orig_index"])
    nd, nrows = load_rows(os.path.join(item["out_dir"], "index.json"))
    ids_same = set(orows) == set(nrows)
    hash_same = ids_same and all(
        orows[s]["scene_hash"] == nrows[s]["scene_hash"] for s in orows)
    const_same = od["constants_hash"] == nd["constants_hash"]
    const_ok = constants_ok(od["constants_hash"], nd["constants_hash"])
    common = sorted(set(orows) & set(nrows))
    b = sum(1 for s in common if orows[s]["success"]
            and not nrows[s]["success"])
    c = sum(1 for s in common if nrows[s]["success"]
            and not orows[s]["success"])
    return {
        "rung": item["rung"], "run": item["run"],
        "evaldir": item["evaldir"], "head_type": item["head_type"],
        "det": {"scene_ids_identical": ids_same,
                "scene_hashes_identical": hash_same,
                "constants_hash_identical": const_same,
                "constants_hash_ok_declared": const_ok},
        "det_ok": bool(ids_same and hash_same and const_ok),
        "n": len(common),
        "orig_successes": sum(1 for r in orows.values() if r["success"]),
        "reeval_successes": sum(1 for r in nrows.values() if r["success"]),
        "agree": sum(1 for s in common
                     if bool(orows[s]["success"]) == bool(nrows[s]["success"])),
        "b_orig_only": b, "c_reeval_only": c,
        "p_mcnemar_exact": mcnemar_exact(b, c),
    }, orows, nrows


def paired_bc(first, second, seeds_scenes):
    """first/second: {seed: {scene_id: bool}} -> (b, c, p)."""
    b = c = 0
    for s in seeds_scenes:
        for sid, v in first[s].items():
            w = second[s][sid]
            if v and not w:
                b += 1
            elif w and not v:
                c += 1
    return {"b": b, "c": c, "p": mcnemar_exact(b, c)}


def build_compare(items_data):
    """items_data: list of (item, summary, orig_rows, new_rows)."""
    cells = {}
    heads = {}
    scenes = {"orig": {}, "re": {}}
    for item, summ, orows, nrows in items_data:
        rt, seed = split_run(item["run"])
        scenes["orig"][(item["rung"], rt, seed, item["evaldir"])] = {
            s: bool(r["success"]) for s, r in orows.items()}
        scenes["re"][(item["rung"], rt, seed, item["evaldir"])] = {
            s: bool(r["success"]) for s, r in nrows.items()}
        h = heads.setdefault(item["head_type"], {"scenes": 0, "same": 0})
        for sid in set(orows) & set(nrows):
            cell = cells.setdefault(
                cell_key(item["rung"], rt, item["evaldir"],
                         orows[sid]["band"]),
                {"n": 0, "orig": 0, "re": 0, "b": 0, "c": 0,
                 "per_seed": {}})
            o, r = bool(orows[sid]["success"]), bool(nrows[sid]["success"])
            ps = cell["per_seed"].setdefault(str(seed), [0, 0])
            cell["n"] += 1
            cell["orig"] += o
            cell["re"] += r
            ps[0] += o
            ps[1] += r
            cell["b"] += o and not r
            cell["c"] += r and not o
            h["scenes"] += 1
            h["same"] += o == r
    cell_out = {}
    for k, v in sorted(cells.items()):
        cell_out[k] = {"n": v["n"], "orig_successes": v["orig"],
                       "reeval_successes": v["re"],
                       "delta": v["re"] - v["orig"],
                       "b": v["b"], "c": v["c"],
                       "p": mcnemar_exact(v["b"], v["c"]),
                       "per_seed_orig_reeval": v["per_seed"]}
    contrasts = {}
    for label, (rung, t1, t2, ed) in KEY_CONTRASTS.items():
        res = {}
        for which in ("orig", "re"):
            d = scenes[which]
            for t in (t1, t2):
                for s in SEEDS:
                    if (rung, t, s, ed) not in d:
                        raise SystemExit(
                            f"contrast '{label}' needs {rung}/{t}_s{s}/{ed}"
                            " in the plan")
            first = {s: d[(rung, t1, s, ed)] for s in SEEDS}
            second = {s: d[(rung, t2, s, ed)] for s in SEEDS}
            res[which] = paired_bc(first, second, SEEDS)
        contrasts[label] = {"orig": res["orig"], "re": res["re"]}
    verdict = anchor_verdict(
        [s["det_ok"] for _, s, _, _ in items_data],
        {k: {"p": v["p"], "delta": v["delta"], "n": v["n"]}
         for k, v in cell_out.items()},
        contrasts)
    verdict["contrast_detail"] = contrasts
    head_info = {k: {"scenes": v["scenes"], "identical_success": v["same"],
                     "fraction_identical": (v["same"] / v["scenes"]
                                            if v["scenes"] else None)}
                 for k, v in sorted(heads.items())}
    return {"verdict": verdict, "cells": cell_out,
            "head_type_agreement_informational": head_info}


def cmd_compare(a):
    plan = json.load(open(a.plan))
    data, missing = [], []
    for it in plan["items"]:
        if not os.path.isfile(os.path.join(it["out_dir"], "index.json")):
            missing.append(f"{it['rung']}/{it['run']}/{it['evaldir']}")
            continue
        summ, o, n = compare_item(it)
        data.append((it, summ, o, n))
    if missing:
        raise SystemExit(f"re-eval missing for {len(missing)} items: "
                         f"{missing[:5]}...")
    out = build_compare(data)
    out["tier"] = plan["tier"]
    out["items"] = [s for _, s, _, _ in data]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    v = out["verdict"]
    print(v["verdict"], "det_pass=", v["det_pass"])
    for k, x in v["findings_pass"].items():
        print("finding", k, x, json.dumps(v["contrast_detail"][k]))
    for k, x in v["cells_pass"].items():
        if not x:
            print("cell FAIL", k, json.dumps(out["cells"][k]))
    return 0


def main():
    p = argparse.ArgumentParser(description="R6 reproduction anchor")
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan")
    pp.add_argument("--runs-dir", required=True)
    pp.add_argument("--tier", required=True, choices=["core", "full"])
    pp.add_argument("--device", required=True, help="cpu | cuda:0 (reproduction scope: record it)")
    pp.add_argument("--out", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--plan", required=True)
    pr.add_argument("--workers", type=int, required=True)
    pr.add_argument("--torch-threads", type=int, required=True)
    pr.add_argument("--log", required=True)
    pc = sub.add_parser("compare")
    pc.add_argument("--plan", required=True)
    pc.add_argument("--out", required=True)
    a = p.parse_args()
    return {"plan": cmd_plan, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
