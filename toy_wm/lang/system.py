"""System evaluation (R8 amendment #11, Phase 3): System 2 drives the policy
over every row of a suite (loop.run_episode), one episode per row.

  python -m toy_wm.lang.system --suite suites/suite_f5_heldout_v1.json \\
      --policy-ckpt runs/take/ckpt.pt --lang-ckpt runs/lang/best.pt \\
      --k-done 2 --refs train --sampler ddim10 --noise-salt '' \\
      --exec-horizon 8 --coherent-k 1 --max-trace 120 --rows all \\
      --device cuda:0 --out runs/sys2_heldout

--policy-ckpt: a policy checkpoint path, or teacher:<name> (a single-
instruction teacher, e.g. teacher:auto4_v2, bound to each issued pair;
for testing the loop). --lang-ckpt: a System 2 checkpoint path, or
`oracle` (answers from the true frame facts; for testing the loop).
Policy noise: seed path = the row's scene seed_path, --noise-salt and the
re-plan counter, exactly as `collect --mode suite` seeds it, so the
token-fed run of the same suite is the paired reference (TOK).

Outputs in --out: one episode .npz per row (schema.write_episode, the
collect episode schema plus loop fields in meta: frames, states and
actions, the still period included), rows.jsonl (one JSON row per episode,
appended as each finishes), index.json (collect-style: episodes + truth
rows + aggregate) and system.json (arguments, aggregate, rows).
RESUMABLE per episode: rerunning with the same arguments skips the rows
already in rows.jsonl (a changed argument is refused).
"""

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

from toy_wm.data.collect import any_scene_from_dict, task_family_of
from toy_wm.data.schema import SCHEMA_VERSION, write_episode
from toy_wm.eval.truth import aggregate as truth_aggregate
from toy_wm.lang import loop as L
from toy_wm.lang import tasks
from toy_wm.util import dep_versions, git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.scenes import load_suite

# arguments that must match for a resumed run
RUN_KEYS = ("suite", "policy_ckpt", "lang_ckpt", "k_done", "refs",
            "sampler", "noise_salt", "exec_horizon", "coherent_k",
            "max_trace", "rows")


def _rate(num: int, den: int):
    return round(num / den, 4) if den else None


def aggregate(rows: list) -> dict:
    """Successes / N and the S-ii / S-iii rates over episode rows (rows
    skipped as unphraseable are counted, not scored). wrong_pair: the t = 0
    grounding answer is not the row's true pair(s), in order;
    whatnow_off_grounded: what-now answers naming a pair that was not
    grounded."""
    ran = [r for r in rows if not r.get("skipped")]

    def block(sub):
        n = len(sub)
        cnt = {k: sum(1 for r in sub if r[k]) for k in
               ("success", "false_done", "missed_done", "wrong_pair")}
        term = {k: sum(1 for r in sub if r["termination"] == k)
                for k in L.TERMINATIONS}
        dc = [x for r in sub for x in r["calls"] if x["kind"] == "done"]
        wc = [x for r in sub for x in r["calls"] if x["kind"] == "whatnow"]
        fy = sum(x["answer"] == "yes" and not x["finished"] for x in dc)
        fn = sum(x["answer"] != "yes" and x["finished"] for x in dc)
        return {
            "n": n, "successes": cnt["success"],
            "rate": _rate(cnt["success"], n),
            "false_done": cnt["false_done"],
            "false_done_rate": _rate(cnt["false_done"], n),
            "missed_done": cnt["missed_done"],
            "missed_done_rate": _rate(cnt["missed_done"], n),
            "wrong_pair": cnt["wrong_pair"],
            "wrong_pair_rate": _rate(cnt["wrong_pair"], n),
            "refused": term[L.TERM_REFUSED],
            "refusal_rate": _rate(term[L.TERM_REFUSED], n),
            "timeout": term[L.TERM_TIMEOUT],
            "timeout_rate": _rate(term[L.TERM_TIMEOUT], n),
            "ended_done": term[L.TERM_DONE],
            "mean_steps": (round(float(np.mean([r["steps"] for r in sub])),
                                 2) if n else None),
            "mean_calls": (round(float(np.mean([r["n_calls"] for r in sub])),
                                 2) if n else None),
            "done_calls": len(dc),
            "done_false_yes": fy, "done_false_yes_rate": _rate(
                fy, sum(1 for x in dc if not x["finished"])),
            "done_false_no": fn, "done_false_no_rate": _rate(
                fn, sum(1 for x in dc if x["finished"])),
            "whatnow_calls": len(wc),
            "whatnow_wrong": sum(not x["correct"] for x in wc),
            "tracker_fired": sum(1 for r in sub if r["tracker_fired_t"] >= 0),
            "whatnow_off_grounded": sum(r["whatnow_off_grounded"]
                                        for r in sub),
            "episodes_whatnow_off_grounded": sum(
                1 for r in sub if r["whatnow_off_grounded"]),
            "grounding_correct": sum(1 for r in sub
                                     if r["grounding_correct"]),
            "mean_still_steps": (round(float(np.mean(
                [r["still_steps"] for r in sub
                 if r["termination"] == L.TERM_DONE])), 2)
                if any(r["termination"] == L.TERM_DONE for r in sub)
                else None),
        }
    bands = sorted({r["band"] for r in ran})
    return {
        "overall": block(ran),
        "trained": block([r for r in ran if not r["heldout"]]),
        "never_trained": block([r for r in ran if r["heldout"]]),
        "per_band": {b: block([r for r in ran if r["band"] == b])
                     for b in bands},
        "skipped_unphraseable": sum(1 for r in rows if r.get("skipped")),
    }


def _truth_row(rec: dict, scene_hash: str) -> dict:
    """A collect-style per-scene truth row (eval.truth.scene_row fields)."""
    return {"scene_id": rec["scene_id"], "scene_hash": scene_hash,
            "band": rec["band"], "heldout": rec["heldout"],
            "success": rec["success"], "termination": rec["termination"],
            "t_success": rec["T"] - 1 if rec["success"] else -1,
            "T": rec["T"], "initial_dist": rec["initial_dist"],
            "final_dist": rec["final_dist"], "progress": rec["progress"],
            "margin": rec["margin"], "t_stage1": -1}


def _select(rows_spec: str, n: int) -> range:
    if rows_spec == "all":
        return range(n)
    lo, hi = rows_spec.split(":")
    lo, hi = int(lo), int(hi)
    if not 0 <= lo < hi <= n:
        raise ValueError(f"--rows {rows_spec!r} outside 0..{n}")
    return range(lo, hi)


def build_components(a):
    """(low-level policy, System 2) from the arguments."""
    if a.policy_ckpt.startswith("teacher:"):
        low = L.TeacherLow(a.policy_ckpt)
    else:
        low = L.CheckpointLow(L.load_policy_model(a.policy_ckpt, a.device),
                              a.device, a.sampler, a.noise_salt,
                              a.exec_horizon, a.coherent_k)
    if a.lang_ckpt == "oracle":
        s2 = L.OracleSystem2(CONSTANTS)
    else:
        from toy_wm.lang.model import load_checkpoint
        model, tok, _ck = load_checkpoint(a.lang_ckpt, a.device)
        if tok.vocab != tasks_vocab():
            raise ValueError(f"{a.lang_ckpt}: its vocabulary is not this "
                             "code's declared word set (retrain)")
        s2 = L.LearnedSystem2(model, tok, a.max_trace)
    return low, s2


def tasks_vocab() -> dict:
    from toy_wm.lang.vocab import Tokenizer
    return Tokenizer.from_words(tasks.declared_words()).vocab


def run(a) -> dict:
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    run_args = {k: getattr(a, k) for k in RUN_KEYS}
    args_path = os.path.join(a.out, "run_args.json")
    if os.path.exists(args_path):
        with open(args_path) as f:
            prev = json.load(f)
        if prev != run_args:
            raise ValueError(f"{a.out} holds a run with other arguments: "
                             f"{prev} != {run_args}")
    else:
        with open(args_path, "w") as f:
            json.dump(run_args, f, indent=1)
    rows_path = os.path.join(a.out, "rows.jsonl")
    done = {}
    if os.path.exists(rows_path):
        with open(rows_path) as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    done[r["scene_id"]] = r
    suite = load_suite(a.suite)
    sel = _select(a.rows, len(suite["scenes"]))
    low, s2 = build_components(a)
    rows, index_rows, truth_rows = [], [], []
    sha = git_sha(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    for i in sel:
        srec = suite["scenes"][i]
        scene = any_scene_from_dict(srec["scene"])
        sid = scene.scene_id
        if sid in done:
            rec = done[sid]
        else:
            rec = run_row(a, scene, srec["scene_hash"], low, s2, sha)
            with open(rows_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        rows.append(rec)
        if rec.get("skipped"):
            continue
        index_rows.append({"episode_id": rec["episode_id"],
                           "seed_path": scene.seed_path,
                           "scene_hash": srec["scene_hash"],
                           "band": rec["band"], "heldout": rec["heldout"],
                           "success": rec["success"],
                           "termination": rec["termination"], "T": rec["T"]})
        truth_rows.append(_truth_row(rec, srec["scene_hash"]))
    agg = aggregate(rows)
    index = {"argv": sys.argv, "mode": "system", "suite": a.suite,
             "policy_id": a.policy_ckpt, "lang_ckpt": a.lang_ckpt,
             "action_noise": 0.0, "sampler": a.sampler,
             "noise_salt": a.noise_salt, "exec_horizon": a.exec_horizon,
             "coherent_k": a.coherent_k, "k_done": a.k_done,
             "refs": a.refs, "constants_hash": CONSTANTS_HASH,
             "episodes": index_rows,
             "counts": {"total": len(index_rows),
                        "successes": sum(r["success"] for r in index_rows)},
             "truth": {"rows": truth_rows,
                       "aggregate": truth_aggregate(truth_rows)}}
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    out = {"args": vars(a), "aggregate": agg, "rows": rows,
           "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "system.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def run_row(a, scene, scene_hash: str, low, s2, sha: str) -> dict:
    c = CONSTANTS
    try:
        clauses = L.instruction_clauses(c, scene, a.refs)
    except tasks.Unphraseable as e:
        return {"scene_id": scene.scene_id, "band": scene.band,
                "heldout": bool(scene.heldout), "skipped": True,
                "reason": str(e)}
    rec, arrays = L.run_episode(c, scene, low, s2, clauses, a.k_done,
                                a.exec_horizon, True)
    from toy_wm.eval.truth import make_tracker
    tr = make_tracker(c, scene)
    p0, p1 = arrays["priv_state"][0], arrays["priv_state"][-1]
    d0, d1 = tr.dists(p0), tr.dists(p1)
    prog = [float(np.clip(1.0 - f / i, 0.0, 1.0)) if i > 0 else 1.0
            for f, i in zip(d1, d0)]
    rec.update({"initial_dist": round(max(d0), 4),
                "final_dist": round(max(d1), 4),
                "progress": round(float(np.mean(prog)), 4),
                "margin": round(c.tol_success - max(d1), 4)})
    meta = {
        "schema_version": SCHEMA_VERSION, "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH, "code_git_sha": sha,
        "versions": dep_versions(), "task_family": task_family_of(scene),
        "scene": srec_dict(scene), "scene_hash": scene_hash,
        "band": scene.band, "heldout": bool(scene.heldout),
        "policy_id": a.policy_ckpt, "action_noise": 0.0,
        "seed_path": scene.seed_path, "T": rec["T"],
        "termination": rec["termination"], "success": rec["success"],
        "t_success": rec["T"] - 1 if rec["success"] else -1,
        "final_dist": rec["final_dist"], "initial_dist": rec["initial_dist"],
        "progress": rec["progress"], "t_stage1": -1,
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "system": {"lang_ckpt": a.lang_ckpt, "k_done": a.k_done,
                   "refs": a.refs, "sampler": a.sampler,
                   "noise_salt": a.noise_salt,
                   "exec_horizon": a.exec_horizon,
                   "coherent_k": a.coherent_k,
                   "record": {k: v for k, v in rec.items()}},
    }
    ep_id, _path = write_episode(a.out, arrays, meta)
    rec["episode_id"] = ep_id
    return rec


def srec_dict(scene) -> dict:
    from toy_wm.data.collect import scene_dict_of
    return scene_dict_of(scene)


def build_parser():
    p = argparse.ArgumentParser(description="toy-wm System 2 + policy "
                                            "system evaluation")
    p.add_argument("--suite", required=True, help="suite JSON")
    p.add_argument("--policy-ckpt", required=True,
                   help="policy checkpoint path, or teacher:<name>")
    p.add_argument("--lang-ckpt", required=True,
                   help="System 2 checkpoint path, or 'oracle'")
    p.add_argument("--k-done", type=int, required=True, choices=[1, 2],
                   help="consecutive yes answers for a done call to count")
    p.add_argument("--refs", required=True, choices=list(tasks.SPLITS),
                   help="reference combinations the row's words draw from")
    p.add_argument("--sampler", required=True, choices=["ddpm100", "ddim10"],
                   help="dp-head sampler (as collect)")
    p.add_argument("--noise-salt", required=True,
                   help="policy noise salt as collect's ('' = legacy seeds, "
                        "collect's default)")
    p.add_argument("--exec-horizon", type=int, required=True,
                   help="policy actions per plan = the done-call cadence "
                        "(8 in amendment #11)")
    p.add_argument("--coherent-k", type=int, required=True,
                   help="policy candidates per re-plan (1 = off)")
    p.add_argument("--max-trace", type=int, required=True,
                   help="System 2 trace tokens decoded at most per call")
    p.add_argument("--rows", required=True,
                   help="'all' or START:STOP (suite row indices)")
    p.add_argument("--device", required=True)
    p.add_argument("--out", required=True, help="output directory")
    return p


def main(argv: list) -> dict:
    a = build_parser().parse_args(argv)
    res = run(a)
    o = res["aggregate"]["overall"]
    print(f"[lang.system] {o['successes']}/{o['n']} successes; false done "
          f"{o['false_done']}, missed done {o['missed_done']}, wrong pair "
          f"{o['wrong_pair']}, refused {o['refused']}, timeout "
          f"{o['timeout']}; mean steps {o['mean_steps']} calls "
          f"{o['mean_calls']} ({res['seconds']} s) -> {a.out}", flush=True)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
