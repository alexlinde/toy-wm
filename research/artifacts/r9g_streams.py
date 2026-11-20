"""R9 amendment #18 ceiling test: the policy of record under the disturbed held-out
suite, eight times, each with a different diffusion-noise stream. No learned model.

`run` wraps the collector's own `main` with `make_policy` patched so the policy's
seed path (which seeds its sampling noise) is salted with the stream; the shake and
perturbation schedules are drawn by `rollout` from the scene's own, unsalted seed
path, so they are identical in every stream. `read` scores the runs as the
amendment specifies."""
import argparse
import json
import os
import sys
import tempfile
import time

SUITE = "suites/suite_f5_heldout_v1.json"
ARRANGE = ("none", "wall", "top", "under", "occupied", "onped", "ontile", "parked")
# the disturbance of runs/r8p4/wide/take_s0/pert_f5_both (its recorded argv), verbatim
DISTURB = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60",
           "--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
           "--perturb-grip-prob", "0.3", "--perturb-window", "60"]


def collect_flags(a) -> list:
    """The collector flags that --disturb and --arrange stand for (R9 amendment #25)."""
    if a.disturb not in ("on", "off"):
        raise SystemExit("--disturb must be on or off")
    if a.arrange not in ARRANGE:
        raise SystemExit(f"--arrange must be one of {ARRANGE}")
    return (DISTURB if a.disturb == "on" else []) + \
        ([] if a.arrange == "none" else ["--arrange", a.arrange])


def add_scene_args(r) -> None:
    r.add_argument("--arrange", required=True, choices=ARRANGE)
    r.add_argument("--disturb", required=True, choices=("on", "off"))
    r.add_argument("--policy", required=True, help="policy checkpoint (.pt)")


def run(a) -> None:
    """One stream over the suite (first `limit` scenes), through the collector's `main`."""
    import torch
    import toy_wm.data.collect as C
    if os.path.exists(os.path.join(a.out, "index.json")):
        raise SystemExit(f"{a.out} holds a collection already")
    if a.stream < 0:
        raise SystemExit("--stream must be >= 0")
    torch.set_num_threads(a.threads)
    suite = SUITE
    tmp = None
    if a.limit != "all":
        with open(SUITE) as f:
            s = json.load(f)
        n = int(a.limit)
        s["scenes"] = s["scenes"][:n]
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(s, tmp)
        tmp.close()
        suite = tmp.name
    salt = f"/stream{a.stream}" if a.stream > 0 else ""
    orig = C.make_policy

    def salted(name, seed_path, device):
        if name.startswith("ckpt:"):
            return orig(name, seed_path + salt, device)
        return orig(name, seed_path, device)

    saved = sys.argv
    C.make_policy = salted
    sys.argv = [C.__file__, "--mode", "suite", "--suite", suite, "--policy", "ckpt:" + a.policy,
                "--action-noise", "0.0", "--out", a.out, "--device", a.device, *collect_flags(a)]
    t0 = time.time()
    try:
        C.main()
    finally:
        C.make_policy, sys.argv = orig, saved
        if tmp is not None:
            os.unlink(tmp.name)
    dt = time.time() - t0
    with open(os.path.join(a.out, "stream.json"), "w") as f:
        json.dump({"stream": a.stream, "salt": salt, "limit": a.limit, "device": a.device,
                   "threads": a.threads, "wall_seconds": dt}, f)
    print(f"stream {a.stream} salt {salt!r}: {dt:.1f} s", flush=True)


def _meta(path: str) -> dict:
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta"]))


def _load(d: str) -> dict:
    with open(os.path.join(d, "index.json")) as f:
        return json.load(f)


def read(a) -> None:
    """Score the streams: checks, per-scene table, C, M, systematic, rescued share, the word."""
    dirs = a.runs.split(",")
    runs = [_load(d) for d in dirs]
    ref = _load(a.ref)
    key = lambda idx: [(r["seed_path"], r["scene_hash"]) for r in idx["episodes"]]
    n = len(runs[0]["episodes"])
    for d, r in zip(dirs, runs):
        if key(r) != key(runs[0]):
            raise SystemExit(f"{d}: scenes differ from {dirs[0]}")
    ref_rows = {(r["seed_path"], r["scene_hash"]): r for r in ref["episodes"]}
    if key(runs[0]) != [k for k in key(ref) if k in set(key(runs[0]))][:n] or \
            any(k not in ref_rows for k in key(runs[0])):
        raise SystemExit("run scenes are not a subset of the ref's, in order")
    # disturbance identical across streams, from the stored episode meta
    dist_bad, dist_missing = 0, 0
    for i in range(n):
        sig = []
        for d, r in zip(dirs, runs):
            m = _meta(os.path.join(d, r["episodes"][i]["episode_id"] + ".npz"))
            if "shake" not in m or "perturb" not in m:
                dist_missing += 1
            sig.append(json.dumps([m.get("shake"), m.get("perturb")], sort_keys=True))
        if len(set(sig)) != 1:
            dist_bad += 1
    S = len(runs)
    succ = [[bool(r["episodes"][i]["success"]) for r in runs] for i in range(n)]
    cnt = [sum(v) for v in succ]
    tot = [sum(succ[i][k] for i in range(n)) for k in range(S)]
    M = sum(cnt) / (n * S)
    C_ = sum(c > 0 for c in cnt) / n
    systematic = [i for i in range(n) if cnt[i] == 0]
    resc = []
    for k in range(S):
        fails = [i for i in range(n) if not succ[i][k]]
        resc.append(sum(any(succ[i][j] for j in range(S) if j != k) for i in fails) / len(fails)
                    if fails else float("nan"))
    valid = [x for x in resc if x == x]  # streams with no failure have no share
    rescued_mean = sum(valid) / len(valid) if valid else float("nan")
    refsucc = [bool(ref_rows[k]["success"]) for k in key(runs[0])]
    ref_diff = [sum(succ[i][k] != refsucc[i] for i in range(n)) for k in range(S)]
    gap = C_ - M
    if gap >= 0.03 and rescued_mean >= 0.5:
        word = "ROOM"
    elif gap < 0.015:
        word = "NO ROOM"
    else:
        word = "MARGINAL"
    rows = runs[0]["episodes"]
    by_band, by_term = {}, {}
    for i in range(n):
        for k in range(S):
            if not succ[i][k]:
                by_band[rows[i]["band"]] = by_band.get(rows[i]["band"], 0) + 1
                t = runs[k]["episodes"][i]["termination"]
                by_term[t] = by_term.get(t, 0) + 1
    sys_band = {}
    for i in systematic:
        sys_band[rows[i]["band"]] = sys_band.get(rows[i]["band"], 0) + 1
    mixed = {}
    for c in cnt:
        if 0 < c < S:
            mixed[c] = mixed.get(c, 0) + 1
    out = {"n_scenes": n, "n_streams": S, "runs": dirs, "ref": a.ref,
           "disturbance_identical_all_scenes": dist_bad == 0 and dist_missing == 0,
           "disturbance_mismatch_scenes": dist_bad, "disturbance_meta_missing": dist_missing,
           "M": M, "C": C_, "C_minus_M": gap, "per_stream_totals": tot,
           "per_stream_min": min(tot), "per_stream_max": max(tot),
           "n_systematic": len(systematic), "rescued_share_per_stream": resc,
           "rescued_share_mean": rescued_mean, "ref_total": sum(refsucc),
           "stream0_total": tot[0], "stream0_minus_ref_total": tot[0] - sum(refsucc),
           "ref_disagreement_per_stream": ref_diff, "word": word,
           "stream_failures_by_band": by_band, "stream_failures_by_termination": by_term,
           "systematic_by_band": sys_band, "mixed_scenes_by_n_success": mixed,
           "scenes": [{"seed_path": k[0], "band": rows[i]["band"], "success": succ[i],
                       "n_success": cnt[i], "ref_success": refsucc[i]}
                      for i, k in enumerate(key(runs[0]))]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"scenes {n}  streams {S}  disturbance identical: {out['disturbance_identical_all_scenes']}"
          f" (mismatch {dist_bad}, missing meta {dist_missing})")
    print(f"per-stream successes {tot}  (min {min(tot)} max {max(tot)})  ref {sum(refsucc)}  "
          f"stream0-ref {tot[0] - sum(refsucc):+d}  per-stream disagreement with ref {ref_diff}")
    print(f"M {M:.4f}  C {C_:.4f}  C-M {gap * 100:.2f} pts  systematic {len(systematic)}")
    print(f"rescued share per stream {[round(x, 3) for x in resc]}  mean {rescued_mean:.3f}")
    print(f"failures by band {dict(sorted(by_band.items()))}\nby termination {by_term}")
    print(f"systematic by band {dict(sorted(sys_band.items()))}\nmixed scenes by n_success {dict(sorted(mixed.items()))}")
    print(f"WORD: {word}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stream", type=int, required=True)
    r.add_argument("--device", required=True)
    r.add_argument("--threads", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", required=True, help="N scenes or 'all'")
    add_scene_args(r)
    d = sub.add_parser("read")
    d.add_argument("--runs", required=True)
    d.add_argument("--ref", required=True)
    d.add_argument("--out", required=True)
    a = p.parse_args()
    run(a) if a.cmd == "run" else read(a)


if __name__ == "__main__":
    main()
