"""R7 Phase-3a DISTIL / Phase-2a BOOTSTRAP driver (design
2026-11-10_r7_design.md sections 3.3 2a and 3.4 + amendment #2(iii)).

--mode distil:    policy `rl:<ckpt>`, namespace root rl7dist, BC from base+
                  (init ckpt MUST differ from the collecting policy).
--mode bootstrap: policy `ckpt:<base>` (plain dp, DDIM-10), root rl7boot,
                  BC from the base on its OWN audited successes (init ckpt
                  MUST be the policy's checkpoint). A family with zero
                  clean successes records NO_FOOTHOLD and is skipped in
                  training (not a failure); if no family has any, training
                  is skipped (no-op; final_ckpt = the init ckpt).
--quota-mode exact: stop a family at --successes-per-family (>0) clean
                  successes. all: keep every clean success up to the
                  episode cap (--successes-per-family must be 0).
Each family reports its clean success rate (p0 estimate) in the summary.

(i) COLLECT: roll out the Phase-2 RL policy (`--policy rl:<ckpt>`, DDIM-10,
deploy semantics) per family on rl7dist/... demo-namespace scenes, in
batches, until the family has `--successes-per-family` exploit-audit-CLEAN
successes or `--max-episodes-per-family` episodes were spent. Every
success is audited (scripts/exploit_audit.audit_dir); exploit successes are
dropped. Kept successes are exposed to the trainer as a filtered per-batch
corpus (symlinked episodes + a filtered index.json; whole-batch order, the
last batch truncated so exactly the quota is kept).
(ii) TRAIN: BC from the BASE+ checkpoint (`--init-ckpt`, never the RL
policy) on {original demo corpora via --demos + kept RL successes via
--train-only-demos}; cosine lr, EMA kept. D1 is deployed ALONE.

Shortfalls (family below quota at the cap) are logged loudly, recorded in
distil_summary.json, and obey the required `--on-shortfall` (train|stop).

Layout under --out:
  distil.log                          truncated at start
  collect/<fam>/b<j>/                 raw collect.py output per batch
  collect/<fam>/b<j>/audit.json       audit result (recomputed if absent)
  kept/<fam>/b<j>/                    filtered corpus the trainer reads
  train/ckpt_<N>.pt                   training-done marker
  distil_summary.json
A collect/kept/train dir that exists without its completion artifact is a
PARTIAL output: PartialOutput error, never overwritten.
Sentinels (last log line + stdout): R7_DISTIL_DONE | R7_DISTIL_FAILED: why
"""

import argparse
import datetime
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r6_selfsft as base  # noqa: E402  (helpers reused, not copied)

FAMILIES = base.FAMILIES
MODE_ROOT = {"distil": "rl7dist", "bootstrap": "rl7boot"}
MODE_PREFIX = {"distil": "rl:", "bootstrap": "ckpt:"}
PartialOutput = base.PartialOutput


# ---- pure logic -----------------------------------------------------------

def parse_families(s: str) -> list:
    fams = s.split(",")
    for f in fams:
        if f not in FAMILIES:
            raise ValueError(f"unknown family {f!r} in --families "
                             f"(allowed: {','.join(FAMILIES)})")
    if len(set(fams)) != len(fams):
        raise ValueError(f"duplicate family in --families {s!r}")
    return fams


def next_batch_size(kept: int, episodes: int, quota, cap: int,
                    init_batch: int, guard: float) -> int:
    """Episodes for the next collection batch; 0 = stop (quota met or cap
    hit). First batch: min(init_batch, cap). Later: remaining / observed
    clean-success rate * guard (rate floored at 1/cap so a zero-success
    family still probes in bounded batches), clipped to the cap."""
    if quota is None:       # keep-all: fixed-size batches up to the cap
        return max(0, min(init_batch, cap - episodes))
    if kept >= quota or episodes >= cap:
        return 0
    if episodes == 0:
        return max(1, min(init_batch, cap))
    rate = max(kept / episodes, 1.0 / cap)
    n = math.ceil((quota - kept) / rate * guard)
    return max(1, min(n, cap - episodes))


def family_status(kept: int, quota, episodes: int, cap: int,
                  mode: str = None) -> dict:
    """Quota/shortfall verdict for one family. quota None = keep-all (met
    iff anything kept). Zero clean successes in bootstrap mode is
    NO_FOOTHOLD (reported, not a shortfall failure). clean_rate = kept /
    episodes (the p0 estimate; computed before quota truncation)."""
    rate = kept / episodes if episodes else 0.0
    if quota is not None:
        kept = min(kept, quota)
    if kept == 0 and mode == "bootstrap":
        status, short = "NO_FOOTHOLD", 0
    elif quota is None:
        status, short = ("met" if kept > 0 else "SHORTFALL"), \
            (0 if kept > 0 else 1)
    else:
        status, short = ("met" if kept >= quota else "SHORTFALL"), \
            max(0, quota - kept)
    return {"quota": quota, "cap": cap, "episodes": episodes, "kept": kept,
            "status": status, "shortfall": short, "clean_rate": rate,
            "cap_hit": episodes >= cap}


def select_kept(batches: list, quota) -> list:
    """batches: ordered list of lists of clean-success rows. Returns the
    per-batch lists truncated so the total is <= quota (collection order)."""
    if quota is None:
        return [list(r) for r in batches]
    out, left = [], quota
    for rows in batches:
        take = rows[:max(0, left)]
        out.append(take)
        left -= len(take)
    return out


def check_namespace(ns: str, mode: str) -> None:
    root = MODE_ROOT[mode]
    base.check_namespace(ns, root)
    others = [r + "/" for r in base.NS_ROOTS if r != root]
    if ns.startswith(tuple(others)):
        raise ValueError(f"namespace {ns!r} not disjoint from other rolls")


def validate_mode(a) -> str:
    """Returns the policy checkpoint path; raises on a mode mismatch."""
    pre = MODE_PREFIX[a.mode]
    if not a.policy.startswith(pre):
        raise ValueError(f"--mode {a.mode} needs --policy {pre}<path>, "
                         f"got {a.policy!r}")
    path = a.policy[len(pre):]
    same = os.path.realpath(path) == os.path.realpath(a.init_ckpt)
    if a.mode == "distil" and same:
        raise ValueError("distil: --init-ckpt (base+) must differ from the "
                         "collecting RL policy")
    if a.mode == "bootstrap" and not same:
        raise ValueError("bootstrap: --init-ckpt must equal the policy "
                         "checkpoint (BC from the base on its own successes)")
    if a.quota_mode == "exact" and a.successes_per_family <= 0:
        raise ValueError("--quota-mode exact needs --successes-per-family>0")
    if a.quota_mode == "all" and a.successes_per_family != 0:
        raise ValueError("--quota-mode all needs --successes-per-family 0")
    return path


def train_cmd(a, specs: list, tdir: str) -> list:
    """train.py command. specs: [(train_family_id, kept_dir)]. --trunk is
    explicit (train.py refuses an init-ckpt arch mismatch)."""
    cmd = [a.python, "-m", "toy_wm.train.train", "--arm", "dp",
           "--demos", a.demo_corpora, "--init-ckpt", a.init_ckpt,
           "--trunk", a.trunk, "--lr-schedule", a.lr_schedule,
           "--steps", str(a.steps), "--batch", str(a.batch),
           "--seed", str(a.seed), "--lr", str(a.lr), "--device", a.device,
           "--out", tdir, "--dev-suite", a.dev_suite,
           "--val-episodes", str(a.val_episodes), "--warmup", str(a.warmup),
           "--horizon", str(a.horizon)]
    if specs:
        cmd += ["--train-only-demos",
                ",".join(f"{fid}:{d}" for fid, d in specs)]
    return cmd


def collect_cmd(a, fam: str, n_eps: int, ns: str, bdir: str) -> list:
    return [a.python, "-m", "toy_wm.data.collect", "--mode", "demos",
            "--task", FAMILIES[fam][0], "--episodes", str(n_eps),
            "--seed-namespace", ns, "--bands",
            base.family_bands(fam, a.bands),
            "--policy", a.policy, "--action-noise", "0.0",
            "--sampler", "ddim10", "--device", a.device,
            "--out", bdir] + base.family_extra_args(fam)


# ---- IO (monkeypatched in tests) -----------------------------------------

def audit_batch(bdir: str) -> list:
    """Episode ids of audited EXPLOIT successes in a collect dir."""
    import exploit_audit
    r = exploit_audit.audit_dir(bdir)
    return [e["episode_id"] for e in r["exploit_ids"]]


def read_ckpt_report(path: str) -> dict:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return {"corpus_report": ck["corpus_report"],
            "dev_result": ck["dev_result"]}


def write_kept(kdir: str, bdir: str, index: dict, rows: list) -> None:
    """Filtered corpus: symlinked episode files + a filtered index.json
    (written last = completion marker)."""
    os.makedirs(kdir)
    for r in rows:
        fn = r["episode_id"] + ".npz"
        os.symlink(os.path.abspath(os.path.join(bdir, fn)),
                   os.path.join(kdir, fn))
    out = dict(index)
    out["episodes"] = rows
    out["filtered_from"] = os.path.abspath(bdir)
    tmp = os.path.join(kdir, "index.json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, os.path.join(kdir, "index.json"))


def collect_family(a, fam: str, quota, log) -> dict:
    cdir = os.path.join(a.out, "collect", fam)
    episodes = kept = rejected = raw_succ = 0
    batches, clean_rows, indices = [], [], []
    j = 0
    while True:
        n = next_batch_size(kept, episodes, quota, a.max_episodes_per_family,
                            a.init_batch_episodes, a.overshoot_guard)
        if n == 0:
            break
        ns = base.batch_namespace(MODE_ROOT[a.mode], fam, a.seed, 1, j)
        check_namespace(ns, a.mode)
        bdir = os.path.join(cdir, f"b{j}")
        if os.path.exists(os.path.join(bdir, "index.json")):
            log.say(f"SKIP collect {fam} b{j} (complete)")
            idx = base.read_index(bdir)
            if idx["seed_namespace"] != ns:
                raise PartialOutput(f"{bdir}: namespace mismatch "
                                    f"{idx['seed_namespace']} != {ns}")
            if len(idx["episodes"]) != n:
                raise PartialOutput(
                    f"{bdir}: has {len(idx['episodes'])} episodes, plan "
                    f"says {n} (args changed since the partial run?)")
        else:
            if os.path.exists(bdir):
                raise PartialOutput(f"partial collect dir (no index.json): "
                                    f"{bdir} -- remove it deliberately")
            os.makedirs(cdir, exist_ok=True)
            base.run_cmd(collect_cmd(a, fam, n, ns, bdir),
                         os.path.join(cdir, f"collect_b{j}.log"), log)
            idx = base.read_index(bdir)
        bad = set(audit_batch(bdir))
        with open(os.path.join(bdir, "audit.json"), "w") as f:
            json.dump({"exploit_episode_ids": sorted(bad)}, f)
        succ = [r for r in idx["episodes"] if r["success"]]
        clean = [r for r in succ if r["episode_id"] not in bad]
        episodes += len(idx["episodes"])
        raw_succ += len(succ)
        rejected += len(succ) - len(clean)
        kept += len(clean)
        batches.append({"dir": bdir, "namespace": ns,
                        "episodes": len(idx["episodes"]),
                        "successes": len(succ), "audit_rejected":
                        len(succ) - len(clean), "clean": len(clean)})
        clean_rows.append(clean)
        indices.append(idx)
        log.say(f"collect {fam} b{j}: {batches[-1]} cumulative clean "
                f"{kept}/{quota if quota is not None else 'all'} episodes {episodes}/"
                f"{a.max_episodes_per_family}")
        j += 1
    # kept corpora (exactly quota, collection order)
    sel = select_kept(clean_rows, quota)
    kept_dirs = []
    for jj, rows in enumerate(sel):
        if not rows:
            continue
        kdir = os.path.join(a.out, "kept", fam, f"b{jj}")
        if os.path.exists(os.path.join(kdir, "index.json")):
            continue
        if os.path.exists(kdir):
            raise PartialOutput(f"partial kept dir (no index.json): {kdir}"
                                " -- remove it deliberately")
        write_kept(kdir, batches[jj]["dir"], indices[jj], rows)
        kept_dirs.append(kdir)
    kept_dirs = [os.path.join(a.out, "kept", fam, f"b{jj}")
                 for jj, rows in enumerate(sel) if rows]
    st = family_status(kept, quota, episodes, a.max_episodes_per_family,
                       a.mode)
    st.update({"successes_raw": raw_succ,
               "raw_success_rate": raw_succ / episodes if episodes else 0.0, "audit_rejected": rejected,
               "clean_collected": kept, "kept_dirs": kept_dirs,
               "batches": batches})
    if st["status"] == "NO_FOOTHOLD":
        log.say(f"NO_FOOTHOLD {fam}: 0 clean successes in {episodes} "
                f"episodes ({raw_succ} raw, {rejected} audit-rejected); "
                "skipped in training")
    elif st["status"] != "met":
        log.say(f"!!! SHORTFALL {fam}: kept {st['kept']}/{quota} after "
                f"{episodes} episodes (cap {a.max_episodes_per_family}, "
                f"{rejected} audit-rejected)")
    return st


def run(a, log) -> dict:
    fams = parse_families(a.families)
    for c in a.demo_corpora.split(","):
        fam, d = c.split(":", 1)
        if not os.path.exists(os.path.join(d, "index.json")):
            raise FileNotFoundError(f"demo corpus {d} has no index.json")
    policy_path = validate_mode(a)
    for pth in (a.init_ckpt, policy_path):
        if not os.path.exists(pth):
            raise FileNotFoundError(pth)
    quota = a.successes_per_family if a.quota_mode == "exact" else None
    log.say(f"args: {vars(a)}")
    summary = {"families": {}, "mode": a.mode, "policy": a.policy,
               "quota_mode": a.quota_mode,
               "init_ckpt": a.init_ckpt, "seed": a.seed,
               "sampler": "ddim10", "ns_root": MODE_ROOT[a.mode]}
    log.stage("collect")
    for fam in fams:
        summary["families"][fam] = collect_family(a, fam, quota, log)
    log.end("collect")
    short = {f: v["shortfall"] for f, v in summary["families"].items()
             if v["status"] == "SHORTFALL"}
    summary["shortfalls"] = short
    summary["no_foothold"] = [f for f, v in summary["families"].items()
                              if v["status"] == "NO_FOOTHOLD"]
    summary["p0_clean_rate"] = {f: v["clean_rate"]
                                for f, v in summary["families"].items()}
    if short:
        log.say(f"!!! SHORTFALLS: {short}")
    specs = [(FAMILIES[f][1], d) for f, v in summary["families"].items()
             for d in v["kept_dirs"]]
    tdir = os.path.join(a.out, "train")
    final = os.path.join(tdir, f"ckpt_{a.steps:06d}.pt")
    sp = os.path.join(a.out, "distil_summary.json")
    if not specs and a.mode == "bootstrap":
        summary["status"] = "no-op: no successes"
        summary["train_cmd"] = None
        summary["final_ckpt"] = a.init_ckpt
        with open(sp, "w") as f:
            json.dump(summary, f, indent=1)
        log.say("no-op: no successes in any family; training skipped, "
                f"final_ckpt = {a.init_ckpt}")
        return summary
    summary["status"] = "trained"
    summary["train_cmd"] = train_cmd(a, specs, tdir)
    summary["final_ckpt"] = final
    with open(sp, "w") as f:
        json.dump(summary, f, indent=1)
    if short and a.on_shortfall == "stop":
        raise RuntimeError(f"shortfalls {short} and --on-shortfall stop "
                           f"(summary: {sp})")
    if not specs:
        raise RuntimeError("no kept RL successes in any family")
    log.stage("train")
    if os.path.exists(final):
        log.say(f"SKIP train ({final} present)")
    else:
        if os.path.exists(tdir):
            raise PartialOutput(f"partial train dir (no {final}): {tdir} "
                                "-- remove it deliberately")
        base.run_cmd(summary["train_cmd"],
                     os.path.join(a.out, "train.log"), log)
        if not os.path.exists(final):
            raise RuntimeError(f"train finished without {final}")
    log.end("train")
    ck = read_ckpt_report(final)
    rep = ck["corpus_report"]
    summary["corpus_composition"] = {
        "demos": {k: v["kept"] for k, v in rep["per_family"].items()},
        "rl_successes": {d: v["kept"]
                         for d, v in rep.get("train_only", {}).items()}}
    summary["train_episodes"] = rep["train_episodes"]
    summary["val_episodes"] = rep["val_episodes"]
    summary["dev_result"] = ck["dev_result"]
    with open(sp, "w") as f:
        json.dump(summary, f, indent=1)
    log.say("DISTIL SUMMARY " + json.dumps(
        {k: v for k, v in summary.items() if k != "families"}))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R7 Phase-3a distil driver")
    p.add_argument("--mode", required=True, choices=["distil", "bootstrap"])
    p.add_argument("--policy", required=True,
                   help="collect.py --policy spec: rl:PATH (distil) or "
                        "ckpt:PATH (bootstrap)")
    p.add_argument("--init-ckpt", required=True,
                   help="distil: base+ ckpt (!= policy); bootstrap: the "
                        "base (== policy ckpt)")
    p.add_argument("--quota-mode", required=True, choices=["exact", "all"],
                   help="exact: stop at --successes-per-family; all: keep "
                        "every clean success up to the cap")
    p.add_argument("--families", required=True,
                   help="subset of f1,f2,f3,f4,tf1,tf2 (comma list)")
    p.add_argument("--successes-per-family", type=int, required=True,
                   help="clean-success quota (exact; >0; distil design 200) "
                        "or 0 (quota-mode all)")
    p.add_argument("--max-episodes-per-family", type=int, required=True)
    p.add_argument("--init-batch-episodes", type=int, required=True)
    p.add_argument("--overshoot-guard", type=float, required=True,
                   help="top-up batch multiplier (>=1)")
    p.add_argument("--on-shortfall", required=True, choices=["train", "stop"])
    p.add_argument("--bands", required=True, help="F1-F3 bands, e.g. A,B,C")
    p.add_argument("--demo-corpora", required=True,
                   help="train.py --demos spec (famId:dir,..., incl. instr:)")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--lr-schedule", required=True,
                   choices=["cosine", "constant"])
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--trunk", required=True, choices=["ssm", "ssm_aux"],
                   help="must match the init ckpt (train.py refuses else)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--val-episodes", type=int, required=True)
    p.add_argument("--dev-suite", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--out", required=True)
    return p


def main():
    a = build_parser().parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = base.Log(os.path.join(a.out, "distil.log"))
    try:
        run(a, log)
    except BaseException as e:   # noqa: BLE001 -- sentinel on ANY failure
        log.say(f"R7_DISTIL_FAILED: {type(e).__name__}: {e}")
        sys.exit(1)
    total = (datetime.datetime.now(datetime.UTC) - log.t0).total_seconds()
    log.say(f"total wall {total:.1f}s")
    log.say("R7_DISTIL_DONE")


if __name__ == "__main__":
    main()
