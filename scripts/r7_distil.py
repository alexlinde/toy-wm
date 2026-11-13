"""R7 Phase-3a DISTIL / Phase-2a FOOTHOLDS driver (design
2026-11-10_r7_design.md sections 3.3 2a and 3.4 + amendment #2(iii)).

--mode distil:    policy `rl:<ckpt>`, namespace root rl7dist, BC from base+
                  (init ckpt MUST differ from the collecting policy).
--mode footholds: policy `ckpt:<base>` (plain dp, DDIM-10), root rl7boot.
                  Same collection + exploit audit + keep logic as distil,
                  but NO training: writes <out>/footholds.json
                  {family: {episodes, kept, clean_rate, successes_raw,
                  audit_rejected, status, kept_dirs}}. A family with zero
                  clean successes records NO_FOOTHOLD (not a failure).
                  The training-only arguments (--init-ckpt, --demo-corpora,
                  --steps, --lr, --lr-schedule, --warmup, --batch,
                  --horizon, --trunk, --val-episodes, --dev-suite) are
                  required in distil mode and REJECTED in footholds mode.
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
(footholds mode: footholds.log / footholds.json instead of distil.log /
distil_summary.json; no train/ dir.)
Sentinels (last log line + stdout): R7_DISTIL_DONE | R7_DISTIL_FAILED: why
(distil); R7_FOOTHOLDS_DONE | R7_FOOTHOLDS_FAILED: why (footholds).
"""

import argparse
import datetime
import json
import math
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# family key -> (collect.py --task, train.py family id). The train id is
# a corpus LABEL only (dataset.load_corpus_ext); F4 uses the `instr:` spec
# form of its demo corpus (runs/r4_corpus_marker_xl).
FAMILIES = {"f1": ("push", 0), "f2": ("push2", 1), "f3": ("pick", 2),
            "f4": ("commanded", "instr"), "tf1": ("tf1", 3), "tf2": ("tf2", 4)}
# rollout namespace roots (footholds: rl7boot, distil: rl7dist); both
# disjoint from suite/ and demos/. rl6sft is the retired R6 self-SFT root,
# kept so its namespaces stay reserved.
NS_ROOTS = ("rl6sft", "rl7boot", "rl7dist")
MODE_ROOT = {"distil": "rl7dist", "footholds": "rl7boot"}
MODE_PREFIX = {"distil": "rl:", "footholds": "ckpt:"}
# train.py-only arguments: required in distil mode, rejected in footholds
TRAIN_ONLY_ARGS = ("init_ckpt", "demo_corpora", "steps", "lr", "lr_schedule",
                    "warmup", "batch", "horizon", "trunk", "val_episodes",
                    "dev_suite")


def family_bands(fam: str, f13_bands: str) -> str:
    """collect.py --bands per family. F1-F3: the --bands flag (A,B,C).
    F4: the 5 TRAINED instruction cells (families.RL_CELLS4; never R4's
    held-out combination), cycled by episode index. TF: the single band T."""
    if fam in ("f1", "f2", "f3"):
        return f13_bands
    if fam == "f4":
        from toy_wm.world.families import RL_CELLS4
        return ",".join(f"o{o}_{g}" for o, g in RL_CELLS4)
    if fam in ("tf1", "tf2"):
        from toy_wm.world.scenes6 import BAND6
        return BAND6
    raise ValueError(f"unknown family {fam!r}")


def family_extra_args(fam: str) -> list:
    """Extra collect.py flags: F4 renders the goal marker in pixels (the
    B*4 corpus / suite_f4_*_marker_v1 form). None for the others."""
    return ["--marker", "1"] if fam == "f4" else []


class PartialOutput(RuntimeError):
    pass


def batch_namespace(root: str, fam: str, seed: int, rnd: int,
                    batch: int) -> str:
    return f"{root}/{fam}/s{seed}/r{rnd}/b{batch}"


class Log:
    def __init__(self, path: str):
        self.f = open(path, "w")      # truncated at start
        self.t0 = datetime.datetime.now(datetime.UTC)
        self.stage_t = {}

    def say(self, msg: str) -> None:
        line = f"[{datetime.datetime.now(datetime.UTC):%Y-%m-%dT%H:%M:%SZ}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def stage(self, name: str) -> None:
        self.stage_t[name] = datetime.datetime.now(datetime.UTC)
        self.say(f"=== STAGE {name} ===")

    def end(self, name: str) -> float:
        dt = (datetime.datetime.now(datetime.UTC)
              - self.stage_t[name]).total_seconds()
        self.say(f"=== END {name} {dt:.1f}s ===")
        return dt


def run_cmd(cmd: list, logpath: str, log: Log) -> None:
    log.say("RUN " + " ".join(cmd))
    with open(logpath, "w") as lf:
        rc = subprocess.run(cmd, cwd=REPO, stdout=lf,
                            stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"rc={rc} (see {logpath}): " + " ".join(cmd[:6]))


def read_index(d: str) -> dict:
    with open(os.path.join(d, "index.json")) as f:
        return json.load(f)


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
    iff anything kept). Zero clean successes in footholds mode is
    NO_FOOTHOLD (reported, not a shortfall failure). clean_rate = kept /
    episodes (the p0 estimate; computed before quota truncation)."""
    rate = kept / episodes if episodes else 0.0
    if quota is not None:
        kept = min(kept, quota)
    if kept == 0 and mode == "footholds":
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
    if ns.startswith("suite/") or ns.startswith("demos/") \
            or not ns.startswith(root + "/"):
        raise ValueError(f"namespace {ns!r} not disjoint from suite/demos")
    others = [r + "/" for r in NS_ROOTS if r != root]
    if ns.startswith(tuple(others)):
        raise ValueError(f"namespace {ns!r} not disjoint from other rolls")


def validate_train_args(a) -> None:
    """Training-only arguments: all present in distil, none in footholds
    (argparse default None; no silent defaults)."""
    given = {k: getattr(a, k) for k in TRAIN_ONLY_ARGS}
    flag = lambda k: "--" + k.replace("_", "-")  # noqa: E731
    if a.mode == "distil":
        miss = [flag(k) for k, v in given.items() if v is None]
        if miss:
            raise ValueError(f"--mode distil requires {', '.join(miss)}")
    else:
        extra = [flag(k) for k, v in given.items() if v is not None]
        if extra:
            raise ValueError(f"--mode footholds does not train; remove "
                             f"{', '.join(extra)}")


def validate_mode(a) -> str:
    """Returns the policy checkpoint path; raises on a mode mismatch."""
    validate_train_args(a)
    pre = MODE_PREFIX[a.mode]
    if not a.policy.startswith(pre):
        raise ValueError(f"--mode {a.mode} needs --policy {pre}<path>, "
                         f"got {a.policy!r}")
    path = a.policy[len(pre):]
    if a.mode == "distil" and \
            os.path.realpath(path) == os.path.realpath(a.init_ckpt):
        raise ValueError("distil: --init-ckpt (base+) must differ from the "
                         "collecting RL policy")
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
            family_bands(fam, a.bands),
            "--policy", a.policy, "--action-noise", "0.0",
            "--sampler", "ddim10", "--device", a.device,
            "--out", bdir] + family_extra_args(fam)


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
        ns = batch_namespace(MODE_ROOT[a.mode], fam, a.seed, 1, j)
        check_namespace(ns, a.mode)
        bdir = os.path.join(cdir, f"b{j}")
        if os.path.exists(os.path.join(bdir, "index.json")):
            log.say(f"SKIP collect {fam} b{j} (complete)")
            idx = read_index(bdir)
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
            run_cmd(collect_cmd(a, fam, n, ns, bdir),
                         os.path.join(cdir, f"collect_b{j}.log"), log)
            idx = read_index(bdir)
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


def _collect_all(a, log, fams: list, quota) -> dict:
    out = {}
    log.stage("collect")
    for fam in fams:
        out[fam] = collect_family(a, fam, quota, log)
    log.end("collect")
    return out


def run_footholds(a, log) -> dict:
    """Collection + audit + keep only; writes <out>/footholds.json."""
    fams = parse_families(a.families)
    policy_path = validate_mode(a)
    if not os.path.exists(policy_path):
        raise FileNotFoundError(policy_path)
    quota = a.successes_per_family if a.quota_mode == "exact" else None
    log.say(f"args: {vars(a)}")
    families = _collect_all(a, log, fams, quota)
    out = {f: {k: v[k] for k in ("episodes", "kept", "clean_rate",
                                 "successes_raw", "audit_rejected",
                                 "status", "kept_dirs")}
           for f, v in families.items()}
    fp = os.path.join(a.out, "footholds.json")
    with open(fp, "w") as f:
        json.dump(out, f, indent=1)
    short = {f: v["shortfall"] for f, v in families.items()
             if v["status"] == "SHORTFALL"}
    if short:
        log.say(f"!!! SHORTFALLS: {short}")
        if a.on_shortfall == "stop":
            raise RuntimeError(f"shortfalls {short} and --on-shortfall stop "
                               f"(footholds: {fp})")
    log.say("FOOTHOLDS SUMMARY " + json.dumps(
        {f: {"kept": v["kept"], "clean_rate": v["clean_rate"],
             "status": v["status"]} for f, v in out.items()}))
    return out


def run(a, log) -> dict:
    if a.mode == "footholds":
        return run_footholds(a, log)
    fams = parse_families(a.families)
    policy_path = validate_mode(a)
    for c in a.demo_corpora.split(","):
        fam, d = c.split(":", 1)
        if not os.path.exists(os.path.join(d, "index.json")):
            raise FileNotFoundError(f"demo corpus {d} has no index.json")
    for pth in (a.init_ckpt, policy_path):
        if not os.path.exists(pth):
            raise FileNotFoundError(pth)
    quota = a.successes_per_family if a.quota_mode == "exact" else None
    log.say(f"args: {vars(a)}")
    summary = {"families": {}, "mode": a.mode, "policy": a.policy,
               "quota_mode": a.quota_mode,
               "init_ckpt": a.init_ckpt, "seed": a.seed,
               "sampler": "ddim10", "ns_root": MODE_ROOT[a.mode]}
    summary["families"] = _collect_all(a, log, fams, quota)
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
        run_cmd(summary["train_cmd"], os.path.join(a.out, "train.log"), log)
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
    p.add_argument("--mode", required=True, choices=["distil", "footholds"])
    p.add_argument("--policy", required=True,
                   help="collect.py --policy spec: rl:PATH (distil) or "
                        "ckpt:PATH (footholds)")
    p.add_argument("--init-ckpt", default=None,
                   help="distil only: base+ ckpt (!= policy)")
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
    p.add_argument("--demo-corpora", default=None,
                   help="distil only: train.py --demos spec "
                        "(famId:dir,..., incl. instr:)")
    # training-only arguments (TRAIN_ONLY_ARGS): default None, validated
    # by validate_train_args (required in distil, rejected in footholds)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr-schedule", default=None,
                   choices=["cosine", "constant"])
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--trunk", default=None, choices=["ssm", "ssm_aux"],
                   help="must match the init ckpt (train.py refuses else)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--val-episodes", type=int, default=None)
    p.add_argument("--dev-suite", default=None)
    p.add_argument("--device", required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--out", required=True)
    return p


def main():
    a = build_parser().parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = "FOOTHOLDS" if a.mode == "footholds" else "DISTIL"
    log = Log(os.path.join(a.out, f"{tag.lower()}.log"))
    try:
        run(a, log)
    except BaseException as e:   # noqa: BLE001 -- sentinel on ANY failure
        log.say(f"R7_{tag}_FAILED: {type(e).__name__}: {e}")
        sys.exit(1)
    total = (datetime.datetime.now(datetime.UTC) - log.t0).total_seconds()
    log.say(f"total wall {total:.1f}s")
    log.say(f"R7_{tag}_DONE")


if __name__ == "__main__":
    main()
