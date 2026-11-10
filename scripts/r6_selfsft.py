"""R6 arm A3 SELF-SFT driver (design 2026-11-07_r6_design.md section 3).

Filtered self-imitation, no critic. Per round: (i) collect current-policy
DDIM-10 rollouts on fresh RL scenes until each family's ENV-STEP quota is
met (episodes end early on success, so collection runs in batches and
counts steps from the outputs; whole episodes are kept, so a family's
total may overshoot its quota by < one batch-tail episode); (ii) BC
fine-tune from the CURRENT weights (train.py --init-ckpt, constant lr, EMA
kept) on the R3 demo corpora PLUS all own SUCCESSFUL rollouts so far.

Distribution choice, named and counted (LEARNINGS A8/A9): the success-only
filter drops every failed own rollout; the per-round summary records
episodes / successes / failed-episode steps per family.

Val pinning: demo corpora go through --demos (val = last N successes per
demo corpus, exactly united_nt's rule, untouched by any own rollout); own
rollouts go through --train-only-demos (train ONLY). So the val set is
bit-identical every round and equal to the base's.

Families (R7 amendment #2 + design §3.3/§3.4): f1/f2/f3 as R6; f4 (the
commanded-marker task: --marker 1, the 5 trained cells, train spec
`instr:`) and tf1/tf2 (band T) for the R7 bootstrap (--ns-root rl7boot)
and distil (--ns-root rl7dist) rollouts.

Layout under --out:
  selfsft.log                      truncated at start; stage markers
  rounds/r<k>/collect/<fam>/b<j>/  one collect.py output per batch
  rounds/r<k>/collect_summary.json collection-done marker (resume guard)
  rounds/r<k>/train/ckpt_<N>.pt    training-done marker (resume guard)
  rounds/r<k>/round_summary.json
A batch/train dir that exists without its completion artifact is a PARTIAL
output: reported as an error, never overwritten.
Sentinels (last log line + stdout): R6_SELFSFT_DONE | R6_SELFSFT_FAILED: why
"""

import argparse
import datetime
import json
import math
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# family key -> (collect.py --task, train.py family id). The train id is
# a corpus LABEL only (dataset.load_corpus_ext); F4 uses the `instr:` spec
# form of its demo corpus (runs/r4_corpus_marker_xl).
FAMILIES = {"f1": ("push", 0), "f2": ("push2", 1), "f3": ("pick", 2),
            "f4": ("commanded", "instr"), "tf1": ("tf1", 3), "tf2": ("tf2", 4)}
# rollout namespace roots: R6 A3 self-SFT, R7 Phase-2a bootstrap, R7 Phase-3
# distil (design 2026-11-10 §3.3/§3.4); all disjoint from suite/ and demos/
NS_ROOTS = ("rl6sft", "rl7boot", "rl7dist")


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


def parse_mix(s: str) -> dict:
    mix = {}
    for part in s.split(","):
        k, v = part.split(":")
        if k not in FAMILIES:
            raise ValueError(f"unknown family {k!r} in --mix")
        mix[k] = float(v)
    if abs(sum(mix.values()) - 1.0) > 1e-6:
        raise ValueError(f"--mix must sum to 1, got {sum(mix.values())}")
    return mix


def quotas(env_steps: int, mix: dict) -> dict:
    return {k: int(round(env_steps * v)) for k, v in mix.items()}


def batch_namespace(root: str, fam: str, seed: int, rnd: int,
                    batch: int) -> str:
    return f"{root}/{fam}/s{seed}/r{rnd}/b{batch}"


def check_namespace(ns: str, root: str) -> None:
    if root not in NS_ROOTS:
        raise ValueError(f"namespace root {root!r} not in {NS_ROOTS}")
    if ns.startswith("suite/") or ns.startswith("demos/") \
            or not ns.startswith(root + "/"):
        raise ValueError(f"namespace {ns!r} not disjoint from suite/demos")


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


def batch_stats(index: dict) -> dict:
    eps = index["episodes"]
    return {"episodes": len(eps),
            "successes": sum(1 for r in eps if r["success"]),
            "env_steps": sum(r["T"] for r in eps),
            "failed_steps": sum(r["T"] for r in eps if not r["success"])}


def collect_family(a, rnd: int, fam: str, quota: int, policy: str,
                   rdir: str, log: Log) -> dict:
    """Batches until env steps >= quota. Deterministic from outputs, so a
    resumed run replays identical batch sizes."""
    task = FAMILIES[fam][0]
    tot = {"episodes": 0, "successes": 0, "env_steps": 0, "failed_steps": 0}
    batches = []
    j = 0
    while tot["env_steps"] < quota:
        remaining = quota - tot["env_steps"]
        if tot["episodes"]:
            mean_t = tot["env_steps"] / tot["episodes"]
        else:
            mean_t = a.init_ep_len
        n_eps = max(1, math.ceil(remaining / mean_t))
        if j > 0:
            n_eps = max(1, math.ceil(n_eps * a.overshoot_guard))
        ns = batch_namespace(a.ns_root, fam, a.seed, rnd, j)
        check_namespace(ns, a.ns_root)
        bdir = os.path.join(rdir, "collect", fam, f"b{j}")
        if os.path.exists(os.path.join(bdir, "index.json")):
            log.say(f"SKIP collect {fam} r{rnd} b{j} (complete)")
            idx = read_index(bdir)
            if idx["seed_namespace"] != ns:
                raise PartialOutput(f"{bdir}: namespace mismatch "
                                    f"{idx['seed_namespace']} != {ns}")
        else:
            if os.path.exists(bdir):
                raise PartialOutput(f"partial collect dir (no index.json): "
                                    f"{bdir} -- remove it deliberately")
            run_cmd([a.python, "-m", "toy_wm.data.collect", "--mode", "demos",
                     "--task", task, "--episodes", str(n_eps),
                     "--seed-namespace", ns, "--bands",
                     family_bands(fam, a.bands),
                     "--policy", f"ckpt:{policy}", "--action-noise", "0.0",
                     "--sampler", "ddim10", "--device", a.device,
                     "--out", bdir] + family_extra_args(fam),
                    os.path.join(rdir, f"collect_{fam}_b{j}.log"), log)
            idx = read_index(bdir)
        st = batch_stats(idx)
        for k in tot:
            tot[k] += st[k]
        batches.append({"dir": bdir, "namespace": ns, **st})
        log.say(f"collect {fam} r{rnd} b{j}: {st} cumulative "
                f"{tot['env_steps']}/{quota}")
        j += 1
        if j > a.max_batches:
            raise RuntimeError(f"{fam} r{rnd}: quota {quota} not met in "
                               f"{a.max_batches} batches")
    return {"quota": quota, **tot, "batches": batches}


def own_specs(out: str, upto_round: int, mix: dict) -> list:
    """(fam_id, dir) for every completed own-rollout batch in rounds
    1..upto_round (train-only corpora)."""
    specs = []
    for r in range(1, upto_round + 1):
        with open(os.path.join(out, "rounds", f"r{r}",
                               "collect_summary.json")) as f:
            cs = json.load(f)
        for fam in mix:
            for b in cs["families"][fam]["batches"]:
                specs.append((FAMILIES[fam][1], b["dir"]))
    return specs


def run(a, log: Log) -> None:
    mix = parse_mix(a.mix)
    q = quotas(a.env_steps_per_round, mix)
    corp = a.demo_corpora.split(",")
    for c in corp:
        fam, d = c.split(":", 1)
        if not os.path.exists(os.path.join(d, "index.json")):
            raise FileNotFoundError(f"demo corpus {d} has no index.json")
    if not os.path.exists(a.base_ckpt):
        raise FileNotFoundError(a.base_ckpt)
    log.say(f"args: {vars(a)}")
    log.say(f"quotas per round (env steps): {q}")
    log.say("DISTRIBUTION CHOICE: success-only filter -- failed own "
            "rollouts are excluded from BC; counts recorded per round")
    timings = {}
    cur = a.base_ckpt
    for rnd in range(1, a.rounds + 1):
        rdir = os.path.join(a.out, "rounds", f"r{rnd}")
        os.makedirs(rdir, exist_ok=True)
        final = os.path.join(rdir, "train", f"ckpt_{a.bc_steps:06d}.pt")
        csum = os.path.join(rdir, "collect_summary.json")
        # (i) collection
        sname = f"collect_r{rnd}"
        log.stage(sname)
        if os.path.exists(csum):
            log.say(f"SKIP collect r{rnd} (collect_summary.json present)")
            with open(csum) as f:
                cs = json.load(f)
        else:
            fams = {}
            for fam in mix:
                fams[fam] = collect_family(a, rnd, fam, q[fam], cur, rdir, log)
            cs = {"round": rnd, "policy": cur, "sampler": "ddim10",
                  "families": fams}
            with open(csum, "w") as f:
                json.dump(cs, f, indent=1)
        timings[sname] = log.end(sname)
        # (ii) BC fine-tune
        sname = f"train_r{rnd}"
        log.stage(sname)
        tdir = os.path.join(rdir, "train")
        if os.path.exists(final):
            log.say(f"SKIP train r{rnd} ({final} present)")
        else:
            if os.path.exists(tdir):
                raise PartialOutput(f"partial train dir (no {final}): "
                                    f"{tdir} -- remove it deliberately")
            specs = own_specs(a.out, rnd, mix)
            train_only = ",".join(f"{fid}:{d}" for fid, d in specs)
            run_cmd([a.python, "-m", "toy_wm.train.train", "--arm", "dp",
                     "--demos", a.demo_corpora, "--train-only-demos",
                     train_only, "--init-ckpt", cur,
                     "--lr-schedule", "constant", "--steps", str(a.bc_steps),
                     "--batch", str(a.batch), "--seed", str(a.seed * 100 + rnd),
                     "--lr", str(a.lr), "--device", a.device, "--out", tdir,
                     "--dev-suite", a.dev_suite,
                     "--val-episodes", str(a.val_episodes),
                     "--warmup", str(a.warmup), "--horizon", "16"],
                    os.path.join(rdir, "train.log"), log)
            if not os.path.exists(final):
                raise RuntimeError(f"train finished without {final}")
        timings[sname] = log.end(sname)
        # per-round record: composition read back from the final ckpt
        import torch
        ck = torch.load(final, map_location="cpu", weights_only=False)
        rep = ck["corpus_report"]
        comp = {"demos": {k: v["kept"] for k, v in rep["per_family"].items()},
                "own_successes_by_family": {}, "own_failed_excluded": {}}
        for d, v in rep.get("train_only", {}).items():
            fid = v["family"]
            comp["own_successes_by_family"][fid] = \
                comp["own_successes_by_family"].get(fid, 0) + v["kept"]
            comp["own_failed_excluded"][fid] = \
                comp["own_failed_excluded"].get(fid, 0) + v["excluded"]
        summ = {"round": rnd, "init_ckpt": cur, "final_ckpt": final,
                "collect": {f: {k: v for k, v in fv.items() if k != "batches"}
                            for f, fv in cs["families"].items()},
                "corpus_composition": comp,
                "val_episodes": rep["val_episodes"],
                "val_band_composition": rep["val_band_composition"],
                "val_split_rule": rep["val_split_rule"],
                "train_episodes": rep["train_episodes"],
                "dev_result": ck["dev_result"],
                "timings_s": {k: round(v, 1) for k, v in timings.items()}}
        with open(os.path.join(rdir, "round_summary.json"), "w") as f:
            json.dump(summ, f, indent=1)
        log.say("ROUND SUMMARY " + json.dumps(summ))
        cur = final
    log.say(f"A3 final checkpoint: {cur}")


def main():
    p = argparse.ArgumentParser(description="R6 A3 SELF-SFT driver")
    p.add_argument("--base-ckpt", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--env-steps-per-round", type=int, required=True)
    p.add_argument("--mix", required=True,
                   help="f2:0.5,f1:0.25,f3:0.25 (families: "
                        "f1,f2,f3,f4,tf1,tf2)")
    p.add_argument("--bc-steps", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--demo-corpora", required=True,
                   help="famId:dir,... exactly the base's --demos spec")
    p.add_argument("--dev-suite", required=True)
    p.add_argument("--val-episodes", type=int, required=True)
    p.add_argument("--bands", required=True,
                   help="F1-F3 bands, e.g. A,B,C (F4 = the 5 trained "
                        "cells, TF = T; fixed by the family)")
    p.add_argument("--ns-root", default="rl6sft", choices=list(NS_ROOTS),
                   help="rollout namespace root: rl6sft (R6 A3), rl7boot "
                        "(R7 2a bootstrap), rl7dist (R7 3a distil)")
    p.add_argument("--init-ep-len", type=float, required=True,
                   help="first-batch mean episode length guess (steps)")
    p.add_argument("--overshoot-guard", type=float, required=True,
                   help="top-up batch size multiplier (>=1)")
    p.add_argument("--max-batches", type=int, required=True)
    p.add_argument("--python", required=True,
                   help="interpreter for sub-commands, e.g. python3")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    log = Log(os.path.join(a.out, "selfsft.log"))
    try:
        run(a, log)
    except BaseException as e:   # noqa: BLE001 -- sentinel on ANY failure
        msg = f"R6_SELFSFT_FAILED: {type(e).__name__}: {e}"
        log.say(msg)
        sys.exit(1)
    total = (datetime.datetime.now(datetime.UTC) - log.t0).total_seconds()
    log.say(f"total wall {total:.1f}s")
    log.say("R6_SELFSFT_DONE")


if __name__ == "__main__":
    main()
