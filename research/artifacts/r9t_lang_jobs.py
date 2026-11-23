"""R9 amendment #44 box session, chain A: the language layer retrained from scratch, three seeds
(R8 Phase 4's `lang_train`, research/artifacts/r8_p4_jobs.py, on the v6 sets plus the stack
sets, with #44's new sampling flags at the grammar note's TRAIN values,
research/artifacts/r9t_lang_grammar.md). Driven by research/artifacts/r9t_lang_chain.sh.

  check     every corpus with its expected episode count (index rows = .npz files), its
            recorded collection (argv elements, takeover driver) and the current world's
            constants hash (v5 allowed only for corpus_f5rec and rtk_s<k>, identical under v6),
            every stack set's record (episodes all stack instructions, its arrangement);
            free disk, imports, devices
  plan      the job list: one training per seed, pinned to one card of --cards
  preflight flags against --help (r9m's check, on the unwrapped commands) and input paths
  mark      run a command and write a done marker only after its clean exit (the trainer
            rewrites ckpt.pt at every validation, so ckpt.pt cannot be the done file; R8's
            TRAIN_DONE convention)
  run / manifest / verify   r9m_jobs' queue, manifest, verify (last queue line R9TL_QUEUE_*)

Recipe (R8 #19 / #22, as r8_p4_jobs.py stage lang_train): --steps 40000 --batch 64 --lr 5e-4,
mix grounding:0.35,done:0.3,question:0.15,whatnow:0.2, R8's sampling flags, two-clause 500,
eval every 2000 on 1024 samples, no perception warm-up, 8 + 8 workers, bf16. The dry run (cpu)
runs --amp off (the trainer refuses bf16 off cuda) and its own step count; nothing else
differs. Corpora (#44 "Language layer": R8's sets re-collected under v6 plus stack episodes):
  --corpus      <data>/corpus_f5, runs/r8p4/corpus_f5rec, <data>/lang/corpus_f5x2,
                <data>/lang/nt_f5, nt_f5rec, nt_f5x2, <data>/tko_s0..2, <data>/rtk_s0..2,
                <data>/set_stack, set_stack_parked, set_stack_wall, set_stack_onped,
                <data>/lang/stack_x2
  --eval-corpus <data>/lang/dev_f5, dev_f5x2, dev_stack, dev_stack_x2
Outputs <out>/lang_s<k>/ (ckpt.pt, TRAIN_DONE). Cards: --cards lists the cuda indices to use
(chosen at launch: the chain may start beside session 1); seed k trains on the k-th listed card
(cycling when fewer cards than seeds, one after another)."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_jobs as M  # noqa: E402
import r9t_jobs as T  # noqa: E402  (set specs, count / record checks, path preflight)

M.QUEUE_TAG = "R9TL_QUEUE"
ALL_SEEDS = (0, 1, 2)
MIX = "grounding:0.35,done:0.3,question:0.15,whatnow:0.2"
SAMP = ["--done-pos-frac", "0.5", "--done-near-weight", "4", "--done-near-band", "2",
        "--done-contact-weight", "8", "--whatnow-none-permille", "30", "--whatnow-x2-permille",
        "500", "--whatnow-x2-own-permille", "750", "--whatnow-s1-two-permille", "500"]
# #44's new flags, the grammar note's TRAIN column
STACK_TRAIN = ["--grounding-stack-permille", "250", "--grounding-refusal-permille", "250",
               "--done-stack-permille", "200", "--whatnow-stack-permille", "250",
               "--whatnow-stack-two-permille", "300", "--question-new-permille", "300",
               "--question-stacked-permille", "250"]
A4, A4V3, A4X2 = "teacher:auto4_v2", "teacher:auto4_v3", "teacher:auto4x2_v2"


def _demos(n, task, ns, bands, teacher, stack=None):
    return {"n": n, "tokens": ["--mode", "demos", "--task", task, ns, "--bands", bands, teacher,
                               "--action-noise", "0.0"],
            "takeover": None, "v5_ok": False, "all_succ": False, "seed": -1,
            **({"stack": stack} if stack else {})}


def _census(n, suite, teacher):
    return {"n": n, "tokens": ["--mode", "suite", f"*suites/suite_{suite}_v1.json", teacher,
                               "--action-noise", "0.0"],
            "takeover": None, "v5_ok": False, "all_succ": False, "seed": -1}


def lang_sets(data_root: str) -> dict:
    """R8's language sets re-collected under v6 (R8's commands, r8_p4_jobs.collect_teacher) and
    #44's stack sets for the language layer, as collected into <data>/lang."""
    L = f"{data_root}/lang"
    return {
        f"{L}/corpus_f5x2": _demos(2400, "commanded2", "demos/r8/f5x2", "trained", A4X2),
        f"{L}/nt_f5": _demos(800, "commanded", "demos/r8/lang_nt/f5", "heldout", A4),
        f"{L}/nt_f5rec": _demos(160, "commanded_rec", "demos/r8/lang_nt/f5rec", "heldout", A4),
        f"{L}/nt_f5x2": _demos(600, "commanded2", "demos/r8/lang_nt/f5x2", "heldout", A4X2),
        f"{L}/stack_x2": _demos(800, "commanded2", "demos/r9t/lang_stack_x2", "stack", A4X2, "fresh"),
        f"{L}/dev_f5": _census(144, "f5_dev", A4),
        f"{L}/dev_f5x2": _census(144, "f5x2_dev", A4X2),
        f"{L}/dev_stack": _demos(200, "commanded", "r9t/lang_dev/stack", "stack", A4V3, "fresh"),
        f"{L}/dev_stack_x2": _demos(100, "commanded2", "r9t/lang_dev/stack_x2", "stack", A4X2, "fresh"),
    }


def corpora(data_root: str) -> tuple:
    L = f"{data_root}/lang"
    train = [f"{data_root}/corpus_f5", T.F5REC, f"{L}/corpus_f5x2", f"{L}/nt_f5", f"{L}/nt_f5rec",
             f"{L}/nt_f5x2", *[f"{data_root}/{p}_s{k}" for k in ALL_SEEDS for p in ("tko", "rtk")],
             *[f"{data_root}/{n}" for n in T.STACK_SETS], f"{L}/stack_x2"]
    dev = [f"{L}/dev_f5", f"{L}/dev_f5x2", f"{L}/dev_stack", f"{L}/dev_stack_x2"]
    return train, dev


def specs_of(data_root: str) -> dict:
    """every corpus of the trainings with what the check asks of it"""
    train, dev = corpora(data_root)
    have = {**T.train_sets(data_root), **lang_sets(data_root)}
    missing = [d for d in train + dev if d not in have]
    if missing:
        raise SystemExit(f"no check registered for {missing}")
    # every seed's tko / rtk is a corpus of every training: no per-seed skipping
    return {d: {**have[d], "seed": -1} for d in train + dev}


def parse_cards(s: str, kind: str) -> list:
    try:
        cards = [int(x) for x in s.split(",")]
    except ValueError:
        raise SystemExit(f"--cards {s!r}: a comma list of cuda indices")
    if not cards or len(set(cards)) != len(cards) or min(cards) < 0:
        raise SystemExit(f"--cards {s!r}: distinct indices >= 0")
    if kind not in ("cuda", "cpu"):
        raise SystemExit(f"--device-kind {kind!r}")
    return [f"cuda:{c}" if kind == "cuda" else "cpu" for c in cards]


# ---------------------------------------------------------------- check
def cmd_check(a) -> int:
    bad = []
    seeds = T.parse_seeds(a.seeds)
    from toy_wm.world.constants import CONSTANTS, WORLD_VERSION, constants_hash
    cur = constants_hash(CONSTANTS)
    print(f"seeds {seeds}; world v{WORLD_VERSION}, constants hash {cur[:12]} (v5's {T.V5_HASH[:12]})")
    bad += T.check_set_specs(specs_of(a.data_root), seeds, a.dry_subset, cur)
    free_gb = shutil.disk_usage(".").free / 1e9
    print(f"free disk {free_gb:.1f} GB (need {a.min_free_gb})")
    if free_gb < a.min_free_gb:
        bad.append(f"free disk {free_gb:.1f} GB < {a.min_free_gb}")
    import torch
    import toy_wm.lang.train  # noqa: F401
    devs = parse_cards(a.cards, a.device_kind)
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"torch {torch.__version__} cuda count {n_cuda}; cards {devs}")
    if a.device_kind == "cuda":
        hi = max(int(d.split(":")[1]) for d in devs)
        if hi >= n_cuda:
            bad.append(f"--cards {a.cards} but torch sees {n_cuda} cuda devices")
    for b in bad:
        print("CHECK_FAIL", b)
    print("CHECK_OK" if not bad else f"CHECK_FAILED {len(bad)}")
    return 0 if not bad else 1


# ---------------------------------------------------------------- plan
def mark_cmd(py: str, done: str, cmd: list) -> list:
    return [py, "research/artifacts/r9t_lang_jobs.py", "mark", "--done", done, "--", *cmd]


def unwrap(cmd: list) -> list:
    """the real command of a `mark` job (for the flag and path preflight)"""
    return cmd[cmd.index("--") + 1:] if len(cmd) > 2 and cmd[2] == "mark" else cmd


def build_jobs(a) -> tuple:
    seeds = T.parse_seeds(a.seeds)
    devs = parse_cards(a.cards, a.device_kind)
    amp = "bf16" if a.device_kind == "cuda" else "off"
    jobs = []

    def job(name, stage, cmd, done, outp, res, after=()):
        jobs.append({"name": name, "stage": stage, "cmd": [str(c) for c in cmd], "done": done,
                     "out": outp, "res": res, "after": list(after), "weight": 1, "pace": None})

    train, dev = corpora(a.data_root)
    dmap = {}

    def dry(path):           # dry run only: first-N copies of every corpus
        if a.dry_subset <= 0:
            return path, []
        if path not in dmap:
            name = "dry_in_" + "_".join(os.path.normpath(path).split(os.sep)[-2:]).replace("/", "_")
            dst = f"{a.state}/dry_inputs/{name[7:]}"
            job(name, "c_inputs", [a.py, "scripts/filter_episodes.py", "--src", path, "--first",
                                    a.dry_subset, "--out", dst], f"{dst}/index.json", dst, "host")
            dmap[path] = (dst, [name])
        return dmap[path]

    tr, after = [], []
    for d in train:
        p, aft = dry(d)
        tr.append(p)
        after += aft
    dv = []
    for d in dev:
        p, aft = dry(d)
        dv.append(p)
        after += aft
    lane_of = {}
    for i, k in enumerate(seeds):
        o = f"{a.out}/lang_s{k}"
        done = f"{o}/TRAIN_DONE"
        lane_of[f"lang_s{k}"] = i % len(devs)
        cmd = [a.py, "-m", "toy_wm.lang.train", "--corpus", ",".join(tr), "--eval-corpus", ",".join(dv),
               "--steps", a.steps, "--batch", "64", "--lr", "5e-4", "--seed", k, "--device", "{dev}",
               "--out", o, "--mix", MIX, *SAMP, *STACK_TRAIN, "--grounding-two-permille", "500",
               "--eval-every", "2000", "--eval-samples", "1024", "--perception-warmup-steps", "0",
               "--num-workers", "8", "--load-workers", "8", "--amp", amp]
        job(f"train_lang_s{k}", "d_train", mark_cmd(a.py, done, cmd), done, o,
            f"pin:{lane_of[f'lang_s{k}']}", sorted(set(after)))
    return devs, jobs, lane_of


def cmd_plan(a) -> int:
    devs, jobs, lane_of = build_jobs(a)
    with open(a.plan_out, "w") as f:
        json.dump({"devices": devs, "jobs": jobs}, f, indent=1)
    by = {}
    for j in jobs:
        by[j["stage"]] = by.get(j["stage"], 0) + 1
    print(f"plan: {len(jobs)} jobs {dict(sorted(by.items()))} -> {a.plan_out}")
    print(f"seeds {a.seeds}; steps {a.steps}; cards {devs}")
    for n, ln in lane_of.items():
        print(f"  {n} on {devs[ln]}")
    return 0


def cmd_preflight(a) -> int:
    with open(a.plan) as f:
        plan = json.load(f)
    for j in plan["jobs"]:
        j["cmd"] = unwrap(j["cmd"])
    tmp = a.plan + ".unwrapped.json"
    with open(tmp, "w") as f:
        json.dump(plan, f)
    rc = M.cmd_preflight(argparse.Namespace(plan=tmp))
    bad = T.check_paths(plan["jobs"])
    for b in bad:
        print("PATHS_FAIL", b)
    print("PATHS_OK" if not bad else f"PATHS_FAILED {len(bad)}")
    return 0 if rc == 0 and not bad else 1


def cmd_mark(a) -> int:
    if os.path.exists(a.done):
        os.remove(a.done)
    cmd = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    if not cmd:
        raise SystemExit("mark: no command after --")
    child = subprocess.Popen(cmd, start_new_session=True)   # its own process group

    def fwd(signum, _frame):       # the queue stops a job by SIGTERM: pass it on to the child's
        try:                       # whole group (the trainer AND its data-loader workers)
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    signal.signal(signal.SIGTERM, fwd)
    signal.signal(signal.SIGINT, fwd)
    rc = child.wait()
    if rc == 0:
        with open(a.done, "w") as f:
            f.write(M.stamp() + "\n")
    return rc


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--seeds", required=True)
    c.add_argument("--cards", required=True, help="comma list of cuda indices")
    c.add_argument("--device-kind", required=True, choices=("cuda", "cpu"))
    c.add_argument("--min-free-gb", type=float, required=True)
    c.add_argument("--data-root", required=True)
    c.add_argument("--dry-subset", type=int, required=True)
    pl = sub.add_parser("plan")
    for f in ("--py", "--out", "--state", "--steps", "--data-root", "--plan-out", "--seeds", "--cards"):
        pl.add_argument(f, required=True)
    pl.add_argument("--device-kind", required=True, choices=("cuda", "cpu"))
    pl.add_argument("--dry-subset", type=int, required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--plan", required=True)
    mk = sub.add_parser("mark")
    mk.add_argument("--done", required=True)
    mk.add_argument("rest", nargs=argparse.REMAINDER, help="-- <command ...>")
    r = sub.add_parser("run")
    for f in ("--plan", "--root", "--own", "--logs", "--status", "--progress"):
        r.add_argument(f, required=True)
    for f in ("--card-slots", "--max-any", "--host-slots", "--max-procs"):
        r.add_argument(f, type=int, required=True)
    r.add_argument("--poll-s", type=float, required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--roots", required=True)
    m.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--map", required=True)
    v.add_argument("--skip", required=True)
    a = p.parse_args()
    if a.cmd == "mark":
        return cmd_mark(a)
    return {"check": cmd_check, "plan": cmd_plan, "preflight": cmd_preflight, "run": M.cmd_run,
            "manifest": M.cmd_manifest, "verify": M.cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
