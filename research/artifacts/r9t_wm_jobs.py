"""R9 amendment #44 box session, chain B: the slot predictor trained again (#29's `slots` recipe,
r9m_jobs.py's train_wm job with only --demos different) on corpus D collected again under world
v6 plus the stack episodes, as #46 and #47 pin it. Driven by research/artifacts/r9t_wm_chain.sh.

  check     the reused session-1 sets (counts, recorded argv, constants hash), the stack
            policy's checkpoint, the embedded collection commands against the records of
            corpus D where those records are on this machine, disk, imports, devices
  plan      the job list: b collections (host CPU jobs, from the start), c corpus step and the
            wait gate, d two trainings (seeds 0 and 1, pinned to --cards)
  preflight flags against --help (r9m's check) and input paths
  corpus    corpus D's size on the card, applying #47's pinned reductions in order until it
            fits --max-gb; records which were applied; refuses if all are not enough
  wait      poll until a file exists (the trainings' start gate, #47: session 1 must be done)
  run / manifest / verify   r9m_jobs' queue, manifest, verify (last queue line R9TW_QUEUE_*)

Corpus D (#47), in r9m's order: <data>/corpus_f5@1000, <wm>/src/cov@750 (#28's fallback from the
start), runs/r8p4/corpus_f5rec, <data>/tko_s0, <data>/rtk_s0, <wm>/src/play_a, play_b,
{wall,top,under,occupied}_calm, play_arr_{wall,top,under,occupied}; then <data>/set_stack@800,
set_stack_parked, set_stack_wall, set_stack_onped, <wm>/src/stack_pol (200 plain) and
stack_pol_shake (200 with r9m's play-style shake). Further reductions, one at a time until the
corpus fits: play_a@750, play_a@500, set_stack@600. The eleven corpus-D sources not taken from
session 1 are collected again with their RECORDED commands (embedded below, checked against the
records by `check` where they exist); none has a policy driver (tko_s0 / rtk_s0, the only ones,
are session 1's v6 sets with the grown stage-1 driver). The dry run (cpu) caps every collection
and every corpus at --dry-subset episodes, trains with --compile none --tf32 off (cuda:
reduce-overhead / on, r9m's) and its own step count; nothing else differs."""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_jobs as M  # noqa: E402
import r9t_jobs as T  # noqa: E402

M.QUEUE_TAG = "R9TW_QUEUE"
WM_SEEDS = (0, 1)
KINDS = ("wall", "top", "under", "occupied")
PLAY_SHAKE = ["--shake-count", "2", "--shake-speed", "16", "--shake-window", "150"]
_C = ["--mode", "demos", "--task", "commanded"]
# corpus D's sources collected again: (record of r9m, recorded command less --out)
RECORDED = {
    "cov": ("runs/r9/cov", _C + ["--episodes", "1500", "--seed-namespace", "demos/r9/cov", "--bands",
            "trained", "--policy", "teacher:auto4_v2", "--action-noise", "0.0", "--perturb-bursts",
            "4", "--perturb-len", "6", "--perturb-motion", "1.0", "--perturb-grip-prob", "0.5",
            "--perturb-window", "60"]),
    "play_a": ("runs/r9/play_a", _C + ["--bands", "trained", "--policy", "play:v1", "--action-noise",
               "0.0", "--episodes", "1000", "--seed-namespace", "demos/r9/play_a", *PLAY_SHAKE]),
    "play_b": ("runs/r9/play_b", _C + ["--bands", "trained", "--policy", "play:v1", "--action-noise",
               "0.0", "--episodes", "600", "--seed-namespace", "demos/r9/play_b", "--takeover-driver",
               "teacher:auto4_v2", "--takeover-lo", "5", "--takeover-hi", "45"]),
    **{f"{k}_calm": (f"runs/r9/arr/{k}_calm", _C + [
        "--episodes", "300" if k == "wall" else "200", "--seed-namespace", f"r9arr/{k}_calm",
        "--bands", "trained", "--policy", "teacher:carry4_v2", "--action-noise", "0.0",
        "--arrange", k]) for k in KINDS},
    **{f"play_arr_{k}": (f"runs/r9m/play_arr_{k}", _C + [
        "--bands", "trained", "--policy", "play:v1", "--action-noise", "0.0", "--episodes", "150",
        "--seed-namespace", f"demos/r9/play_arr_{k}", *PLAY_SHAKE, "--arrange", k]) for k in KINDS},
}
STACK_POL_N = 200                       # #47: 200 plain + 200 with play-style shake
REDUCTIONS = ("play_a@750", "play_a@500", "set_stack@600")    # #47, in this order


def episodes_of(argv: list) -> int:
    return int(argv[argv.index("--episodes") + 1])


def with_episodes(argv: list, n: int) -> list:
    out = list(argv)
    out[out.index("--episodes") + 1] = str(n)
    return out


def corpus_specs(data_root: str, wm: str) -> list:
    """(name, spec) in r9m's order, #47's pins applied"""
    s = [("corpus_f5", f"{data_root}/corpus_f5@1000"), ("cov", f"{wm}/src/cov@750"),
         ("corpus_f5rec", T.F5REC), ("tko_s0", f"{data_root}/tko_s0"), ("rtk_s0", f"{data_root}/rtk_s0"),
         ("play_a", f"{wm}/src/play_a"), ("play_b", f"{wm}/src/play_b"),
         *[(f"{k}_calm", f"{wm}/src/{k}_calm") for k in KINDS],
         *[(f"play_arr_{k}", f"{wm}/src/play_arr_{k}") for k in KINDS],
         ("set_stack", f"{data_root}/set_stack@800"),
         *[(f"set_stack_{k}", f"{data_root}/set_stack_{k}") for k in ("parked", "wall", "onped")],
         ("stack_pol", f"{wm}/src/stack_pol"), ("stack_pol_shake", f"{wm}/src/stack_pol_shake")]
    return s


def reused_specs(data_root: str) -> dict:
    ts = T.train_sets(data_root)
    keep = [f"{data_root}/corpus_f5", T.F5REC, f"{data_root}/tko_s0", f"{data_root}/rtk_s0",
            *[f"{data_root}/{n}" for n in T.STACK_SETS]]
    return {d: ts[d] for d in keep}


# ---------------------------------------------------------------- check
def cmd_check(a) -> int:
    bad = []
    from toy_wm.world.constants import CONSTANTS, WORLD_VERSION, constants_hash
    cur = constants_hash(CONSTANTS)
    print(f"world v{WORLD_VERSION}, constants hash {cur[:12]}")
    bad += T.check_set_specs(reused_specs(a.data_root), (0,), a.dry_subset, cur)
    for name, (rec, argv) in RECORDED.items():
        p = os.path.join(rec, "index.json")
        if not os.path.isfile(p):
            print(f"note {name}: record {rec} not on this machine (command embedded, checked on the VM)")
            continue
        with open(p) as f:
            ra = json.load(f)["argv"]
        i = ra.index("--out")
        ra = ra[1:i] + ra[i + 2:]
        if ra != argv:
            bad.append(f"{name}: embedded command differs from the record {rec}: {ra}")
        else:
            print(f"ok {name}: embedded command = the record's ({rec})")
    if not os.path.isfile(a.stack_pol_ckpt):
        bad.append(f"missing {a.stack_pol_ckpt}")
    else:
        print(f"ok {a.stack_pol_ckpt}")
    free_gb = shutil.disk_usage(".").free / 1e9
    print(f"free disk {free_gb:.1f} GB (need {a.min_free_gb})")
    if free_gb < a.min_free_gb:
        bad.append(f"free disk {free_gb:.1f} GB < {a.min_free_gb}")
    import torch
    import toy_wm.data.collect  # noqa: F401
    import toy_wm.wm.train  # noqa: F401
    from r9t_lang_jobs import parse_cards
    devs = parse_cards(a.cards, a.device_kind)
    if len(devs) != len(WM_SEEDS):
        bad.append(f"--cards {a.cards}: need {len(WM_SEEDS)} cards, one per seed")
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"torch {torch.__version__} cuda count {n_cuda}; cards {devs}")
    if a.device_kind == "cuda" and max(int(d.split(":")[1]) for d in devs) >= n_cuda:
        bad.append(f"--cards {a.cards} but torch sees {n_cuda} cuda devices")
    for b in bad:
        print("CHECK_FAIL", b)
    print("CHECK_OK" if not bad else f"CHECK_FAILED {len(bad)}")
    return 0 if not bad else 1


# ---------------------------------------------------------------- plan
def build_jobs(a) -> tuple:
    from r9t_lang_jobs import parse_cards
    devs = parse_cards(a.cards, a.device_kind)
    py, st, wm = a.py, a.state, f"{a.out}/wm"
    dry = a.dry_subset
    jobs = []

    def job(name, stage, cmd, done, outp, res, after=(), pace=None):
        jobs.append({"name": name, "stage": stage, "cmd": [str(c) for c in cmd], "done": done,
                     "out": outp, "res": res, "after": list(after), "weight": 1, "pace": pace})

    # b. collections (host CPU jobs): the eleven, then the stack policy's two halves
    for name, (_, argv) in RECORDED.items():
        o = f"{wm}/src/{name}"
        n = episodes_of(argv) if dry <= 0 else min(dry, episodes_of(argv))
        job(f"collect_{name}", "b_collect", [py, "-m", "toy_wm.data.collect",
                                             *with_episodes(argv, n), "--out", o],
            f"{o}/index.json", o, "host")
    n_pol = STACK_POL_N if dry <= 0 else min(dry, STACK_POL_N)
    for name, ns, extra in (("stack_pol", "r9t/wm/stack_pol", []),
                            ("stack_pol_shake", "r9t/wm/stack_pol_shake", PLAY_SHAKE)):
        o = f"{wm}/src/{name}"
        job(f"collect_{name}", "b_collect",
            [py, "-m", "toy_wm.data.collect", "--mode", "demos", "--task", "commanded",
             "--episodes", n_pol, "--seed-namespace", ns, "--bands", "stack",
             "--policy", f"ckpt:{a.stack_pol_ckpt}", "--action-noise", "0.0",
             "--device", a.collect_device, *extra, "--out", o], f"{o}/index.json", o, "host")
    # c. corpus D and the start gate
    specs = corpus_specs(a.data_root, wm)
    cj, cs = f"{st}/corpus_d.json", f"{st}/corpus_d.spec"
    job("corpus_d", "c_corpus",
        [py, "research/artifacts/r9t_wm_jobs.py", "corpus", "--spec", ",".join(s for _, s in specs),
         "--names", ",".join(n for n, _ in specs), "--max-gb", a.max_gb, "--cap", dry,
         "--out", cj, "--spec-out", cs],
        cj, cj, "host", [j["name"] for j in jobs if j["stage"] == "b_collect"])
    gate = f"{st}/wait_ok"
    job("wait_gate", "c_corpus", [py, "research/artifacts/r9t_wm_jobs.py", "wait", "--path",
                                  a.wait_for, "--poll-s", "30", "--done", gate], gate, gate, "host")
    # d. trainings: r9m's train_wm job (slots), only --demos different
    comp, tf32 = ("reduce-overhead", "on") if a.device_kind == "cuda" else ("none", "off")
    lane_of = {}
    for i, k in enumerate(WM_SEEDS):
        o = f"{wm}/slots_s{k}"
        lane_of[f"slots_s{k}"] = i
        job(f"train_wm_slots_s{k}", "d_train",
            [py, "-m", "toy_wm.wm.train", "--variant", "slots", "--demos", "{cat:%s}" % cs,
             "--steps", a.wm_steps, "--batch", "64", "--seed", k, "--lr", "1e-4", "--warmup", "500",
             "--device", "{dev}", "--compile", comp, "--tf32", tf32, "--out", o,
             "--log-every", a.wm_log_every],
            f"{o}/train_done.json", o, f"pin:{i}", ["corpus_d", "wait_gate"],
            pace={"log": f"{o}/train_log.jsonl", "steps": int(a.wm_steps), "max_h": a.pace_max_h,
                  "field": "steps_per_s"})
    return devs, jobs, lane_of


def cmd_plan(a) -> int:
    devs, jobs, lane_of = build_jobs(a)
    with open(a.plan_out, "w") as f:
        json.dump({"devices": devs, "jobs": jobs}, f, indent=1)
    by = {}
    for j in jobs:
        by[j["stage"]] = by.get(j["stage"], 0) + 1
    print(f"plan: {len(jobs)} jobs {dict(sorted(by.items()))} -> {a.plan_out}")
    print(f"wm steps {a.wm_steps}; cards {devs}; gate {a.wait_for}")
    for n, ln in lane_of.items():
        print(f"  {n} on {devs[ln]}")
    return 0


def cmd_preflight(a) -> int:
    with open(a.plan) as f:
        plan = json.load(f)
    rc = M.cmd_preflight(argparse.Namespace(plan=a.plan))
    jobs = plan["jobs"]
    for j in jobs:              # the trainers' --demos is resolved from corpus_d's spec at launch
        c = j["cmd"]
        if "--demos" in c and c[c.index("--demos") + 1].startswith("{cat:"):
            i = c.index("--demos")
            j["cmd"] = c[:i] + c[i + 2:]
    bad = T.check_paths(jobs)
    for b in bad:
        print("PATHS_FAIL", b)
    print("PATHS_OK" if not bad else f"PATHS_FAILED {len(bad)}")
    return 0 if rc == 0 and not bad else 1


# ---------------------------------------------------------------- corpus D
def cmd_corpus(a) -> int:
    specs, names = a.spec.split(","), a.names.split(",")
    if len(specs) != len(names):
        raise SystemExit("--spec and --names differ in length")
    bpf = 49268     # bytes per frame on the card (toy_wm/wm/dataset.py, r9m's figure)

    def measure(ss):
        rows = [(s, *M.spec_frames(s)) for s in ss]
        return rows, sum(r[1] for r in rows), sum(r[2] for r in rows)

    if a.cap > 0:      # dry run only: the stand-ins are small; every corpus to its first `cap`
        def capped(sp):
            d = sp.rsplit("@", 1)[0]
            want = int(sp.rsplit("@", 1)[1]) if "@" in sp else a.cap
            return f"{d}@{min(a.cap, want, M.n_episodes(d))}"
        specs = [capped(sp) for sp in specs]
        print(f"DRY CAP: every corpus capped to {a.cap} episodes")
    cur = dict(zip(names, specs))
    applied = []
    rows, eps, frames = measure(list(cur.values()))
    print(f"corpus D (#47 pins): {len(specs)} corpora, {eps} episodes, {frames} frames, "
          f"{frames * bpf / 1e9:.2f} GB (limit {a.max_gb} GB)")
    for red in REDUCTIONS:
        if frames * bpf / 1e9 <= a.max_gb:
            break
        n, cap = red.split("@")
        d = cur[n].rsplit("@", 1)[0]
        cur[n] = f"{d}@{min(int(cap), a.cap, M.n_episodes(d)) if a.cap > 0 else cap}"
        applied.append(red)
        rows, eps, frames = measure(list(cur.values()))
        print(f"REDUCTION (#47) {red} -> {eps} episodes, {frames} frames, {frames * bpf / 1e9:.2f} GB")
    gb = frames * bpf / 1e9
    if gb > a.max_gb:
        raise SystemExit(f"still {gb:.2f} GB > {a.max_gb} after every pinned reduction {applied}")
    used = list(cur.values())
    train_specs = used
    for s, e, f in rows:
        print(f"  {s}: {e} episodes, {f} frames")
    rec = {"specs_pinned": specs, "reductions_applied": applied, "specs_used": used,
           "train_specs": train_specs, "episodes": eps, "frames": frames, "gb": round(gb, 3),
           "bytes_per_frame": bpf, "max_gb": a.max_gb, "dry_cap": a.cap,
           "per_corpus": [{"spec": s, "episodes": e, "frames": f} for s, e, f in rows]}
    with open(a.out + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    with open(a.spec_out, "w") as f:
        f.write(",".join(train_specs) + "\n")
    os.replace(a.out + ".tmp", a.out)      # the done file is written last
    return 0


def cmd_wait(a) -> int:
    print(f"{M.stamp()} waiting for {a.path}", flush=True)
    while not os.path.exists(a.path):
        time.sleep(a.poll_s)
    with open(a.done, "w") as f:
        f.write(f"{M.stamp()} {a.path} exists\n")
    print(f"{M.stamp()} {a.path} exists", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    for f in ("--cards", "--data-root", "--stack-pol-ckpt"):
        c.add_argument(f, required=True)
    c.add_argument("--device-kind", required=True, choices=("cuda", "cpu"))
    c.add_argument("--min-free-gb", type=float, required=True)
    c.add_argument("--dry-subset", type=int, required=True)
    pl = sub.add_parser("plan")
    for f in ("--py", "--out", "--state", "--cards", "--data-root", "--stack-pol-ckpt",
              "--collect-device", "--wait-for", "--wm-steps", "--wm-log-every", "--max-gb",
              "--plan-out"):
        pl.add_argument(f, required=True)
    pl.add_argument("--device-kind", required=True, choices=("cuda", "cpu"))
    pl.add_argument("--dry-subset", type=int, required=True)
    pl.add_argument("--pace-max-h", type=float, required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--plan", required=True)
    q = sub.add_parser("corpus")
    for f in ("--spec", "--names", "--out", "--spec-out"):
        q.add_argument(f, required=True)
    q.add_argument("--max-gb", type=float, required=True)
    q.add_argument("--cap", type=int, required=True, help="dry run: cap every corpus (0 = off)")
    w = sub.add_parser("wait")
    w.add_argument("--path", required=True)
    w.add_argument("--poll-s", type=float, required=True)
    w.add_argument("--done", required=True)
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
    return {"check": cmd_check, "plan": cmd_plan, "preflight": cmd_preflight, "corpus": cmd_corpus,
            "wait": cmd_wait, "run": M.cmd_run, "manifest": M.cmd_manifest,
            "verify": M.cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
