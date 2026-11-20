"""R9 amendment #36 box session: the pedestal fine-tune (FT-PED, FT-PT, three seeds each) and
the censuses of nine policies (the six arms and the three p4_take controls). Driven by
research/artifacts/r9p_chain.sh.

  check     inputs exist with their expected episode counts (and the added sets are the ones
            #36 names), suites have their registered scene counts, free disk, imports, devices
  plan      write the job list (every command of the session, with dependencies) and print
            how it lies on the cards
  preflight diff every planned command's flags against its CLI's --help (r9m's check), then
            check every input path a command names: present on disk (episode sets: index.json
            rows = .npz files) or produced by a job the command depends on
  run       the queue (r9m_jobs.cmd_run, unchanged; its last line here is R9P_QUEUE_DONE or
            R9P_QUEUE_FAILED <...>)
  manifest  sha256 of every checkpoint and JSON under the output root (r9m_jobs)
  verify    (on the VM, after the pull) the pulled files against that manifest (r9m_jobs)

The queue, preflight's flag diff, manifest and verify are imported from r9m_jobs.py, not
copied; r9m's check and plan are tied to its world-model stages and its eight cards, so this
file has its own.

Cards. --gpus N physical cards (required; any N >= 1) and --lanes L training lanes per card
(required). The plan makes N * L LOGICAL CARDS ("lanes"); lane i runs on device cuda:(i % N),
so consecutive lanes rotate over the physical cards. The six trainings go to lanes 0..5 in the
order ft_ped_s0, ft_pt_s0, ft_ped_s1, ft_pt_s1, ft_ped_s2, ft_pt_s2; when there are fewer than
six lanes, training k goes to lane k % (N * L) and a lane's trainings run one after another.
A lane holds its trainings alone (r9m's queue: no census is placed on a lane while a training
pinned to it is pending or running); a lane with no training takes censuses from the start, a
training lane takes them once its trainings are done. With N = 8, L = 1: one training per card
on cards 0-5, censuses on cards 6-7 from the start and on every card after. With L > 1 several
trainings share a physical card (R8: three of this recipe fill a 40 GB A100, 31.9 GB at batch
64); a lane beyond the sixth shares its card with a training and takes censuses.

Censuses: ten per policy, the controls' first (they need no training), each policy's longest
first.

Seeds. --seeds (required) lists the seeds this box holds: 0,1,2 for the whole session on one box
(96 jobs), or one seed k for a per-seed box (#36's box change: three single-A100 boxes): then the
plan holds ft_ped_s<k>, ft_pt_s<k> and p4_take_s<k> with their ten censuses each (2 trainings +
30 censuses), and check needs only that seed's inputs. Job names and paths under --out do not
depend on --seeds, so per-seed boxes write disjoint trees apart from <out>/state. Per-seed box on
one 40 GB card: --gpus 1 --lanes 3 puts the two trainings on lanes 0-1 and the control's
censuses on lane 2 from the start; the arms' censuses go on all three lanes after."""
import argparse
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_jobs as M  # noqa: E402  (queue, flag preflight, manifest, verify: reused)

M.QUEUE_TAG = "R9P_QUEUE"

P4, R9 = "runs/r8p4", "runs/r9"
SET_ONPED = "runs/r9o/set_onped"
TOP_CALM = f"{R9}/arr/top_calm"
ADDED = {"ped": [SET_ONPED], "pt": [SET_ONPED, TOP_CALM]}          # #36's two arms
ALL_SEEDS = (0, 1, 2)
TRAIN_ARMS = tuple((f"ft_{arm}_s{k}", arm, k) for k in ALL_SEEDS for arm in ("ped", "pt"))
CONTROLS = tuple(f"p4_take_s{k}" for k in ALL_SEEDS)
KINDS = ("onped", "ontile", "parked", "top", "under", "occupied", "wall")
# longest first (r9m's recorded minutes; onped / ontile / parked by their scene counts)
CENSUSES = ("arr_under", "arr_top", "disturbed", "arr_occupied", "heldout", "arr_onped",
            "arr_parked", "arr_ontile", "arr_wall", "nearmiss")
HELDOUT, RECOVERY, DEV_SMALL = M.HELDOUT, M.RECOVERY, M.DEV_SMALL
SUITE_SCENES = {HELDOUT: 1080, RECOVERY: 218}
EXPECTED = {f"{P4}/corpus_f5": 3000, f"{P4}/corpus_f5rec": 600,
            **{f"{P4}/{p}_s{k}": 600 for p in ("tko", "rtk") for k in ALL_SEEDS},
            SET_ONPED: 400, TOP_CALM: 200}
# what #36 says the added sets are (checked against their recorded argv)
ADDED_ARGV = {SET_ONPED: ["teacher:auto4_v3", "--arrange", "onped", "r9o_onped", "trained"],
              TOP_CALM: ["--arrange", "top", "trained"]}
FILES = [HELDOUT, RECOVERY, DEV_SMALL,
         *[f"{P4}/wide/base_s{k}/ckpt_274000.pt" for k in ALL_SEEDS],
         *[f"{P4}/wide/take_s{k}/train/ckpt_040000.pt" for k in ALL_SEEDS]]


def parse_seeds(s: str) -> tuple:
    try:
        seeds = tuple(int(x) for x in s.split(","))
    except ValueError:
        raise SystemExit(f"--seeds {s!r}: a comma list of seeds from {ALL_SEEDS}")
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(ALL_SEEDS):
        raise SystemExit(f"--seeds {s!r}: distinct seeds from {ALL_SEEDS}")
    return tuple(sorted(seeds))


def seed_of(path: str) -> int:
    """the seed a per-seed input belongs to (tko_s1, base_s2/..., take_s0/...), else -1"""
    m = re.search(r"/(?:tko|rtk|base|take)_s(\d)(?:/|$)", path)
    return int(m.group(1)) if m else -1


def needed(paths, seeds: tuple) -> list:
    return [p for p in paths if seed_of(p) in (-1, *seeds)]


def lanes_of(gpus: int, lanes: int, kind: str) -> list:
    if gpus < 1 or lanes < 1:
        raise SystemExit(f"--gpus {gpus} and --lanes {lanes} must both be >= 1")
    if kind not in ("cuda", "cpu"):
        raise SystemExit(f"--device-kind {kind!r} must be cuda or cpu")
    return [f"cuda:{i % gpus}" if kind == "cuda" else "cpu" for i in range(gpus * lanes)]


# ---------------------------------------------------------------- check
def cmd_check(a) -> int:
    bad = []
    seeds = parse_seeds(a.seeds)
    print(f"seeds {seeds}")
    for d in needed(EXPECTED, seeds):
        n = EXPECTED[d]
        if not os.path.isfile(os.path.join(d, "index.json")):
            bad.append(f"missing {d}/index.json")
            continue
        got = M.n_episodes(d)
        nz = sum(1 for f in os.listdir(d) if f.endswith(".npz"))
        if got != n or nz != n:
            bad.append(f"{d}: {got} index rows, {nz} .npz files, expected {n}")
        else:
            print(f"ok {d} {n}")
    for d, toks in ADDED_ARGV.items():
        p = os.path.join(d, "index.json")
        if os.path.isfile(p):
            with open(p) as f:
                idx = json.load(f)
            argv = idx.get("argv", [])
            miss = [t for t in toks if t not in argv]
            if miss:
                bad.append(f"{d}: recorded argv lacks {miss}")
            if idx["counts"]["successes"] != EXPECTED[d]:
                bad.append(f"{d}: {idx['counts']['successes']} successes, expected {EXPECTED[d]}")
            else:
                print(f"ok {d} argv has {toks}, {EXPECTED[d]} successes")
    for f in needed(FILES, seeds):
        if not os.path.isfile(f):
            bad.append(f"missing {f}")
    for s, n in SUITE_SCENES.items():
        if os.path.isfile(s):
            with open(s) as f:
                got = len(json.load(f)["scenes"])
            if got != n:
                bad.append(f"{s}: {got} scenes, registered {n}")
            else:
                print(f"ok {s} {n} scenes")
    st = shutil.disk_usage(".")
    free_gb = st.free / 1e9
    print(f"free disk {free_gb:.1f} GB (need {a.min_free_gb})")
    if free_gb < a.min_free_gb:
        bad.append(f"free disk {free_gb:.1f} GB < {a.min_free_gb}")
    ncpu = os.cpu_count()
    print(f"cpus {ncpu}, max-procs {a.max_procs}")
    if a.max_procs > ncpu:
        bad.append(f"--max-procs {a.max_procs} > {ncpu} cpus")
    import numpy  # noqa: F401
    import torch
    import toy_wm.data.collect  # noqa: F401
    import toy_wm.train.train  # noqa: F401
    devs = lanes_of(a.gpus, a.lanes, a.device_kind)
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"torch {torch.__version__} cuda available {torch.cuda.is_available()} count {n_cuda}; "
          f"{a.gpus} gpus x {a.lanes} lanes = {len(devs)} logical cards")
    if a.device_kind == "cuda" and n_cuda < a.gpus:
        bad.append(f"--gpus {a.gpus} but torch sees {n_cuda} cuda devices")
    if a.device_kind == "cuda" and n_cuda > a.gpus:
        print(f"NOTE torch sees {n_cuda} cuda devices, the plan uses {a.gpus}")
    for b in bad:
        print("CHECK_FAIL", b)
    print("CHECK_OK" if not bad else f"CHECK_FAILED {len(bad)}")
    return 0 if not bad else 1


# ---------------------------------------------------------------- plan
def ckpt_name(steps) -> str:
    return f"ckpt_{int(steps):06d}.pt"


def build_jobs(a) -> tuple:
    py, out, state = a.py, a.out, a.state
    devs = lanes_of(a.gpus, a.lanes, a.device_kind)
    seeds = parse_seeds(a.seeds)
    train_arms = [t for t in TRAIN_ARMS if t[2] in seeds]
    controls = [c for c in CONTROLS if int(c[-1]) in seeds]
    jobs = []

    def job(name, stage, cmd, done, outp, res, after=()):
        jobs.append({"name": name, "stage": stage, "cmd": [str(c) for c in cmd], "done": done,
                     "out": outp, "res": res, "after": list(after), "weight": 1, "pace": None})

    dmap = {}     # dry run only: first-N copies of the episode sets a training loads whole

    def dry(path):
        if a.dry_subset <= 0:
            return path, []
        if path not in dmap:
            tail = "_".join(os.path.normpath(path).split(os.sep)[-2:])
            name = "dry_in_" + re.sub(r"[^A-Za-z0-9]+", "_", tail).strip("_")
            dst = f"{state}/dry_inputs/{name[7:]}"
            job(name, "c_inputs", [py, "scripts/filter_episodes.py", "--src", path, "--first",
                                    a.dry_subset, "--out", dst], f"{dst}/index.json", dst, "host")
            dmap[path] = (dst, [name])
        return dmap[path]

    # d. trainings: r9m's FT-CALM job with only the added train-only sets different
    dev_suite = M.trimmed_suite(DEV_SMALL, a.census_limit, state)
    f5, f5_after = dry(f"{P4}/corpus_f5")
    n_lanes = len(devs)
    lane_of = {}
    for i, (name, arm, seed) in enumerate(train_arms):
        o = f"{out}/pol/{name}/train"
        extra, after = [], list(f5_after)
        for d in [f"{P4}/corpus_f5rec", f"{P4}/tko_s{seed}", f"{P4}/rtk_s{seed}", *ADDED[arm]]:
            p, aft = dry(d)
            extra.append(p)
            after += aft
        lane_of[name] = i % n_lanes
        job(f"train_pol_{name}", "d_train",
            [py, "-m", "toy_wm.train.train", "--demos", f"instr:{f5}",
             "--train-only-demos", ",".join(f"instr:{p}" for p in extra),
             "--init-ckpt", f"{P4}/wide/base_s{seed}/ckpt_274000.pt", "--steps", a.pol_steps,
             "--batch", "64", "--seed", seed, "--lr", "5e-5", "--device", "{dev}", "--out", o,
             "--dev-suite", dev_suite, "--val-episodes", "20", "--warmup", "500",
             "--horizon", "16", "--cotrain-ground", "16"],
            f"{o}/{ckpt_name(a.pol_steps)}", o, f"pin:{lane_of[name]}", sorted(set(after)))
    # e. censuses: 9 policies x 10 (r9m's census job; the arranged ones through --arrange)
    heldout = M.trimmed_suite(HELDOUT, a.census_limit, state)
    recovery = M.trimmed_suite(RECOVERY, a.census_limit, state)
    cflags = {"heldout": [heldout, []], "nearmiss": [recovery, []],
              "disturbed": [heldout, M.DISTURB],
              **{f"arr_{k}": [heldout, ["--arrange", k]] for k in KINDS}}
    pols = [(c, f"{P4}/wide/take_s{c[-1]}/train/ckpt_040000.pt", []) for c in controls] + \
        [(name, f"{out}/pol/{name}/train/{ckpt_name(a.pol_steps)}", [f"train_pol_{name}"])
         for name, _, _ in train_arms]
    for pol, ck, after in pols:
        for c in CENSUSES:
            o = f"{out}/census/{pol}/{c}"
            suite, fl = cflags[c]
            job(f"census_{pol}_{c}", "e_census",
                [py, "-m", "toy_wm.data.collect", "--mode", "suite", "--suite", suite,
                 "--policy", f"ckpt:{ck}", "--device", "{dev}", "--action-noise", "0.0",
                 "--out", o, *fl], f"{o}/index.json", o, "any", after)
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate job names")
    for j in jobs:
        for d in j["after"]:
            if d not in names:
                raise SystemExit(f"{j['name']}: unknown dependency {d}")
    return devs, jobs, lane_of


def layout_lines(devs: list, gpus: int, lane_of: dict) -> list:
    lines = []
    for i, d in enumerate(devs):
        tr = [n for n, ln in lane_of.items() if ln == i]
        what = (" then ".join(tr) + ", then censuses") if tr else "censuses from the start"
        lines.append(f"  lane {i} (card {i % gpus}, {d}): {what}")
    if gpus < len(devs):
        for g in range(gpus):
            ls = [i for i in range(len(devs)) if i % gpus == g]
            n_tr = sum(1 for ln in lane_of.values() if ln in ls)
            lines.append(f"  card {g}: lanes {ls}, {n_tr} trainings")
    rounds = max(sum(1 for ln in lane_of.values() if ln == i) for i in range(len(devs)))
    free0 = sum(1 for i in range(len(devs)) if i not in lane_of.values())
    lines.append(f"  trainings run in {rounds} round(s); {free0} lane(s) take censuses from the start")
    return lines


def cmd_plan(a) -> int:
    devs, jobs, lane_of = build_jobs(a)
    with open(a.plan_out, "w") as f:
        json.dump({"devices": devs, "jobs": jobs}, f, indent=1)
    by = {}
    for j in jobs:
        by[j["stage"]] = by.get(j["stage"], 0) + 1
    print(f"plan: {len(jobs)} jobs {dict(sorted(by.items()))} -> {a.plan_out}")
    print(f"seeds: {','.join(map(str, parse_seeds(a.seeds)))}; "
          f"cards: {a.gpus} x {a.lanes} lanes = {len(devs)} logical cards")
    for ln in layout_lines(devs, a.gpus, lane_of):
        print(ln)
    return 0


# ---------------------------------------------------------------- preflight
PATH_FLAGS = ("--demos", "--train-only-demos", "--init-ckpt", "--dev-suite", "--suite",
              "--policy", "--src")


def input_paths(cmd: list) -> list:
    out = []
    for i, x in enumerate(cmd[:-1]):
        if x in PATH_FLAGS:
            for part in cmd[i + 1].split(","):
                out.append(part.split(":", 1)[1] if x in ("--demos", "--train-only-demos", "--policy")
                           else part)
    return out


def check_paths(jobs: list) -> list:
    by = {j["name"]: j for j in jobs}
    bad, seen = [], {}
    for j in jobs:
        for p in input_paths(j["cmd"]):
            outs = [by[d]["out"] for d in j["after"]]
            if any(os.path.normpath(p) == os.path.normpath(o) or
                   os.path.normpath(p).startswith(os.path.normpath(o) + os.sep) for o in outs):
                continue            # made by a job this one waits for
            if p in seen:
                if seen[p]:
                    bad.append(f"{j['name']}: {seen[p]}")
                continue
            msg = ""
            if not os.path.exists(p):
                msg = f"input missing and made by no dependency: {p}"
            elif os.path.isdir(p):
                if not os.path.isfile(os.path.join(p, "index.json")):
                    msg = f"episode set without index.json: {p}"
                else:
                    n, nz = M.n_episodes(p), sum(1 for f in os.listdir(p) if f.endswith(".npz"))
                    if n != nz or n == 0:
                        msg = f"{p}: {n} index rows, {nz} .npz files"
                    else:
                        print(f"input ok {p} ({n} episodes)")
            else:
                print(f"input ok {p}")
            seen[p] = msg
            if msg:
                bad.append(f"{j['name']}: {msg}")
    return bad


def cmd_preflight(a) -> int:
    rc = M.cmd_preflight(a)            # flags against --help: PREFLIGHT_OK / PREFLIGHT_FAILED n
    with open(a.plan) as f:
        jobs = json.load(f)["jobs"]
    bad = check_paths(jobs)
    for b in bad:
        print("PATHS_FAIL", b)
    print("PATHS_OK" if not bad else f"PATHS_FAILED {len(bad)}")
    return 0 if rc == 0 and not bad else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--seeds", required=True, help="comma list of the seeds this box holds")
    c.add_argument("--gpus", type=int, required=True)
    c.add_argument("--lanes", type=int, required=True)
    c.add_argument("--device-kind", required=True, choices=("cuda", "cpu"))
    c.add_argument("--max-procs", type=int, required=True)
    c.add_argument("--min-free-gb", type=float, required=True)
    pl = sub.add_parser("plan")
    for f in ("--py", "--out", "--state", "--pol-steps", "--census-limit", "--plan-out"):
        pl.add_argument(f, required=True)
    pl.add_argument("--seeds", required=True, help="comma list of the seeds this box holds (0,1,2 = all)")
    pl.add_argument("--gpus", type=int, required=True, help="physical cards (any >= 1)")
    pl.add_argument("--lanes", type=int, required=True, help="training lanes per card")
    pl.add_argument("--device-kind", required=True, choices=("cuda", "cpu"))
    pl.add_argument("--dry-subset", type=int, required=True, help="0 = real run")
    pf = sub.add_parser("preflight")
    pf.add_argument("--plan", required=True)
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--root", required=True)
    r.add_argument("--own", required=True, help="comma list of roots whose partial outputs may be removed")
    r.add_argument("--logs", required=True)
    r.add_argument("--status", required=True)
    r.add_argument("--progress", required=True)
    r.add_argument("--card-slots", type=int, required=True, help="census jobs per free lane")
    r.add_argument("--max-any", type=int, required=True)
    r.add_argument("--host-slots", type=int, required=True)
    r.add_argument("--max-procs", type=int, required=True, help="all jobs at once (CPU bound)")
    r.add_argument("--poll-s", type=float, required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--roots", required=True)
    m.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--map", required=True, help="OLD=NEW[,OLD=NEW] path prefix rewrites ('' = none)")
    v.add_argument("--skip", required=True, help="comma list of path prefixes not to check ('' = none)")
    a = p.parse_args()
    return {"check": cmd_check, "plan": cmd_plan, "preflight": cmd_preflight, "run": M.cmd_run,
            "manifest": M.cmd_manifest, "verify": M.cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
