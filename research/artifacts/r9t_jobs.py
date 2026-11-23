"""R9 amendment #44 box session: the stacking fine-tunes (stk40, stk100, three seeds each) and
fifteen censuses of each of the six arms. Driven by research/artifacts/r9t_chain.sh. The
direct successor of r9p_jobs.py (#36): the same check / plan / preflight, the queue, manifest
and verify imported from r9m_jobs.py.

  check     every training set with its expected episode count (index rows = .npz files),
            its recorded collection (argv elements, takeover driver) and the CURRENT world's
            constants hash (only corpus_f5rec and rtk_s<k>, identical under v6 by the replay,
            may carry v5's); the four stack sets (fresh 1,200; arranged parked 134, wall 133,
            onped 133: every episode a stack instruction, --bands stack, teacher:auto4_v3, no
            noise, the set's one arrangement); the
            grown init checkpoints (grow_dest_emb.py's record); suites with their registered
            scene counts (the stack suite 600); free disk, imports, devices
  plan      write the job list (every command of the session, with dependencies) and print
            how it lies on the cards
  preflight diff every planned command's flags against its CLI's --help (r9m's check), then
            check every input path a command names: present on disk (episode sets: index.json
            rows = .npz files) or produced by a job the command depends on
  run       the queue (r9m_jobs.cmd_run, unchanged; its last line here is R9T_QUEUE_DONE or
            R9T_QUEUE_FAILED <...>)
  manifest  sha256 of every checkpoint and JSON under the given roots (r9m_jobs)
  verify    (on the VM, after the pull) the pulled files against that manifest (r9m_jobs)

Trainings (#44 "Policy"): r9p's FT-PED job with exactly these differences: --init-ckpt the
stage-1 checkpoint with the destination embedding grown by one row
(runs/r9t/init/base_s<k>_grown.pt); the sets re-collected under world v6 (#44 "Existing
episodes under v6": the replay check found 3-4% of corpus_f5, tko_s<k> and set_onped changed,
over the 2% line) in place of the old ones: --demos <data-root>/corpus_f5, train-only
runs/r8p4/corpus_f5rec (replay identical, kept), <data-root>/tko_s<k>, <data-root>/rtk_s<k>
(the old sets less the episodes that differ), <data-root>/set_onped; the four stack sets added
(<data-root>/set_stack, set_stack_parked, set_stack_wall, set_stack_onped); the step count per arm (stk40: --steps-stk40, stk100:
--steps-stk100; 40,000 and 100,000 of record, both shrinkable for the dry run). The
re-collection is a pre-step outside this chain.

Cards (r9p's rule). --gpus N physical cards and --lanes L training lanes per card make N * L
logical cards ("lanes"); lane i runs on cuda:(i % N). The six trainings go to lanes 0..5 in the
order stk40_s0, stk40_s1, stk40_s2, stk100_s0, stk100_s1, stk100_s2 (fewer than six lanes:
training k on lane k % lanes, one after another, so a lane runs its stk40 before its stk100).
A lane holds its trainings alone; a lane with no training takes censuses from the start, a
training lane once its trainings are done. With N = 8, L = 1: one training per card on cards
0-5; stk40's lanes (0-2) free up after ~22 min, stk100's (3-5) after ~55 min.

Censuses: fifteen per arm (r9p's ten on the held-out and recovery suites, five on the stack
suite); a census depends on its arm's training only, so stk40's start while stk100 trains.
Order: stk40's before stk100's, each arm's longest first. The controls (ft_ped_s<k>, ten
censuses each under world v6) are not jobs of this chain; r9t_read.py reads them from
runs/r9t/census_ctl.

Seeds. --seeds lists the seeds this box holds (0,1,2 = the whole session: 6 trainings + 90
censuses; one seed k = 2 trainings + 30 censuses). Job names and paths do not depend on it.

Data root. --data-root holds corpus_f5, tko_s<k>, rtk_s<k>, set_onped and the four stack
sets: runs/r9t of record; the dry run points it at small stand-ins collected the same
way (their counts are then only required to cover --dry-subset; argv, driver, hash and
stack record are checked as for the real sets)."""
import argparse
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_jobs as M  # noqa: E402  (queue, flag preflight, manifest, verify: reused)

M.QUEUE_TAG = "R9T_QUEUE"

P4, R9T = "runs/r8p4", "runs/r9t"
F5REC = f"{P4}/corpus_f5rec"
V5_HASH = "f10c4739845fde2d718f4dcb7b035423c994da5ef181b0ee241be3c69f9f00cd"   # world v5's
# #44 "Data": 1,200 fresh starts and 400 arranged starts, the latter one set per kind
STACK_SETS = {"set_stack": (1200, None), "set_stack_parked": (134, "parked"),
              "set_stack_wall": (133, "wall"), "set_stack_onped": (133, "onped")}
ALL_SEEDS = (0, 1, 2)
ARMS = ("stk40", "stk100")
TRAIN_ARMS = tuple((f"{arm}_s{k}", arm, k) for arm in ARMS for k in ALL_SEEDS)
INIT = {k: f"{R9T}/init/base_s{k}_grown.pt" for k in ALL_SEEDS}
INIT_STEP, INIT_ROWS = 274000, 7          # stage 1's last step; 6 destinations + NULL
KINDS = ("onped", "ontile", "parked", "top", "under", "occupied", "wall")
STACK_KINDS = ("parked", "wall", "onped")                         # #44's arranged stack starts
# longest first: r9m / r9p recorded minutes; the stack censuses (600 scenes) by guess until
# measured: disturbed and arranged ones after the long held-out ones
CENSUSES = ("arr_under", "arr_top", "disturbed", "arr_occupied", "heldout", "arr_onped",
            "stack_dist", "stack_arr_onped", "arr_parked", "stack", "stack_arr_parked",
            "arr_ontile", "stack_arr_wall", "arr_wall", "nearmiss")
HELDOUT, RECOVERY, DEV_SMALL = M.HELDOUT, M.RECOVERY, M.DEV_SMALL
STACK_SUITE = "suites/suite_f5_stack_v1.json"
SUITE_SCENES = {HELDOUT: 1080, RECOVERY: 218, STACK_SUITE: 600}
RTK_N = {0: 600, 1: 600, 2: 599}          # the r8p4 sets less the episodes that differ under v6


def train_sets(data_root: str) -> dict:
    """FT-PED's sets as #44 has them under world v6: path -> what the check asks of it.
    tokens: elements of the recorded argv; takeover: (lo, hi, path the driver ends with);
    v5_ok: may carry world v5's constants hash (replay under v6 identical); all_succ: every
    episode a success."""
    out = {f"{data_root}/corpus_f5": {
        "n": 3000, "tokens": ["--task", "commanded", "demos/r8/f5", "--bands", "trained",
                              "teacher:auto4_v2", "--action-noise", "0.0"],
        "takeover": None, "v5_ok": False, "all_succ": False, "seed": -1},
        F5REC: {
        "n": 600, "tokens": ["--task", "commanded_rec", "demos/r8/f5rec", "--bands", "trained",
                             "teacher:auto4_v2", "--action-noise", "0.0"],
        "takeover": None, "v5_ok": True, "all_succ": False, "seed": -1},
        f"{data_root}/set_onped": {
        "n": 400, "tokens": ["--task", "commanded", "r9o_onped", "--bands", "trained",
                             "teacher:auto4_v3", "--action-noise", "0.0", "--arrange", "onped"],
        "takeover": None, "v5_ok": False, "all_succ": True, "seed": -1}}
    for k in ALL_SEEDS:
        out[f"{data_root}/tko_s{k}"] = {
            "n": 600, "tokens": ["--task", "commanded", "r8pert/tko", "--bands", "trained",
                                 "teacher:auto4_v2", "--action-noise", "0.0", *M.DISTURB],
            "takeover": (20, 100, f"{R9T}/init/base_s{k}_grown.pt"), "v5_ok": False,
            "all_succ": False, "seed": k}
        out[f"{data_root}/rtk_s{k}"] = {
            "n": RTK_N[k], "tokens": ["--task", "commanded_rec", "r8pert/rtk", "--bands", "trained",
                                      "teacher:auto4_v2", "--action-noise", "0.0"],
            "takeover": (10, 60, f"{P4}/wide/base_s{k}/ckpt_274000.pt"), "v5_ok": True,
            "all_succ": False, "seed": k}
    for name, (n, kind) in STACK_SETS.items():
        ns = "demos/r9t/stack" + (f"_{kind}" if kind else "")
        out[f"{data_root}/{name}"] = {
            "n": n, "tokens": ["--mode", "demos", "--task", "commanded", ns, "--bands", "stack",
                               "teacher:auto4_v3", "--action-noise", "0.0",
                               *(["--arrange", kind] if kind else [])],
            "takeover": None, "v5_ok": False, "all_succ": True, "seed": -1, "stack": kind or "fresh"}
    return out
FILES = [HELDOUT, RECOVERY, DEV_SMALL, STACK_SUITE, *INIT.values()]


def set_record_bad(idx: dict, spec: dict, cur_hash: str) -> list:
    """what is wrong with a training set's record (empty = it is the one #44 names)"""
    bad = []
    argv = idx.get("argv", [])
    # a token "*tail" matches an element ending in tail (a path recorded relative or absolute)
    miss = [t for t in spec["tokens"] if not any(
        x.endswith(t[1:]) if t.startswith("*") else x == t for x in argv)]
    if miss:
        bad.append(f"recorded argv lacks {miss}")
    tk = idx.get("takeover")
    if spec["takeover"] is None:
        if tk:
            bad.append(f"takeover {tk} recorded; this set has none")
    else:
        lo, hi, drv = spec["takeover"]
        if not tk or tk.get("lo") != lo or tk.get("hi") != hi or \
                not str(tk.get("driver", "")).endswith(drv):
            bad.append(f"takeover {tk}, expected lo {lo} hi {hi} driver ...{drv}")
    if spec.get("stack"):           # a stack set: every episode a stack instruction, its one kind
        nonstack = [e["episode_id"] for e in idx["episodes"]
                    if not str(e.get("band", "")).endswith("-obj")]
        if nonstack:
            bad.append(f"{len(nonstack)} episodes not stack instructions (band <colour>-obj), "
                       f"e.g. {nonstack[0]}")
        kind = (idx.get("arrange") or {}).get("kind")
        if kind != (None if spec["stack"] == "fresh" else spec["stack"]):
            bad.append(f"arrangement {kind}, this set is {spec['stack']}")
    if idx.get("shake") or idx.get("perturb"):
        if "--shake-count" not in spec["tokens"]:
            bad.append("collected with a disturbance; this set has none")
    ok_hash = (cur_hash, V5_HASH) if spec["v5_ok"] else (cur_hash,)
    if idx.get("constants_hash") not in ok_hash:
        bad.append(f"constants {str(idx.get('constants_hash'))[:12]}, allowed "
                   f"{[h[:12] for h in ok_hash]}")
    return bad


def parse_seeds(s: str) -> tuple:
    try:
        seeds = tuple(int(x) for x in s.split(","))
    except ValueError:
        raise SystemExit(f"--seeds {s!r}: a comma list of seeds from {ALL_SEEDS}")
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(ALL_SEEDS):
        raise SystemExit(f"--seeds {s!r}: distinct seeds from {ALL_SEEDS}")
    return tuple(sorted(seeds))


def seed_of(path: str) -> int:
    """the seed a per-seed input belongs to (tko_s1, base_s2_grown.pt, ...), else -1"""
    m = re.search(r"/(?:tko|rtk|base)_s(\d)(?:/|_grown\.pt$|$)", path)
    return int(m.group(1)) if m else -1


def needed(paths, seeds: tuple) -> list:
    return [p for p in paths if seed_of(p) in (-1, *seeds)]


def lanes_of(gpus: int, lanes: int, kind: str) -> list:
    if gpus < 1 or lanes < 1:
        raise SystemExit(f"--gpus {gpus} and --lanes {lanes} must both be >= 1")
    if kind not in ("cuda", "cpu"):
        raise SystemExit(f"--device-kind {kind!r} must be cuda or cpu")
    return [f"cuda:{i % gpus}" if kind == "cuda" else "cpu" for i in range(gpus * lanes)]


def set_counts(d: str) -> tuple:
    return M.n_episodes(d), sum(1 for f in os.listdir(d) if f.endswith(".npz"))


# ---------------------------------------------------------------- check
def count_bad(d: str, idx: dict, n: int, all_succ: bool, dry: int) -> str:
    """'' when the set's counts are right; a dry run (dry > 0) asks only rows = .npz >= dry"""
    got, nz = set_counts(d)
    succ = idx["counts"]["successes"]
    if dry > 0:
        if got != nz or got < dry or (all_succ and succ != got):
            return (f"{got} index rows, {nz} .npz, {succ} successes; the dry run needs rows = "
                    f".npz >= {dry}" + (" = successes" if all_succ else ""))
        print(f"ok DRY stand-in {d} {got} (registered {n} not asked in a dry run)")
        return ""
    if got != n or nz != n or (all_succ and succ != n):
        return f"{got} index rows, {nz} .npz files, {succ} successes, expected {n}"
    print(f"ok {d} {n}" + (f", {succ} successes" if all_succ else ""))
    return ""


def check_set_specs(specs: dict, seeds: tuple, dry: int, cur: str) -> list:
    """counts and records of every set in specs (train_sets' form) that the seeds need"""
    bad = []
    for d, spec in specs.items():
        if spec["seed"] not in (-1, *seeds):
            continue
        p = os.path.join(d, "index.json")
        if not os.path.isfile(p):
            bad.append(f"missing {p}")
            continue
        with open(p) as f:
            idx = json.load(f)
        m = count_bad(d, idx, spec["n"], spec["all_succ"], dry)
        if m:
            bad.append(f"{d}: {m}")
        msgs = set_record_bad(idx, spec, cur)
        bad += [f"{d}: {x}" for x in msgs]
        if not msgs:
            print(f"ok {d} record: constants {idx['constants_hash'][:12]}, argv has the "
                  f"registered elements" + (f", takeover {idx['takeover']}" if spec["takeover"] else ""))
    return bad


def cmd_check(a) -> int:
    bad = []
    seeds = parse_seeds(a.seeds)
    print(f"seeds {seeds}")
    from toy_wm.world.constants import CONSTANTS, WORLD_VERSION, constants_hash
    cur = constants_hash(CONSTANTS)
    print(f"world v{WORLD_VERSION}, constants hash {cur[:12]} (v5's {V5_HASH[:12]})")
    bad += check_set_specs(train_sets(a.data_root), seeds, a.dry_subset, cur)
    for f in needed(FILES, seeds):
        if not os.path.isfile(f):
            bad.append(f"missing {f}")
    import numpy  # noqa: F401
    import torch
    for k in seeds:
        if os.path.isfile(INIT[k]):
            ck = torch.load(INIT[k], map_location="cpu", weights_only=False)
            g = ck.get("grown_from") or {}
            if g.get("step") != INIT_STEP or g.get("rows_after") != INIT_ROWS:
                bad.append(f"{INIT[k]}: grown_from {g} is not stage 1's step {INIT_STEP} grown "
                           f"to {INIT_ROWS} rows")
            elif f"base_s{k}" not in str(g.get("file", "")):
                bad.append(f"{INIT[k]}: grown from {g.get('file')}, not base_s{k}")
            else:
                print(f"ok {INIT[k]} grown from {os.path.basename(os.path.dirname(g['file']))}/"
                      f"{os.path.basename(g['file'])} step {g['step']} to {g['rows_after']} rows")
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
    steps = {"stk40": int(a.steps_stk40), "stk100": int(a.steps_stk100)}
    if min(steps.values()) < 1:
        raise SystemExit(f"step counts must be >= 1: {steps}")
    train_arms = [t for t in TRAIN_ARMS if t[2] in seeds]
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

    # d. trainings: r9p's FT-PED job + the grown init, the v6 sets, the four stack sets, steps
    dev_suite = M.trimmed_suite(DEV_SMALL, a.census_limit, state)
    dr = a.data_root
    f5, f5_after = dry(f"{dr}/corpus_f5")
    n_lanes = len(devs)
    lane_of = {}
    for i, (name, arm, seed) in enumerate(train_arms):
        o = f"{out}/pol/{name}/train"
        extra, after = [], list(f5_after)
        for d in [F5REC, f"{dr}/tko_s{seed}", f"{dr}/rtk_s{seed}", f"{dr}/set_onped",
                  *[f"{dr}/{n}" for n in STACK_SETS]]:
            p, aft = dry(d)
            extra.append(p)
            after += aft
        lane_of[name] = i % n_lanes
        job(f"train_pol_{name}", "d_train",
            [py, "-m", "toy_wm.train.train", "--demos", f"instr:{f5}",
             "--train-only-demos", ",".join(f"instr:{p}" for p in extra),
             "--init-ckpt", INIT[seed], "--steps", steps[arm],
             "--batch", "64", "--seed", seed, "--lr", "5e-5", "--device", "{dev}", "--out", o,
             "--dev-suite", dev_suite, "--val-episodes", "20", "--warmup", "500",
             "--horizon", "16", "--cotrain-ground", "16"],
            f"{o}/{ckpt_name(steps[arm])}", o, f"pin:{lane_of[name]}", sorted(set(after)))
    # e. censuses: 6 arms x 15 (r9p's ten + five on the stack suite)
    heldout = M.trimmed_suite(HELDOUT, a.census_limit, state)
    recovery = M.trimmed_suite(RECOVERY, a.census_limit, state)
    stacks = M.trimmed_suite(STACK_SUITE, a.census_limit, state)
    cflags = {"heldout": [heldout, []], "nearmiss": [recovery, []],
              "disturbed": [heldout, M.DISTURB],
              **{f"arr_{k}": [heldout, ["--arrange", k]] for k in KINDS},
              "stack": [stacks, []], "stack_dist": [stacks, M.DISTURB],
              **{f"stack_arr_{k}": [stacks, ["--arrange", k]] for k in STACK_KINDS}}
    if set(cflags) != set(CENSUSES):
        raise SystemExit(f"census table {sorted(cflags)} is not {sorted(CENSUSES)}")
    for name, arm, _ in train_arms:
        ck = f"{out}/pol/{name}/train/{ckpt_name(steps[arm])}"
        for c in CENSUSES:
            o = f"{out}/census/{name}/{c}"
            suite, fl = cflags[c]
            job(f"census_{name}_{c}", "e_census",
                [py, "-m", "toy_wm.data.collect", "--mode", "suite", "--suite", suite,
                 "--policy", f"ckpt:{ck}", "--device", "{dev}", "--action-noise", "0.0",
                 "--out", o, *fl], f"{o}/index.json", o, "any", [f"train_pol_{name}"])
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
    print(f"seeds: {','.join(map(str, parse_seeds(a.seeds)))}; steps: stk40 {a.steps_stk40}, "
          f"stk100 {a.steps_stk100}; cards: {a.gpus} x {a.lanes} lanes = {len(devs)} logical cards")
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
                if x == "--policy" and not part.startswith("ckpt:"):
                    continue                     # a teacher or play policy names no file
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
                    n, nz = set_counts(p)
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
    c.add_argument("--data-root", required=True, help="holds the v6 training sets (runs/r9t)")
    c.add_argument("--dry-subset", type=int, required=True, help="0 = real run")
    pl = sub.add_parser("plan")
    for f in ("--py", "--out", "--state", "--steps-stk40", "--steps-stk100", "--census-limit",
              "--data-root", "--plan-out"):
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
