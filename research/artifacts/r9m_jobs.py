"""R9 amendment #28 (phase 1) box session: job plan, preflight, a device-slot queue,
corpus D's size check and the manifest. Driven by research/artifacts/r9m_chain.sh.

  check     inputs exist with their expected episode counts, free disk, imports, devices
  plan      write the job list (every command of the session, with dependencies)
  preflight diff every planned command's flags against its CLI's --help (required args
            present, no unknown flag, choice values legal)
  corpus    corpus D's frames and GB; applies #28's fallback (cov halved) above --max-gb
  run       the queue: jobs start when their dependencies are done and a slot is free
  manifest  sha256 of every checkpoint and JSON under the output root
  verify    (on the VM, after the pull) the pulled files against that manifest

Devices are LOGICAL CARDS 0..7, each mapped to a device string (`cuda:3`, or `cpu` for the
dry run), so a card's bookkeeping does not depend on the string. Card roles (#28): 0 slots
seed 0, 1 slots seed 1, 2 step_wide seed 0, 3-5 FT-CALM seeds 0-2, 6 FT-ALL seed 0, 7
censuses from the start. A training job holds its card alone; every other GPU job takes
slots on any card whose training is finished (or that never had one). Host jobs (CPU
collection, set building) run in a separate pool.

Queue rules (RUNBOOK chain rules): a job whose `done` file exists is skipped; a job whose
`out` exists without `done` is a partial run and is deleted and re-run, but only under the
roots given by --own (anything else is refused as partial); a job whose dependency failed
is BLOCKED and never started (no stage runs on missing inputs); status lines are appended
to the status file; the final line of the queue is R9M_QUEUE_DONE or R9M_QUEUE_FAILED
<names>. SIGTERM / SIGINT to the queue terminate its children by PID and fail the queue."""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

KINDS = ("wall", "top", "under", "occupied")
P4, R9 = "runs/r8p4", "runs/r9"
CORPUS_1C = [f"{P4}/corpus_f5@1500", f"{R9}/cov", f"{P4}/corpus_f5rec", f"{P4}/tko_s0",
             f"{P4}/rtk_s0", f"{R9}/play_a", f"{R9}/play_b"]          # step 1c's PLAY arm (#5)
COV_FULL, COV_HALF = f"{R9}/cov", f"{R9}/cov@750"                    # #28's fallback
CALM = [f"{R9}/arr/{k}_calm" for k in KINDS]
DIST_SETS = ("wall_dist", "top_dist", "under_dist", "occupied_dist", "plain_dist")
DIST_KEYS = {s: "wall_leak_ids,untouched_success_ids" for s in DIST_SETS[:4]}
DIST_KEYS["plain_dist"] = "wall_leak_ids"     # the pushing teacher never holds the object (#24)
GATES = "research/artifacts/r9k_gates.json"
E_SETS_1C = f"teach:{R9}/e_teach,pol:{P4}/wide/take_s0/heldout_f5,pert:{P4}/wide/take_s0/pert_f5_both"
E_PLAY = f"play:{R9}/e_play"
E_BRANCH = f"{R9}/e_branch"
HELDOUT, RECOVERY = "suites/suite_f5_heldout_v1.json", "suites/suite_f5_recovery_v1.json"
DEV_SMALL = "suites/suite_f5_dev_small_v1.json"
DISTURB = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60",
           "--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
           "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
PLAY_SHAKE = ["--shake-count", "2", "--shake-speed", "16", "--shake-window", "150"]  # play_a's
WM_ARMS = (("slots_s0", "slots", 0, 0), ("slots_s1", "slots", 1, 1), ("step_wide_s0", "step_wide", 0, 2))
POL_ARMS = (("ft_calm_s0", 0, False, 3), ("ft_calm_s1", 1, False, 4), ("ft_calm_s2", 2, False, 5),
            ("ft_all_s0", 0, True, 6))
CONTROLS = ("p4_take_s0", "p4_take_s1", "p4_take_s2")
CENSUSES = ("heldout", "nearmiss", "disturbed", "arr_wall", "arr_top", "arr_under", "arr_occupied")
CENSUS_CARD = 7
QUEUE_TAG = "R9M_QUEUE"   # sentinel prefix of the queue's last line; r9p_jobs.py sets its own

# input dirs and their episode counts (verified on the VM 2026-11-19)
EXPECTED = {f"{P4}/corpus_f5": 3000, f"{P4}/corpus_f5rec": 600,
            **{f"{P4}/{p}_s{k}": 600 for p in ("tko", "rtk") for k in (0, 1, 2)},
            f"{R9}/cov": 1500, f"{R9}/play_a": 1000, f"{R9}/play_b": 600,
            f"{R9}/arr/wall_calm": 300, f"{R9}/arr/top_calm": 200, f"{R9}/arr/under_calm": 200,
            f"{R9}/arr/occupied_calm": 200, f"{R9}/arr/wall_dist": 300, f"{R9}/arr/top_dist": 200,
            f"{R9}/arr/under_dist": 200, f"{R9}/arr/occupied_dist": 200,
            f"{R9}/arr/plain_dist": 600,
            f"{R9}/arr0/s0_wall": 606, f"{R9}/arr0/s0_top": 1080, f"{R9}/arr0/s0_under": 1080,
            f"{R9}/arr0/s0_occupied": 785,
            f"{R9}/e_teach": 1080, f"{R9}/e_play": 300,
            f"{P4}/wide/take_s0/heldout_f5": 1080, f"{P4}/wide/take_s0/pert_f5_both": 1080}
ARR_USE_SUCCESSES = {"wall_dist": 294, "top_dist": 166, "under_dist": 169,
                     "occupied_dist": 180, "plain_dist": 581}            # #24's usable counts
FILES = [GATES, HELDOUT, RECOVERY, DEV_SMALL, f"{E_BRANCH}/branch.json",
         *[f"{P4}/wide/base_s{k}/ckpt_274000.pt" for k in (0, 1, 2)],
         *[f"{P4}/wide/take_s{k}/train/ckpt_040000.pt" for k in (0, 1, 2)]]


def stamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def n_episodes(d: str) -> int:
    with open(os.path.join(d, "index.json")) as f:
        return len(json.load(f)["episodes"])


# ---------------------------------------------------------------- check
def cmd_check(a) -> int:
    bad = []
    for d, n in EXPECTED.items():
        if not os.path.isfile(os.path.join(d, "index.json")):
            bad.append(f"missing {d}/index.json")
            continue
        got = n_episodes(d)
        nz = sum(1 for f in os.listdir(d) if f.endswith(".npz"))
        if got != n or nz != n:
            bad.append(f"{d}: {got} index rows, {nz} .npz files, expected {n}")
        else:
            print(f"ok {d} {n}")
    for f in FILES:
        if not os.path.isfile(f):
            bad.append(f"missing {f}")
    for s in DIST_SETS:          # arr_use: built by the queue if absent; checked if present
        d = os.path.join(a.arr_use, s)
        if os.path.isfile(os.path.join(d, "index.json")):
            with open(os.path.join(d, "index.json")) as f:
                succ = json.load(f)["counts"]["successes"]
            if succ != ARR_USE_SUCCESSES[s]:
                bad.append(f"{d}: {succ} successes, #24 says {ARR_USE_SUCCESSES[s]}")
            else:
                print(f"ok {d} {succ} successes")
    st = shutil.disk_usage(".")
    free_gb = st.free / 1e9
    print(f"free disk {free_gb:.1f} GB (need {a.min_free_gb})")
    if free_gb < a.min_free_gb:
        bad.append(f"free disk {free_gb:.1f} GB < {a.min_free_gb}")
    import numpy  # noqa: F401
    import torch
    import toy_wm.data.collect  # noqa: F401
    import toy_wm.train.train  # noqa: F401
    import toy_wm.wm.evaluate  # noqa: F401
    import toy_wm.wm.train  # noqa: F401
    devs = a.devices.split(",")
    cuda = sorted({int(d.split(":")[1]) for d in devs if d.startswith("cuda:")})
    print(f"torch {torch.__version__} cuda available {torch.cuda.is_available()} "
          f"count {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
    if cuda and (not torch.cuda.is_available() or torch.cuda.device_count() <= max(cuda)):
        bad.append(f"devices {devs} need cuda:{max(cuda)}")
    for d in devs:
        if not (d == "cpu" or re.fullmatch(r"cuda:\d+", d)):
            bad.append(f"bad device {d!r}")
    if len(devs) != 8:
        bad.append(f"need 8 logical cards, got {len(devs)}")
    for b in bad:
        print("CHECK_FAIL", b)
    print("CHECK_OK" if not bad else f"CHECK_FAILED {len(bad)}")
    return 0 if not bad else 1


# ---------------------------------------------------------------- corpus D
def spec_frames(spec: str) -> tuple:
    d, n = (spec.rsplit("@", 1)[0], int(spec.rsplit("@", 1)[1])) if "@" in spec else (spec, None)
    with open(os.path.join(d, "index.json")) as f:
        rows = json.load(f)["episodes"]
    if n is not None:
        if len(rows) < n:
            raise SystemExit(f"{spec}: {len(rows)} episodes, fewer than {n}")
        rows = rows[:n]
    return len(rows), sum(r["T"] + 1 for r in rows)     # frames = T + 1 per episode


def cmd_corpus(a) -> int:
    specs = a.spec.split(",")
    bpf = 49268     # bytes per frame on the card, toy_wm/wm/dataset.py report (step 1c)

    def size(ss):
        rows = [(s, *spec_frames(s)) for s in ss]
        return rows, sum(r[1] for r in rows), sum(r[2] for r in rows)
    rows, eps, frames = size(specs)
    gb = frames * bpf / 1e9
    fallback = gb > a.max_gb
    print(f"corpus D: {len(specs)} corpora, {eps} episodes, {frames} frames, {gb:.2f} GB "
          f"(limit {a.max_gb} GB)")
    for s, e, f in rows:
        print(f"  {s}: {e} episodes, {f} frames")
    used = specs
    if fallback:
        if COV_FULL not in specs:
            raise SystemExit(f"over {a.max_gb} GB and {COV_FULL} is not in the spec")
        used = [COV_HALF if s == COV_FULL else s for s in specs]
        rows, eps, frames = size(used)
        gb = frames * bpf / 1e9
        print(f"FALLBACK (#28): cov halved -> {eps} episodes, {frames} frames, {gb:.2f} GB")
        if gb > a.max_gb:
            raise SystemExit(f"still {gb:.2f} GB > {a.max_gb} after the fallback")
    train_specs = used
    if a.cap > 0:      # dry run only: every corpus capped to its first `cap` episodes
        train_specs = [s.rsplit("@", 1)[0] + f"@{min(a.cap, spec_frames(s)[0])}" for s in used]
        print(f"DRY CAP: every corpus capped to {a.cap} episodes for training")
    rec = {"specs_of_record": specs, "fallback_applied": fallback, "specs_used": used,
           "train_specs": train_specs, "episodes": eps, "frames": frames, "gb": round(gb, 3),
           "bytes_per_frame": bpf, "max_gb": a.max_gb, "dry_cap": a.cap,
           "per_corpus": [{"spec": s, "episodes": e, "frames": f} for s, e, f in rows]}
    with open(a.out + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    with open(a.spec_out, "w") as f:
        f.write(",".join(train_specs) + "\n")
    os.replace(a.out + ".tmp", a.out)      # the done file is written last
    return 0


# ---------------------------------------------------------------- plan
def trimmed_suite(src: str, n: str, state: str) -> str:
    if n == "all":
        return src
    with open(src) as f:
        s = json.load(f)
    s["scenes"] = s["scenes"][: int(n)]
    os.makedirs(os.path.join(state, "suites"), exist_ok=True)
    out = os.path.join(state, "suites", f"{os.path.basename(src)[:-5]}_first{n}.json")
    with open(out, "w") as f:
        json.dump(s, f)
    return out


def cmd_plan(a) -> int:
    py, out, state, au = a.py, a.out, a.state, a.arr_use
    devs = a.devices.split(",")
    if len(devs) != 8:
        raise SystemExit(f"need 8 logical cards, got {devs}")
    jobs = []

    def job(name, stage, cmd, done, outp, res, after=(), weight=1, pace=None):
        jobs.append({"name": name, "stage": stage, "cmd": [str(c) for c in cmd], "done": done,
                     "out": outp, "res": res, "after": list(after), "weight": weight,
                     "pace": pace})

    # dry run only: small first-N copies of the data inputs that trainings load whole
    dmap = {}

    def dry(path, after=()):
        if a.dry_subset <= 0:
            return path, list(after)
        if path not in dmap:
            tail = "_".join(os.path.normpath(path).split(os.sep)[-2:])
            name = "dry_in_" + re.sub(r"[^A-Za-z0-9]+", "_", tail).strip("_")
            dst = f"{state}/dry_inputs/{name[7:]}"
            job(name, "c_inputs", [py, "scripts/filter_episodes.py", "--src", path, "--first",
                                    a.dry_subset, "--out", dst], f"{dst}/index.json", dst,
                "host", after)
            dmap[path] = (dst, [name])
        return dmap[path]

    # b. arranged play for corpus D (host CPU, one thread each)
    for k in KINDS:
        o = f"{out}/play_arr_{k}"
        job(f"collect_play_{k}", "b_collect",
            [py, "-m", "toy_wm.data.collect", "--mode", "demos", "--task", "commanded",
             "--bands", "trained", "--policy", "play:v1", "--action-noise", "0.0",
             "--episodes", a.play_eps, "--seed-namespace", f"demos/r9/play_arr_{k}",
             *PLAY_SHAKE, "--arrange", k, "--out", o], f"{o}/index.json", o, "host")
    # c. arr_use (the five disturbed sets less the listed episodes), E-arr, corpus D
    for s in DIST_SETS:
        o = f"{au}/{s}"
        job(f"arr_use_{s}", "c_inputs",
            [py, "scripts/filter_episodes.py", "--src", f"{R9}/arr/{s}", "--exclude-from", GATES,
             "--keys", DIST_KEYS[s], "--out", o], f"{o}/index.json", o, "host")
    earr = f"{out}/e_arr"
    job("e_arr", "c_inputs",
        [py, "scripts/filter_episodes.py", "--src", ",".join(f"{R9}/arr0/s0_{k}" for k in KINDS),
         "--first", a.earr_n, "--out", earr], f"{earr}/index.json", earr, "host")
    spec_full = CORPUS_1C + CALM + [f"{out}/play_arr_{k}" for k in KINDS]
    cj, cs = f"{state}/corpus_d.json", f"{state}/corpus_d.spec"
    job("corpus_d", "c_inputs",
        [py, "research/artifacts/r9m_jobs.py", "corpus", "--spec", ",".join(spec_full),
         "--max-gb", a.max_gb, "--cap", a.dry_subset, "--out", cj, "--spec-out", cs],
        cj, cj, "host", [f"collect_play_{k}" for k in KINDS])
    # d. trainings, one per card
    for arm, var, seed, card in WM_ARMS:
        o = f"{out}/wm/{arm}"
        job(f"train_wm_{arm}", "d_train",
            [py, "-m", "toy_wm.wm.train", "--variant", var, "--demos", "{cat:%s}" % cs,
             "--steps", a.wm_steps, "--batch", a.wm_batch, "--seed", seed, "--lr", "1e-4",
             "--warmup", "500", "--device", "{dev}", "--compile", a.compile, "--tf32", a.tf32,
             "--out", o, "--log-every", a.wm_log_every],
            f"{o}/train_done.json", o, f"pin:{card}", ["corpus_d"],
            pace={"log": f"{o}/train_log.jsonl", "steps": int(a.wm_steps),
                  "max_h": a.pace_max_h, "field": "steps_per_s"})
    dev_suite = trimmed_suite(DEV_SMALL, a.census_limit, state)
    f5, f5_after = dry(f"{P4}/corpus_f5")
    for arm, seed, add_all, card in POL_ARMS:
        o = f"{out}/pol/{arm}/train"
        extra, after = [], list(f5_after)
        for d in [f"{P4}/corpus_f5rec", f"{P4}/tko_s{seed}", f"{P4}/rtk_s{seed}", *CALM]:
            p, aft = dry(d)
            extra.append(p)
            after += aft
        if add_all:
            for s in DIST_SETS:
                p, aft = dry(f"{au}/{s}", [f"arr_use_{s}"])
                extra.append(p)
                after += aft + [f"arr_use_{s}"]
        job(f"train_pol_{arm}", "d_train",
            [py, "-m", "toy_wm.train.train", "--demos", f"instr:{f5}",
             "--train-only-demos", ",".join(f"instr:{p}" for p in extra),
             "--init-ckpt", f"{P4}/wide/base_s{seed}/ckpt_274000.pt", "--steps", a.pol_steps,
             "--batch", "64", "--seed", seed, "--lr", "5e-5", "--device", "{dev}", "--out", o,
             "--dev-suite", dev_suite, "--val-episodes", "20", "--warmup", "500",
             "--horizon", "16", "--cotrain-ground", "16"],
            f"{o}/ckpt_{int(a.pol_steps):06d}.pt", o, f"pin:{card}", sorted(set(after)))
    # e. censuses: 7 arms x 7 censuses (controls first: they can start at once on card 7)
    heldout = trimmed_suite(HELDOUT, a.census_limit, state)
    recovery = trimmed_suite(RECOVERY, a.census_limit, state)
    cflags = {"heldout": [heldout, []], "nearmiss": [recovery, []],
              "disturbed": [heldout, DISTURB],
              **{f"arr_{k}": [heldout, ["--arrange", k]] for k in KINDS}}
    arms = [(c, f"{P4}/wide/take_s{c[-1]}/train/ckpt_040000.pt", []) for c in CONTROLS] + \
        [(arm, f"{out}/pol/{arm}/train/ckpt_{int(a.pol_steps):06d}.pt", [f"train_pol_{arm}"])
         for arm, _, _, _ in POL_ARMS]
    for arm, ck, after in arms:
        for c in CENSUSES:
            o = f"{out}/census/{arm}/{c}"
            suite, fl = cflags[c]
            job(f"census_{arm}_{c}", "e_census",
                [py, "-m", "toy_wm.data.collect", "--mode", "suite", "--suite", suite,
                 "--policy", f"ckpt:{ck}", "--device", "{dev}", "--action-noise", "0.0",
                 "--out", o, *fl], f"{o}/index.json", o, "any", after)
    # f. world-model evaluations: step 1c's two set lists verbatim, plus the display set
    #    (E-pol and E-arr, pooled by #28's DISPLAYABLE)
    for arm, _, _, _ in WM_ARMS:
        o = f"{out}/wm/{arm}"
        for sub, sets in (("eval", E_SETS_1C), ("eval_play", E_PLAY),
                          ("eval_disp", f"pol:{P4}/wide/take_s0/heldout_f5,arr:{earr}")):
            job(f"{sub}_{arm}", "f_wm_eval",
                [py, "-m", "toy_wm.wm.evaluate", "--ckpt", f"{o}/ckpt.pt", "--sets", sets,
                 "--branch", E_BRANCH, "--device", "{dev}", "--batch", "256",
                 "--max-episodes-per-set", a.wm_eval_max, "--out", f"{o}/{sub}"],
                f"{o}/{sub}/eval.json", f"{o}/{sub}", "any",
                [f"train_wm_{arm}"] + (["e_arr"] if sub == "eval_disp" else []),
                weight=a.eval_weight)
    # g. chooser, a measurement (#27, #28): K = 8, 8-step score; no chooser = K = 1
    n_sc = 1080 if a.chooser_limit == "all" else int(a.chooser_limit)
    parts = int(a.chooser_parts)
    bounds = [(n_sc * i // parts, n_sc * (i + 1) // parts) for i in range(parts)]
    wm_ck = f"{out}/wm/slots_s0/ckpt.pt"
    for setname, arrange, disturb in (("dist", "none", "on"), ("top", "top", "off")):
        for fc, k, spec, after in (("wm_slots_s0", 8, f"wm:{wm_ck}", ["train_wm_slots_s0"]),
                                   ("sim", 8, "sim", []), ("k1", 1, "sim", [])):
            for i, (lo, hi) in enumerate(bounds):
                if hi <= lo:
                    continue
                o = f"{out}/chooser/{setname}_{fc}/p{i}"
                job(f"chooser_{setname}_{fc}_p{i}", "g_chooser",
                    [py, "research/artifacts/r9h_chooser.py", "run", "--k", k, "--device", "{dev}",
                     "--threads", "1", "--start", lo, "--limit", hi - lo, "--forecast", spec,
                     "--horizon", "8", "--suite", HELDOUT, "--arrange", arrange, "--disturb", disturb,
                     "--policy", f"{P4}/wide/take_s0/train/ckpt_040000.pt", "--debug", "0",
                     "--out", o], f"{o}/chooser.json", o, "any", after)
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate job names")
    for j in jobs:
        for d in j["after"]:
            if d not in names:
                raise SystemExit(f"{j['name']}: unknown dependency {d}")
    with open(a.plan_out, "w") as f:
        json.dump({"devices": devs, "jobs": jobs}, f, indent=1)
    by = {}
    for j in jobs:
        by[j["stage"]] = by.get(j["stage"], 0) + 1
    print(f"plan: {len(jobs)} jobs {dict(sorted(by.items()))} -> {a.plan_out}")
    return 0


# ---------------------------------------------------------------- preflight
def _strip_brackets(s: str) -> str:
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"\[[^\[\]]*\]", " ", s)
    return s


def cli_key(cmd: list) -> tuple:
    if cmd[1] == "-m":
        return tuple(cmd[:3]), 3
    if len(cmd) > 2 and not cmd[2].startswith("-"):
        return tuple(cmd[:3]), 3      # script + subcommand
    return tuple(cmd[:2]), 2


def help_spec(key: tuple) -> dict:
    r = subprocess.run([*key, "--help"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(key)} --help failed:\n{r.stderr[-2000:]}")
    txt = r.stdout
    usage = txt.split("\n\n")[0]
    req = re.findall(r"(--[A-Za-z0-9-]+)", _strip_brackets(usage))
    allf = set(re.findall(r"(--[A-Za-z0-9-]+)", txt))
    choices = {f: {x.strip() for x in c.split(",")}
               for f, c in re.findall(r"(--[A-Za-z0-9-]+)\s+\{([^}]*)\}", usage)}
    return {"required": set(req) - {"--help"}, "all": allf, "choices": choices}


def cmd_preflight(a) -> int:
    with open(a.plan) as f:
        jobs = json.load(f)["jobs"]
    specs, bad = {}, []
    for j in jobs:
        key, n0 = cli_key(j["cmd"])
        if key not in specs:
            specs[key] = help_spec(key)
            print(f"{' '.join(key[1:])}: required {sorted(specs[key]['required'])}")
        sp = specs[key]
        args = j["cmd"][n0:]
        flags = [x for x in args if x.startswith("--")]
        for f in sp["required"] - set(flags):
            bad.append(f"{j['name']}: missing required {f}")
        for f in set(flags) - sp["all"]:
            bad.append(f"{j['name']}: unknown flag {f}")
        for i, x in enumerate(args[:-1]):
            if x in sp["choices"] and args[i + 1] not in sp["choices"][x] and "{" not in args[i + 1]:
                bad.append(f"{j['name']}: {x} {args[i + 1]} not in {sorted(sp['choices'][x])}")
    for b in bad:
        print("PREFLIGHT_FAIL", b)
    print("PREFLIGHT_OK" if not bad else f"PREFLIGHT_FAILED {len(bad)}")
    return 0 if not bad else 1


# ---------------------------------------------------------------- run (the queue)
def _under(path: str, roots: list) -> bool:
    p = os.path.realpath(path)
    return any(p == r or p.startswith(r + os.sep) for r in roots)


def _resolve(tok: str, dev: str) -> str:
    tok = tok.replace("{dev}", dev)
    m = re.fullmatch(r"\{cat:(.+)\}", tok)
    if m:
        with open(m.group(1)) as f:
            return f.read().strip()
    return tok


def _pace_hours(p: dict) -> float:
    """Projected hours of a training from its SECOND logged window's steps/s (the first
    window carries torch.compile's warm-up), or -1 while there is no second row."""
    if not os.path.isfile(p["log"]):
        return -1.0
    rows = []
    with open(p["log"]) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("step", 0) > 0 and r.get(p["field"], 0) > 0:
                rows.append(r)
    if len(rows) < 2:
        return -1.0
    return p["steps"] / float(rows[1][p["field"]]) / 3600


def cmd_run(a) -> int:
    with open(a.plan) as f:
        plan = json.load(f)
    devs, jobs = plan["devices"], plan["jobs"]
    own = [os.path.realpath(r) for r in a.own.split(",")]
    os.makedirs(a.logs, exist_ok=True)
    stf = open(a.status, "a")

    def say(msg):
        stf.write(f"{msg} {stamp()}\n")
        stf.flush()

    by = {j["name"]: j for j in jobs}
    for j in jobs:
        j["weight"] = min(int(j["weight"]), a.card_slots)
    state = {}          # name -> pending | running | done | failed | blocked
    for j in jobs:
        state[j["name"]] = "done" if os.path.exists(j["done"]) else "pending"
        if state[j["name"]] == "done":
            say(f"SKIP {j['name']}")
    running = {}        # name -> (Popen, fh, card or None, t0)
    stages = sorted({j["stage"] for j in jobs})
    stage_said = set()
    for s in stages:
        if all(state[j["name"]] == "done" for j in jobs if j["stage"] == s):
            stage_said.add(s)
    killed = {"sig": None}

    def on_signal(signum, _frame):
        killed["sig"] = signum
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def card_use(c):
        return sum(by[n]["weight"] for n, (_, _, cc, _) in running.items() if cc == c)

    def reserved(c):     # a training is pending or running on card c
        return any(j["res"] == f"pin:{c}" and state[j["name"]] in ("pending", "running")
                   for j in jobs)

    def launch(j, card):
        dev = devs[card] if card is not None else "cpu"
        cmd = [_resolve(t, dev) for t in j["cmd"]]
        if os.path.exists(j["out"]):
            if not _under(j["out"], own):
                say(f"FAIL {j['name']} partial output outside the owned roots: {j['out']}")
                state[j["name"]] = "failed"
                return
            shutil.rmtree(j["out"]) if os.path.isdir(j["out"]) else os.remove(j["out"])
            say(f"RERUN {j['name']} (partial output removed)")
        for p in (j["out"] + ".partial",):
            if os.path.isdir(p) and _under(p, own):
                shutil.rmtree(p)
        fh = open(os.path.join(a.logs, f"{j['name']}.log"), "w")
        fh.write(f"# {stamp()} card={card} dev={dev}\n# {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=a.root)
        running[j["name"]] = (proc, fh, card, time.time())
        state[j["name"]] = "running"
        say(f"START {j['name']} pid={proc.pid} card={card} dev={dev}")

    try:
        while True:
            if killed["sig"] is not None:
                for n, (proc, fh, _, _) in running.items():
                    proc.terminate()
                for n, (proc, fh, _, _) in running.items():
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    fh.close()
                    state[n] = "failed"
                say(f"{QUEUE_TAG}_FAILED killed by signal {killed['sig']}")
                return 1
            # finished jobs
            for n in list(running):
                proc, fh, card, t0 = running[n]
                rc = proc.poll()
                if rc is None:
                    p = by[n]["pace"]
                    if p and p.get("max_h") and p.get("checked") is None:
                        h = _pace_hours(p)
                        if h >= 0:
                            p["checked"] = h
                            say(f"PACE {n} projected_hours={h:.2f} max={p['max_h']}")
                            if h > float(p["max_h"]):
                                proc.kill()
                                say(f"KILL {n} slow (projected {h:.2f} h > {p['max_h']})")
                    continue
                fh.close()
                del running[n]
                mins = (time.time() - t0) / 60
                if rc == 0 and os.path.exists(by[n]["done"]):
                    state[n] = "done"
                    say(f"FINISH {n} {mins:.1f} min")
                else:
                    state[n] = "failed"
                    say(f"FAIL {n} rc={rc} done_present={os.path.exists(by[n]['done'])} "
                        f"{mins:.1f} min (log {a.logs}/{n}.log)")
            # blocked
            changed = True
            while changed:
                changed = False
                for j in jobs:
                    if state[j["name"]] == "pending" and \
                            any(state[d] in ("failed", "blocked") for d in j["after"]):
                        state[j["name"]] = "blocked"
                        bad = [d for d in j["after"] if state[d] in ("failed", "blocked")]
                        say(f"BLOCKED {j['name']} (needs {','.join(bad)})")
                        changed = True
            for s in stages:
                if s not in stage_said and all(state[j["name"]] in ("done", "failed", "blocked")
                                               for j in jobs if j["stage"] == s):
                    nd = sum(state[j["name"]] == "done" for j in jobs if j["stage"] == s)
                    nt = sum(1 for j in jobs if j["stage"] == s)
                    say(f"STAGE {s} {'done' if nd == nt else 'ended'} {nd}/{nt}")
                    stage_said.add(s)
            # launch
            for j in jobs:
                if state[j["name"]] != "pending" or any(state[d] != "done" for d in j["after"]):
                    continue
                if len(running) >= a.max_procs:
                    break
                n_host = sum(1 for n in running if by[n]["res"] == "host")
                n_any = sum(1 for n in running if by[n]["res"] == "any")
                if j["res"] == "host":
                    if n_host < a.host_slots:
                        launch(j, None)
                elif j["res"].startswith("pin:"):
                    c = int(j["res"][4:])
                    if card_use(c) == 0:
                        launch(j, c)
                elif n_any < a.max_any:
                    free = [(a.card_slots - card_use(c), c) for c in range(len(devs))
                            if not reserved(c) and a.card_slots - card_use(c) >= j["weight"]]
                    if free:
                        launch(j, max(free)[1])
            pend = [n for n, s in state.items() if s == "pending"]
            with open(a.progress + ".tmp", "w") as f:
                cnt = {s: sum(1 for v in state.values() if v == s)
                       for s in ("done", "running", "pending", "failed", "blocked")}
                f.write(f"{stamp()} " + " ".join(f"{k}={v}" for k, v in cnt.items()) + "\n")
                for n, (_, _, card, t0) in sorted(running.items()):
                    f.write(f"  running {n} card={card} {(time.time() - t0) / 60:.1f} min\n")
            os.replace(a.progress + ".tmp", a.progress)
            if not running and not pend:
                break
            if not running and pend:
                say(f"{QUEUE_TAG}_FAILED stuck: nothing runs and {len(pend)} jobs cannot start "
                    f"(e.g. {pend[0]})")
                return 1
            time.sleep(a.poll_s)
    except BaseException as e:
        say(f"{QUEUE_TAG}_FAILED runner aborted ({type(e).__name__}: {e})")
        for proc, fh, _, _ in running.values():
            proc.terminate()
        raise
    bad = [n for n, s in state.items() if s in ("failed", "blocked")]
    if bad:
        say(f"{QUEUE_TAG}_FAILED {len(bad)} jobs: {','.join(bad)}")
        return 1
    say(f"{QUEUE_TAG}_DONE")
    return 0


# ---------------------------------------------------------------- manifest
def cmd_manifest(a) -> int:
    rows = {}
    for root in a.roots.split(","):
        for dp, _, fs in os.walk(root):
            for fn in sorted(fs):
                if fn.endswith((".pt", ".json")) and fn != "MANIFEST.json":
                    p = os.path.join(dp, fn)
                    h = hashlib.sha256()
                    with open(p, "rb") as f:
                        for b in iter(lambda: f.read(1 << 20), b""):
                            h.update(b)
                    rows[p] = {"sha256": h.hexdigest(), "bytes": os.path.getsize(p)}
    with open(a.out, "w") as f:
        json.dump({"written": stamp(), "n_files": len(rows), "files": rows}, f, indent=1)
    print(f"manifest: {len(rows)} files -> {a.out}")
    return 0


def cmd_verify(a) -> int:
    """Local check of a pulled tree against the box's manifest. --map OLD=NEW rewrites a path
    prefix (e.g. runs/r9/arr_use=runs/r9m/arr_use_box); a manifest path under a --skip prefix is
    not checked."""
    with open(a.manifest) as f:
        rows = json.load(f)["files"]
    maps = [m.split("=", 1) for m in a.map.split(",") if m]
    skip = [s for s in a.skip.split(",") if s]
    ok, bad, skipped = 0, [], 0
    for p, r in rows.items():
        if any(p.startswith(s) for s in skip):
            skipped += 1
            continue
        q = p
        for old, new in maps:
            if q.startswith(old):
                q = new + q[len(old):]
        if not os.path.isfile(q):
            bad.append(f"missing {q}")
            continue
        h = hashlib.sha256()
        with open(q, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        if h.hexdigest() != r["sha256"]:
            bad.append(f"sha256 differs {q}")
        else:
            ok += 1
    for b in bad[:50]:
        print(b)
    print(f"verified {ok}/{len(rows) - skipped} files ({skipped} skipped, {len(bad)} bad)")
    return 0 if not bad else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--devices", required=True)
    c.add_argument("--arr-use", required=True)
    c.add_argument("--min-free-gb", type=float, required=True)
    q = sub.add_parser("corpus")
    q.add_argument("--spec", required=True)
    q.add_argument("--max-gb", type=float, required=True)
    q.add_argument("--cap", type=int, required=True, help="dry run: cap every corpus (0 = off)")
    q.add_argument("--out", required=True)
    q.add_argument("--spec-out", required=True)
    pl = sub.add_parser("plan")
    for f in ("--py", "--out", "--state", "--arr-use", "--devices", "--wm-steps", "--wm-batch",
              "--wm-log-every", "--pol-steps", "--census-limit", "--chooser-limit",
              "--chooser-parts", "--play-eps", "--earr-n", "--compile", "--tf32",
              "--wm-eval-max", "--max-gb", "--plan-out"):
        pl.add_argument(f, required=True)
    pl.add_argument("--pace-max-h", type=float, required=True)
    pl.add_argument("--dry-subset", type=int, required=True, help="0 = real run")
    pl.add_argument("--eval-weight", type=int, required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--plan", required=True)
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--root", required=True)
    r.add_argument("--own", required=True, help="comma list of roots whose partial outputs may be removed")
    r.add_argument("--logs", required=True)
    r.add_argument("--status", required=True)
    r.add_argument("--progress", required=True)
    r.add_argument("--card-slots", type=int, required=True)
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
    return {"verify": cmd_verify, "check": cmd_check, "corpus": cmd_corpus, "plan": cmd_plan, "preflight": cmd_preflight,
            "run": cmd_run, "manifest": cmd_manifest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
