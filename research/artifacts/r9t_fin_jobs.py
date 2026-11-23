"""R9 amendment #44 box session, chain C: the reads that need the adopted arm. Driven by
research/artifacts/r9t_fin_chain.sh; read by research/artifacts/r9t_read2.py.

  (1) language evaluation, three seeds: R8 Phase 4's `lang_eval` (r8_p4_jobs.py) twice per
      seed: the EXISTING strata (every #44 knob at 0: --n-stack-* 0) on the adopted arm's
      held-out and near-miss censuses of seeds 0-2 plus lang/test_f5x2 (comparable with #43),
      and the NEW strata (--n-grounding/done/question/whatnow 0) on the adopted arm's stack
      censuses of seeds 0-2 plus lang/test_stack_x2, with the grammar note's EVALUATE values;
  (2) the whole system of #40 (r9r_sys.sh's command: toy_wm.lang.system, sys2 = trained
      phrasings, sys2h = unfamiliar), language seeds 0-2, policy <ARM>_s0, suites f5_heldout,
      f5_recovery, f5x2_heldout (sys2 only, as R8) and the stack suite (both); the
      instruction-id references are session 1's censuses of <ARM>_s0;
  (3) the switch of #38 (#30's test: r9h_chooser.py, K = 8, 8-step score): policies <ARM>_s0..2,
      arms k1 (no chooser), wm (the learned chooser, predictor WM), sim (simulator), sets dist
      (held-out suite, disturbed), top (held-out suite, stacked starts) and the new row
      stackdist (the stack suite, disturbed), each split into --chooser-parts scene ranges;
  (4) the predictor's display read of #41 (moved here from chain B: it needs the arm):
      E-arr = the first 200 episodes of each of <ARM>_s0's arr_{wall,top,under,occupied}
      censuses (filter_episodes --first, as #41), then toy_wm.wm.evaluate with #28's display
      arguments on pol: <ARM>_s0's held-out census, arr: E-arr, stack: <ARM>_s0's stack census,
      for both predictor seeds under --wm-root.
Outputs under <out>/fin (lang/, sys/, switch/, e_arr/, wm_disp/); r9t_read2.py reads them."""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r9m_jobs as M  # noqa: E402
import r9t_jobs as T  # noqa: E402
import r9t_lang_jobs as L  # noqa: E402
import r9t_read as RD  # noqa: E402  (registered census scene counts)

M.QUEUE_TAG = "R9TF_QUEUE"
SEEDS = (0, 1, 2)
# the grammar note's EVALUATE column ("forced" knobs are passed at the TRAIN value)
STACK_EVAL = ["--grounding-stack-permille", "250", "--grounding-refusal-permille", "250",
              "--done-stack-permille", "200", "--whatnow-stack-permille", "250",
              "--whatnow-stack-two-permille", "300", "--question-new-permille", "300",
              "--question-stacked-permille", "500"]
N_EXIST = {"--n-grounding": 4000, "--n-done": 8000, "--n-question": 3000, "--n-whatnow": 3000}
N_NEW = {"--n-stack-grounding": 4000, "--n-stack-done": 4000, "--n-stack-whatnow": 3000,
         "--n-new-question": 3000, "--n-where-stacked": 1000}
SUITES = {"f5_heldout": "suites/suite_f5_heldout_v1.json",
          "f5_recovery": "suites/suite_f5_recovery_v1.json",
          "f5x2_heldout": "suites/suite_f5x2_heldout_v1.json",
          "f5_stack": "suites/suite_f5_stack_v1.json"}
SYS_ARMS = (("sys2", "train", ("f5_heldout", "f5_recovery", "f5x2_heldout", "f5_stack")),
            ("sys2h", "heldout_refs", ("f5_heldout", "f5_recovery", "f5_stack")))
SW_SETS = {"dist": ("f5_heldout", "none", "on"), "top": ("f5_heldout", "top", "off"),
           "stackdist": ("f5_stack", "none", "on")}
E_ARR_KINDS = ("wall", "top", "under", "occupied")


def lang_test_specs(data_root: str) -> dict:
    Ld = f"{data_root}/lang"
    return {f"{Ld}/test_f5x2": L._census(432, "f5x2_heldout", L.A4X2),
            f"{Ld}/test_stack_x2": L._demos(300, "commanded2", "r9t/lang_test/stack_x2", "stack",
                                            L.A4X2, "fresh")}


def census_dir(out: str, arm: str, k: int, c: str) -> str:
    return f"{out}/census/{arm}_s{k}/{c}"


def pol_ckpt(out: str, arm: str, k: int, steps: str) -> str:
    return f"{out}/pol/{arm}_s{k}/train/ckpt_{int(steps):06d}.pt"


def awaited(a) -> list:
    """the files whose existence closes the predictor trainings (wm.train writes ckpt.pt and
    then train_done.json): WM's run and both seeds under --wm-root"""
    runs = [os.path.dirname(a.wm), *[f"{a.wm_root}/slots_s{k}" for k in (0, 1)]]
    out = []
    for r in runs:
        p = os.path.join(r, "train_done.json")
        if p not in out:
            out.append(p)
    return out


# ---------------------------------------------------------------- check
def cmd_check(a) -> int:
    bad = []
    from toy_wm.world.constants import CONSTANTS, constants_hash
    cur = constants_hash(CONSTANTS)
    bad += T.check_set_specs(lang_test_specs(a.data_root), SEEDS, a.dry_subset, cur)
    exp = RD.load_expected(a.expect)
    for k in SEEDS:
        ck = pol_ckpt(a.pol_root, a.arm, k, a.arm_steps)
        if not os.path.isfile(ck):
            bad.append(f"missing {ck}")
        for c in ("heldout", "nearmiss", "stack", *(f"arr_{x}" for x in E_ARR_KINDS)):
            d = census_dir(a.pol_root, a.arm, k, c)
            p = os.path.join(d, "index.json")
            if not os.path.isfile(p):
                bad.append(f"missing {p}")
                continue
            n, nz = T.set_counts(d)
            if n != exp[c] or nz != n:
                bad.append(f"{d}: {n} rows, {nz} .npz, expected {exp[c]}")
            else:
                print(f"ok {d} {n}")
        lk = f"{a.out}/lang_s{k}"
        for f in ("TRAIN_DONE", "ckpt.pt"):
            if not os.path.isfile(os.path.join(lk, f)):
                bad.append(f"missing {lk}/{f}")
    for w in awaited(a):            # the predictor may still be training: awaited, not required
        print(f"{'ok' if os.path.isfile(w) else 'awaited'} {w}")
    for f in ("runs/r9/e_branch/branch.json", *SUITES.values()):
        if not os.path.isfile(f):
            bad.append(f"missing {f}")
        else:
            print(f"ok {f}")
    free_gb = shutil.disk_usage(".").free / 1e9
    print(f"free disk {free_gb:.1f} GB (need {a.min_free_gb})")
    if free_gb < a.min_free_gb:
        bad.append(f"free disk {free_gb:.1f} GB < {a.min_free_gb}")
    import torch
    import toy_wm.lang.evaluate  # noqa: F401
    import toy_wm.lang.system  # noqa: F401
    import toy_wm.wm.evaluate  # noqa: F401
    devs = L.parse_cards(a.cards, a.device_kind)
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
    devs = L.parse_cards(a.cards, a.device_kind)
    py, out, arm, F = a.py, a.out, a.arm, f"{a.out}/fin"
    pr, ps = a.pol_root, int(a.pol_seed)
    if ps not in SEEDS:
        raise SystemExit(f"--pol-seed {a.pol_seed}: one of {SEEDS}")
    jobs = []

    def job(name, stage, cmd, done, outp, res, after=(), weight=1):
        jobs.append({"name": name, "stage": stage, "cmd": [str(c) for c in cmd], "done": done,
                     "out": outp, "res": res, "after": list(after), "weight": weight, "pace": None})

    def n_of(table):
        return [x for f, n in table.items()
                for x in (f, n if a.lang_n == "registered" else int(a.lang_n))]
    zero_new = [x for f in N_NEW for x in (f, 0)]
    zero_exist = [x for f in N_EXIST for x in (f, 0)]
    # (1) language evaluation
    exist = [census_dir(pr, arm, k, c) for k in SEEDS for c in ("heldout", "nearmiss")] + \
        [f"{a.data_root}/lang/test_f5x2"]
    new = [census_dir(pr, arm, k, "stack") for k in SEEDS] + [f"{a.data_root}/lang/test_stack_x2"]
    for k in SEEDS:
        for kind, corpus, ns in (("exist", exist, n_of(N_EXIST) + zero_new),
                                 ("new", new, zero_exist + n_of(N_NEW))):
            o = f"{F}/lang/lang_s{k}_{kind}.json"
            job(f"lang_eval_s{k}_{kind}", "d_lang",
                [py, "-m", "toy_wm.lang.evaluate", "--ckpt", f"{out}/lang_s{k}/ckpt.pt",
                 "--corpus", ",".join(corpus), *ns, *L.SAMP, *STACK_EVAL,
                 "--grounding-two-permille", "300", "--seed", "0", "--device", "{dev}",
                 "--batch", "256", "--load-workers", "8", "--max-trace", "120", "--out", o],
                o, o, "any")
    # (2) the whole system (r9r_sys.sh's command), the shipped policy <ARM>_s<POL_SEED>
    for k in SEEDS:
        for sarm, refs, suites in SYS_ARMS:
            for su in suites:
                o = f"{F}/sys/{sarm}_l{k}_{su}"
                job(f"sys_{sarm}_l{k}_{su}", "e_sys",
                    [py, "-m", "toy_wm.lang.system", "--suite",
                     M.trimmed_suite(SUITES[su], a.sys_limit, a.state),
                     "--policy-ckpt", pol_ckpt(pr, arm, ps, a.arm_steps),
                     "--lang-ckpt", f"{out}/lang_s{k}/ckpt.pt", "--refs", refs, "--max-trace", "120",
                     "--rows", "all", "--device", "{dev}", "--out", o], f"{o}/system.json", o, "any")
    # the predictor gate: a host job polling until the predictor runs are closed (chain B's
    # train_done.json); only the jobs that read the predictor wait for it
    gate = f"{a.state}/wm_ready"
    job("wait_wm", "c_gate", [py, "research/artifacts/r9t_fin_jobs.py", "wait", "--paths",
                              ",".join(awaited(a)), "--poll-s", "30", "--done", gate], gate, gate, "host")
    # (3) the switch (#30's arms), K = 8, 8-step score
    parts = int(a.chooser_parts)
    for s, (su, arrange, disturb) in SW_SETS.items():
        suite = SUITES[su]
        with open(suite) as f:
            n_sc = len(json.load(f)["scenes"])
        if a.chooser_limit != "all":
            n_sc = min(n_sc, int(a.chooser_limit))
        bounds = [(n_sc * i // parts, n_sc * (i + 1) // parts) for i in range(parts)]
        for k in SEEDS:
            for sw, kk, fc in (("k1", 1, "sim"), ("wm", 8, f"wm:{a.wm}"), ("sim", 8, "sim")):
                for i, (lo, hi) in enumerate(bounds):
                    if hi <= lo:
                        continue
                    o = f"{F}/switch/s{k}/{s}_{sw}/p{i}"
                    job(f"switch_s{k}_{s}_{sw}_p{i}", "f_switch",
                        [py, "research/artifacts/r9h_chooser.py", "run", "--k", kk, "--device", "{dev}",
                         "--threads", "1", "--start", lo, "--limit", hi - lo, "--forecast", fc,
                         "--horizon", "8", "--suite", suite, "--arrange", arrange, "--disturb", disturb,
                         "--policy", pol_ckpt(pr, arm, k, a.arm_steps), "--debug", "0", "--out", o],
                        f"{o}/chooser.json", o, "any", ["wait_wm"] if sw == "wm" else [])
    # (4) display read (#41)
    earr = f"{F}/e_arr"
    job("e_arr", "g_disp", [py, "scripts/filter_episodes.py", "--src",
                            ",".join(census_dir(pr, arm, ps, f"arr_{x}") for x in E_ARR_KINDS),
                            "--first", a.e_arr_n, "--out", earr], f"{earr}/index.json", earr, "host")
    sets = f"pol:{census_dir(pr, arm, ps, 'heldout')},arr:{earr},stack:{census_dir(pr, arm, ps, 'stack')}"
    for k in (0, 1):
        o = f"{F}/wm_disp/slots_s{k}/eval_disp"
        job(f"wm_disp_slots_s{k}", "g_disp",
            [py, "-m", "toy_wm.wm.evaluate", "--ckpt", f"{a.wm_root}/slots_s{k}/ckpt.pt", "--sets", sets,
             "--branch", "runs/r9/e_branch", "--device", "{dev}", "--batch", "256",
             "--max-episodes-per-set", "0", "--out", o], f"{o}/eval.json", o, "any", ["e_arr", "wait_wm"],
            weight=4)
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate job names")
    return devs, jobs


def cmd_plan(a) -> int:
    devs, jobs = build_jobs(a)
    with open(a.plan_out, "w") as f:
        json.dump({"devices": devs, "jobs": jobs}, f, indent=1)
    by = {}
    for j in jobs:
        by[j["stage"]] = by.get(j["stage"], 0) + 1
    print(f"plan: {len(jobs)} jobs {dict(sorted(by.items()))} -> {a.plan_out}")
    print(f"arm {a.arm} (steps {a.arm_steps}) under {a.pol_root}, shipped seed {a.pol_seed}; "
          f"wm {a.wm} (awaited: {', '.join(awaited(a))}); cards {devs}")
    return 0


def cmd_preflight(a) -> int:
    with open(a.plan) as f:
        jobs = json.load(f)["jobs"]
    rc = M.cmd_preflight(argparse.Namespace(plan=a.plan))
    by = {j["name"]: j for j in jobs}
    wait_paths = []
    if "wait_wm" in by:
        c = by["wait_wm"]["cmd"]
        wait_paths = [os.path.dirname(p) for p in c[c.index("--paths") + 1].split(",")]
    for j in jobs:                         # --ckpt, --corpus, --policy-ckpt, --lang-ckpt, --sets
        c = j["cmd"]
        extra = []
        for i, x in enumerate(c[:-1]):
            if x in ("--ckpt", "--policy-ckpt", "--lang-ckpt"):     # --branch: checked in stage a
                extra.append(c[i + 1])
            elif x == "--corpus":
                extra += c[i + 1].split(",")
            elif x == "--sets":
                extra += [p.split(":", 1)[1] for p in c[i + 1].split(",")]
            elif x == "--forecast" and c[i + 1].startswith("wm:"):
                extra.append(c[i + 1][3:])
            elif x == "--policy" and c[1].endswith("r9h_chooser.py"):
                extra.append(c[i + 1])                     # r9h_chooser takes a bare path
        if "wait_wm" in j["after"]:           # a predictor file: awaited by the gate, not required now
            extra = [p for p in extra if not any(
                os.path.normpath(p).startswith(os.path.normpath(w) + os.sep) for w in wait_paths)]
        j["cmd"] = c + [y for p in extra for y in ("--suite", p)]   # check_paths reads --suite
    bad = T.check_paths(jobs)
    for b in bad:
        print("PATHS_FAIL", b)
    print("PATHS_OK" if not bad else f"PATHS_FAILED {len(bad)}")
    return 0 if rc == 0 and not bad else 1


def cmd_wait(a) -> int:
    import time
    paths = a.paths.split(",")
    print(f"{M.stamp()} waiting for {paths}", flush=True)
    while not all(os.path.exists(p) for p in paths):
        time.sleep(a.poll_s)
    with open(a.done, "w") as f:
        f.write(f"{M.stamp()} {paths} exist\n")
    print(f"{M.stamp()} all exist", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    for f in ("--out", "--pol-root", "--arm", "--arm-steps", "--wm", "--wm-root", "--cards",
              "--data-root", "--expect"):
        c.add_argument(f, required=True)
    c.add_argument("--device-kind", required=True, choices=("cuda", "cpu"))
    c.add_argument("--min-free-gb", type=float, required=True)
    c.add_argument("--dry-subset", type=int, required=True)
    pl = sub.add_parser("plan")
    for f in ("--py", "--out", "--state", "--pol-root", "--pol-seed", "--arm", "--arm-steps", "--wm",
              "--wm-root", "--cards",
              "--data-root", "--lang-n", "--sys-limit", "--chooser-limit", "--chooser-parts",
              "--e-arr-n", "--plan-out"):
        pl.add_argument(f, required=True)
    pl.add_argument("--device-kind", required=True, choices=("cuda", "cpu"))
    w = sub.add_parser("wait")
    w.add_argument("--paths", required=True, help="comma list; done when all exist")
    w.add_argument("--poll-s", type=float, required=True)
    w.add_argument("--done", required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--plan", required=True)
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
    if getattr(a, "arm", None) is not None and a.arm not in ("stk40", "stk100"):
        raise SystemExit(f"--arm {a.arm!r}: stk40 or stk100")
    return {"check": cmd_check, "plan": cmd_plan, "preflight": cmd_preflight, "wait": cmd_wait,
            "run": M.cmd_run,
            "manifest": M.cmd_manifest, "verify": M.cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
