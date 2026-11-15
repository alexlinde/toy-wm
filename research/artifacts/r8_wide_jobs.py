"""R8 WIDE arm jobs: world version 5 (F4 generalised in place), single-instruction policy.
usage: python3 -I make_wide_jobs.py <root> <stage> <seed> <out.json>
stages: collect_base train_base eval_base collect_take train_take eval_take
Structure and takeover/disturbance flags copied from make_res_jobs.py (RES)."""
import json, sys
root, stage, s, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
R = f"{root}/runs"
SHK = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60"]
BST = ["--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
       "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
SU = {"f5": "suite_f5_heldout_v1", "rec": "suite_f5_recovery_v1"}
F5, F5REC = f"{R}/r8_wide_corpus_f5", f"{R}/r8_wide_corpus_f5rec"
BASE_DIR = f"{R}/r8/wide/base_s{s}"
BASE = f"{BASE_DIR}/ckpt_274000.pt"
TAKE_DIR = f"{R}/r8/wide/take_s{s}"
TAKE = f"{TAKE_DIR}/train/ckpt_040000.pt"
TKO, RTK = f"{R}/r8_wide_tko_s{s}", f"{R}/r8_wide_rtk_s{s}"
A4 = "teacher:auto4_v2"
def demos(name, od, task, eps, ns, bands, teacher, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "demos", "--action-noise", "0.0",
        "--task", task, "--episodes", str(eps), "--seed-namespace", ns, "--bands", bands,
        "--policy", teacher, "--out", od] + flags}
def ev(name, ck, od, suite, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "suite",
        "--suite", f"{root}/suites/{suite}.json", "--policy", f"ckpt:{ck}",
        "--action-noise", "0.0", "--out", od, "--device", "cuda:0", "--sampler", "ddim10"] + flags}
DEV = f"{root}/suites/suite_f5_dev_small_v1.json"
jobs = []
if stage == "collect_base":
    jobs.append(demos("corpus_f5", F5, "commanded", 3000, "demos/r8/f5", "trained", A4, []))
    jobs.append(demos("corpus_f5rec", F5REC, "commanded_rec", 600, "demos/r8/f5rec", "trained", A4, []))
elif stage == "train_base":
    jobs.append({"name": f"wide_base_s{s}", "out": BASE_DIR, "done": BASE, "cmd": [
        "python3", "-m", "toy_wm.train.train", "--arm", "dp",
        "--demos", f"instr:{F5}", "--train-only-demos", f"instr:{F5REC}",
        "--steps", "274000", "--batch", "64", "--seed", str(s), "--lr", "1e-4",
        "--device", "cuda:0", "--out", BASE_DIR, "--dev-suite", DEV, "--val-episodes", "20",
        "--warmup", "500", "--horizon", "16", "--trunk", "ssm_aux", "--instr", "filmg"]})
elif stage == "eval_base":
    for f, suite in SU.items():
        jobs.append(ev(f"base_s{s}_{f}", BASE, f"{BASE_DIR}/heldout_{f}", suite, []))
elif stage == "collect_take":
    # --sampler/--device are for the ckpt driver, as in RES
    drv = ["--sampler", "ddim10", "--device", "cuda:0", "--takeover-driver", f"ckpt:{BASE}"]
    jobs.append(demos(f"wide_tko_s{s}", TKO, "commanded", 600, "r8pert/tko", "trained", A4,
                      drv + ["--takeover-lo", "20", "--takeover-hi", "100"] + SHK + BST))
    jobs.append(demos(f"wide_rtk_s{s}", RTK, "commanded_rec", 600, "r8pert/rtk", "trained", A4,
                      drv + ["--takeover-lo", "10", "--takeover-hi", "60"]))
elif stage == "train_take":
    recs = [F5REC, TKO, RTK]
    # flock: one fine-tune at a time when several seed chains share one card
    jobs.append({"name": f"wide_take_s{s}", "out": f"{TAKE_DIR}/train", "done": TAKE, "cmd": [
        "flock", "/tmp/wide_take.lock",
        "python3", "-m", "toy_wm.train.train", "--arm", "dp",
        "--demos", f"instr:{F5}",
        "--train-only-demos", ",".join(f"instr:{d}" for d in recs),
        "--init-ckpt", BASE, "--trunk", "ssm_aux", "--instr", "filmg",
        "--lr-schedule", "cosine", "--steps", "40000", "--batch", "64", "--seed", str(s),
        "--lr", "5e-5", "--device", "cuda:0", "--out", f"{TAKE_DIR}/train",
        "--dev-suite", DEV, "--val-episodes", "20", "--warmup", "500", "--horizon", "16"]})
elif stage == "eval_take":
    for f, suite in SU.items():
        jobs.append(ev(f"take_s{s}_{f}", TAKE, f"{TAKE_DIR}/heldout_{f}", suite, []))
    jobs.append(ev(f"take_s{s}_f5_both", TAKE, f"{TAKE_DIR}/pert_f5_both", SU["f5"], SHK + BST))
else:
    raise SystemExit(f"unknown stage {stage!r}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
