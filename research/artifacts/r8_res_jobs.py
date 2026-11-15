"""R8 RES arm jobs (amendment #2): R7c recipe re-run at world version 4 (128 px render).
usage: python3 -I make_res_jobs.py <root> <stage> <seed> <out.json>
stages: collect_base train_base eval_base collect_take train_take eval_take
Commands copied from r7c_p0_jobs / r7c_p0b_jobs / r7c_p2_jobs / r7c_p2b_jobs (FILMG-J, TAKE only).
The retired --marker flag is omitted (collect.py no longer has it)."""
import json, sys
root, stage, s, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
R = f"{root}/runs"
T5 = "o0_tile_a,o0_tile_b,o0_ped,o1_tile_a,o1_ped"
CELLS2 = ("o0_tile_a+o1_ped,o1_ped+o0_tile_a,o0_tile_b+o1_tile_a,o1_tile_a+o0_tile_b,"
          "o0_tile_b+o1_ped,o1_ped+o0_tile_b,o0_ped+o1_tile_a,o1_tile_a+o0_ped")
SHK = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60"]
BST = ["--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
       "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
SU = {"f4": "suite_f4_heldout_v1", "rec": "suite_f4_recovery_v1", "x2": "suite_f4x2_heldout_v1"}
C = {n: f"{R}/r8_res_corpus_{n}" for n in ("f4", "f4rec", "f4rec_ped", "f4x2")}
BASE_DIR = f"{R}/r8/res/base_s{s}"
BASE = f"{BASE_DIR}/ckpt_285000.pt"
TAKE_DIR = f"{R}/r8/res/take_s{s}"
TAKE = f"{TAKE_DIR}/train/ckpt_020000.pt"
TKO, RTK = f"{R}/r8_res_tko_s{s}", f"{R}/r8_res_rtk_s{s}"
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
DEV = f"{root}/suites/suite_f4_dev_small_v1.json"
jobs = []
if stage == "collect_base":
    A4 = "teacher:auto4_v2"
    jobs.append(demos("corpus_f4", C["f4"], "commanded", 1500, "demos/r4c", T5, A4, []))
    jobs.append(demos("corpus_f4rec", C["f4rec"], "commanded_rec", 300, "r7rec/corpus", T5, A4, []))
    jobs.append(demos("corpus_f4rec_ped", C["f4rec_ped"], "commanded_rec", 280, "r7rec/corpus_ped", "o0_ped,o1_ped", A4, []))
    jobs.append(demos("corpus_f4x2", C["f4x2"], "commanded2", 1200, "demos/r7c/f4x2", CELLS2, "teacher:auto4x2_v2", []))
elif stage == "train_base":
    jobs.append({"name": f"res_base_s{s}", "out": BASE_DIR, "done": BASE, "cmd": [
        "python3", "-m", "toy_wm.train.train", "--arm", "dp",
        "--demos", f"instr:{C['f4']},instr:{C['f4x2']}",
        "--train-only-demos", f"instr:{C['f4rec']},instr:{C['f4rec_ped']}",
        "--steps", "285000", "--batch", "64", "--seed", str(s), "--lr", "1e-4",
        "--device", "cuda:0", "--out", BASE_DIR, "--dev-suite", DEV, "--val-episodes", "20",
        "--warmup", "500", "--horizon", "16", "--trunk", "ssm_aux", "--instr", "filmg"]})
elif stage == "eval_base":
    for f, suite in SU.items():
        jobs.append(ev(f"base_s{s}_{f}", BASE, f"{BASE_DIR}/heldout_{f}", suite, []))
elif stage == "collect_take":
    A4 = "teacher:auto4_v2"
    # the --sampler/--device flags are for the ckpt driver, as in r7c_p2_jobs
    drv = ["--sampler", "ddim10", "--device", "cuda:0", "--takeover-driver", f"ckpt:{BASE}"]
    jobs.append(demos(f"res_tko_s{s}", TKO, "commanded", 300, "r7cpert/tko", T5, A4,
                      drv + ["--takeover-lo", "20", "--takeover-hi", "100"] + SHK + BST))
    jobs.append(demos(f"res_rtk_s{s}", RTK, "commanded_rec", 300, "r7cpert/rtk", T5, A4,
                      drv + ["--takeover-lo", "10", "--takeover-hi", "60"]))
elif stage == "train_take":
    recs = [C["f4rec"], C["f4rec_ped"], TKO, RTK]
    # flock: one fine-tune at a time when several seed chains share a 40 GB card
    # (three base trainings already hold 36 GB; the takeover corpora add ~3 GB each)
    jobs.append({"name": f"res_take_s{s}", "out": f"{TAKE_DIR}/train", "done": TAKE, "cmd": [
        "flock", "/tmp/res_take.lock",
        "python3", "-m", "toy_wm.train.train", "--arm", "dp",
        "--demos", f"instr:{C['f4']},instr:{C['f4x2']}",
        "--train-only-demos", ",".join(f"instr:{d}" for d in recs),
        "--init-ckpt", BASE, "--trunk", "ssm_aux", "--instr", "filmg",
        "--lr-schedule", "cosine", "--steps", "20000", "--batch", "64", "--seed", str(s),
        "--lr", "5e-5", "--device", "cuda:0", "--out", f"{TAKE_DIR}/train",
        "--dev-suite", DEV, "--val-episodes", "20", "--warmup", "500", "--horizon", "16"]})
elif stage == "eval_take":
    for f, suite in SU.items():
        jobs.append(ev(f"take_s{s}_{f}", TAKE, f"{TAKE_DIR}/heldout_{f}", suite, []))
    jobs.append(ev(f"take_s{s}_f4_both", TAKE, f"{TAKE_DIR}/pert_f4_both", SU["f4"], SHK + BST))
else:
    raise SystemExit(f"unknown stage {stage!r}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
