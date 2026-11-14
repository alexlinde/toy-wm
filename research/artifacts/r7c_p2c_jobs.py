"""R7c Phase 2c jobs (amendment #7): PERT-M only, mask now in the loss. usage: python3 -I make_p2c_jobs.py <root> <train|eval> <seeds e.g. 0,1,2> <out.json>
Corpora are shipped from the Phase 2 pulls (identical across boxes except the per-seed takeover sets)."""
import json, sys
root, kind, seeds, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
R = f"{root}/runs"
SHK = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60"]
BST = ["--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
       "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
STRONG = ["--shake-count", "5", "--shake-speed", "20", "--shake-window", "80",
          "--perturb-bursts", "3", "--perturb-len", "6", "--perturb-motion", "1.0",
          "--perturb-grip-prob", "0.5", "--perturb-window", "80"]
COND = {"shk": SHK, "bst": BST, "both": SHK + BST, "strong": STRONG}
SU = {"f4": "suite_f4_heldout_v1", "rec": "suite_f4_recovery_v1", "x2": "suite_f4x2_heldout_v1"}
RECS = [f"{R}/r7c_corpus_f4rec", f"{R}/r7c_corpus_f4rec_ped"]
def ev(name, ck, od, suite, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "suite",
        "--suite", f"{root}/suites/{suite}.json", "--policy", f"ckpt:{ck}",
        "--action-noise", "0.0", "--out", od, "--device", "cuda:0", "--sampler", "ddim10"] + flags}
jobs = []
for s in seeds:
    base = f"{R}/r7c/p0b/filmg_j_s{s}/ckpt_285000.pt"
    take = [f"{R}/r7c_pert_tko_s{s}", f"{R}/r7c_pert_rtk_s{s}"]
    extra = {"take": take,
             "pertm": [f"{R}/r7c_pert_shk", f"{R}/r7c_pert_bst"] + take + [f"{R}/r7c_pert_x2p_{p}" for p in "abcd"]}
    for arm in ("pertm",):
        o = f"{R}/r7c/p2c/{arm}_s{s}"
        ck = f"{o}/train/ckpt_020000.pt"
        if kind == "train":
            jobs.append({"name": f"{arm}_s{s}", "out": f"{o}/train", "done": ck, "cmd": [
                "python3", "-m", "toy_wm.train.train", "--arm", "dp",
                "--demos", f"instr:{R}/r7c_corpus_f4,instr:{R}/r7c_corpus_f4x2",
                "--train-only-demos", ",".join(f"instr:{d}" for d in RECS + extra[arm]),
                "--init-ckpt", base, "--trunk", "ssm_aux", "--instr", "filmg",
                "--lr-schedule", "cosine", "--steps", "20000", "--batch", "64", "--seed", str(s),
                "--lr", "5e-5", "--device", "cuda:0", "--out", f"{o}/train",
                "--dev-suite", f"{root}/suites/suite_f4_dev_small_v1.json", "--val-episodes", "20",
                "--warmup", "500", "--horizon", "16"]})
        else:
            for f, suite in SU.items():
                jobs.append(ev(f"{arm}_s{s}_{f}", ck, f"{o}/heldout_{f}", suite, []))
            for c, fl in COND.items():
                jobs.append(ev(f"{arm}_s{s}_f4_{c}", ck, f"{o}/pert_f4_{c}", SU["f4"], fl))
            jobs.append(ev(f"{arm}_s{s}_x2_both", ck, f"{o}/pert_x2_both", SU["x2"], COND["both"]))
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
