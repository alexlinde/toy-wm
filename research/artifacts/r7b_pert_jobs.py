"""R7b amendment #4 jobs. usage: python3 -I make_pert_jobs.py <root> <collect|train|eval> <out.json>"""
import json, sys
root, kind, out = sys.argv[1], sys.argv[2], sys.argv[3]
R = f"{root}/runs"
pooled = (f"0:{R}/r7b_corpus_push,1:{R}/r7b_corpus_push2,2:{R}/r3_corpus_pick,instr:{R}/r7b_corpus_marker_xl")
extra = f"instr:{R}/r7b_corpus_f4rec,instr:{R}/r7b_corpus_f4rec_ped,1:{R}/r7b_corpus_f2rec"
SU = {"f1": "suite_r1_heldout_v1", "f2": "suite_r2_heldout_v1", "f3": "suite_f3_heldout_v1",
      "f4": "suite_f4_heldout_marker_v1", "rec": "suite_f4_recovery_marker_v1"}
TRAINED = "o0_tile_a,o0_tile_b,o0_ped,o1_tile_a,o1_ped"
SHK = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60"]
BST = ["--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
       "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
STRONG = ["--shake-count", "5", "--shake-speed", "20", "--shake-window", "80",
          "--perturb-bursts", "3", "--perturb-len", "6", "--perturb-motion", "1.0",
          "--perturb-grip-prob", "0.5", "--perturb-window", "80"]
COND = {"shk": SHK, "bst": BST, "both": SHK + BST, "strong": STRONG}
def base_ck(s): return f"{R}/r7b/p1/r3_s{s}/ckpt_207000.pt"
def demo(name, ns, od, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "demos", "--episodes", "300",
        "--seed-namespace", ns, "--bands", TRAINED, "--task", "commanded", "--marker", "1",
        "--policy", "teacher:auto4_v2", "--action-noise", "0.0", "--sampler", "ddim10",
        "--device", "cuda:0", "--out", od] + flags}
def ev(name, ck, od, suite, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "suite",
        "--suite", f"{root}/suites/{suite}.json", "--policy", f"ckpt:{ck}",
        "--action-noise", "0.0", "--out", od, "--device", "cuda:0", "--sampler", "ddim10"] + flags}
def pert_evals(tag, ck, o):
    js = [ev(f"{tag}_f4_{c}", ck, f"{o}/pert_f4_{c}", SU["f4"], fl) for c, fl in COND.items()]
    js += [ev(f"{tag}_{f}_both", ck, f"{o}/pert_{f}_both", SU[f], COND["both"]) for f in ("f1", "f2", "f3")]
    return js
jobs = []
if kind == "collect":
    jobs.append(demo("shk", "r7bpert/shk", f"{R}/r7b_pert_shk", SHK))
    jobs.append(demo("bst", "r7bpert/bst", f"{R}/r7b_pert_bst", BST))
    for s in (0, 1, 2):
        jobs.append(demo(f"tko_s{s}", "r7bpert/tko", f"{R}/r7b_pert_tko_s{s}",
                         ["--takeover-driver", f"ckpt:{base_ck(s)}", "--takeover-lo", "20",
                          "--takeover-hi", "100"] + SHK + BST))
for s in (0, 1, 2):
    for arm in ("pert", "ctl"):
        o = f"{R}/r7b/pert/{arm}_s{s}"
        ck = f"{o}/train/ckpt_020000.pt"
        if kind == "train":
            x = extra
            if arm == "pert":
                x += f",instr:{R}/r7b_pert_shk,instr:{R}/r7b_pert_bst,instr:{R}/r7b_pert_tko_s{s}"
            jobs.append({"name": f"{arm}_s{s}", "out": f"{o}/train", "done": ck, "cmd": [
                "python3", "-m", "toy_wm.train.train", "--arm", "dp", "--demos", pooled,
                "--train-only-demos", x, "--init-ckpt", base_ck(s), "--trunk", "ssm_aux",
                "--lr-schedule", "cosine", "--steps", "20000", "--batch", "64", "--seed", str(s),
                "--lr", "5e-5", "--device", "cuda:0", "--out", f"{o}/train",
                "--dev-suite", f"{root}/suites/suite_dev_v1.json", "--val-episodes", "20",
                "--warmup", "500", "--horizon", "16"]})
        elif kind == "eval":
            for f, suite in SU.items():
                jobs.append(ev(f"{arm}_s{s}_{f}", ck, f"{o}/heldout_{f}", suite, []))
            jobs += pert_evals(f"{arm}_s{s}", ck, o)
    if kind == "eval":
        jobs += pert_evals(f"r3_s{s}", base_ck(s), f"{R}/r7b/pert/r3_s{s}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
