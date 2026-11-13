"""R7c Phase 2 jobs (amendment #4). usage: python3 -I make_p2_jobs.py <root> <collect|train|eval> <seed> <out.json>"""
import json, sys
root, kind, s, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
R = f"{root}/runs"
T5 = "o0_tile_a,o0_tile_b,o0_ped,o1_tile_a,o1_ped"
CELLS2 = ("o0_tile_a+o1_ped,o1_ped+o0_tile_a,o0_tile_b+o1_tile_a,o1_tile_a+o0_tile_b,"
          "o0_tile_b+o1_ped,o1_ped+o0_tile_b,o0_ped+o1_tile_a,o1_tile_a+o0_ped")
BASE = f"{R}/r7c/p0b/filmg_j_s{s}/ckpt_285000.pt"
SHK = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60"]
BST = ["--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
       "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
STRONG = ["--shake-count", "5", "--shake-speed", "20", "--shake-window", "80",
          "--perturb-bursts", "3", "--perturb-len", "6", "--perturb-motion", "1.0",
          "--perturb-grip-prob", "0.5", "--perturb-window", "80"]
COND = {"shk": SHK, "bst": BST, "both": SHK + BST, "strong": STRONG}
SU = {"f4": "suite_f4_heldout_v1", "rec": "suite_f4_recovery_v1", "x2": "suite_f4x2_heldout_v1"}
X2P = ("a", "b", "c", "d")
def demo(name, task, eps, ns, bands, teacher, flags):
    od = f"{R}/r7c_{name}"
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "demos", "--action-noise", "0.0",
        "--task", task, "--episodes", str(eps), "--seed-namespace", ns, "--bands", bands,
        "--policy", teacher, "--marker", "0", "--sampler", "ddim10", "--device", "cuda:0",
        "--out", od] + flags}
def ev(name, ck, od, suite, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "suite",
        "--suite", f"{root}/suites/{suite}.json", "--policy", f"ckpt:{ck}",
        "--action-noise", "0.0", "--out", od, "--device", "cuda:0", "--sampler", "ddim10"] + flags}
jobs = []
if kind == "collect":
    A4 = "teacher:auto4_v2"
    # the base's own corpora (same definitions as Phase 0 / 0b; f4x2 is shipped from the VM copy)
    jobs.append(demo("corpus_f4", "commanded", 1500, "demos/r4c", T5, A4, []))
    jobs.append(demo("corpus_f4rec", "commanded_rec", 300, "r7rec/corpus", T5, A4, []))
    jobs.append(demo("corpus_f4rec_ped", "commanded_rec", 280, "r7rec/corpus_ped", "o0_ped,o1_ped", A4, []))
    # perturbed corpora
    jobs.append(demo("pert_shk", "commanded", 300, "r7cpert/shk", T5, A4, SHK))
    jobs.append(demo("pert_bst", "commanded", 300, "r7cpert/bst", T5, A4, BST))
    jobs.append(demo(f"pert_tko_s{s}", "commanded", 300, "r7cpert/tko", T5, A4,
                     ["--takeover-driver", f"ckpt:{BASE}", "--takeover-lo", "20", "--takeover-hi", "100"] + SHK + BST))
    jobs.append(demo(f"pert_rtk_s{s}", "commanded_rec", 300, "r7cpert/rtk", T5, A4,
                     ["--takeover-driver", f"ckpt:{BASE}", "--takeover-lo", "10", "--takeover-hi", "60"]))
    for p in X2P:
        jobs.append(demo(f"pert_x2p_{p}", "commanded2", 300, f"r7cpert/x2p/{p}", CELLS2,
                         "teacher:auto4x2_v2", SHK + BST))
PERT = [f"{R}/r7c_pert_shk", f"{R}/r7c_pert_bst", f"{R}/r7c_pert_tko_s{s}", f"{R}/r7c_pert_rtk_s{s}"] + \
       [f"{R}/r7c_pert_x2p_{p}" for p in X2P]
RECS = [f"{R}/r7c_corpus_f4rec", f"{R}/r7c_corpus_f4rec_ped"]
for arm in ("pert", "ctl"):
    o = f"{R}/r7c/p2/{arm}_s{s}"
    ck = f"{o}/train/ckpt_020000.pt"
    if kind == "train":
        x = RECS + (PERT if arm == "pert" else [])
        jobs.append({"name": f"{arm}_s{s}", "out": f"{o}/train", "done": ck, "cmd": [
            "python3", "-m", "toy_wm.train.train", "--arm", "dp",
            "--demos", f"instr:{R}/r7c_corpus_f4,instr:{R}/r7c_corpus_f4x2",
            "--train-only-demos", ",".join(f"instr:{d}" for d in x),
            "--init-ckpt", BASE, "--trunk", "ssm_aux", "--instr", "filmg",
            "--lr-schedule", "cosine", "--steps", "20000", "--batch", "64", "--seed", str(s),
            "--lr", "5e-5", "--device", "cuda:0", "--out", f"{o}/train",
            "--dev-suite", f"{root}/suites/suite_f4_dev_small_v1.json", "--val-episodes", "20",
            "--warmup", "500", "--horizon", "16"]})
if kind == "eval":
    for tag, ck in (("pert", f"{R}/r7c/p2/pert_s{s}/train/ckpt_020000.pt"),
                    ("ctl", f"{R}/r7c/p2/ctl_s{s}/train/ckpt_020000.pt"), ("base", BASE)):
        o = f"{R}/r7c/p2/{tag}_s{s}"
        for f, suite in SU.items():
            jobs.append(ev(f"{tag}_s{s}_{f}", ck, f"{o}/heldout_{f}", suite, []))
        for c, fl in COND.items():
            jobs.append(ev(f"{tag}_s{s}_f4_{c}", ck, f"{o}/pert_f4_{c}", SU["f4"], fl))
        jobs.append(ev(f"{tag}_s{s}_x2_both", ck, f"{o}/pert_x2_both", SU["x2"], COND["both"]))
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
