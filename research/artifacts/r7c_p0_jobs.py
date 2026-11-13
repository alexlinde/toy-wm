"""R7c Phase 0 jobs. usage: python3 -I make_p0_jobs.py <root> <collect|train|eval> <seeds e.g. 0,1,2> <out.json>"""
import json, sys
root, kind, seeds, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
R = f"{root}/runs"
T5 = "o0_tile_a,o0_tile_b,o0_ped,o1_tile_a,o1_ped"
STEPS = 137000
# (name, task, episodes, namespace, bands)
CORP = [("f4", "commanded", 1500, "demos/r4c", T5),
        ("f4rec", "commanded_rec", 300, "r7rec/corpus", T5),
        ("f4rec_ped", "commanded_rec", 280, "r7rec/corpus_ped", "o0_ped,o1_ped")]
MARK = {n: f"{R}/r7c_corpus_mk_{n}" for n, *_ in CORP}   # marker twins, collected on the same box
NOMK = {n: f"{R}/r7c_corpus_{n}" for n, *_ in CORP}
SU = {"mark": {"f4": "suite_f4_heldout_marker_v1", "rec": "suite_f4_recovery_marker_v1"},
      "tok": {"f4": "suite_f4_heldout_v1", "rec": "suite_f4_recovery_v1"}}
DEV = {"mark": "suite_f4_dev_small_marker_v1", "tok": "suite_f4_dev_small_v1"}
ARMS = {"mark": ("none", MARK, "mark"), "late": ("late", NOMK, "tok"), "film": ("film", NOMK, "tok")}
jobs = []
if kind == "collect":
    for n, task, eps, ns, bands in CORP:
        for mk, od in (("0", NOMK[n]), ("1", MARK[n])):
            jobs.append({"name": f"corpus_{n}_m{mk}", "out": od, "done": f"{od}/index.json", "cmd": [
                "python3", "-m", "toy_wm.data.collect", "--mode", "demos", "--action-noise", "0.0",
                "--task", task, "--episodes", str(eps), "--seed-namespace", ns, "--bands", bands,
                "--policy", "teacher:auto4_v2", "--marker", mk, "--out", od]})
for s in seeds:
    for arm, (instr, corp, su) in ARMS.items():
        o = f"{R}/r7c/p0/{arm}_s{s}"
        ck = f"{o}/ckpt_{STEPS:06d}.pt"
        if kind == "train":
            cmd = ["python3", "-m", "toy_wm.train.train", "--arm", "dp", "--demos", f"instr:{corp['f4']}",
                   "--train-only-demos", f"instr:{corp['f4rec']},instr:{corp['f4rec_ped']}",
                   "--steps", str(STEPS), "--batch", "64", "--seed", str(s), "--lr", "1e-4",
                   "--device", "cuda:0", "--out", o, "--dev-suite", f"{root}/suites/{DEV[su]}.json",
                   "--val-episodes", "20", "--warmup", "500", "--horizon", "16", "--trunk", "ssm_aux",
                   "--instr", instr]
            jobs.append({"name": f"{arm}_s{s}", "out": o, "done": ck, "cmd": cmd})
        elif kind == "eval":
            for f, suite in SU[su].items():
                od = f"{o}/heldout_{f}"
                jobs.append({"name": f"{arm}_s{s}_{f}", "out": od, "done": f"{od}/index.json", "cmd": [
                    "python3", "-m", "toy_wm.data.collect", "--mode", "suite",
                    "--suite", f"{root}/suites/{suite}.json", "--policy", f"ckpt:{ck}",
                    "--action-noise", "0.0", "--out", od, "--device", "cuda:0", "--sampler", "ddim10"]})
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
