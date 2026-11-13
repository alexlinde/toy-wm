"""R7c Phase 0b jobs (amendment #2). usage: python3 -I make_p0b_jobs.py <root> <collect|train|eval> <seeds> <out.json>"""
import json, sys
root, kind, seeds, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
R = f"{root}/runs"
CELLS2 = ("o0_tile_a+o1_ped,o1_ped+o0_tile_a,o0_tile_b+o1_tile_a,o1_tile_a+o0_tile_b,"
          "o0_tile_b+o1_ped,o1_ped+o0_tile_b,o0_ped+o1_tile_a,o1_tile_a+o0_ped")
X2 = f"{R}/r7c_corpus_f4x2"
SINGLES = f"instr:{R}/r7c_corpus_f4"
RECS = f"instr:{R}/r7c_corpus_f4rec,instr:{R}/r7c_corpus_f4rec_ped"
# arm -> (instr mode, joint?, steps)
ARMS = {"filmg": ("filmg", False, 137000), "film_j": ("film", True, 285000), "filmg_j": ("filmg", True, 285000)}
SU = {"f4": "suite_f4_heldout_v1", "rec": "suite_f4_recovery_v1", "x2": "suite_f4x2_heldout_v1"}
jobs = []
if kind == "collect":
    jobs.append({"name": "corpus_f4x2", "out": X2, "done": f"{X2}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "demos", "--action-noise", "0.0",
        "--task", "commanded2", "--episodes", "1200", "--seed-namespace", "demos/r7c/f4x2",
        "--bands", CELLS2, "--policy", "teacher:auto4x2_v2", "--marker", "0", "--out", X2]})
for s in seeds:
    for arm, (instr, joint, steps) in ARMS.items():
        o = f"{R}/r7c/p0b/{arm}_s{s}"
        ck = f"{o}/ckpt_{steps:06d}.pt"
        if kind == "train":
            demos = SINGLES + (f",instr:{X2}" if joint else "")
            jobs.append({"name": f"{arm}_s{s}", "out": o, "done": ck, "cmd": [
                "python3", "-m", "toy_wm.train.train", "--arm", "dp", "--demos", demos,
                "--train-only-demos", RECS, "--steps", str(steps), "--batch", "64", "--seed", str(s),
                "--lr", "1e-4", "--device", "cuda:0", "--out", o,
                "--dev-suite", f"{root}/suites/suite_f4_dev_small_v1.json", "--val-episodes", "20",
                "--warmup", "500", "--horizon", "16", "--trunk", "ssm_aux", "--instr", instr]})
        elif kind == "eval":
            for f, suite in SU.items():
                od = f"{o}/heldout_{f}"
                jobs.append({"name": f"{arm}_s{s}_{f}", "out": od, "done": f"{od}/index.json", "cmd": [
                    "python3", "-m", "toy_wm.data.collect", "--mode", "suite",
                    "--suite", f"{root}/suites/{suite}.json", "--policy", f"ckpt:{ck}",
                    "--action-noise", "0.0", "--out", od, "--device", "cuda:0", "--sampler", "ddim10"]})
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
