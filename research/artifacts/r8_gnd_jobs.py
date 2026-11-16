"""R8 pilot GND3 (amendment #38): jobs for the one arm on one box.
usage: python3 -I r8_gnd_jobs.py <repo root> <python exe> <stage> <seed> <out.json>
stages: train_base | eval_base
Arm GND3 = the additive model of #32 + current-position labels + --cotrain-ground 16 on #8's corpora. Base stage only (274k steps), #8's arguments.
Corpora under <root>/runs/r8p4 (corpus_f5, corpus_f5rec); outputs under <root>/runs/bind/GND3 (beside arm F, its comparator)."""
import json, sys
root, PY, stage, s, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
D = f"{root}/runs/r8p4"
F5, F5REC = f"{D}/corpus_f5", f"{D}/corpus_f5rec"
R = f"{root}/runs/bind/GND3"
SUITE = lambda n: f"{root}/suites/suite_{n}_v1.json"
def base_dir(k): return f"{R}/base_s{k}"
def base_ck(k): return f"{base_dir(k)}/ckpt_274000.pt"
jobs = []
if stage == "train_base":
    jobs.append({"name": f"GND3_base_s{s}", "out": base_dir(s), "done": base_ck(s), "cmd": [
        PY, "-m", "toy_wm.train.train", "--demos", f"instr:{F5}", "--train-only-demos", f"instr:{F5REC}",
        "--steps", "274000", "--batch", "64", "--seed", str(s), "--lr", "1e-4",
        "--device", "cuda:0", "--out", base_dir(s), "--dev-suite", SUITE("f5_dev_small"), "--val-episodes", "20",
        "--warmup", "500", "--horizon", "16", "--cotrain-ground", "16"]})
elif stage == "eval_base":
    for f, su in (("f5", "f5_heldout"), ("rec", "f5_recovery")):
        od = f"{base_dir(s)}/heldout_{f}"
        jobs.append({"name": f"GND3_base_s{s}_{f}", "out": od, "done": f"{od}/index.json", "cmd": [
            PY, "-m", "toy_wm.data.collect", "--mode", "suite", "--suite", SUITE(su), "--policy", f"ckpt:{base_ck(s)}",
            "--action-noise", "0.0", "--out", od, "--device", "cuda:0"]})
else:
    raise SystemExit(f"unknown stage {stage!r}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
