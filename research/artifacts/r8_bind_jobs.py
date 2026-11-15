"""R8 pilot BIND (amendment #29): jobs for one arm on one box.
usage: python3 -I r8_bind_jobs.py <repo root> <python exe> <arm F|G|FG> <stage> <seed> <out.json>
stages: collect_any (seed ignored) | train_base | eval_base
Arm F = additive FiLM on WIDE's corpora; G = WIDE's model + 1,000 wildcard demos; FG = both. Base stage only (274k steps), #8's arguments.
Corpora under <root>/runs/r8p4 (corpus_f5, corpus_f5rec, any); outputs under <root>/runs/bind/<arm>."""
import json, sys
root, PY, arm, stage, s, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
assert arm in ("F", "G", "FG"), arm
D = f"{root}/runs/r8p4"
F5, F5REC, ANY = f"{D}/corpus_f5", f"{D}/corpus_f5rec", f"{D}/any"
R = f"{root}/runs/bind/{arm}"
SUITE = lambda n: f"{root}/suites/suite_{n}_v1.json"
def base_dir(k): return f"{R}/base_s{k}"
def base_ck(k): return f"{base_dir(k)}/ckpt_274000.pt"
FILM = "additive" if "F" in arm else "joint"
DEMOS = f"instr:{F5}" + (f",any:{ANY}" if "G" in arm else "")
jobs = []
if stage == "collect_any":
    jobs.append({"name": "any", "out": ANY, "done": f"{ANY}/index.json", "cmd": [
        PY, "-m", "toy_wm.data.collect", "--mode", "demos", "--action-noise", "0.0", "--task", "commanded_any",
        "--episodes", "1000", "--seed-namespace", "demos/r8/any", "--bands", "trained",
        "--policy", "teacher:auto4_v2", "--out", ANY]})
elif stage == "train_base":
    jobs.append({"name": f"{arm}_base_s{s}", "out": base_dir(s), "done": base_ck(s), "cmd": [
        PY, "-m", "toy_wm.train.train", "--demos", DEMOS, "--train-only-demos", f"instr:{F5REC}",
        "--steps", "274000", "--batch", "64", "--seed", str(s), "--lr", "1e-4",
        "--device", "cuda:0", "--out", base_dir(s), "--dev-suite", SUITE("f5_dev_small"), "--val-episodes", "20",
        "--warmup", "500", "--horizon", "16", "--film", FILM]})
elif stage == "eval_base":
    for f, su in (("f5", "f5_heldout"), ("rec", "f5_recovery")):
        od = f"{base_dir(s)}/heldout_{f}"
        jobs.append({"name": f"{arm}_base_s{s}_{f}", "out": od, "done": f"{od}/index.json", "cmd": [
            PY, "-m", "toy_wm.data.collect", "--mode", "suite", "--suite", SUITE(su), "--policy", f"ckpt:{base_ck(s)}",
            "--action-noise", "0.0", "--out", od, "--device", "cuda:0"]})
else:
    raise SystemExit(f"unknown stage {stage!r}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
