"""R9 step 1c (design 2026-11-17_r9_design.md amendment #8): the predictor pilot's training and evaluation jobs.
Shipped to the box as r9_jobs.py so that r9_all.sh drives it unchanged (same argv).
usage: python3 -I r9c_jobs.py <repo root> <python exe> <stage> <variants> <layout> <steps> <log_every> <devices> <out.json>
  stage     train | eval
  variants  comma list of predictor variants (toy_wm.wm.model registry), e.g. step,step_wide,step_dense,jump_wide
  layout    multi: every variant x seeds 0,1, run i on devices[i]  (the pilot of record: 4 variants, 8 devices)
            one:   seed 0 of every variant, all on devices[0]      (fixture)
Run of record: steps 120000, log_every 2000, the PLAY arm's data (#5). Outputs under
<root>/runs/r9/wm/c_<variant>_s<seed>/ (ckpt.pt, train_log.jsonl, train_done.json, eval/, eval_play/)."""
import json, sys
root, PY, stage, variants, layout, steps, log_every, devices, out = sys.argv[1:10]
int(steps), int(log_every)
devs = devices.split(",")
VARS = variants.split(",")
P4, R9 = f"{root}/runs/r8p4", f"{root}/runs/r9"
PLAY = (f"{P4}/corpus_f5@1500,{R9}/cov,{P4}/corpus_f5rec,{P4}/tko_s0,{P4}/rtk_s0,"
        f"{R9}/play_a,{R9}/play_b")                           # the PLAY arm of #5: 6,400 episodes
SETS = f"teach:{R9}/e_teach,pol:{P4}/wide/take_s0/heldout_f5,pert:{P4}/wide/take_s0/pert_f5_both"
PLAY_SET = f"play:{R9}/e_play"
if layout == "multi":
    runs = [(v, k) for v in VARS for k in (0, 1)]
    if len(devs) != len(runs):
        raise SystemExit(f"layout multi needs {len(runs)} devices, got {devs}")
    dev_of = {r: devs[i] for i, r in enumerate(runs)}
elif layout == "one":
    if len(devs) != 1:
        raise SystemExit(f"layout one needs one device, got {devs}")
    runs = [(v, 0) for v in VARS]
    dev_of = {r: devs[0] for r in runs}
else:
    raise SystemExit(f"unknown layout {layout!r}")
jobs = []
for v, k in runs:
    od = f"{R9}/wm/c_{v}_s{k}"
    d = dev_of[(v, k)]
    if stage == "train":
        jobs.append({"name": f"train_{v}_s{k}", "out": od, "done": f"{od}/train_done.json", "cmd": [
            PY, "-m", "toy_wm.wm.train", "--variant", v, "--demos", PLAY, "--steps", steps, "--batch", "64",
            "--seed", str(k), "--lr", "1e-4", "--warmup", "500", "--device", d, "--out", od, "--log-every", log_every]})
    elif stage == "eval":
        for sub, sets in (("eval", SETS), ("eval_play", PLAY_SET)):
            jobs.append({"name": f"{sub}_{v}_s{k}", "out": f"{od}/{sub}", "done": f"{od}/{sub}/eval.json", "cmd": [
                PY, "-m", "toy_wm.wm.evaluate", "--ckpt", f"{od}/ckpt.pt", "--sets", sets, "--branch", f"{R9}/e_branch",
                "--device", d, "--batch", "256", "--max-episodes-per-set", "0", "--out", f"{od}/{sub}"]})
    else:
        raise SystemExit(f"unknown stage {stage!r}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
