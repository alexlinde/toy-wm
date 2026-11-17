"""R9 steps 1 and 1b (design 2026-11-17_r9_design.md §3-§5, amendments #2, #5): the training and evaluation jobs.
usage: python3 -I r9_jobs.py <repo root> <python exe> <stage> <arms> <layout> <steps> <log_every> <devices> <out.json>
  stage    train | eval
  arms     two arm names, comma separated: cov,demo (step 1) or play,playonly (step 1b)
  layout   multi      all six runs (both arms x seeds 0,1,2), run i on devices[i]
           seed:<k>   seed k of both arms, both on devices[0]
  devices  comma list, e.g. cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5 (multi) or cuda:0 (seed:<k>) or cpu (fixture)
Runs of record: step 1 steps 80000, step 1b steps 120000; log_every 2000. Outputs under
<root>/runs/r9/wm/<arm>_s<seed>/ (ckpt.pt, train_log.jsonl, train_done.json, eval/, and for step 1b eval_play/).
The plan format is scripts/r6_jobs.py's (a job with its `done` file present is skipped)."""
import json, sys
root, PY, stage, arms, layout, steps, log_every, devices, out = sys.argv[1:10]
int(steps), int(log_every)
devs = devices.split(",")
P4, R9 = f"{root}/runs/r8p4", f"{root}/runs/r9"
REST = f"{P4}/corpus_f5rec,{P4}/tko_s0,{P4}/rtk_s0"
COV = f"{P4}/corpus_f5@1500,{R9}/cov,{REST}"
PLAY = f"{R9}/play_a,{R9}/play_b"
DEMOS = {"cov": COV,                                         # 4,800 episodes, action bursts in 1,500
         "demo": f"{P4}/corpus_f5,{REST}",                   # 4,800 episodes, demonstrations only
         "play": f"{COV},{PLAY}",                            # #5: cov + 1,000 play (shaken) + 600 play after a teacher prefix
         "playonly": PLAY}                                   # #5: no teacher demonstration
ARMS = arms.split(",")
if len(ARMS) != 2 or any(a not in DEMOS for a in ARMS):
    raise SystemExit(f"arms must be two of {sorted(DEMOS)}, got {arms!r}")
PLAY_SET = f"play:{R9}/e_play"                              # #5: held-out play, reported without a bar
SETS = f"teach:{R9}/e_teach,pol:{P4}/wide/take_s0/heldout_f5,pert:{P4}/wide/take_s0/pert_f5_both"
if layout == "multi":
    runs = [(arm, k) for arm in ARMS for k in (0, 1, 2)]
    if len(devs) != len(runs):
        raise SystemExit(f"layout multi needs {len(runs)} devices, got {devs}")
    dev_of = {r: devs[i] for i, r in enumerate(runs)}
elif layout.startswith("seed:"):
    k = int(layout.split(":", 1)[1])
    if k not in (0, 1, 2) or len(devs) != 1:
        raise SystemExit(f"layout {layout!r} needs a seed in 0..2 and one device, got {devs}")
    runs = [(ARMS[0], k), (ARMS[1], k)]
    dev_of = {r: devs[0] for r in runs}
else:
    raise SystemExit(f"unknown layout {layout!r}")
jobs = []
for arm, k in runs:
    od = f"{R9}/wm/{arm}_s{k}"
    if stage == "train":
        jobs.append({"name": f"train_{arm}_s{k}", "out": od, "done": f"{od}/train_done.json", "cmd": [
            PY, "-m", "toy_wm.wm.train", "--variant", "jump", "--demos", DEMOS[arm], "--steps", steps, "--batch", "64", "--seed", str(k),
            "--lr", "1e-4", "--warmup", "500", "--device", dev_of[(arm, k)], "--out", od, "--log-every", log_every]})
    elif stage == "eval":
        jobs.append({"name": f"eval_{arm}_s{k}", "out": f"{od}/eval", "done": f"{od}/eval/eval.json", "cmd": [
            PY, "-m", "toy_wm.wm.evaluate", "--ckpt", f"{od}/ckpt.pt", "--sets", SETS, "--branch", f"{R9}/e_branch",
            "--device", dev_of[(arm, k)], "--batch", "256", "--max-episodes-per-set", "0", "--out", f"{od}/eval"]})
        if arm in ("play", "playonly"):
            jobs.append({"name": f"evalplay_{arm}_s{k}", "out": f"{od}/eval_play", "done": f"{od}/eval_play/eval.json", "cmd": [
                PY, "-m", "toy_wm.wm.evaluate", "--ckpt", f"{od}/ckpt.pt", "--sets", PLAY_SET, "--branch", f"{R9}/e_branch",
                "--device", dev_of[(arm, k)], "--batch", "256", "--max-episodes-per-set", "0", "--out", f"{od}/eval_play"]})
    else:
        raise SystemExit(f"unknown stage {stage!r}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
