"""R7c Phase 3 jobs (amendment #10): evaluation-only sampler variants on the TAKE checkpoints.
usage: python3 -I make_p3_jobs.py <root> <seeds e.g. 0,1,2> <out.json>"""
import json, sys
root, seeds, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
R = f"{root}/runs"
SHK = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60"]
BST = ["--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
       "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
SU = {"f4": "suite_f4_heldout_v1", "rec": "suite_f4_recovery_v1", "x2": "suite_f4x2_heldout_v1"}
ARMS = {"coh": (8, 8), "short": (1, 4), "cohshort": (8, 4)}   # (coherent-k, exec-horizon)
def ev(name, ck, od, suite, k, e, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "suite",
        "--suite", f"{root}/suites/{suite}.json", "--policy", f"ckpt:{ck}",
        "--action-noise", "0.0", "--out", od, "--device", "cuda:0", "--sampler", "ddim10",
        "--coherent-k", str(k), "--exec-horizon", str(e)] + flags}
jobs = []
ck0 = f"{R}/r7c/p2b/take_s{seeds[0]}/train/ckpt_020000.pt"
# reproduction check: defaults must equal TAKE's stored Phase 2b census scene for scene
jobs.append(ev(f"ref_s{seeds[0]}_f4", ck0, f"{R}/r7c/p3/ref_s{seeds[0]}/heldout_f4", SU["f4"], 1, 8, []))
for s in seeds:
    ck = f"{R}/r7c/p2b/take_s{s}/train/ckpt_020000.pt"
    for a, (k, e) in ARMS.items():
        o = f"{R}/r7c/p3/{a}_s{s}"
        for f, suite in SU.items():
            jobs.append(ev(f"{a}_s{s}_{f}", ck, f"{o}/heldout_{f}", suite, k, e, []))
        jobs.append(ev(f"{a}_s{s}_f4_both", ck, f"{o}/pert_f4_both", SU["f4"], k, e, SHK + BST))
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
