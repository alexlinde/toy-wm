"""R8 Phase 4 (amendment #23): every job of the from-scratch retrain, one generator.
usage: python3 -I r8_p4_jobs.py <repo root> <python exe> <stage> <seed | policy seed M> <out.json>
stages (seed ignored unless noted):
  collect_teacher                      every teacher corpus (policy base corpora; System 2's x2, never-trained, validation, x2 test)
  train_base eval_base collect_take train_take eval_take      per policy seed
  lang_train lang_eval                 System 2 (variant D of #19: 2,400 x2 demos, never-trained teacher demos, 40k steps, final ckpt)
  sys                                  whole-system arms with policy seed M (SYS-2 trained phrasings, held-out phrasings)
All outputs under <root>/runs/r8p4. Recipe = #8 (WIDE) and #19/#22 (System 2), command lines as stripped in #24;
both policy stages add grounding co-training (--cotrain-ground 16, adopted in #40)."""
import json, shlex, sys
root, PY, stage, s, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
R = f"{root}/runs/r8p4"
SEEDS = (0, 1, 2)
SUITE = lambda n: f"{root}/suites/suite_{n}_v1.json"
SHK = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60"]
BST = ["--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
       "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
A4, A4X2 = "teacher:auto4_v2", "teacher:auto4x2_v2"
GND = ["--cotrain-ground", "16"]   # #40: adopted from pilot GND3, both policy stages
F5, F5REC = f"{R}/corpus_f5", f"{R}/corpus_f5rec"
X2 = f"{R}/lang_corpus_f5x2"
NT = [f"{R}/lang_nt_f5", f"{R}/lang_nt_f5rec", f"{R}/lang_nt_f5x2"]
DEV = [f"{R}/lang_dev_f5", f"{R}/lang_dev_f5x2"]
X2_TEST = f"{R}/lang_test_f5x2"
def base_dir(k): return f"{R}/wide/base_s{k}"
def base_ck(k): return f"{base_dir(k)}/ckpt_274000.pt"
def take_dir(k): return f"{R}/wide/take_s{k}"
def take_ck(k): return f"{take_dir(k)}/train/ckpt_040000.pt"
def tko(k): return f"{R}/tko_s{k}"
def rtk(k): return f"{R}/rtk_s{k}"
def lang(k): return f"{R}/lang_s{k}"
def demos(name, od, task, eps, ns, bands, teacher, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        PY, "-m", "toy_wm.data.collect", "--mode", "demos", "--action-noise", "0.0",
        "--task", task, "--episodes", str(eps), "--seed-namespace", ns, "--bands", bands,
        "--policy", teacher, "--out", od] + flags}
def census(name, policy, od, suite, flags):
    return {"name": name, "out": od, "done": f"{od}/index.json", "cmd": [
        PY, "-m", "toy_wm.data.collect", "--mode", "suite", "--suite", SUITE(suite),
        "--policy", policy, "--action-noise", "0.0", "--out", od] + flags}
def ck_census(name, ck, od, suite, flags):
    return census(name, f"ckpt:{ck}", od, suite, ["--device", "cuda:0"] + flags)
SAMP = ["--done-pos-frac", "0.5", "--done-near-weight", "4", "--done-near-band", "2", "--done-contact-weight", "8",
        "--whatnow-none-permille", "30", "--whatnow-x2-permille", "500", "--whatnow-x2-own-permille", "750",
        "--whatnow-s1-two-permille", "500"]
DEVSUITE = SUITE("f5_dev_small")
jobs = []
if stage == "collect_teacher":
    jobs += [demos("corpus_f5", F5, "commanded", 3000, "demos/r8/f5", "trained", A4, []),
             demos("corpus_f5rec", F5REC, "commanded_rec", 600, "demos/r8/f5rec", "trained", A4, []),
             demos("lang_corpus_f5x2", X2, "commanded2", 2400, "demos/r8/f5x2", "trained", A4X2, []),
             demos("lang_nt_f5", NT[0], "commanded", 800, "demos/r8/lang_nt/f5", "heldout", A4, []),
             demos("lang_nt_f5rec", NT[1], "commanded_rec", 160, "demos/r8/lang_nt/f5rec", "heldout", A4, []),
             demos("lang_nt_f5x2", NT[2], "commanded2", 600, "demos/r8/lang_nt/f5x2", "heldout", A4X2, []),
             census("lang_dev_f5", A4, DEV[0], "f5_dev", []),
             census("lang_dev_f5x2", A4X2, DEV[1], "f5x2_dev", []),
             census("lang_test_f5x2", A4X2, X2_TEST, "f5x2_heldout", [])]
elif stage == "train_base":
    jobs.append({"name": f"base_s{s}", "out": base_dir(s), "done": base_ck(s), "cmd": [
        PY, "-m", "toy_wm.train.train", "--demos", f"instr:{F5}", "--train-only-demos", f"instr:{F5REC}",
        "--steps", "274000", "--batch", "64", "--seed", str(s), "--lr", "1e-4",
        "--device", "cuda:0", "--out", base_dir(s), "--dev-suite", DEVSUITE, "--val-episodes", "20",
        "--warmup", "500", "--horizon", "16"] + GND})
elif stage == "eval_base":
    jobs += [ck_census(f"base_s{s}_f5", base_ck(s), f"{base_dir(s)}/heldout_f5", "f5_heldout", []),
             ck_census(f"base_s{s}_rec", base_ck(s), f"{base_dir(s)}/heldout_rec", "f5_recovery", [])]
elif stage == "collect_take":
    drv = ["--device", "cuda:0", "--takeover-driver", f"ckpt:{base_ck(s)}"]
    jobs += [demos(f"tko_s{s}", tko(s), "commanded", 600, "r8pert/tko", "trained", A4,
                   drv + ["--takeover-lo", "20", "--takeover-hi", "100"] + SHK + BST),
             demos(f"rtk_s{s}", rtk(s), "commanded_rec", 600, "r8pert/rtk", "trained", A4,
                   drv + ["--takeover-lo", "10", "--takeover-hi", "60"])]
elif stage == "train_take":
    # flock: one fine-tune at a time when the seed chains share one card (as in WIDE)
    jobs.append({"name": f"take_s{s}", "out": f"{take_dir(s)}/train", "done": take_ck(s), "cmd": [
        "flock", "/tmp/p4_take.lock", PY, "-m", "toy_wm.train.train", "--demos", f"instr:{F5}",
        "--train-only-demos", ",".join(f"instr:{d}" for d in (F5REC, tko(s), rtk(s))),
        "--init-ckpt", base_ck(s), "--steps", "40000", "--batch", "64", "--seed", str(s),
        "--lr", "5e-5", "--device", "cuda:0", "--out", f"{take_dir(s)}/train",
        "--dev-suite", DEVSUITE, "--val-episodes", "20", "--warmup", "500", "--horizon", "16"] + GND})
elif stage == "eval_take":
    jobs += [ck_census(f"take_s{s}_f5", take_ck(s), f"{take_dir(s)}/heldout_f5", "f5_heldout", []),
             ck_census(f"take_s{s}_rec", take_ck(s), f"{take_dir(s)}/heldout_rec", "f5_recovery", []),
             ck_census(f"take_s{s}_f5_both", take_ck(s), f"{take_dir(s)}/pert_f5_both", "f5_heldout", SHK + BST)]
elif stage == "lang_train":
    TRAIN = [F5, F5REC, X2] + NT + [d for k in SEEDS for d in (tko(k), rtk(k))]
    for k in SEEDS:
        cmd = [PY, "-m", "toy_wm.lang.train", "--corpus", ",".join(TRAIN), "--eval-corpus", ",".join(DEV),
               "--steps", "40000", "--batch", "64", "--lr", "5e-4", "--seed", str(k), "--device", "cuda:0",
               "--out", lang(k), "--mix", "grounding:0.35,done:0.3,question:0.15,whatnow:0.2"] + SAMP + [
               "--grounding-two-permille", "500", "--eval-every", "2000", "--eval-samples", "1024",
               "--perception-warmup-steps", "0", "--num-workers", "8", "--load-workers", "8", "--amp", "bf16"]
        # ckpt.pt is rewritten at every validation, so the done file is a marker written only after a clean exit
        jobs.append({"name": f"lang_s{k}", "out": lang(k), "done": f"{lang(k)}/TRAIN_DONE",
                     "cmd": ["bash", "-c", shlex.join(cmd) + f" && touch {lang(k)}/TRAIN_DONE"]})
elif stage == "lang_eval":
    TEST = [f"{take_dir(k)}/heldout_{c}" for k in SEEDS for c in ("f5", "rec")] + [X2_TEST]
    for k in SEEDS:
        od = f"{R}/lang_s{k}_test.json"
        jobs.append({"name": f"lang_eval_s{k}", "out": od, "done": od, "cmd": [
            PY, "-m", "toy_wm.lang.evaluate", "--ckpt", f"{lang(k)}/ckpt.pt", "--corpus", ",".join(TEST),
            "--n-grounding", "4000", "--n-done", "8000", "--n-question", "3000", "--n-whatnow", "3000"] + SAMP +
            ["--grounding-two-permille", "300", "--seed", "0", "--device", "cuda:0", "--batch", "256",
             "--load-workers", "8", "--max-trace", "120", "--out", od]})
elif stage == "sys":
    ARMS = [("sys2", "train", ("f5_heldout", "f5_recovery", "f5x2_heldout")),
            ("sys2h", "heldout_refs", ("f5_heldout", "f5_recovery"))]
    for k in SEEDS:
        for arm, refs, suites in ARMS:
            for su in suites:
                od = f"{R}/sys/{arm}_l{k}_{su}"
                jobs.append({"name": f"{arm}_l{k}_{su}", "out": od, "done": f"{od}/system.json", "cmd": [
                    PY, "-m", "toy_wm.lang.system", "--suite", SUITE(su), "--policy-ckpt", take_ck(s),
                    "--lang-ckpt", f"{lang(k)}/ckpt.pt", "--refs", refs, "--max-trace", "120", "--rows", "all",
                    "--device", "cuda:0", "--out", od]})
else:
    raise SystemExit(f"unknown stage {stage!r}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
