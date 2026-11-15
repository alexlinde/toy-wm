"""R8 Phase 2 (System 2 training + evaluation) and Phase 3 (system arms) jobs.
usage: python3 -I make_p23_jobs.py <main root> <wide runs root> <stage> <policy seed M> <variant A|B> <out.json>
stages: collect train eval sys
variant A = amendments #9/#11 arguments (x2 corpus 600); B = PILOT-2 (#16: x2 corpus 2,400, two-clause share 500, mixture, 40k steps);
C = PILOT-3 (#17: B + training never asks done / what-now about a never-trained pairing); D = PILOT-4 (#17: B + teacher demos of the
never-trained pairings in System 2's corpus). Checkpoint of record: the FINAL checkpoint ckpt.pt (#17)."""
import json, shlex, sys
root, wr, stage, M, var, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
R = f"{root}/runs"
SEEDS = (0, 1, 2)
SAMP = ["--done-pos-frac", "0.5", "--done-near-weight", "4", "--done-near-band", "2", "--done-contact-weight", "8",
        "--whatnow-none-permille", "30", "--whatnow-x2-permille", "500", "--whatnow-x2-own-permille", "750",
        "--whatnow-s1-two-permille", "500"]
B = {"x2": f"{R}/r8_lang_corpus_f5x2", "mix": "grounding:0.35,done:0.3,question:0.15,whatnow:0.2", "two": "500", "steps": "40000",
     "skip": "0", "extra": []}
V = {"A": {"x2": f"{R}/r8_lang_corpus_f5x2_600", "mix": "grounding:0.3,done:0.3,question:0.2,whatnow:0.2", "two": "300", "steps": "30000",
           "skip": "0", "extra": []},
     "B": B, "C": dict(B, skip="1"),
     "D": dict(B, extra=[f"{R}/r8_lang_nt_f5", f"{R}/r8_lang_nt_f5rec", f"{R}/r8_lang_nt_f5x2"])}[var]
TRAIN = [f"{wr}/r8_wide_corpus_f5", f"{wr}/r8_wide_corpus_f5rec", V["x2"]] + V["extra"] + \
        [f"{wr}/r8_wide_{k}_s{s}" for s in SEEDS for k in ("tko", "rtk")]
DEV = [f"{R}/r8_lang_dev_f5", f"{R}/r8_lang_dev_f5x2"]
X2_TEST = f"{R}/r8_lang_test_f5x2"
TEST = [f"{wr}/r8/wide/take_s{s}/heldout_{c}" for s in SEEDS for c in ("f5", "rec")] + [X2_TEST]
POL = f"{wr}/r8/wide/take_s{M}/train/ckpt_040000.pt"
def lang(s): return f"{R}/r8_lang_s{s}"
jobs = []
if stage == "collect":
    jobs.append({"name": "lang_test_f5x2", "out": X2_TEST, "done": f"{X2_TEST}/index.json", "cmd": [
        "python3", "-m", "toy_wm.data.collect", "--mode", "suite", "--suite", f"{root}/suites/suite_f5x2_heldout_v1.json",
        "--policy", "teacher:auto4x2_v2", "--action-noise", "0.0", "--out", X2_TEST]})
elif stage == "train":
    for s in SEEDS:
        cmd = [
            "python3", "-m", "toy_wm.lang.train", "--corpus", ",".join(TRAIN), "--eval-corpus", ",".join(DEV),
            "--steps", V["steps"], "--batch", "64", "--lr", "5e-4", "--seed", str(s), "--device", "cuda:0",
            "--out", lang(s), "--mix", V["mix"]] + SAMP + ["--grounding-two-permille", V["two"],
            "--eval-every", "2000", "--eval-samples", "1024", "--perception-warmup-steps", "0",
            "--num-workers", "8", "--load-workers", "8", "--amp", "bf16", "--skip-never-trained-questions", V["skip"]]
        # ckpt.pt is rewritten at every validation, so the done file is a marker written only after a clean exit
        jobs.append({"name": f"lang_s{s}", "out": lang(s), "done": f"{lang(s)}/TRAIN_DONE",
                     "cmd": ["bash", "-c", shlex.join(cmd) + f" && touch {lang(s)}/TRAIN_DONE"]})
elif stage == "eval":
    for s in SEEDS:
        od = f"{R}/r8_lang_s{s}_test.json"
        jobs.append({"name": f"lang_eval_s{s}", "out": od, "done": od, "cmd": [
            "python3", "-m", "toy_wm.lang.evaluate", "--ckpt", f"{lang(s)}/ckpt.pt", "--corpus", ",".join(TEST),
            "--n-grounding", "4000", "--n-done", "8000", "--n-question", "3000", "--n-whatnow", "3000"] + SAMP +
            ["--grounding-two-permille", "300", "--seed", "0", "--device", "cuda:0", "--batch", "256",
             "--load-workers", "8", "--max-trace", "120", "--out", od]})
elif stage == "sys":
    ARMS = [("sys1", "1", "train", ("f5_heldout", "f5_recovery")), ("sys2", "2", "train", ("f5_heldout", "f5_recovery", "f5x2_heldout")),
            ("sys2h", "2", "heldout_refs", ("f5_heldout", "f5_recovery"))]
    for s in SEEDS:
        for arm, k, refs, suites in ARMS:
            for su in suites:
                od = f"{R}/r8_sys/{arm}_l{s}_{su}"
                jobs.append({"name": f"{arm}_l{s}_{su}", "out": od, "done": f"{od}/system.json", "cmd": [
                    "python3", "-m", "toy_wm.lang.system", "--suite", f"{root}/suites/suite_{su}_v1.json",
                    "--policy-ckpt", POL, "--lang-ckpt", f"{lang(s)}/ckpt.pt", "--k-done", k, "--refs", refs,
                    "--sampler", "ddim10", "--noise-salt", "", "--exec-horizon", "8", "--coherent-k", "1",
                    "--max-trace", "120", "--rows", "all", "--device", "cuda:0", "--out", od]})
else:
    raise SystemExit(f"unknown stage {stage!r}")
json.dump(jobs, open(out, "w"), indent=1)
print(out, len(jobs))
