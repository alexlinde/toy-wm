"""R9 world-model trainer CLI (design §3): `python -m toy_wm.wm.train`.

All arguments required. --variant names one of the five pinned predictor
variants (R9 amendment #8; toy_wm/wm/model.py VARIANTS); batches are drawn
at that variant's supervision spacing from a variant-independent anchor
set, so runs of different variants see the same anchors seed for seed.
Linear warm-up then cosine to zero, AdamW and the
cudnn determinism flags as the policy trainer (toy_wm/train/train.py);
deterministic given --seed in the same way (seeded torch global RNG for
the init, a seeded CPU generator for the anchor draws). The FINAL
checkpoint OUT/ckpt.pt is the one of record (no model selection, no EMA).
Every --log-every steps a JSON line (step, the loss parts averaged over
the window_steps since the last line, lr, seconds, steps/s) is appended to
OUT/train_log.jsonl and printed. OUT/train_done.json closes the run.
"""

import argparse
import json
import math
import os
import sys
import time

import torch

from toy_wm.util import dep_versions, git_sha
from toy_wm.wm.dataset import load_wm_corpus
from toy_wm.wm.model import (VARIANTS, WorldModel, config_to_dict,
                             save_checkpoint, wm_config)
from toy_wm.world.constants import CONSTANTS_HASH
from toy_wm.world.rng import seed_from_path

MASK63 = (1 << 63) - 1
PARTS = ("total", "read", "forecast", "latent")


def main():
    p = argparse.ArgumentParser(description="toy-wm R9 world-model trainer")
    p.add_argument("--variant", required=True, choices=VARIANTS,
                   help="pinned predictor variant (R9 amendment #8)")
    p.add_argument("--demos", required=True,
                   help="DIR[@N][,DIR[@N]...]: corpora, @N = first N "
                        "episodes in index order")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log-every", type=int, required=True)
    a = p.parse_args()
    if a.steps < 1 or a.batch < 1 or a.log_every < 1 or a.warmup < 1:
        raise SystemExit("--steps, --batch, --log-every and --warmup must "
                         "be >= 1")

    ckpt_path = os.path.join(a.out, "ckpt.pt")
    log_path = os.path.join(a.out, "train_log.jsonl")
    for path in (ckpt_path, log_path):
        if os.path.exists(path):
            raise SystemExit(f"{path} exists: refusing to overwrite a run")
    os.makedirs(a.out, exist_ok=True)

    seed64 = seed_from_path(f"train/wm/{a.seed}")
    torch.manual_seed(seed64 & MASK63)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # provenance first: a repo without git must fail before training, not
    # at the checkpoint write after it
    repo = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    code_sha = git_sha(repo)
    versions = {**dep_versions(), "torch": torch.__version__}

    specs = a.demos.split(",")
    ds, report = load_wm_corpus(specs, a.device)
    print("DATASET:", json.dumps(report, indent=1), flush=True)

    cfg = wm_config(a.variant)
    model = WorldModel(cfg).to(a.device)
    n_params = sum(q.numel() for q in model.parameters())
    n_train = sum(q.numel() for q in model.parameters() if q.requires_grad)
    n_pred = sum(q.numel() for q in model.pred_mlp.parameters())
    print(f"world model variant={cfg.variant} params={n_params} "
          f"trainable={n_train} predictor={n_pred} "
          f"anchors={ds.n_anchors}", flush=True)

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                            lr=a.lr, betas=(0.95, 0.999), weight_decay=1e-6)

    def lr_lambda(step):
        if step < a.warmup:
            return (step + 1) / a.warmup
        t = (step - a.warmup) / max(1, a.steps - a.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen_idx = torch.Generator().manual_seed(seed64 & MASK63)

    t0 = time.time()
    t_last, s_last = t0, 0
    acc = {k: 0.0 for k in PARTS}
    n_acc = 0
    last_row = None
    model.train()
    with open(log_path, "a") as logf:
        for step in range(1, a.steps + 1):
            b = ds.batch(ds.draw(a.batch, gen_idx), cfg.sup_every)
            loss, parts = model.loss(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            acc["total"] += loss.item()
            for k in PARTS[1:]:
                acc[k] += parts[k].item()
            n_acc += 1
            if step % a.log_every == 0 or step == a.steps:
                now = time.time()
                row = {"step": step,
                       **{k: acc[k] / n_acc for k in PARTS},
                       "window_steps": n_acc,
                       "lr": sched.get_last_lr()[0],
                       "seconds": round(now - t0, 2),
                       "steps_per_s": round((step - s_last)
                                            / max(now - t_last, 1e-9), 3)}
                logf.write(json.dumps(row) + "\n")
                logf.flush()
                print(row, flush=True)
                last_row = row
                acc = {k: 0.0 for k in PARTS}
                n_acc = 0
                t_last, s_last = now, step

    seconds = time.time() - t0
    save_checkpoint(ckpt_path, model, {
        "step": a.steps, "seed": a.seed, "corpora": specs,
        "corpus_report": report, "argv": sys.argv,
        "code_git_sha": code_sha, "constants_hash": CONSTANTS_HASH,
        "versions": versions, "variant": cfg.variant,
        "n_params": n_params, "n_trainable": n_train,
        "n_predictor_params": n_pred,
    })
    done = {"steps": a.steps, "seconds": round(seconds, 1),
            "final_loss_parts": {k: last_row[k] for k in PARTS},
            "final_window_steps": last_row["window_steps"],
            "variant": cfg.variant, "n_params": n_params,
            "n_trainable": n_train, "n_predictor_params": n_pred,
            "config": config_to_dict(cfg),
            "dataset": report, "argv": sys.argv}
    with open(os.path.join(a.out, "train_done.json"), "w") as f:
        json.dump(done, f, indent=1)
    print(f"DONE world model variant={cfg.variant} seed={a.seed} "
          f"ckpt={ckpt_path} "
          f"wall={seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
