"""System 2 trainer (ported from toy-cot train_model.py).

Regime, as toy-cot: AdamW (betas 0.9 / 0.95, weight decay 0.01 except
embeddings, type vectors, positional scale and 1-d params), cosine LR with
a 3% linear warm-up, gradient clip 1.0, rationale / answer loss weights
1.0 / 1.0, auxiliary weight decaying 0.3 -> 0.1 over training, an optional
aux-only perception warm-up (its steps count toward --steps),
teacher-forced validation on fixed seeded sets (answer exact match per
set, trace token accuracy), best-by-validation tracking with toy-cot's
non-saturating tiebreak, JSONL logging. Data: data.LangDataset (training
grounding draws only the trained reference combinations).

  python -m toy_wm.lang.train --corpus D1,D2 --eval-corpus E1 \\
      --steps N --batch 64 --lr 5e-4 --seed 0 --device cpu --out OUT \\
      --mix grounding:0.3,done:0.3,question:0.2,whatnow:0.2 \\
      --done-contact-weight 4 --grounding-two-permille 300 \\
      --whatnow-none-permille 30 --whatnow-x2-permille 500 \\
      --whatnow-x2-own-permille 750 --whatnow-s1-two-permille 500 \\
      --eval-every 500 \\
      --eval-samples 512 --done-pos-frac 0.5 --done-near-weight 4 \\
      --done-near-band 2 --perception-warmup-steps 0 --num-workers 4 \\
      --load-workers 4 --amp off --skip-never-trained-questions 0

--skip-never-trained-questions 1 drops done / what-now questions that ask a
never-trained pair from the TRAINING sampler only (data.py docstring); the
validation sets (--eval-corpus) always ask every pair.

Outputs in OUT: ckpt.pt (last; carries config, vocabulary, args, step),
best.pt, train_log.jsonl, composition.json.
"""

import argparse
import functools
import json
import math
import os
import sys
import time

import numpy as np
import torch

from toy_wm.world.constants import CONSTANTS
from toy_wm.lang import tasks
from toy_wm.lang.data import (AUX_NAMES, Corpus, DoneSampler, LangDataset,
                              WhatnowSampler, collate, parse_mixture)
from toy_wm.lang.evaluate import add_sampling_args, sample_cfg
from toy_wm.lang.model import (ToyVLM, compute_weighted_loss, norm_frames,
                               save_checkpoint, standard_config)
from toy_wm.lang.vocab import Tokenizer

WARMUP_FRAC = 0.03                       # toy-cot: 3% of total steps
AUX_W0, AUX_W1 = 0.3, 0.1                # toy-cot's aux decay
PERCEPTION_WARMUP_WEIGHTS = {'rationale': 0.0, 'answer': 0.0, 'aux': 1.0}
VAL_SETS = (("grounding_train", {"grounding": 1.0}, "train"),
            ("grounding_heldout_refs", {"grounding": 1.0}, "heldout_refs"),
            ("done", {"done": 1.0}, "train"),
            ("question", {"question": 1.0}, "train"),
            ("whatnow", {"whatnow": 1.0}, "train"))


def build_param_groups(model: ToyVLM, wd: float) -> list:
    no_wd = {id(model.token_embedding.weight),
             id(model.position_embedding.weight),
             id(model.text_type), id(model.vision_type),
             id(model.vision_token_encoder.pos_embed_2d),
             id(model.vision_token_encoder.pos_scale)}
    decay, nodecay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (nodecay if id(p) in no_wd or p.ndim == 1 else decay).append(p)
    return [{'params': decay, 'weight_decay': wd},
            {'params': nodecay, 'weight_decay': 0.0}]


def lr_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * prog))


def loss_weights(step: int, warm: int, total: int) -> dict:
    if step < warm:
        return PERCEPTION_WARMUP_WEIGHTS
    frac = (step - warm) / max(1, total - warm - 1)
    return {'rationale': 1.0, 'answer': 1.0,
            'aux': AUX_W0 + min(1.0, frac) * (AUX_W1 - AUX_W0)}


def is_new_best(cand: tuple, best: tuple) -> bool:
    """toy-cot: lexicographic >= on (answer_em, trace tiebreak)."""
    if cand[0] != best[0]:
        return cand[0] > best[0]
    return cand[1] >= best[1]


def autocast_ctx(device: str, amp: str):
    if amp == "bf16":
        if not device.startswith("cuda"):
            raise ValueError("--amp bf16 needs a cuda device")
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@torch.no_grad()
def teacher_forced(model: ToyVLM, val: dict, device: str, amp: str) -> dict:
    """Per validation set: answer EM (whole answer span argmax-correct,
    incl. </FINAL>) and trace token accuracy."""
    model.eval()
    out = {}
    for name, batches in val.items():
        n = ok = rc = rt = 0
        for b in batches:
            with autocast_ctx(device, amp):
                logits = model(norm_frames(b["frames"].to(device)),
                               b["input_ids"].to(device), False)
            tgt = b["target_ids"].to(device)
            match = logits.argmax(-1) == tgt
            am = b["ans_mask"].to(device).bool()
            rm = b["rat_mask"].to(device).bool()
            ok += int(((match | ~am).all(1) & am.any(1)).sum())
            n += int(am.any(1).sum())
            rc += int((match & rm).sum())
            rt += int(rm.sum())
        out[name] = {"answer_em": ok / max(1, n),
                     "trace_token_acc": rc / max(1, rt), "n": n}
    model.train()
    return out


def composition(corpus: Corpus) -> dict:
    eps = corpus.episodes
    return {"episodes": len(eps), "frames": corpus.n_frames,
            "successes": sum(e.success for e in eps),
            "heldout_episodes": sum(e.heldout for e in eps),
            "takeover_episodes": sum(e.takeover for e in eps),
            "policies": sorted({e.policy_id for e in eps}),
            "done_candidates": int(len(corpus.done_label)),
            "done_finished": int(corpus.done_label.sum()),
            "done_delivered": int(corpus.done_deliv.sum()),
            "done_delivered_in_contact": int(
                (corpus.done_deliv & ~corpus.done_label).sum()),
            "memory_bytes": corpus.memory_bytes()}


def _done_comp(corpus: Corpus, cfg) -> dict:
    return DoneSampler(corpus, cfg.done_pos_frac, cfg.done_near_weight,
                       cfg.done_near_band, cfg.done_contact_weight,
                       cfg.skip_never_trained).composition()


def main(argv: list) -> dict:
    p = argparse.ArgumentParser(description="toy-wm System 2 trainer")
    p.add_argument("--corpus", required=True,
                   help="comma list of training corpus dirs (index.json)")
    p.add_argument("--eval-corpus", required=True,
                   help="comma list of validation corpus dirs")
    p.add_argument("--steps", type=int, required=True,
                   help="optimizer steps in all (incl. perception warm-up)")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True, help="cpu | cuda:0 ...")
    p.add_argument("--out", required=True)
    p.add_argument("--mix", required=True,
                   help="task mixture, e.g. grounding:0.4,done:0.3,question:0.3")
    add_sampling_args(p)
    p.add_argument("--eval-every", type=int, required=True)
    p.add_argument("--eval-samples", type=int, required=True,
                   help="teacher-forced validation samples per set (one "
                        "set per task kind in the mixture; grounding has "
                        "two: trained / held-out refs)")
    p.add_argument("--perception-warmup-steps", type=int, required=True,
                   help="aux-only steps at the start (0 = none)")
    p.add_argument("--num-workers", type=int, required=True)
    p.add_argument("--load-workers", type=int, required=True)
    p.add_argument("--amp", required=True, choices=["off", "bf16"])
    p.add_argument("--skip-never-trained-questions", type=int, required=True,
                   choices=[0, 1],
                   help="1 = the training sampler never asks a done / "
                        "what-now question about a never-trained pair "
                        "(validation always asks all pairs)")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the model (cuda)")
    p.add_argument("--log-every", type=int, default=50)
    a = p.parse_args(argv)
    if a.steps < 1 or a.batch < 1 or a.eval_every < 1 or a.eval_samples < 1:
        p.error("--steps, --batch, --eval-every, --eval-samples must be >= 1")
    if not 0 <= a.perception_warmup_steps < a.steps:
        p.error("--perception-warmup-steps must be in [0, steps)")

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    mix = parse_mixture(a.mix)
    with_wn = mix.get("whatnow", 0) > 0
    cfg = sample_cfg(a, with_wn, bool(a.skip_never_trained_questions))
    vcfg = sample_cfg(a, with_wn, False)       # validation asks every pair
    wcfg = cfg.whatnow
    tok = Tokenizer.from_words(tasks.declared_words())
    t0 = time.time()
    corpus = Corpus(a.corpus.split(","), CONSTANTS, a.load_workers)
    ecorpus = Corpus(a.eval_corpus.split(","), CONSTANTS, a.load_workers)
    comp = {"train": composition(corpus), "eval": composition(ecorpus),
            "load_seconds": round(time.time() - t0, 1),
            "vocab_size": tok.get_vocab_size(), "mix": mix,
            "aux_heads": list(AUX_NAMES),
            "whatnow_cfg": vars(wcfg) if wcfg else None,
            "skip_never_trained_questions": a.skip_never_trained_questions,
            "done_train": _done_comp(corpus, cfg) if "done" in mix else None,
            "done_eval": _done_comp(ecorpus, vcfg) if "done" in mix else None,
            "whatnow_train": (WhatnowSampler(corpus, wcfg,
                                             cfg.skip_never_trained
                                             ).composition()
                              if wcfg else None),
            "whatnow_eval": (WhatnowSampler(ecorpus, wcfg,
                                            vcfg.skip_never_trained
                                            ).composition()
                             if wcfg else None)}
    with open(os.path.join(a.out, "composition.json"), "w") as f:
        json.dump(comp, f, indent=1)
    print(f"[lang.train] train {comp['train']['episodes']} eps "
          f"{comp['train']['frames']} frames; eval "
          f"{comp['eval']['episodes']} eps; loaded in {comp['load_seconds']} s",
          flush=True)

    col = functools.partial(collate, pad_id=tok.pad_token_id)
    val = {}
    for name, m, split in VAL_SETS:
        if not any(mix.get(k, 0) > 0 for k in m):
            continue
        ds = LangDataset(ecorpus, tok, m, split, f"val/{name}",
                         a.eval_samples, vcfg)
        items = [ds[i] for i in range(len(ds))]
        val[name] = [col(items[k:k + a.batch])
                     for k in range(0, len(items), a.batch)]

    model = ToyVLM(standard_config(tok, len(AUX_NAMES))).to(a.device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    print(f"[lang.train] parameters {n_params:,}", flush=True)
    fmodel = torch.compile(model) if a.compile else model
    opt = torch.optim.AdamW(build_param_groups(model, 0.01), lr=a.lr,
                            betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    warm = int(WARMUP_FRAC * a.steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, warm, a.steps))
    ds = LangDataset(corpus, tok, mix, "train", f"train/{a.seed}",
                     a.steps * a.batch, cfg)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=a.batch, shuffle=False, collate_fn=col,
        num_workers=a.num_workers, persistent_workers=a.num_workers > 0,
        prefetch_factor=4 if a.num_workers > 0 else None,
        pin_memory=a.device.startswith("cuda"), drop_last=True)
    log_path = os.path.join(a.out, "train_log.jsonl")
    open(log_path, "w").close()
    best = (-1.0, -1.0)
    run = {"loss": 0.0, "rat": 0.0, "ans": 0.0, "aux": 0.0, "n": 0}
    t_start = time.time()
    t_last = t_start
    step = 0
    model.train()
    for b in dl:
        w = loss_weights(step, a.perception_warmup_steps, a.steps)
        frames = norm_frames(b["frames"].to(a.device, non_blocking=True))
        inp = b["input_ids"].to(a.device, non_blocking=True)
        tgt = b["target_ids"].to(a.device, non_blocking=True)
        with autocast_ctx(a.device, a.amp):
            logits, aux = fmodel(frames, inp, True)
        loss, rl, al, xl = compute_weighted_loss(
            logits, tgt, b["rat_mask"].to(a.device),
            b["ans_mask"].to(a.device), aux, b["aux"].to(a.device),
            tok.pad_token_id, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        for k, v in (("loss", loss), ("rat", rl), ("ans", al), ("aux", xl)):
            run[k] += float(v.detach())
        run["n"] += 1
        if step % a.log_every == 0 or step == a.steps:
            now = time.time()
            rec = {"step": step, **{k: run[k] / run["n"] for k in
                                    ("loss", "rat", "ans", "aux")},
                   "lr": opt.param_groups[0]["lr"], "weights": w,
                   "sec_per_step": (now - t_last) / run["n"],
                   "elapsed": now - t_start}
            print(f"[lang.train] step {step} loss {rec['loss']:.4f} "
                  f"(trace {rec['rat']:.3f} ans {rec['ans']:.3f} "
                  f"aux {rec['aux']:.3f}) {rec['sec_per_step']:.3f} s/step",
                  flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"type": "train", **rec}) + "\n")
            run = {"loss": 0.0, "rat": 0.0, "ans": 0.0, "aux": 0.0, "n": 0}
            t_last = now
        if step % a.eval_every == 0 or step == a.steps:
            v = teacher_forced(model, val, a.device, a.amp)
            tot = sum(x["n"] for x in v.values())
            em = sum(x["answer_em"] * x["n"] for x in v.values()) / max(1, tot)
            ta = sum(x["trace_token_acc"] * x["n"] for x in v.values()) \
                / max(1, tot)
            extra = {"args": vars(a), "step": step, "val": v,
                     "n_params": n_params}
            save_checkpoint(os.path.join(a.out, "ckpt.pt"), model, tok, extra)
            if step > a.perception_warmup_steps and is_new_best((em, ta), best):
                best = (em, ta)
                save_checkpoint(os.path.join(a.out, "best.pt"), model, tok,
                                extra)
            print(f"[lang.train] val step {step}: answer EM {em:.3f} trace "
                  f"token acc {ta:.3f} " + " ".join(
                      f"{k}={x['answer_em']:.3f}" for k, x in v.items()),
                  flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"type": "val", "step": step, "val": v,
                                    "answer_em": em,
                                    "trace_token_acc": ta}) + "\n")
        if step >= a.steps:
            break
    return {"steps": step, "n_params": n_params, "best": best,
            "seconds": time.time() - t_start}


if __name__ == "__main__":
    main(sys.argv[1:])
