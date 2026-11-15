"""System 2 evaluation by greedy decoding (amendment #9 bars G / D / Q).

On the given corpus dirs, with fixed sample counts and a seed:
- grounding: half the samples from the trained reference combinations,
  half from the held-out ones; exact match of the answer on trained refs /
  held-out refs (all samples and valid-only), `none` given when it should
  be (gold none) and given when it should not (gold valid);
- done: drawn like training (label-balanced, near-line-weighted; weights
  are arguments); accuracy overall and per distance band
  (tasks.DONE_BANDS: <=3 u resting & released / <=3 u otherwise / 3-3.5 /
  3.5-5 / 5-6.5 / 6.5-7 / >7), false-yes and false-no rates per band, and
  the 3.5-6.5 u aggregate (D-ii);
- questions: exact match per question type;
- trace exact match (grounding, questions);
every block also split by frames from never-trained-pairing episodes vs
trained ones (`by_episode_pairing`). One JSON.

  python -m toy_wm.lang.evaluate --ckpt OUT/best.pt --corpus E1,E2 \\
      --n-grounding 2000 --n-done 2000 --n-question 2000 --seed 0 \\
      --device cpu --batch 64 --done-pos-frac 0.5 --done-near-weight 4 \\
      --done-near-band 2 --load-workers 4 --out eval.json
"""

import argparse
import json
import sys
import time

import torch

from toy_wm.world.constants import CONSTANTS
from toy_wm.lang import tasks
from toy_wm.lang.data import Corpus, LangDataset, sample_meta
from toy_wm.lang.model import greedy_decode, load_checkpoint

MAX_ANSWER = 4           # answer tokens decoded at most (answers <= 3)


def _rate(num: int, den: int):
    return round(num / den, 4) if den else None


def _draw(corpus, tok, kind: str, split: str, stream: str, n: int, a) -> list:
    ds = LangDataset(corpus, tok, {kind: 1.0}, split, stream, n,
                     a.done_pos_frac, a.done_near_weight, a.done_near_band)
    out = []
    for i in range(n):
        g, s = ds.draw(i)
        out.append({"g": g, "sample": s, "meta": sample_meta(corpus, g, s)})
    return out


def _decode_all(model, tok, corpus, items: list, batch: int,
                max_trace: int) -> None:
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        frames = torch.stack([torch.from_numpy(corpus.frame(it["g"]).copy())
                              for it in chunk])
        prompts = [tok.tokenize_words(it["sample"].prompt, True)
                   for it in chunk]
        for it, (tr, an) in zip(chunk, greedy_decode(model, tok, frames,
                                                     prompts, max_trace,
                                                     MAX_ANSWER)):
            it["pred_trace"] = tuple(tok.decode_words(tr))
            it["pred_answer"] = tuple(tok.decode_words(an))


def _em(items: list) -> dict:
    n = len(items)
    ok = sum(it["pred_answer"] == it["sample"].answer for it in items)
    return {"n": n, "correct": ok, "em": _rate(ok, n)}


def _trace_em(items: list) -> dict:
    t = [it for it in items if it["sample"].trace is not None]
    ok = sum(it["pred_trace"] == it["sample"].trace for it in t)
    return {"n": len(t), "correct": ok, "em": _rate(ok, len(t))}


def grounding_metrics(items: list) -> dict:
    tr = [i for i in items if not i["meta"]["combo_heldout"]]
    ho = [i for i in items if i["meta"]["combo_heldout"]]
    gold_none = [i for i in items if not i["meta"]["valid"]]
    gold_valid = [i for i in items if i["meta"]["valid"]]
    said_none = sum(i["pred_answer"] == (tasks.NONE,) for i in gold_none)
    wrong_none = sum(i["pred_answer"] == (tasks.NONE,) for i in gold_valid)
    return {
        "trained_refs": _em(tr), "heldout_refs": _em(ho),
        "trained_refs_valid": _em([i for i in tr if i["meta"]["valid"]]),
        "heldout_refs_valid": _em([i for i in ho if i["meta"]["valid"]]),
        "should_be_none": {"n": len(gold_none), "said_none": said_none,
                           "rate": _rate(said_none, len(gold_none))},
        "wrongly_none": {"n": len(gold_valid), "said_none": wrong_none,
                         "rate": _rate(wrong_none, len(gold_valid))},
        "valid_by_asked_pairing": {
            "trained": _em([i for i in gold_valid
                            if not i["meta"]["pair_heldout"]]),
            "never_trained": _em([i for i in gold_valid
                                  if i["meta"]["pair_heldout"]])},
        "per_combo": {f"{o}+{d}": _em([i for i in items
                                       if i["meta"]["obj_kind"] == o
                                       and i["meta"]["dest_kind"] == d])
                      for o in tasks.OBJ_REF_KINDS
                      for d in tasks.DEST_REF_KINDS},
        "trace": _trace_em(items),
    }


def _done_block(items: list) -> dict:
    pos = [i for i in items if i["meta"]["label"]]
    neg = [i for i in items if not i["meta"]["label"]]
    fy = sum(i["pred_answer"] == ("yes",) for i in neg)
    fn = sum(i["pred_answer"] == ("no",) for i in pos)
    ok = sum(i["pred_answer"] == i["sample"].answer for i in items)
    return {"n": len(items), "n_yes": len(pos), "n_no": len(neg),
            "acc": _rate(ok, len(items)),
            "false_yes": fy, "false_yes_rate": _rate(fy, len(neg)),
            "false_no": fn, "false_no_rate": _rate(fn, len(pos))}


def done_metrics(items: list) -> dict:
    return {
        "overall": _done_block(items),
        "per_band": {b: _done_block([i for i in items
                                     if i["meta"]["band"] == b])
                     for b in tasks.DONE_BANDS},
        "near_line_3.5_6.5": _done_block([i for i in items if i["meta"]["band"]
                                          in ("3.5-5", "5-6.5")]),
        "by_asked_pairing": {
            "trained": _done_block([i for i in items
                                    if not i["meta"]["pair_heldout"]]),
            "never_trained": _done_block([i for i in items
                                          if i["meta"]["pair_heldout"]])},
    }


def question_metrics(items: list) -> dict:
    return {"overall": _em(items),
            "per_type": {q: _em([i for i in items
                                 if i["meta"]["qtype"] == q])
                         for q in tasks.QTYPES},
            "trace": _trace_em(items),
            "trace_per_type": {q: _trace_em([i for i in items
                                             if i["meta"]["qtype"] == q])
                               for q in tasks.QTYPES}}


def all_metrics(g: list, d: list, q: list) -> dict:
    return {"grounding": grounding_metrics(g) if g else None,
            "done": done_metrics(d) if d else None,
            "questions": question_metrics(q) if q else None}


def run(ckpt: str, dirs: list, n_g: int, n_d: int, n_q: int, seed: int,
        device: str, batch: int, a, load_workers: int,
        max_trace: int) -> dict:
    t0 = time.time()
    model, tok, ck = load_checkpoint(ckpt, device)
    corpus = Corpus(dirs, CONSTANTS, load_workers)
    tok.n_unk = 0
    g = (_draw(corpus, tok, "grounding", "train", f"eval/{seed}/g_train",
               n_g - n_g // 2, a)
         + _draw(corpus, tok, "grounding", "heldout_refs",
                 f"eval/{seed}/g_heldout", n_g // 2, a)) if n_g else []
    d = _draw(corpus, tok, "done", "train", f"eval/{seed}/done", n_d, a) \
        if n_d else []
    q = _draw(corpus, tok, "question", "train", f"eval/{seed}/q", n_q, a) \
        if n_q else []
    t1 = time.time()
    _decode_all(model, tok, corpus, g + d + q, batch, max_trace)
    t2 = time.time()
    out = {
        "ckpt": ckpt, "ckpt_step": ck.get("step"), "corpus": dirs,
        "seed": seed, "n": {"grounding": len(g), "done": len(d),
                            "question": len(q)},
        "done_weights": {"pos_frac": a.done_pos_frac,
                         "near_weight": a.done_near_weight,
                         "near_band": a.done_near_band},
        "episodes": len(corpus.episodes), "frames": corpus.n_frames,
        "prompt_unk_tokens": tok.n_unk,
        **all_metrics(g, d, q),
        "by_episode_pairing": {
            "trained": all_metrics(*[[i for i in x
                                      if not i["meta"]["ep_heldout"]]
                                     for x in (g, d, q)]),
            "never_trained": all_metrics(*[[i for i in x
                                            if i["meta"]["ep_heldout"]]
                                           for x in (g, d, q)])},
        "seconds": {"load_and_draw": round(t1 - t0, 1),
                    "decode": round(t2 - t1, 1),
                    "decode_per_sample": round((t2 - t1)
                                               / max(1, len(g + d + q)), 4)},
        "examples": [{"kind": it["sample"].kind,
                      "prompt": " ".join(it["sample"].prompt),
                      "gold_trace": " ".join(it["sample"].trace or ()),
                      "pred_trace": " ".join(it["pred_trace"]),
                      "gold": " ".join(it["sample"].answer),
                      "pred": " ".join(it["pred_answer"])}
                     for it in (g[:3] + d[:3] + q[:3])],
    }
    return out


def main(argv: list) -> dict:
    p = argparse.ArgumentParser(description="toy-wm System 2 evaluation")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--corpus", required=True, help="comma list of dirs")
    p.add_argument("--n-grounding", type=int, required=True)
    p.add_argument("--n-done", type=int, required=True)
    p.add_argument("--n-question", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--batch", type=int, required=True,
                   help="decoding batch size")
    p.add_argument("--done-pos-frac", type=float, required=True)
    p.add_argument("--done-near-weight", type=float, required=True)
    p.add_argument("--done-near-band", type=float, required=True)
    p.add_argument("--load-workers", type=int, required=True)
    p.add_argument("--max-trace", type=int, default=120,
                   help="trace tokens decoded at most (gold traces <= ~50)")
    p.add_argument("--out", required=True, help="output JSON path")
    a = p.parse_args(argv)
    res = run(a.ckpt, a.corpus.split(","), a.n_grounding, a.n_done,
              a.n_question, a.seed, a.device, a.batch, a, a.load_workers,
              a.max_trace)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    gm, dm, qm = res["grounding"], res["done"], res["questions"]
    print(f"[lang.eval] grounding trained {gm and gm['trained_refs']['em']} "
          f"heldout {gm and gm['heldout_refs']['em']} | done "
          f"{dm and dm['overall']['acc']} | questions "
          f"{qm and qm['overall']['em']} -> {a.out}", flush=True)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
