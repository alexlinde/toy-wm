"""System 2 evaluation by greedy decoding (amendment #9 bars G / D / Q,
amendment #11 bar N).

On the given corpus dirs, with fixed sample counts and a seed:
- grounding: half the samples from the trained reference combinations,
  half from the held-out ones (one or two clauses, --grounding-two-
  permille); exact match of the answer on trained refs / held-out refs
  (all samples and valid-only), each also split one- vs two-clause, `none`
  given when it should be (gold none) and given when it should not (gold
  valid), per (object, destination) reference combination (one clause);
- done (label: finished = delivered and let go of): drawn like training
  (label-balanced, near-line- and contact-weighted; weights are
  arguments); accuracy overall, per distance band (tasks.DONE_BANDS: <=3 u
  finished / <=3 u otherwise / 3-3.5 / 3.5-5 / 5-6.5 / 6.5-7 / >7) and per
  contact class (tasks.CONTACT_CLASSES: delivered & clear / delivered &
  effector within CLEAR_GAP / not delivered), false-yes and false-no rates
  per stratum, and the 3.5-6.5 u aggregate (D-ii);
- questions: exact match per question type;
- what now (canonical prompts): drawn like training (WhatnowSampler; the
  proportions are arguments); exact match overall, by outcome class
  (clause1 / clause2 / done / none), by one vs two clauses, by asked
  pairing (any clause on a never-trained pairing) and by draw mode;
- trace exact match (grounding, questions, what now);
every block also split by frames from never-trained-pairing episodes vs
trained ones (`by_episode_pairing`).

EXISTING vs NEW strata (R9 amendment #44). The four blocks above are drawn
with every #44 knob at 0 (no stack clause, no new question type, no
stacked-frame preference), which reproduces the pre-#44 draws exactly, so
they stay comparable with earlier figures. The new strata are drawn on
their own streams with the stack / new-question share forced to 1000 and
the other #44 knobs as given:
- stack_grounding (--n-stack-grounding, half trained / half held-out
  stack combinations): exact match per split (all, allowed-only),
  refusals (gold `cannot`: said `cannot`) by reason, `none` when due,
  wrongly `cannot`, one vs two clauses;
- stack_done (--n-stack-done): the done block on stack candidates;
- stack_whatnow (--n-stack-whatnow): exact match by outcome and clauses;
- new_questions (--n-new-question): what_on / is_on, by destination kind
  and answer kind;
- where_stacked (--n-where-stacked): `where` asked of an object resting
  on the other object (gold `<colour> <shape>`);
`new_strata` lists the eight headline numbers the #44 bars read.
One JSON.

  python -m toy_wm.lang.evaluate --ckpt OUT/best.pt --corpus E1,E2 \\
      --n-grounding 2000 --n-done 2000 --n-question 2000 --seed 0 \\
      --device cpu --batch 64 --done-pos-frac 0.5 --done-near-weight 4 \\
      --done-near-band 2 --done-contact-weight 4 \\
      --grounding-two-permille 300 --load-workers 4 --n-whatnow 2000 \\
      --whatnow-none-permille 30 --whatnow-x2-permille 500 \\
      --whatnow-x2-own-permille 750 --whatnow-s1-two-permille 500 \\
      --whatnow-stack-permille 1000 --whatnow-stack-two-permille 300 \\
      --done-stack-permille 1000 --grounding-stack-permille 1000 \\
      --grounding-refusal-permille 250 --question-new-permille 1000 \\
      --question-stacked-permille 500 --n-stack-grounding 2000 \\
      --n-stack-done 2000 --n-stack-whatnow 2000 --n-new-question 2000 \\
      --n-where-stacked 500 --out eval.json
"""

import argparse
import dataclasses
import json
import sys
import time

import torch

from toy_wm.world.constants import CONSTANTS
from toy_wm.lang import tasks
from toy_wm.lang.data import (Corpus, LangDataset, SampleCfg, WhatnowCfg,
                              sample_meta)
from toy_wm.world.rng import rng_for
from toy_wm.lang.model import greedy_decode, load_checkpoint

MAX_ANSWER = 6           # answer tokens decoded at most (answers <= 5)
# where_stacked: draws of the where generator per item before giving up
WHERE_STACKED_TRIES = 200


def _rate(num: int, den: int):
    return round(num / den, 4) if den else None


def whatnow_cfg(a):
    """WhatnowCfg from the --whatnow-* arguments (train and evaluate)."""
    return WhatnowCfg(a.whatnow_none_permille, a.whatnow_x2_permille,
                      a.whatnow_x2_own_permille, a.whatnow_s1_two_permille,
                      a.whatnow_stack_permille, a.whatnow_stack_two_permille)


def sample_cfg(a, with_whatnow: bool) -> SampleCfg:
    """SampleCfg from the shared sampling arguments (train and evaluate)."""
    return SampleCfg(a.done_pos_frac, a.done_near_weight, a.done_near_band,
                     a.done_contact_weight, a.done_stack_permille,
                     a.grounding_two_permille, a.grounding_stack_permille,
                     a.grounding_refusal_permille, a.question_new_permille,
                     a.question_stacked_permille,
                     whatnow_cfg(a) if with_whatnow else None)


def existing_cfg(cfg: SampleCfg) -> SampleCfg:
    """cfg with every amendment-#44 knob at 0: the pre-#44 draws."""
    return dataclasses.replace(
        cfg, done_stack_permille=0, grounding_stack_permille=0,
        question_new_permille=0, question_stacked_permille=0,
        whatnow=None if cfg.whatnow is None else dataclasses.replace(
            cfg.whatnow, stack_permille=0))


def new_cfg(cfg: SampleCfg) -> SampleCfg:
    """cfg with the stack / new-question shares at 1000 (the new strata);
    refusal, two-clause and stacked-frame shares as given."""
    return dataclasses.replace(
        cfg, done_stack_permille=1000, grounding_stack_permille=1000,
        question_new_permille=1000,
        whatnow=None if cfg.whatnow is None else dataclasses.replace(
            cfg.whatnow, stack_permille=1000))


def add_sampling_args(p) -> None:
    """The per-kind draw arguments shared by train and evaluate."""
    p.add_argument("--done-pos-frac", type=float, required=True,
                   help="share of done samples whose label is yes")
    p.add_argument("--done-near-weight", type=float, required=True,
                   help="relative weight of done candidates near the line")
    p.add_argument("--done-near-band", type=float, required=True,
                   help="'near' = |distance - tol_success| <= this, u")
    p.add_argument("--done-contact-weight", type=float, required=True,
                   help="relative weight of done candidates delivered but "
                        "with the effector within CLEAR_GAP (label no)")
    p.add_argument("--grounding-two-permille", type=int, required=True,
                   help="grounding: share (per mille) of two-clause prompts")
    p.add_argument("--whatnow-none-permille", type=int, required=True,
                   help="what now: share (per mille) naming a colour absent "
                        "from the frame")
    p.add_argument("--whatnow-x2-permille", type=int, required=True,
                   help="what now: share drawn from two-instruction "
                        "episodes' frames (when both kinds are present)")
    p.add_argument("--whatnow-x2-own-permille", type=int, required=True,
                   help="what now, two-instruction frames: share asked the "
                        "episode's own two instructions (else another valid "
                        "clause pair)")
    p.add_argument("--whatnow-s1-two-permille", type=int, required=True,
                   help="what now, single-instruction frames: share asked a "
                        "two-clause prompt (own instruction + another)")
    p.add_argument("--whatnow-stack-permille", type=int, required=True,
                   help="what now: share (per mille) with stack clauses "
                        "(evaluate: forced to 1000 / 0 on the new / "
                        "existing strata)")
    p.add_argument("--whatnow-stack-two-permille", type=int, required=True,
                   help="what now, stack draws: share in the two-clause "
                        "form 'A on a tile or the pedestal, then B on A'")
    p.add_argument("--done-stack-permille", type=int, required=True,
                   help="done: share (per mille) asking a stack clause "
                        "(evaluate: forced as above)")
    p.add_argument("--grounding-stack-permille", type=int, required=True,
                   help="grounding: share (per mille) with a stack clause "
                        "(evaluate: forced as above)")
    p.add_argument("--grounding-refusal-permille", type=int, required=True,
                   help="grounding, stack prompts: share (per mille) that "
                        "are refused ('cannot': the base is a ball, the "
                        "same object twice, or two clauses not of the "
                        "allowed form)")
    p.add_argument("--question-new-permille", type=int, required=True,
                   help="questions: share (per mille) of the new types "
                        "what_on / is_on (evaluate: forced as above)")
    p.add_argument("--question-stacked-permille", type=int, required=True,
                   help="questions of the location types (where, what_on, "
                        "is_on): share (per mille) asked on a frame where "
                        "one object rests on the other (evaluate: 0 on the "
                        "existing strata)")


def _draw(corpus, tok, kind: str, split: str, stream: str, n: int,
          cfg: SampleCfg) -> list:
    if kind != "whatnow":
        cfg = dataclasses.replace(cfg, whatnow=None)
    ds = LangDataset(corpus, tok, {kind: 1.0}, split, stream, n, cfg)
    out = []
    for i in range(n):
        g, s = ds.draw(i)
        out.append({"g": g, "sample": s, "meta": sample_meta(corpus, g, s)})
    return out


def _draw_where_stacked(corpus, stream: str, n: int) -> list:
    """n `where` questions on frames where one object rests on the other,
    each about the resting object (gold `<colour> <shape>`): item i draws
    a stacked frame and where questions from rng_for(f"{stream}/{i}")
    until one asks about that object."""
    st = corpus.stacked_frames
    if n and not len(st):
        raise ValueError("where_stacked: the corpus has no frame where one "
                         "object rests on the other")
    out = []
    for i in range(n):
        rng = rng_for(f"{stream}/{i}")
        g = int(st[rng.randbelow(len(st))])
        f = corpus.facts(g)
        for _ in range(WHERE_STACKED_TRIES):
            s = tasks.question_sample(f, rng, "where")
            if len(s.answer) == 2:
                break
        else:
            raise RuntimeError(f"where_stacked: item {i} found no question "
                               "about the resting object")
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


def _by_clauses(items: list) -> dict:
    return {str(n): _em([i for i in items if i["meta"]["n_clauses"] == n])
            for n in range(1, tasks.MAX_CLAUSES + 1)}


def grounding_metrics(items: list) -> dict:
    tr = [i for i in items if not i["meta"]["combo_heldout"]]
    ho = [i for i in items if i["meta"]["combo_heldout"]]
    gold_none = [i for i in items if not i["meta"]["valid"]]
    gold_valid = [i for i in items if i["meta"]["valid"]]
    said_none = sum(i["pred_answer"] == (tasks.NONE,) for i in gold_none)
    wrong_none = sum(i["pred_answer"] == (tasks.NONE,) for i in gold_valid)
    return {
        "trained_refs": _em(tr), "heldout_refs": _em(ho),
        "by_n_clauses": _by_clauses(items),
        "trained_refs_by_n_clauses": _by_clauses(tr),
        "heldout_refs_by_n_clauses": _by_clauses(ho),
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
        "per_combo_one_clause": {
            f"{o}+{d}": _em([i for i in items if i["meta"]["n_clauses"] == 1
                             and i["meta"]["combos"][0] == f"{o}+{d}"])
            for o in tasks.OBJ_REF_KINDS for d in tasks.DEST_REF_KINDS},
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
        "per_contact": {k: _done_block([i for i in items
                                        if i["meta"]["contact"] == k])
                        for k in tasks.CONTACT_CLASSES},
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
                         for q in tasks.QTYPES_OLD},
            "trace": _trace_em(items),
            "trace_per_type": {q: _trace_em([i for i in items
                                             if i["meta"]["qtype"] == q])
                               for q in tasks.QTYPES_OLD}}


def whatnow_metrics(items: list) -> dict:
    return {
        "overall": _em(items),
        "by_outcome": {o: _em([i for i in items
                               if i["meta"]["outcome"] == o])
                       for o in tasks.WHATNOW_OUTCOMES},
        "by_n_clauses": _by_clauses(items),
        "by_outcome_and_n_clauses": {
            f"{o}/{n}": _em([i for i in items if i["meta"]["outcome"] == o
                             and i["meta"]["n_clauses"] == n])
            for o in tasks.WHATNOW_OUTCOMES
            for n in range(1, tasks.MAX_CLAUSES + 1)},
        "by_asked_pairing": {
            "trained": _em([i for i in items
                            if not i["meta"]["pair_heldout"]]),
            "never_trained": _em([i for i in items
                                  if i["meta"]["pair_heldout"]])},
        "by_mode": {m: _em([i for i in items if i["meta"]["mode"] == m])
                    for m in ("own2", "other2", "own1", "mix2")},
        "trace": _trace_em(items),
    }


def stack_grounding_metrics(items: list) -> dict:
    tr = [i for i in items if not i["meta"]["combo_heldout"]]
    ho = [i for i in items if i["meta"]["combo_heldout"]]

    def gold(sub, k):
        return [i for i in sub if i["meta"]["gold"] == k]
    cannot = (tasks.CANNOT,)
    said_none = sum(i["pred_answer"] == (tasks.NONE,)
                    for i in gold(items, "none"))
    wrong_cannot = sum(i["pred_answer"] == cannot
                       for i in gold(items, "pairs"))
    return {
        "trained_refs": _em(tr), "heldout_refs": _em(ho),
        "trained_refs_allowed": _em(gold(tr, "pairs")),
        "heldout_refs_allowed": _em(gold(ho, "pairs")),
        "by_n_clauses": _by_clauses(items),
        "refusals": _em(gold(items, "cannot")),
        "refusals_by_split": {"trained": _em(gold(tr, "cannot")),
                              "heldout": _em(gold(ho, "cannot"))},
        "refusals_by_reason": {
            r: _em([i for i in items if i["meta"]["refusal"] == r])
            for r in tasks.REFUSAL_REASONS},
        "should_be_none": {"n": len(gold(items, "none")),
                           "said_none": said_none,
                           "rate": _rate(said_none, len(gold(items, "none")))},
        "wrongly_cannot": {"n": len(gold(items, "pairs")),
                           "said_cannot": wrong_cannot,
                           "rate": _rate(wrong_cannot,
                                         len(gold(items, "pairs")))},
        "per_combo_one_clause": {
            f"{o}+{d}": _em([i for i in items if i["meta"]["n_clauses"] == 1
                             and i["meta"]["combos"][0] == f"{o}+{d}"])
            for o in tasks.OBJ_REF_KINDS for d in tasks.OBJ_DEST_KINDS},
        "trace": _trace_em(items),
    }


def stack_done_metrics(items: list) -> dict:
    return {
        "overall": _done_block(items),
        "per_contact": {k: _done_block([i for i in items
                                        if i["meta"]["contact"] == k])
                        for k in tasks.CONTACT_CLASSES},
        "held": _done_block([i for i in items if i["meta"]["held"]]),
    }


def stack_whatnow_metrics(items: list) -> dict:
    return {
        "overall": _em(items),
        "by_outcome": {o: _em([i for i in items
                               if i["meta"]["outcome"] == o])
                       for o in tasks.WHATNOW_OUTCOMES},
        "by_n_clauses": _by_clauses(items),
        "by_mode": {m: _em([i for i in items if i["meta"]["mode"] == m])
                    for m in ("stack1", "stack2")},
        "trace": _trace_em(items),
    }


def new_question_metrics(items: list) -> dict:
    wo = [i for i in items if i["meta"]["qtype"] == "what_on"]
    io = [i for i in items if i["meta"]["qtype"] == "is_on"]
    return {
        "per_type": {q: _em([i for i in items if i["meta"]["qtype"] == q])
                     for q in tasks.QTYPES_NEW},
        "what_on_by_kind": {k: _em([i for i in wo
                                    if i["meta"]["on_kind"] == k])
                            for k in ("pedestal", "tile", "obj")},
        "what_on_by_answer": {k: _em([i for i in wo
                                      if i["meta"]["answer_kind"] == k])
                              for k in ("one", "nothing", "two", "none")},
        "is_on_by_kind": {k: _em([i for i in io
                                  if i["meta"]["dest_kind"] == k])
                          for k in ("pedestal", "tile", "obj")},
        "is_on_by_answer": {k: _em([i for i in io
                                    if i["meta"]["answer_kind"] == k])
                            for k in ("yes", "no", "none")},
        "trace_per_type": {q: _trace_em([i for i in items
                                         if i["meta"]["qtype"] == q])
                           for q in tasks.QTYPES_NEW},
    }


def new_strata(m: dict) -> dict:
    """The eight headline numbers the amendment-#44 bars read (>= 97%
    each); None where the block was not drawn."""
    def get(*path):
        x = m
        for k in path:
            if x is None:
                return None
            x = x[k]
        return x
    return {"stack_grounding_trained": get("stack_grounding",
                                           "trained_refs", "em"),
            "stack_grounding_unfamiliar": get("stack_grounding",
                                              "heldout_refs", "em"),
            "refusals": get("stack_grounding", "refusals", "em"),
            "stack_done": get("stack_done", "overall", "acc"),
            "stack_whatnow": get("stack_whatnow", "overall", "em"),
            "where_on_object": get("where_stacked", "em"),
            "what_on": get("new_questions", "per_type", "what_on", "em"),
            "is_on": get("new_questions", "per_type", "is_on", "em")}


def all_metrics(g: list, d: list, q: list, w: list) -> dict:
    return {"grounding": grounding_metrics(g) if g else None,
            "done": done_metrics(d) if d else None,
            "questions": question_metrics(q) if q else None,
            "whatnow": whatnow_metrics(w) if w else None}


def run(ckpt: str, dirs: list, n: dict, seed: int, device: str, batch: int,
        a, load_workers: int, max_trace: int) -> dict:
    """n: sample counts per block (grounding, done, question, whatnow,
    stack_grounding, stack_done, stack_whatnow, new_question,
    where_stacked)."""
    t0 = time.time()
    model, tok, ck = load_checkpoint(ckpt, device)
    corpus = Corpus(dirs, CONSTANTS, load_workers)
    tok.n_unk = 0
    base = sample_cfg(a, True)
    ex, nw = existing_cfg(base), new_cfg(base)

    def halves(stream, k, cfg):
        return (_draw(corpus, tok, "grounding", "train", f"{stream}_train",
                      k - k // 2, cfg)
                + _draw(corpus, tok, "grounding", "heldout_refs",
                        f"{stream}_heldout", k // 2, cfg)) if k else []

    def one(kind, stream, k, cfg):
        return _draw(corpus, tok, kind, "train", stream, k, cfg) if k else []
    g = halves(f"eval/{seed}/g", n["grounding"], ex)
    d = one("done", f"eval/{seed}/done", n["done"], ex)
    q = one("question", f"eval/{seed}/q", n["question"], ex)
    w = one("whatnow", f"eval/{seed}/w", n["whatnow"], ex)
    sg = halves(f"eval/{seed}/sg", n["stack_grounding"], nw)
    sd = one("done", f"eval/{seed}/sdone", n["stack_done"], nw)
    sw = one("whatnow", f"eval/{seed}/sw", n["stack_whatnow"], nw)
    nq = one("question", f"eval/{seed}/nq", n["new_question"], nw)
    ws = _draw_where_stacked(corpus, f"lang/eval/{seed}/ws",
                             n["where_stacked"])
    every = g + d + q + w + sg + sd + sw + nq + ws
    t1 = time.time()
    _decode_all(model, tok, corpus, every, batch, max_trace)
    t2 = time.time()
    new = {"stack_grounding": stack_grounding_metrics(sg) if sg else None,
           "stack_done": stack_done_metrics(sd) if sd else None,
           "stack_whatnow": stack_whatnow_metrics(sw) if sw else None,
           "new_questions": new_question_metrics(nq) if nq else None,
           "where_stacked": _em(ws) if ws else None}
    out = {
        "ckpt": ckpt, "ckpt_step": ck.get("step"), "corpus": dirs,
        "seed": seed, "n": {"grounding": len(g), "done": len(d),
                            "question": len(q), "whatnow": len(w),
                            "stack_grounding": len(sg), "stack_done": len(sd),
                            "stack_whatnow": len(sw), "new_question": len(nq),
                            "where_stacked": len(ws)},
        "sample_cfg": {k: v for k, v in vars(base).items()
                       if k != "whatnow"},
        "episodes": len(corpus.episodes), "frames": corpus.n_frames,
        "stacked_frames": int(len(corpus.stacked_frames)),
        "prompt_unk_tokens": tok.n_unk,
        "whatnow_cfg": vars(whatnow_cfg(a)) if (n["whatnow"]
                                                or n["stack_whatnow"])
        else None,
        **all_metrics(g, d, q, w),
        **new,
        "new_strata": new_strata(new),
        "by_episode_pairing": {
            "trained": all_metrics(*[[i for i in x
                                      if not i["meta"]["ep_heldout"]]
                                     for x in (g, d, q, w)]),
            "never_trained": all_metrics(*[[i for i in x
                                            if i["meta"]["ep_heldout"]]
                                           for x in (g, d, q, w)])},
        "seconds": {"load_and_draw": round(t1 - t0, 1),
                    "decode": round(t2 - t1, 1),
                    "decode_per_sample": round(
                        (t2 - t1) / max(1, len(every)), 4)},
        "examples": [{"kind": it["sample"].kind,
                      "prompt": " ".join(it["sample"].prompt),
                      "gold_trace": " ".join(it["sample"].trace or ()),
                      "pred_trace": " ".join(it["pred_trace"]),
                      "gold": " ".join(it["sample"].answer),
                      "pred": " ".join(it["pred_answer"])}
                     for x in (g, d, q, w, sg, sd, sw, nq, ws)
                     for it in x[:3]],
    }
    return out


def main(argv: list) -> dict:
    p = argparse.ArgumentParser(description="toy-wm System 2 evaluation")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--corpus", required=True, help="comma list of dirs")
    p.add_argument("--n-grounding", type=int, required=True)
    p.add_argument("--n-done", type=int, required=True)
    p.add_argument("--n-question", type=int, required=True)
    p.add_argument("--n-whatnow", type=int, required=True)
    p.add_argument("--n-stack-grounding", type=int, required=True,
                   help="stack grounding samples (half trained, half "
                        "held-out stack combinations)")
    p.add_argument("--n-stack-done", type=int, required=True)
    p.add_argument("--n-stack-whatnow", type=int, required=True)
    p.add_argument("--n-new-question", type=int, required=True,
                   help="what_on / is_on questions")
    p.add_argument("--n-where-stacked", type=int, required=True,
                   help="where questions about an object resting on the "
                        "other object")
    add_sampling_args(p)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--batch", type=int, required=True,
                   help="decoding batch size")
    p.add_argument("--load-workers", type=int, required=True)
    p.add_argument("--max-trace", type=int, default=120,
                   help="trace tokens decoded at most (gold traces <= ~50)")
    p.add_argument("--out", required=True, help="output JSON path")
    a = p.parse_args(argv)
    n = {"grounding": a.n_grounding, "done": a.n_done,
         "question": a.n_question, "whatnow": a.n_whatnow,
         "stack_grounding": a.n_stack_grounding,
         "stack_done": a.n_stack_done, "stack_whatnow": a.n_stack_whatnow,
         "new_question": a.n_new_question,
         "where_stacked": a.n_where_stacked}
    res = run(a.ckpt, a.corpus.split(","), n, a.seed, a.device, a.batch, a,
              a.load_workers, a.max_trace)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    gm, dm, qm = res["grounding"], res["done"], res["questions"]
    wm = res["whatnow"]
    print(f"[lang.eval] grounding trained {gm and gm['trained_refs']['em']} "
          f"heldout {gm and gm['heldout_refs']['em']} | done "
          f"{dm and dm['overall']['acc']} | questions "
          f"{qm and qm['overall']['em']} | what now "
          f"{wm and wm['overall']['em']} | new {res['new_strata']} -> "
          f"{a.out}", flush=True)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
