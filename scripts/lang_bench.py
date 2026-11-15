"""System 2 pace check: corpus load time and memory, dataset samples/s,
parameter count, training-step wall clock, and a few generated samples
per task (with the oracle-free trace grammar spelled out).

  python scripts/lang_bench.py --corpus D1,D2 --batch 64 --device cpu \\
      --steps 5 --load-workers 4 --n-samples 2000 --examples 3
"""

import argparse
import json
import time

import torch

from toy_wm.world.constants import CONSTANTS
from toy_wm.lang import tasks
from toy_wm.lang.data import AUX_NAMES, Corpus, LangDataset, SampleCfg, collate
from toy_wm.lang.model import (ToyVLM, compute_weighted_loss, norm_frames,
                               standard_config)
from toy_wm.lang.vocab import Tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--steps", type=int, required=True,
                   help="timed training steps (after one warm-up step)")
    p.add_argument("--load-workers", type=int, required=True)
    p.add_argument("--n-samples", type=int, required=True,
                   help="dataset items drawn for the samples/s figure")
    p.add_argument("--examples", type=int, required=True,
                   help="examples printed per task kind")
    a = p.parse_args()
    out = {}
    tok = Tokenizer.from_words(tasks.declared_words())
    out["vocab_size"] = tok.get_vocab_size()
    t0 = time.time()
    corpus = Corpus(a.corpus.split(","), CONSTANTS, a.load_workers)
    out["load_seconds"] = round(time.time() - t0, 2)
    out["frames"] = corpus.n_frames
    out["memory_bytes"] = corpus.memory_bytes()
    out["done_candidates"] = int(len(corpus.done_label))
    out["done_delivered"] = int(corpus.done_label.sum())
    mix = {"grounding": 0.4, "done": 0.3, "question": 0.3}
    ds = LangDataset(corpus, tok, mix, "train", "bench/0", a.n_samples,
                     SampleCfg(0.5, 4.0, 2.0, 1.0, 0, None, False))
    t0 = time.time()
    items = [ds[i] for i in range(a.n_samples)]
    out["dataset_samples_per_s_1proc"] = round(
        a.n_samples / (time.time() - t0), 1)
    out["max_tokens"] = max(len(i["input_ids"]) for i in items)
    shown = {k: 0 for k in tasks.KINDS}
    for it in items:
        k = it["meta"]["kind"]
        if shown[k] < a.examples:
            shown[k] += 1
            print(f"[{k}] {' '.join(it['prompt'])} | "
                  f"{' '.join(it['trace'] or ('-',))} | "
                  f"{' '.join(it['answer'])}")
    torch.manual_seed(0)
    model = ToyVLM(standard_config(tok, len(AUX_NAMES))).to(a.device)
    out["parameters"] = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    b = collate(items[:a.batch], tok.pad_token_id)
    times = []
    for s in range(a.steps + 1):
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        logits, aux = model(norm_frames(b["frames"].to(a.device)),
                            b["input_ids"].to(a.device), True)
        loss = compute_weighted_loss(
            logits, b["target_ids"].to(a.device), b["rat_mask"].to(a.device),
            b["ans_mask"].to(a.device), aux, b["aux"].to(a.device),
            tok.pad_token_id, {"rationale": 1.0, "answer": 1.0, "aux": 0.3})[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        if s:
            times.append(time.time() - t0)
    out["batch"] = a.batch
    out["batch_tokens"] = list(b["input_ids"].shape)
    out["step_seconds"] = round(sum(times) / len(times), 3)
    out["torch_threads"] = torch.get_num_threads()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
