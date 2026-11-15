"""System 2 tokenizer, model, dataset and a tiny end-to-end train + evaluate
run (toy_wm/lang). The corpus is 4 teacher episodes collected to a temp
dir (3 commanded + 1 commanded2, --bands all)."""

import json
import os

import numpy as np
import pytest
import torch

from toy_wm.data.collect import run_collection
from toy_wm.lang import evaluate as lang_eval
from toy_wm.lang import tasks as T
from toy_wm.lang import train as lang_train
from toy_wm.lang.data import AUX_NAMES, Corpus, LangDataset, collate
from toy_wm.lang.model import (ToyVLM, compute_weighted_loss, greedy_decode,
                               load_checkpoint, norm_frames, predict,
                               standard_config)
from toy_wm.lang.vocab import (PREFIX_LEN, SPECIAL_TOKENS, Tokenizer,
                               prepare_input_sequence)
from toy_wm.world.constants import CONSTANTS as C

MIX = {"grounding": 0.4, "done": 0.3, "question": 0.3}


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.from_words(T.declared_words())


@pytest.fixture(scope="module")
def corpus_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("lang_corpus")
    dirs = []
    for task, n, pol, name in (("commanded", 3, "teacher:auto4_v2", "c1"),
                               ("commanded2", 1, "teacher:auto4x2_v2", "c2")):
        d = str(root / name)
        run_collection("demos", None, n, f"lang_test_e2e/{name}", ["all"],
                       pol, 0.0, d, "", task, "ddpm100", "", 8, 1, None,
                       None, None)
        dirs.append(d)
    return dirs


@pytest.fixture(scope="module")
def corpus(corpus_dirs):
    return Corpus(corpus_dirs, C, 1)


def test_tokenizer_round_trip_and_unk(tok):
    for w, i in SPECIAL_TOKENS.items():
        assert tok.vocab[w] == i
    words = ["put", "the", "leftmost", "cube", "onto", "the", "tile",
             "nearest", "the", "pedestal", "red", "at", "17", "."]
    ids = tok.tokenize_words(words, False)
    assert tok.decode_words(ids) == words
    # deterministic in the word set, not its order
    again = Tokenizer.from_words(sorted(T.declared_words(), reverse=True))
    assert again.vocab == tok.vocab
    with pytest.raises(ValueError):
        tok.tokenize_words(["put", "the", "purple", "one"], False)
    before = tok.n_unk
    ids = tok.tokenize_words(["put", "the", "purple", "one"], True)
    assert ids[2] == tok.unk_token_id and tok.n_unk == before + 1


def test_sequence_layout_and_masks(tok):
    inp, tgt, rat, ans = prepare_input_sequence(
        tok, ("is", "red", "on", "cyan"), None, ("yes",))
    assert inp[PREFIX_LEN] == tok.user_token_id
    assert len(tgt) == len(inp) - 1
    assert sum(rat) == 1 and sum(ans) == 2          # </THINK>; yes </FINAL>
    sup = [t for t, m in zip(tgt, ans) if m]
    assert sup == [tok.vocab["yes"], tok.final_end_id]


def test_dataset_deterministic_and_balanced(corpus, tok):
    ds = LangDataset(corpus, tok, MIX, "train", "t/0", 600, 0.5, 4.0, 2.0)
    a, b = ds[17], ds[17]
    assert a["input_ids"] == b["input_ids"] and (a["frame"] == b["frame"]).all()
    assert a["frame"].shape == (128, 128, 3) and a["frame"].dtype == np.uint8
    kinds = [ds[i]["meta"]["kind"] for i in range(300)]
    for k in MIX:
        assert kinds.count(k) > 40
    dd = LangDataset(corpus, tok, {"done": 1.0}, "train", "t/1", 400, 0.5,
                     4.0, 2.0)
    labels = [dd[i]["meta"]["label"] for i in range(400)]
    assert 0.4 < np.mean(labels) < 0.6
    # the frame is the episode's stored observation at that step
    from toy_wm.data.schema import read_episode
    it = ds[3]["meta"]
    arr, _ = read_episode(os.path.join(it["corpus"], it["episode_id"] + ".npz"))
    assert (arr["obs"][it["t"]] == ds[3]["frame"]).all()


def test_model_forward_backward_shapes(corpus, tok):
    torch.manual_seed(0)
    m = ToyVLM(standard_config(tok, len(AUX_NAMES)))
    ds = LangDataset(corpus, tok, MIX, "train", "t/2", 8, 0.5, 4.0, 2.0)
    b = collate([ds[i] for i in range(4)], tok.pad_token_id)
    logits, aux = m(norm_frames(b["frames"]), b["input_ids"], True)
    B, L = b["input_ids"].shape
    assert logits.shape == (B, L, tok.get_vocab_size())
    assert aux.shape == (B, len(AUX_NAMES), 2)
    loss, rl, al, xl = compute_weighted_loss(
        logits, b["target_ids"], b["rat_mask"], b["ans_mask"], aux, b["aux"],
        tok.pad_token_id, {"rationale": 1.0, "answer": 1.0, "aux": 0.3})
    loss.backward()
    assert float(rl) == pytest.approx(np.log(tok.get_vocab_size()), rel=0.2)
    assert m.vision_token_encoder.conv1.weight.grad.abs().sum() > 0
    assert m.token_embedding.weight.grad.abs().sum() > 0
    assert all(p.grad is not None for p in m.parameters())


def test_prefix_lm_mask_and_padding_invariance(corpus, tok):
    torch.manual_seed(0)
    m = ToyVLM(standard_config(tok, len(AUX_NAMES))).eval()
    ds = LangDataset(corpus, tok, {"question": 1.0}, "train", "t/3", 2, 0.5,
                     4.0, 2.0)
    it = ds[0]
    fr = norm_frames(torch.from_numpy(it["frame"].copy()).unsqueeze(0))
    ids = torch.tensor([it["input_ids"]])
    with torch.no_grad():
        base = m(fr, ids, False)
        padded = torch.cat([ids, torch.zeros(1, 9, dtype=torch.long)], 1)
        lp = m(fr, padded, False)
        changed = ids.clone()
        changed[0, -2] = tok.vocab["red"]
        lc = m(fr, changed, False)
    n = ids.shape[1]
    assert torch.allclose(base, lp[:, :n], atol=1e-5)
    assert torch.allclose(base[:, :n - 2], lc[:, :n - 2], atol=1e-5)
    assert not torch.allclose(base[:, n - 2:], lc[:, n - 2:])


def test_batched_greedy_equals_single(corpus, tok):
    torch.manual_seed(1)
    m = ToyVLM(standard_config(tok, len(AUX_NAMES))).eval()
    ds = LangDataset(corpus, tok, MIX, "train", "t/4", 3, 0.5, 4.0, 2.0)
    items = [ds[i] for i in range(3)]
    frames = torch.stack([torch.from_numpy(i["frame"].copy()) for i in items])
    prompts = [tok.tokenize_words(i["prompt"], False) for i in items]
    batched = greedy_decode(m, tok, frames, prompts, 6, 3)
    for i, it in enumerate(items):
        tr, an = predict(m, tok, it["frame"], list(it["prompt"]), 6, 3)
        assert tok.decode_words(batched[i][0]) == tr
        assert tok.decode_words(batched[i][1]) == an
        assert len(an) <= 3 and len(tr) <= 6


def test_end_to_end_train_and_evaluate(corpus_dirs, tmp_path):
    out = str(tmp_path / "run")
    dirs = ",".join(corpus_dirs)
    res = lang_train.main([
        "--corpus", dirs, "--eval-corpus", corpus_dirs[0], "--steps", "30",
        "--batch", "4", "--lr", "5e-4", "--seed", "0", "--device", "cpu",
        "--out", out, "--mix", "grounding:0.4,done:0.3,question:0.3",
        "--eval-every", "15", "--eval-samples", "4", "--done-pos-frac", "0.5",
        "--done-near-weight", "4", "--done-near-band", "2",
        "--perception-warmup-steps", "5", "--num-workers", "0",
        "--load-workers", "1", "--amp", "off", "--log-every", "10"])
    assert res["steps"] == 30
    logs = [json.loads(x) for x in open(os.path.join(out, "train_log.jsonl"))]
    tr = [r for r in logs if r["type"] == "train"]
    assert tr[-1]["loss"] < tr[0]["loss"] or tr[-1]["ans"] < tr[0]["ans"]
    model, tok2, ck = load_checkpoint(os.path.join(out, "ckpt.pt"), "cpu")
    assert ck["step"] == 30 and tok2.vocab == Tokenizer.from_words(
        T.declared_words()).vocab
    ev = lang_eval.main([
        "--ckpt", os.path.join(out, "ckpt.pt"), "--corpus", dirs,
        "--n-grounding", "6", "--n-done", "6", "--n-question", "6",
        "--seed", "0", "--device", "cpu", "--batch", "18",
        "--done-pos-frac", "0.5", "--done-near-weight", "4",
        "--done-near-band", "2", "--load-workers", "1", "--max-trace", "6",
        "--out", str(tmp_path / "eval.json")])
    saved = json.load(open(tmp_path / "eval.json"))
    assert saved["n"] == {"grounding": 6, "done": 6, "question": 6}
    for k in ("trained_refs", "heldout_refs", "should_be_none",
              "wrongly_none", "trace"):
        assert k in saved["grounding"]
    assert set(saved["done"]["per_band"]) == set(T.DONE_BANDS)
    assert set(saved["questions"]["per_type"]) == set(T.QTYPES)
    assert set(saved["by_episode_pairing"]) == {"trained", "never_trained"}
    assert ev["prompt_unk_tokens"] == 0
