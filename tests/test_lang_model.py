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
from toy_wm.lang.data import (AUX_NAMES, Corpus, DoneSampler, LangDataset,
                              SampleCfg, WhatnowCfg, WhatnowSampler, collate)
from toy_wm.lang.model import (ToyVLM, compute_weighted_loss, greedy_decode,
                               load_checkpoint, norm_frames, predict,
                               standard_config)
from toy_wm.lang.vocab import (PREFIX_LEN, SPECIAL_TOKENS, Tokenizer,
                               prepare_input_sequence)
from toy_wm.world.constants import CONSTANTS as C

MIX = {"grounding": 0.4, "done": 0.3, "question": 0.3}
CFG = SampleCfg(0.5, 4.0, 2.0, 4.0, 300, None, False)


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
    ds = LangDataset(corpus, tok, MIX, "train", "t/0", 600, CFG)
    a, b = ds[17], ds[17]
    assert a["input_ids"] == b["input_ids"] and (a["frame"] == b["frame"]).all()
    assert a["frame"].shape == (128, 128, 3) and a["frame"].dtype == np.uint8
    kinds = [ds[i]["meta"]["kind"] for i in range(300)]
    for k in MIX:
        assert kinds.count(k) > 40
    dd = LangDataset(corpus, tok, {"done": 1.0}, "train", "t/1", 400, CFG)
    labels = [dd[i]["meta"]["label"] for i in range(400)]
    assert 0.4 < np.mean(labels) < 0.6
    # the frame is the episode's stored observation at that step
    from toy_wm.data.schema import read_episode
    it = ds[3]["meta"]
    arr, _ = read_episode(os.path.join(it["corpus"], it["episode_id"] + ".npz"))
    assert (arr["obs"][it["t"]] == ds[3]["frame"]).all()


def test_whatnow_dataset_balance(corpus, tok):
    """Canonical what-now draws over the corpus (3 single + 1 two-
    instruction episodes): every outcome class of one- and two-clause
    prompts, ~3% `none`, all four modes; two-clause grounding at its
    share; the contact stratum of done is reachable."""
    cfg = SampleCfg(0.5, 4.0, 2.0, 4.0, 300, WhatnowCfg(30, 500, 750, 500),
                    False)
    n = 1200
    ds = LangDataset(corpus, tok, {"whatnow": 1.0}, "train", "t/w", n, cfg)
    metas = [ds.draw(i)[1].meta for i in range(n)]
    out = [m["outcome"] for m in metas]
    assert 0.01 < out.count("none") / n < 0.06
    assert {m["mode"] for m in metas} == {"own2", "other2", "own1", "mix2"}
    two = [m["outcome"] for m in metas if m["n_clauses"] == 2
           and m["outcome"] != "none"]
    one = [m["outcome"] for m in metas if m["n_clauses"] == 1
           and m["outcome"] != "none"]
    # (a class absent from a mode in this 4-episode corpus is not drawn
    # there, so the pooled two-clause shares are only roughly thirds)
    for k in ("clause1", "clause2", "done"):
        assert 0.15 < two.count(k) / len(two) < 0.5, (k, two)
    assert 0.35 < one.count("done") / len(one) < 0.65
    item = ds[5]
    assert item["meta"]["kind"] == "whatnow" and item["trace"]
    assert item["prompt"][1] == "on"                  # canonical
    with pytest.raises(ValueError, match="WhatnowCfg"):
        LangDataset(corpus, tok, {"whatnow": 1.0}, "train", "t/w", 2, CFG)
    gd = LangDataset(corpus, tok, {"grounding": 1.0}, "train", "t/g", 400,
                     cfg)
    gm = [gd.draw(i)[1].meta for i in range(400)]
    assert 0.2 < sum(m["n_clauses"] == 2 for m in gm) / 400 < 0.4
    dd = LangDataset(corpus, tok, {"done": 1.0}, "train", "t/dc", 400, cfg)
    contact = [dd.draw(i)[1].meta["contact"] for i in range(400)]
    assert contact.count("contact") > 20
    assert ds.whatnow is not None and dd.done.n_contact > 0


def test_skip_never_trained_questions(corpus, tok):
    """Flag on: no done / what-now draw asks a never-trained pair (the
    `none` path included) and the index shrinks by exactly those
    candidates / cells; flag off: the full, unchanged pool."""
    wc = WhatnowCfg(100, 500, 0, 500)      # no own2: its one cell set is all
    # never-trained in this 4-episode corpus (the build then fails loudly)
    on = SampleCfg(0.5, 4.0, 2.0, 4.0, 300, wc, True)
    off = SampleCfg(0.5, 4.0, 2.0, 4.0, 300, wc, False)
    nt = corpus.done_never_trained()
    assert 0 < nt.sum() < len(nt)
    for k in range(0, len(nt), 97):
        g, c = int(corpus.done_frame[k]), int(corpus.done_slot[k]) * 3 \
            + int(corpus.done_dest[k])
        assert nt[k] == T.pair_heldout(*corpus.cand_pair(g, c))
    d_on = DoneSampler(corpus, 0.5, 4.0, 2.0, 4.0, True)
    d_off = DoneSampler(corpus, 0.5, 4.0, 2.0, 4.0, False)
    assert d_off.n_total == len(nt) and d_off.n_excluded == 0
    assert d_off.n_pos + d_off.n_neg == len(nt)
    assert d_on.n_excluded == nt.sum()
    assert d_on.n_pos + d_on.n_neg == len(nt) - nt.sum()
    with pytest.raises(ValueError, match="own2"):
        WhatnowSampler(corpus, WhatnowCfg(100, 500, 500, 500), True)
    w_on = WhatnowSampler(corpus, wc, True)
    w_off = WhatnowSampler(corpus, wc, False)
    assert all(v == 0 for v in w_off.cells_excluded.values())
    assert w_off.cells_total == w_on.cells_total
    assert sum(w_on.cells_excluded.values()) > 0
    n = 600
    for kind in ("done", "whatnow"):
        ds_on = LangDataset(corpus, tok, {kind: 1.0}, "train", "t/nt", n, on)
        ds_off = LangDataset(corpus, tok, {kind: 1.0}, "train", "t/nt", n, off)
        assert not any(ds_on.draw(i)[1].meta["pair_heldout"]
                       for i in range(n))
        assert any(ds_off.draw(i)[1].meta["pair_heldout"] for i in range(n))
    lab = [LangDataset(corpus, tok, {"done": 1.0}, "train", "t/nt", n,
                       on).draw(i)[1].meta["label"] for i in range(n)]
    assert 0.4 < np.mean(lab) < 0.6


def test_model_forward_backward_shapes(corpus, tok):
    torch.manual_seed(0)
    m = ToyVLM(standard_config(tok, len(AUX_NAMES)))
    ds = LangDataset(corpus, tok, MIX, "train", "t/2", 8, CFG)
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
    ds = LangDataset(corpus, tok, {"question": 1.0}, "train", "t/3", 2, CFG)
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
    ds = LangDataset(corpus, tok, MIX, "train", "t/4", 3, CFG)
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
        "--out", out, "--mix",
        "grounding:0.3,done:0.3,question:0.2,whatnow:0.2",
        "--whatnow-none-permille", "30", "--whatnow-x2-permille", "500",
        "--done-contact-weight", "4", "--grounding-two-permille", "300",
        "--whatnow-x2-own-permille", "750", "--whatnow-s1-two-permille",
        "500",
        "--eval-every", "15", "--eval-samples", "4", "--done-pos-frac", "0.5",
        "--done-near-weight", "4", "--done-near-band", "2",
        "--perception-warmup-steps", "5", "--num-workers", "0",
        "--load-workers", "1", "--amp", "off", "--log-every", "10",
        "--skip-never-trained-questions", "0"])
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
        "--n-whatnow", "6", "--whatnow-none-permille", "30",
        "--done-contact-weight", "4", "--grounding-two-permille", "300",
        "--whatnow-x2-permille", "500", "--whatnow-x2-own-permille", "750",
        "--whatnow-s1-two-permille", "500",
        "--seed", "0", "--device", "cpu", "--batch", "18",
        "--done-pos-frac", "0.5", "--done-near-weight", "4",
        "--done-near-band", "2", "--load-workers", "1", "--max-trace", "6",
        "--out", str(tmp_path / "eval.json")])
    saved = json.load(open(tmp_path / "eval.json"))
    assert saved["n"] == {"grounding": 6, "done": 6, "question": 6,
                          "whatnow": 6}
    for k in ("by_outcome", "by_n_clauses", "by_outcome_and_n_clauses",
              "by_asked_pairing", "trace"):
        assert k in saved["whatnow"]
    for k in ("trained_refs", "heldout_refs", "should_be_none",
              "wrongly_none", "trace"):
        assert k in saved["grounding"]
    assert set(saved["done"]["per_band"]) == set(T.DONE_BANDS)
    assert set(saved["done"]["per_contact"]) == set(T.CONTACT_CLASSES)
    assert set(saved["questions"]["per_type"]) == set(T.QTYPES)
    assert set(saved["by_episode_pairing"]) == {"trained", "never_trained"}
    assert ev["prompt_unk_tokens"] == 0
