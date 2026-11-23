"""Web export of System 2 (toy_wm/lang): the language layer's ONNX graphs,
its manifest, and the cross-language fixtures web/tests/lang_*.test.ts
read. The checkpoint is an argument (it is swapped when the real one
lands); everything else is derived from the lab code.

  uv run python scripts/export_lang_web.py \\
      --ckpt runs/<lang run>/best.pt --lang-id <id> \\
      --corpus runs/r8_lang_eval_f5,runs/r8_lang_eval_f5x2 \\
      --n-per-kind 16 --pool 400 --seed 0 --max-trace 120 \\
      --load-workers 8 \\
      --loop-policy teacher:auto4_v2 --cadence 8 \\
      --loop-episodes "single_tile=suites/suite_f5_dev_v1.json#0#train,\\
single_ped=suites/suite_f5_dev_v1.json#2#train,\\
single_heldout_refs=suites/suite_f5_dev_v1.json#1#heldout_refs,\\
two_clause=suites/suite_f5x2_dev_v1.json#0#train,\\
refusal=suites/suite_f5_dev_v1.json#3#invalid,\\
false_done=suites/suite_f5x2_dev_v1.json#120#train,\\
timeout=suites/suite_f5x2_dev_v1.json#16#train" \\
      --out-model-dir web/public/model/lang --out-fixtures-dir web/fixtures

web/public/model/lang/ (gitignored; stale *.onnx there are removed first;
scripts/export_web.py only clears web/public/model/*.onnx, not this dir)
  manifest.json      vocabulary (word -> id, the checkpoint's own), the
                     special ids, the sequence layout (PREFIX_LEN, image
                     positions, MAX_SEQ_LEN), decode budgets (max trace,
                     max answer), the loop's done rule (`k_done` =
                     loop.K_DONE, 2) and --cadence, file names,
                     checkpoint provenance (path, step, sha256), the cache
                     dimensions (`kv`: layers, heads, head_dim) and the
                     parity-gate counts
  <id>_vision.onnx   frame float32 [1,128,128,3] (raw 0-255) ->
                     img_tokens float32 [1,64,H] (ToyVLM.encode_image_tokens,
                     normalisation and coordinate channels inside)
  <id>_decoder.onnx  ToyVLM.decode with a key/value cache (DecoderGraph):
                     img_tokens [1,64,H], ids int64 [1,n] (the tokens after
                     the cached ones; the first call passes the whole
                     prompt prefix, <IMG> placeholders at 2..65, with an
                     empty cache), past float32 [L,2,1,heads,Tp,d_k] ->
                     logits float32 [1,V] at the last new position,
                     present [L,2,1,heads,Tp+n,d_k]. The TS greedy loop
                     feeds each call only what it appended since the last
                     one; decoder passes are the same as
                     model.greedy_decode's

web/fixtures/ (committed)
  lang_io.json       the tokenizer twin's cases (raw text -> preprocess_text,
                     ids, unknown words), the generator grammar the TS chips
                     and the honest-truth parser mirror (tasks.py word sets
                     and phrasings), and n samples per call kind drawn with
                     the lab's own generators (LangDataset, sampling
                     settings from the checkpoint's training args, the
                     R9 #44 shares from the grammar note's EVALUATE
                     column) from --corpus: grounding (trained and
                     held-out reference combinations), done, question,
                     what now, each drawn twice: with every #44 knob at
                     0 (the pre-#44 strata, evaluate.existing_cfg) and
                     with the stack / new-question share at 1000 (stack
                     grounding incl. `cannot` refusals, stack done, stack
                     what now, what_on / is_on and stacked frames;
                     evaluate.new_cfg). --corpus must hold stack episodes
                     (e.g. runs/r9t/set_stack). Per sample:
                     the scene and the frame's draw state (the TS
                     rasteriser re-renders the frame byte-exact; sha256
                     given), prompt words, Python's greedy token ids and
                     words (model.greedy_decode, batch 1), the parsed
                     answer (loop.classify_grounding / classify_whatnow)
                     and the generator's gold answer.
  lang_loop.json     transcripts of real loop runs (loop.run_episode, the
                     torch System 2 of --ckpt, --loop-policy as the low
                     level): per call t, kind, prompt, trace, answer; the
                     actions taken (float32, base64), the termination, the
                     tracker verdict and when the episode tracker fired.
                     The rows above were picked so the checkpoints (prelim, then r8_lang_s1)
                     covers single and two-clause success, a refusal, a
                     false done and a timeout (the last two are the
                     teacher's own two-instruction failures, amendment
                     #13); with another checkpoint, check the printed
                     terminations still cover them (the TS test asserts
                     it) and re-pick rows if not.
                     web/tests/lang_loop.test.ts replays each through the
                     TS loop and engine with stub System 2 / low level.

Frames: the model input for every fixture sample is the frame the
rasteriser draws from the stored float32 state (the TS twin draws the same
bytes); how many of those equal the stored episode frame is reported.

Gate (the export fails loudly): for every fixture sample, a numpy twin of
the TS greedy loop (web/lib/lang.ts, cached decoder) over the ORT graphs
must produce exactly the token ids of Python's uncached greedy_decode. Max
|logit| difference on the first decode step and the smallest top-1 minus
top-2 margin over any decode step are reported (mismatches list their
sample's margin).
"""

import argparse
import base64
import glob
import hashlib
import json
import os

import numpy as np
import torch

from toy_wm.lang import loop as L
from toy_wm.lang import tasks
from toy_wm.lang.data import Corpus, LangDataset, SampleCfg, WhatnowCfg
from toy_wm.lang.evaluate import existing_cfg, new_cfg
from toy_wm.lang.facts import PEDESTAL
from toy_wm.lang.model import greedy_decode, load_checkpoint, norm_frames
from toy_wm.lang.system import tasks_vocab
from toy_wm.lang.vocab import (IMG_POS_START, MAX_SEQ_LEN, NUM_IMG_TOKENS,
                               PREFIX_LEN, SPECIAL_TOKENS, preprocess_text,
                               prompt_prefix_ids)
from toy_wm.world import raster
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.raster import OBS_PX
from toy_wm.world.scenes import load_suite
from toy_wm.world.scenes4 import OBJ_COLOR_NAMES, TILE_COLOR_NAMES

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = CONSTANTS
MAX_ANSWER = L.MAX_ANSWER
# raw strings for the tokenizer twin (case, punctuation, digits, unknown
# words, '.' kept as a token)
TOKENIZER_CASES = (
    "Put the red block on the cyan tile",
    "move the LEFT one to the pedestal, then put the green ball on the "
    "brown tile.",
    "Where is the red ball?",
    "what is the robot holding",
    "how many cubes",
    "is red on cyan",
    "put the purple block on the moon",
    "  push   the ball   onto the tile nearest the pedestal  ",
    "which is left: red or yellow?!",
    "pick up the red one and drop it",
    "red on cyan then green on pedestal",
    "it's 3.5 units",
)


# ------------------------------------------------------------------ graphs

class VisionGraph(torch.nn.Module):
    """Raw frame -> image tokens: VisionTokenEncoder.forward with the
    coordinate channels as a constant (the torch linspace exports as
    float64) and the /255 + NHWC -> NCHW of model.norm_frames inside."""

    def __init__(self, model):
        super().__init__()
        self.e = model.vision_token_encoder
        px = self.e.img_px
        self.register_buffer("coords", self.e._coord_channels(
            1, px, px, "cpu", torch.float32).clone())

    def forward(self, frame):
        import torch.nn.functional as F
        e = self.e
        x = (frame / 255.0).permute(0, 3, 1, 2)
        x = torch.cat([x, self.coords], dim=1)
        x = F.silu(e.conv1(x)); x = e.pool1(x)
        x = F.silu(e.conv2(x)); x = e.pool2(x)
        x = F.silu(e.conv3(x)); x = e.pool3(x)
        x = F.silu(e.conv4(x)); x = e.se4(x); x = e.pool4(x)
        x = x + e.pos_scale * e.pos_embed_2d
        tokens = x.permute(0, 2, 3, 1).reshape(1, NUM_IMG_TOKENS, x.shape[1])
        return e.ln(e.proj(tokens))


class DecoderGraph(torch.nn.Module):
    """ToyVLM.decode for batch 1 with a key/value cache. ids [1, n] are
    the n tokens after the `past` ones (past [L, 2, 1, heads, Tp, d_k];
    Tp = 0 for the first call, which carries the whole prompt prefix). A
    token at an image position (2..65) takes its image token instead of
    its embedding, as decode splices them; the mask is decode's prefix-LM
    mask (a query sees every key at or before it, and the 67-token image
    prefix sees itself whole), restricted to the new queries. Every
    position after the prefix is causal, so the cached keys and values
    are the ones a full recompute would produce. -> (logits [1, V] at the
    last new position, present [L, 2, 1, heads, Tp + n, d_k])."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, img_tokens, ids, past):
        import torch.nn.functional as F
        m = self.m
        n = ids.shape[1]
        tp = past.shape[4]
        s, ni = IMG_POS_START, NUM_IMG_TOKENS
        pos = torch.arange(n) + tp
        is_img = ((pos >= s) & (pos < s + ni))[None, :, None]
        idx = torch.clamp(pos - s, 0, ni - 1)
        emb = torch.where(is_img, img_tokens[:, idx], m.token_embedding(ids))
        typ = torch.where(is_img, m.vision_type, m.text_type)
        h = m.input_norm(emb + m.position_embedding(pos)[None] + typ)
        kpos = torch.arange(tp + n)
        mask = (kpos[None, :] <= pos[:, None]) | (
            (pos[:, None] < PREFIX_LEN) & (kpos[None, :] < PREFIX_LEN))
        present = []
        for li, blk in enumerate(m.transformer_blocks):
            a = blk.attn
            x = blk.norm1(h)
            q, k, v = (w(x).view(1, n, a.num_heads, a.d_k).transpose(1, 2)
                       for w in (a.W_q, a.W_k, a.W_v))
            k = torch.cat([past[li, 0], k], dim=2)
            v = torch.cat([past[li, 1], v], dim=2)
            present.append(torch.stack([k, v]))
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            h = h + a.W_o(ctx.transpose(1, 2).reshape(1, n, a.d_model))
            h = h + blk.ffn(blk.norm2(h))
        return (m.output_projection(m.final_norm(h[:, -1])),
                torch.stack(present))


def kv_dims(model) -> dict:
    blk = model.transformer_blocks[0].attn
    return {"layers": len(model.transformer_blocks),
            "heads": blk.num_heads, "head_dim": blk.d_k}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def export_graphs(model, out_dir: str, lang_id: str) -> tuple:
    vis = VisionGraph(model).eval()
    dec = DecoderGraph(model).eval()
    vpath = os.path.join(out_dir, f"{lang_id}_vision.onnx")
    dpath = os.path.join(out_dir, f"{lang_id}_decoder.onnx")
    fr = torch.zeros(1, OBS_PX, OBS_PX, 3)
    torch.onnx.export(vis, (fr,), vpath, input_names=["frame"],
                      output_names=["img_tokens"], opset_version=17,
                      dynamo=False)
    with torch.no_grad():
        it = vis(fr)
    kd = kv_dims(model)
    # traced on a mid-sequence call (both axes dynamic; Tp = 0 also runs)
    ids = torch.full((1, 2), SPECIAL_TOKENS["<FINAL>"], dtype=torch.long)
    past = torch.zeros(kd["layers"], 2, 1, kd["heads"], PREFIX_LEN + 3,
                       kd["head_dim"])
    torch.onnx.export(dec, (it, ids, past), dpath,
                      input_names=["img_tokens", "ids", "past"],
                      output_names=["logits", "present"],
                      dynamic_axes={"ids": {1: "n"}, "past": {4: "T"},
                                    "present": {4: "T_next"}},
                      opset_version=17, dynamo=False)
    return vpath, dpath


# ------------------------------------------------------- the TS greedy twin

def ort_greedy(sv, sd, tok, kd: dict, frame: np.ndarray, prompt_ids: list,
               max_trace: int, max_answer: int) -> tuple:
    """numpy twin of web/lib/lang.ts greedyDecode on the ORT graphs: the
    stop rules and budgets of model.greedy_decode for one row, the
    decoder fed only the tokens appended since its last call (KV cache).
    -> (trace ids, answer ids, first-step logits, smallest top-1 minus
    top-2 margin over the allowed tokens of any step)."""
    img = sv.run(["img_tokens"], {"frame": frame[None].astype(np.float32)})[0]
    seq = prompt_prefix_ids(tok, list(prompt_ids))
    past = np.zeros((kd["layers"], 2, 1, kd["heads"], 0, kd["head_dim"]),
                    dtype=np.float32)
    fed = 0
    special = sorted(tok.special_ids)
    trace, answer, first, margin = [], [], None, np.inf
    stage, count = 1, 0
    while stage < 3:
        lg, past = sd.run(["logits", "present"], {
            "img_tokens": img, "past": past,
            "ids": np.array([seq[fed:]], dtype=np.int64)})
        lg = lg[0]
        fed = len(seq)
        if first is None:
            first = lg.copy()
        allow = tok.think_end_id if stage == 1 else tok.final_end_id
        masked = lg.astype(np.float64).copy()
        for s in special:
            if s != allow:
                masked[s] = -np.inf
        nxt = int(np.argmax(masked))
        top2 = np.sort(masked)[-2:]
        margin = min(margin, float(top2[1] - top2[0]))
        count += 1
        if stage == 1:
            if nxt == tok.think_end_id:
                seq += [tok.think_end_id, tok.final_start_id]
                stage, count = 2, 0
                continue
            trace.append(nxt)
            seq.append(nxt)
            if count >= max_trace or len(seq) >= MAX_SEQ_LEN - 4:
                seq += [tok.think_end_id, tok.final_start_id]
                stage, count = 2, 0
        else:
            if nxt == tok.final_end_id:
                stage = 3
                continue
            answer.append(nxt)
            seq.append(nxt)
            if count >= max_answer or len(seq) >= MAX_SEQ_LEN - 1:
                stage = 3
    return trace, answer, first, margin


# ----------------------------------------------------------------- frames

def info_scene(info) -> dict:
    """SceneInfo -> the fields the TS rasteriser and grammar need."""
    return {"objects": [{"shape": s, "color_idx": OBJ_COLOR_NAMES.index(c)}
                        for s, c in zip(info.shapes, info.colours)],
            "tile_xa": info.tile_x[0], "tile_xb": info.tile_x[1],
            "tile_colors": [TILE_COLOR_NAMES.index(c)
                            for c in info.tile_colours],
            "ped_x": info.ped_x}


def render_state(scene: dict, state: dict) -> np.ndarray:
    """The obs frame raster.py draws for a scene + draw state (the same
    call World.render_obs makes)."""
    objs = [{"shape": o["shape"], "color_idx": o["color_idx"],
             "x": state["bodies"][i][0], "z": state["bodies"][i][1],
             "angle": 0.0} for i, o in enumerate(scene["objects"])]
    tiles = [(scene["tile_xa"], C.tile_colors[scene["tile_colors"][0]]),
             (scene["tile_xb"], C.tile_colors[scene["tile_colors"][1]])]
    hi = raster.draw_scene_hi(C, (state["eff_x"], state["eff_z"]),
                              state["grip"], objs, scene["ped_x"], tiles)
    return raster.downsample_to_obs(hi)


def draw_state(corpus, g: int) -> dict:
    p = corpus.priv[g]
    return {"eff_x": float(p[0]), "eff_z": float(p[1]),
            "grip": bool(corpus.grip[g]),
            "bodies": [[float(p[2 + 5 * i]), float(p[3 + 5 * i])]
                       for i in range(2)]}


# ---------------------------------------------------------------- samples

# The amendment-#44 sampling shares the fixture draws with: the EVALUATE
# column of research/artifacts/r9t_lang_grammar.md. The stack /
# new-question shares themselves are forced by evaluate.existing_cfg (0,
# the pre-#44 draws) and evaluate.new_cfg (1000, the new strata); these
# are the shares within those draws.
EVAL_GROUNDING_REFUSAL_PERMILLE = 250
EVAL_WHATNOW_STACK_TWO_PERMILLE = 300
EVAL_QUESTION_STACKED_PERMILLE = 500


def sample_cfg_from(ck: dict) -> SampleCfg:
    """The checkpoint's own training draw settings (fails if absent) with
    the evaluate column's #44 shares; keyword arguments throughout, so a
    field added to SampleCfg / WhatnowCfg cannot shift silently."""
    a = ck["args"]
    return SampleCfg(
        done_pos_frac=a["done_pos_frac"],
        done_near_weight=a["done_near_weight"],
        done_near_band=a["done_near_band"],
        done_contact_weight=a["done_contact_weight"],
        done_stack_permille=1000,            # forced by new_cfg / existing
        grounding_two_permille=a["grounding_two_permille"],
        grounding_stack_permille=1000,       # forced
        grounding_refusal_permille=EVAL_GROUNDING_REFUSAL_PERMILLE,
        question_new_permille=1000,          # forced
        question_stacked_permille=EVAL_QUESTION_STACKED_PERMILLE,
        whatnow=WhatnowCfg(
            none_permille=a["whatnow_none_permille"],
            x2_permille=a["whatnow_x2_permille"],
            x2_own_permille=a["whatnow_x2_own_permille"],
            s1_two_permille=a["whatnow_s1_two_permille"],
            stack_permille=1000,             # forced
            stack_two_permille=EVAL_WHATNOW_STACK_TWO_PERMILLE))


# the fixture's draws: (kind, split, stratum); stratum "old" draws with
# every #44 knob at 0 (evaluate.existing_cfg), "new" with the stack /
# new-question share at 1000 (evaluate.new_cfg)
DRAWS = (("grounding", "train", "old"), ("grounding", "heldout_refs", "old"),
         ("done", "train", "old"), ("question", "train", "old"),
         ("whatnow", "train", "old"),
         ("grounding", "train", "new"), ("grounding", "heldout_refs", "new"),
         ("done", "train", "new"), ("question", "train", "new"),
         ("whatnow", "train", "new"))


def category(kind: str, s) -> str:
    """Coverage class of a sample (selection only)."""
    m = s.meta
    if kind == "grounding":
        if m["gold"] == "none":
            return "none"
        if m["gold"] == "cannot":
            return f"cannot/{m['refusal']}"
        st = "stack/" if m["stack"] else ""
        return (f"{st}{m['n_clauses']}cl/"
                f"{'ho' if m['combo_heldout'] else 'tr'}")
    if kind == "done":
        return f"{'stack/' if m['stack'] else ''}{s.answer[0]}/{m['contact']}"
    if kind == "question":
        return m["qtype"] + (f"/{m['answer_kind']}" if "answer_kind" in m
                             else "")
    return (f"{'stack/' if m['stack'] else ''}{m['outcome']}/"
            f"{m['n_clauses']}")


def pick(pool: list, kind: str, n: int) -> list:
    """Deterministic coverage-first selection: round-robin over the
    pool's categories (sorted), in pool order within each, until n."""
    by = {}
    for g, s in pool:
        by.setdefault(category(kind, s), []).append((g, s))
    cats = sorted(by)
    out, k = [], 0
    while len(out) < n and any(by[c] for c in cats):
        c = cats[k % len(cats)]
        if by[c]:
            out.append(by[c].pop(0))
        k += 1
    if len(out) < n:
        raise SystemExit(f"{kind}: only {len(out)} samples in the pool")
    return out


def parsed(kind: str, answer: tuple) -> dict:
    if kind == "grounding":
        k, pairs = L.classify_grounding(answer)
        return {"kind": k, "pairs": [list(p) for p in pairs] if pairs
                else None}
    if kind == "whatnow":
        k, pair = L.classify_whatnow(answer)
        return {"kind": k, "pair": list(pair) if pair else None}
    return {"kind": "words", "words": list(answer)}


def fixture_samples(model, tok, sv, sd, corpus, cfg, n: int, pool_n: int,
                    seed: int, max_trace: int) -> tuple:
    kd = kv_dims(model)
    rows, gate = [], {"n": 0, "identical": 0, "max_first_logit_diff": 0.0,
                      "frames_equal_stored": 0, "mismatches": [],
                      "min_top2_margin": float("inf")}
    for kind, split, stratum in DRAWS:
        dcfg = existing_cfg(cfg) if stratum == "old" else new_cfg(cfg)
        stream = f"webfix/{seed}/{kind}/{split}" + (
            "" if stratum == "old" else "/new")
        ds = LangDataset(corpus, tok, {kind: 1.0}, split, stream, pool_n,
                         dcfg)
        pool = [ds.draw(i) for i in range(pool_n)]
        for g, s in pick(pool, kind, n):
            e = corpus.episode_of(g)
            scene = info_scene(e.info)
            st = draw_state(corpus, g)
            frame = render_state(scene, st)
            gate["frames_equal_stored"] += int(
                np.array_equal(frame, corpus.frame(g)))
            ids = tok.tokenize_words(s.prompt, False)
            (tr, an), = greedy_decode(model, tok,
                                      torch.from_numpy(frame.copy())[None],
                                      [ids], max_trace, MAX_ANSWER)
            otr, oan, first, margin = ort_greedy(sv, sd, tok, kd, frame,
                                                 ids, max_trace, MAX_ANSWER)
            gate["min_top2_margin"] = min(gate["min_top2_margin"], margin)
            with torch.no_grad():
                img = model.encode_image_tokens(norm_frames(
                    torch.from_numpy(frame.copy())[None]))
                seq = torch.tensor([prompt_prefix_ids(tok, ids)])
                tl = model.decode(img, seq)[0, -1].numpy()
            gate["max_first_logit_diff"] = max(
                gate["max_first_logit_diff"], float(np.abs(tl - first).max()))
            gate["n"] += 1
            same = (list(tr), list(an)) == (otr, oan)
            gate["identical"] += int(same)
            if not same:
                gate["mismatches"].append(
                    f"{kind}/{e.episode_id}/{corpus.time_of(g)} "
                    f"(min top-2 margin {margin:.3g})")
            ans_words = tuple(tok.decode_words(an))
            rows.append({
                "kind": kind, "split": split, "stratum": stratum,
                "category": category(kind, s),
                "corpus": os.path.basename(e.corpus.rstrip("/")),
                "episode_id": e.episode_id, "t": corpus.time_of(g),
                "scene": scene, "state": st,
                "frame_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
                "prompt": list(s.prompt), "prompt_ids": ids,
                "trace_ids": list(tr), "answer_ids": list(an),
                "trace": tok.decode_words(tr), "answer": list(ans_words),
                "parsed": parsed(kind, ans_words),
                "gold_trace": list(s.trace) if s.trace else [],
                "gold_answer": list(s.answer),
                "meta": {k: v for k, v in s.meta.items()
                         if k in ("combos", "combo_heldout", "valid",
                                  "n_clauses", "qtype", "outcome", "label",
                                  "contact", "pairs", "stack", "gold",
                                  "refusal", "answer_kind")},
            })
    return rows, gate


def tokenizer_cases(tok) -> list:
    out = []
    for text in TOKENIZER_CASES:
        pre = preprocess_text(text)
        tok.n_unk = 0
        ids = tok.tokenize(text, True)
        out.append({"text": text, "preprocessed": pre, "ids": ids,
                    "n_unk": tok.n_unk,
                    "unknown": [w for w in pre.split() if w not in tok.vocab]})
    tok.n_unk = 0
    return out


def grammar() -> dict:
    """tasks.py word sets and phrasings the TS grammar mirrors."""
    return {
        "obj_colours": list(tasks.OBJ_COLOURS),
        "tile_colours": list(tasks.TILE_COLOURS),
        "shape_words": list(tasks.SHAPE_WORDS),
        "shape_plurals": dict(tasks.SHAPE_PLURALS),
        "canon_shape": dict(tasks.CANON_SHAPE),
        "verbs": list(tasks.VERBS), "preps": list(tasks.PREPS),
        "obj_ref_kinds": list(tasks.OBJ_REF_KINDS),
        "dest_ref_kinds": list(tasks.DEST_REF_KINDS),
        "obj_dest_kinds": list(tasks.OBJ_DEST_KINDS),
        "obj_phrasings": {k: [list(p) for p in tasks.obj_phrasings(k)]
                          for k in tasks.OBJ_REF_KINDS},
        "dest_phrasings": {k: [list(p) for p in tasks.dest_phrasings(k)]
                           for k in tasks.ALL_DEST_KINDS},
        "heldout_combos": [list(c) for c in tasks.HELDOUT_COMBOS],
        "heldout_stack_combos": [list(c)
                                 for c in tasks.HELDOUT_STACK_COMBOS],
        "cannot": tasks.CANNOT,
        "refusal_reasons": list(tasks.REFUSAL_REASONS),
        "qtypes": list(tasks.QTYPES),
        "things": list(tasks.THINGS), "max_ux": tasks.MAX_UX,
        "max_clauses": tasks.MAX_CLAUSES, "then": tasks.THEN,
        "done": tasks.DONE, "none": tasks.NONE, "pedestal": PEDESTAL,
        "declared_words": sorted(tasks.declared_words()),
        "max_answer": MAX_ANSWER,
        "still_cap_factor": L.STILL_CAP_FACTOR,
        "t_max": C.t_max, "t_max_two_stage": C.t_max_two_stage,
    }


# ------------------------------------------------------------ loop records

def b64f32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(
        a, dtype=np.float32).tobytes()).decode()


def loop_episodes(spec: str, policy: str, model, tok, max_trace: int,
                  cadence: int) -> list:
    """Run loop.run_episode on each NAME=SUITE#ROW#WORDS (WORDS: a
    reference split of tasks.SPLITS, or `invalid` = tasks.invalid_clause
    for every bound pair, drawn from the same seeded stream)."""
    from toy_wm.data.collect import any_scene_from_dict
    from toy_wm.lang.facts import scene_info
    from toy_wm.world.rng import rng_for
    from toy_wm.world.scenes4 import scene4_to_dict
    from toy_wm.world.world import World
    out = []
    for item in spec.split(","):
        name, rest = item.split("=")
        suite_path, row, words = rest.split("#")
        srec = load_suite(suite_path)["scenes"][int(row)]
        scene = any_scene_from_dict(srec["scene"])
        if words == "invalid":
            info = scene_info(scene4_to_dict(scene))
            f0 = L.world_facts(C, World(scene, C), info)
            rng = rng_for(L.WORDS_STREAM + scene.scene_id)
            clauses = [tasks.invalid_clause(f0, rng, "train")
                       for _ in L.true_pairs(scene)]
        else:
            clauses = L.instruction_clauses(C, scene, words)
        low = L.TeacherLow(policy) if policy.startswith("teacher:") else None
        if low is None:
            raise SystemExit("--loop-policy must be teacher:<name> (the "
                             "transcripts replay its actions)")
        s2 = L.LearnedSystem2(model, tok, max_trace)
        rec, arrays = L.run_episode(C, scene, low, s2, clauses, cadence,
                                    False)
        sd = srec["scene"]
        pairs = sd["pairs"] if "pairs" in sd else [[sd["obj_slot"],
                                                     sd["goal_slot"]]]
        out.append({
            "name": name, "suite": os.path.basename(suite_path),
            "row": int(row), "words_from": words,
            "scene": {k: sd[k] for k in ("scene_id", "seed_path", "objects",
                                         "tile_xa", "tile_xb", "tile_colors",
                                         "ped_x", "eff_x0", "eff_z0")},
            "true_slots": pairs, "true_pairs": rec["true_pairs"],
            "words": rec["words"].split(), "k_done": L.K_DONE,
            "cadence": cadence, "t_max": rec["t_max"],
            "calls": [{"t": c["t"], "kind": c["kind"],
                       "prompt": c["prompt"].split(),
                       "trace": c.get("trace", "").split(),
                       "answer": c["answer"].split()} for c in rec["calls"]],
            "issues": rec["issues"],
            "actions_b64": b64f32(arrays["actions"]),
            "n_actions": int(len(arrays["actions"])),
            "termination": rec["termination"],
            "refusal_reason": rec["refusal_reason"],
            "success": rec["success"], "false_done": rec["false_done"],
            "steps": rec["steps"], "still_steps": rec["still_steps"],
            "T": rec["T"], "tracker_fired_t": rec["tracker_fired_t"],
            "canonical": rec["canonical"].split() if rec["canonical"]
            else None,
            "grounded_pairs": rec["grounded_pairs"],
        })
        print(f"loop {name}: {rec['termination']} success={rec['success']} "
              f"steps={rec['steps']} still={rec['still_steps']} "
              f"calls={rec['n_calls']} words={rec['words']!r}")
    return out


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description="System 2 web export")
    p.add_argument("--ckpt", required=True, help="System 2 checkpoint")
    p.add_argument("--lang-id", required=True,
                   help="short id; prefixes the ONNX file names")
    p.add_argument("--corpus", required=True,
                   help="comma list of episode dirs the samples come from")
    p.add_argument("--n-per-kind", type=int, required=True,
                   help="fixture samples per draw (grounding trained refs, "
                        "grounding held-out refs, done, question, what now; "
                        "each for the pre-#44 and the #44 strata)")
    p.add_argument("--pool", type=int, required=True,
                   help="candidate draws per kind (coverage selection)")
    p.add_argument("--seed", type=int, required=True,
                   help="sample stream seed")
    p.add_argument("--max-trace", type=int, required=True,
                   help="trace tokens decoded at most (the loop's)")
    p.add_argument("--load-workers", type=int, required=True)
    p.add_argument("--loop-policy", required=True,
                   help="teacher:<name>, the low level of the transcripts")
    p.add_argument("--cadence", type=int, required=True,
                   help="control steps between done calls (8)")
    p.add_argument("--loop-episodes", required=True,
                   help="comma list NAME=SUITE#ROW#WORDS, WORDS = train | "
                        "heldout_refs | invalid")
    p.add_argument("--out-model-dir", required=True)
    p.add_argument("--out-fixtures-dir", required=True)
    a = p.parse_args()

    import onnxruntime as ort
    os.makedirs(a.out_model_dir, exist_ok=True)
    os.makedirs(a.out_fixtures_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(a.out_model_dir, "*.onnx")):
        os.remove(stale)

    model, tok, ck = load_checkpoint(a.ckpt, "cpu")
    if tok.vocab != tasks_vocab():
        raise SystemExit(f"{a.ckpt}: vocabulary is not this code's declared "
                         "word set (retrain)")
    vpath, dpath = export_graphs(model, a.out_model_dir, a.lang_id)
    sv, sd = ort.InferenceSession(vpath), ort.InferenceSession(dpath)

    corpus = Corpus(a.corpus.split(","), C, a.load_workers)
    rows, gate = fixture_samples(model, tok, sv, sd, corpus,
                                 sample_cfg_from(ck), a.n_per_kind, a.pool,
                                 a.seed, a.max_trace)
    print(f"parity: {gate['identical']}/{gate['n']} identical greedy "
          f"decodes; first-step max |logit diff| "
          f"{gate['max_first_logit_diff']:.2e}; smallest top-1/top-2 "
          f"margin {gate['min_top2_margin']:.3g}; frames equal to stored "
          f"{gate['frames_equal_stored']}/{gate['n']}")
    if gate["identical"] != gate["n"]:
        raise SystemExit(f"PARITY FAIL: {gate['n'] - gate['identical']} "
                         f"samples decode differently: "
                         f"{gate['mismatches']}")

    with open(os.path.join(a.out_fixtures_dir, "lang_io.json"), "w") as f:
        json.dump({"max_trace": a.max_trace, "max_answer": MAX_ANSWER,
                   "vocab": tok.vocab, "grammar": grammar(),
                   "tokenizer": tokenizer_cases(tok), "samples": rows}, f,
                  separators=(",", ":"))

    episodes = loop_episodes(a.loop_episodes, a.loop_policy, model, tok,
                             a.max_trace, a.cadence)
    with open(os.path.join(a.out_fixtures_dir, "lang_loop.json"), "w") as f:
        json.dump({"policy": a.loop_policy, "lang_ckpt_sha256":
                   sha256_file(a.ckpt), "episodes": episodes}, f,
                  separators=(",", ":"))

    ckp = os.path.abspath(a.ckpt)
    manifest = {
        "id": a.lang_id,
        "vision_file": os.path.basename(vpath),
        "decoder_file": os.path.basename(dpath),
        "vocab": tok.vocab,
        "special": dict(SPECIAL_TOKENS),
        "layout": {"prefix_len": PREFIX_LEN, "img_pos_start": IMG_POS_START,
                   "num_img_tokens": NUM_IMG_TOKENS,
                   "max_seq_len": MAX_SEQ_LEN},
        "hidden_dim": model.cfg.hidden_dim,
        "kv": kv_dims(model),
        "max_trace": a.max_trace, "max_answer": MAX_ANSWER,
        "k_done": L.K_DONE, "cadence": a.cadence,
        "obs_px": OBS_PX, "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH,
        "ckpt": {"path": os.path.relpath(ckp, REPO)
                 if ckp.startswith(REPO + os.sep) else ckp,
                 "sha256": sha256_file(a.ckpt), "step": ck.get("step")},
        "bytes": {"vision": os.path.getsize(vpath),
                  "decoder": os.path.getsize(dpath)},
        "torch": torch.__version__,
        "parity": gate,
    }
    with open(os.path.join(a.out_model_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"exported {a.lang_id} -> {a.out_model_dir} "
          f"({manifest['bytes']}); fixtures -> {a.out_fixtures_dir}")


if __name__ == "__main__":
    main()
