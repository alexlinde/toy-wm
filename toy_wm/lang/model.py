"""The language-layer model: the sibling project toy-cot's ToyVLM retargeted to a 128 px frame.

Ported faithfully (toy-cot model.py / utils_loss.py): a small CNN with
always-on (x, y) coordinate channels and a squeeze-and-excitation block ->
64 image tokens on an 8 x 8 grid with learned 2-D positional embeddings ->
spliced at fixed positions 2..65 of a 6-layer, 4-head, 256-wide pre-LN
decoder with prefix-LM attention (bidirectional within the 67-token image
prefix, causal after), a weight-tied LM head, Xavier init, GPT-style small
embedding init, and auxiliary heads over attention-pooled image tokens.

Changes (each forced by this world):
- 128 px input: one more conv + 2x2 average-pool stage, so the encoder
  still emits 8 x 8 = 64 tokens (128 -> 64 -> 32 -> 16 -> 8; channels
  32, 64, 128, 128; the SE block sits on the last conv stage, as it does
  on toy-cot's last stage).
- Auxiliary heads: toy-cot's per-shape / size / colour COUNT heads are
  replaced by 8 binary PRESENCE heads (2-way softmax, CE like toy-cot's
  count heads): one per object colour (red, green, blue, pink) and one per
  tile colour (yellow, magenta, cyan, brown). Labels: data.aux_labels.
- Decoding: greedy two-stage decoding as toy-cot's generate_response
  (special tokens banned except the closing tag of the current stage),
  batched over prompts of different lengths (each row reads its logits at
  its own last position; the causal mask makes right-padding inert), and
  without re-padding to MAX_SEQ_LEN (equivalent for the same reason).
"""

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from toy_wm.lang.vocab import (IMG_POS_START, MAX_SEQ_LEN, NUM_IMG_TOKENS,
                               PREFIX_LEN, Tokenizer, prompt_prefix_ids)

GRID = 8                     # image tokens per side


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    img_token_id: int
    hidden_dim: int
    num_heads: int
    num_layers: int
    channels: int
    img_px: int
    max_seq_len: int
    n_aux: int

    def to_dict(self) -> dict:
        return asdict(self)


def standard_config(tok: Tokenizer, n_aux: int) -> ModelConfig:
    """toy-cot's sizes (256 wide, 4 heads, 6 layers, 128 channels) at 128 px."""
    return ModelConfig(vocab_size=tok.get_vocab_size(),
                       img_token_id=tok.img_token_id, hidden_dim=256,
                       num_heads=4, num_layers=6, channels=128, img_px=128,
                       max_seq_len=MAX_SEQ_LEN, n_aux=n_aux)


def norm_frames(frames: torch.Tensor) -> torch.Tensor:
    """uint8 [B, H, W, 3] -> float32 [B, 3, H, W] in [0, 1]."""
    return frames.to(torch.float32).permute(0, 3, 1, 2).contiguous() / 255.0


class SE(nn.Module):
    """Squeeze-and-excitation."""

    def __init__(self, c: int, r: int):
        super().__init__()
        self.fc1 = nn.Linear(c, max(1, c // r))
        self.fc2 = nn.Linear(max(1, c // r), c)

    def forward(self, x):
        b, c, _h, _w = x.shape
        s = x.mean(dim=(2, 3))
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.view(b, c, 1, 1)


class VisionTokenEncoder(nn.Module):
    """CNN -> 8x8 grid tokens -> linear to hidden_dim, with always-on (x, y)
    coordinate channels."""

    def __init__(self, hidden_dim: int, channels: int, img_px: int):
        super().__init__()
        if img_px != 128:
            raise ValueError(f"encoder is built for 128 px, got {img_px}")
        self.img_px = img_px
        self.conv1 = nn.Conv2d(5, 32, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.AvgPool2d(2)                      # -> 64
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.AvgPool2d(2)                      # -> 32
        self.conv3 = nn.Conv2d(64, channels, kernel_size=3, padding=1)
        self.pool3 = nn.AvgPool2d(2)                      # -> 16
        self.conv4 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.pool4 = nn.AvgPool2d(2)                      # -> 8
        self.se4 = SE(channels, 8)
        self.pos_embed_2d = nn.Parameter(torch.randn(1, channels, GRID, GRID)
                                         * 0.02)
        self.pos_scale = nn.Parameter(torch.tensor(1.0))
        self.proj = nn.Linear(channels, hidden_dim)
        self.drop = nn.Dropout(p=0.1)
        self.ln = nn.LayerNorm(hidden_dim, eps=1e-5)

    @staticmethod
    def _coord_channels(B: int, H: int, W: int, device, dtype):
        y = torch.linspace(0.0, 1.0, steps=H, device=device,
                           dtype=dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        x = torch.linspace(0.0, 1.0, steps=W, device=device,
                           dtype=dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([x, y], dim=1)

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == 3 and H == self.img_px and W == self.img_px, \
            f"expected (B, 3, {self.img_px}, {self.img_px}), got {tuple(x.shape)}"
        x = torch.cat([x, self._coord_channels(B, H, W, x.device, x.dtype)],
                      dim=1)
        x = F.silu(self.conv1(x)); x = self.pool1(x)
        x = F.silu(self.conv2(x)); x = self.pool2(x)
        x = F.silu(self.conv3(x)); x = self.pool3(x)
        x = F.silu(self.conv4(x)); x = self.se4(x); x = self.pool4(x)
        x = x + self.pos_scale * self.pos_embed_2d
        B, C, H, W = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        tokens = self.ln(self.drop(self.proj(tokens)))
        assert tokens.size(1) == NUM_IMG_TOKENS
        return tokens


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask):
        B, T, _ = x.shape
        Q, K, V = (p(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
                   for p in (self.W_q, self.W_k, self.W_v))
        ctx = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask)
        return self.W_o(ctx.transpose(1, 2).reshape(B, T, self.d_model))


class TransformerBlock(nn.Module):
    """Pre-LN transformer block (no LayerScale)."""

    def __init__(self, d_model: int, num_heads: int, attn_dropout: float,
                 resid_dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(),
                                 nn.Linear(d_model * 4, d_model))
        self.resid_drop = nn.Dropout(resid_dropout)

    def forward(self, x, mask):
        x = x + self.attn_drop(self.attn(self.norm1(x), mask))
        return x + self.resid_drop(self.ffn(self.norm2(x)))


class TokenPool(nn.Module):
    """Single-query attention pooling over tokens."""

    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x):
        B, N, D = x.shape
        q = self.q.expand(B, -1, -1)
        attn = torch.softmax(q @ x.transpose(1, 2) / math.sqrt(D), dim=-1)
        return (attn @ x).squeeze(1)


class PresenceHeads(nn.Module):
    """n_aux binary presence heads (2 logits each) over pooled image tokens."""

    def __init__(self, hidden_dim: int, n_aux: int):
        super().__init__()
        self.token_pool = TokenPool(hidden_dim)
        self.pool_norm = nn.LayerNorm(hidden_dim)
        self.pool_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                       nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 2)
                                    for _ in range(n_aux)])

    def forward(self, vision_tokens):
        p = self.pool_proj(self.pool_norm(self.token_pool(vision_tokens)))
        return torch.stack([h(p) for h in self.heads], dim=1)  # [B, n_aux, 2]


class ToyVLM(nn.Module):
    """Vision-language model with an image-first token prefix and prefix-LM
    attention."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_dim
        self.vision_token_encoder = VisionTokenEncoder(H, cfg.channels,
                                                       cfg.img_px)
        self.token_embedding = nn.Embedding(cfg.vocab_size, H)
        self.position_embedding = nn.Embedding(cfg.max_seq_len, H)
        self.text_type = nn.Parameter(torch.zeros(1, 1, H))
        self.vision_type = nn.Parameter(torch.zeros(1, 1, H))
        self.input_norm = nn.LayerNorm(H)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(H, cfg.num_heads, 0.0, 0.1)
            for _ in range(cfg.num_layers)])
        self.final_norm = nn.LayerNorm(H)
        self.dropout = nn.Dropout(0.1)
        L = cfg.max_seq_len
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool))
        prefix = torch.zeros(L, L, dtype=torch.bool)
        prefix[:PREFIX_LEN, :PREFIX_LEN] = True
        self.register_buffer("attn_mask", causal | prefix, persistent=False)
        self.output_projection = nn.Linear(H, cfg.vocab_size)
        self.auxiliary_heads = PresenceHeads(H, cfg.n_aux)

        def _init_weights(m):
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(_init_weights)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.output_projection.weight = self.token_embedding.weight
        nn.init.zeros_(self.output_projection.bias)

    def encode_image_tokens(self, images):
        return self.vision_token_encoder(images)

    def decode(self, img_tokens, input_tokens):
        """Logits [B, T, V] given precomputed image tokens [B, 64, H]."""
        B, T = input_tokens.shape
        s, n = IMG_POS_START, NUM_IMG_TOKENS
        assert T >= s + n, f"sequence too short for the image block: {T}"
        assert (input_tokens[:, s:s + n] == self.cfg.img_token_id).all(), \
            "<IMG> placeholders not at fixed positions - layout mismatch"
        emb = self.token_embedding(input_tokens)
        emb = torch.cat([emb[:, :s], img_tokens.to(emb.dtype),
                         emb[:, s + n:]], dim=1)
        type_add = torch.cat([self.text_type.expand(B, s, -1),
                              self.vision_type.expand(B, n, -1),
                              self.text_type.expand(B, T - s - n, -1)], dim=1)
        pos = torch.arange(T, device=input_tokens.device).unsqueeze(0)
        h = self.dropout(self.input_norm(emb + self.position_embedding(pos)
                                         + type_add))
        mask = self.attn_mask[:T, :T]
        for blk in self.transformer_blocks:
            h = blk(h, mask)
        return self.output_projection(self.final_norm(h))

    def forward(self, images, input_tokens, return_aux: bool):
        img_tokens = self.encode_image_tokens(images)
        logits = self.decode(img_tokens, input_tokens)
        if not return_aux:
            return logits
        return logits, self.auxiliary_heads(img_tokens)


def compute_weighted_loss(logits, target_tokens, rat_mask, ans_mask,
                          aux_logits, aux_labels, pad_id: int,
                          loss_weights: dict) -> tuple:
    """toy-cot utils_loss.compute_weighted_loss: masked CE means over the
    trace span and the answer span, plus the mean CE of the presence
    heads. Returns (total, trace_loss, answer_loss, aux_loss)."""
    V = logits.size(-1)
    ce = F.cross_entropy(logits.reshape(-1, V).float(),
                         target_tokens.reshape(-1), ignore_index=pad_id,
                         reduction='none').view(target_tokens.size(0), -1)

    def masked_mean(x, m):
        return (x * m).sum() / m.sum().clamp_min(1.0)
    rat = masked_mean(ce, rat_mask)
    ans = masked_mean(ce, ans_mask)
    if aux_logits is not None:
        aux = F.cross_entropy(aux_logits.reshape(-1, 2).float(),
                              aux_labels.reshape(-1))
    else:
        aux = torch.zeros((), device=logits.device)
    total = (loss_weights['rationale'] * rat + loss_weights['answer'] * ans
             + loss_weights['aux'] * aux)
    return total, rat, ans, aux


@torch.no_grad()
def greedy_decode(model: ToyVLM, tok: Tokenizer, frames: torch.Tensor,
                  prompt_ids: list, max_trace: int, max_answer: int) -> list:
    """Batched two-stage greedy decoding (toy-cot generate_response,
    temperature 0). frames: uint8 [B, 128, 128, 3]; prompt_ids: B lists of
    prompt token ids. Returns B (trace ids, answer ids)."""
    model.eval()
    device = next(model.parameters()).device
    img_tokens = model.encode_image_tokens(norm_frames(frames.to(device)))
    seqs = [prompt_prefix_ids(tok, list(p)) for p in prompt_ids]
    stage = [1] * len(seqs)                  # 1 trace, 2 answer, 3 done
    traces = [[] for _ in seqs]
    answers = [[] for _ in seqs]
    counts = [0] * len(seqs)
    special = sorted(tok.special_ids)
    ban1 = torch.zeros(tok.get_vocab_size(), dtype=torch.bool)
    ban1[special] = True
    ban2 = ban1.clone()
    ban1[tok.think_end_id] = False
    ban2[tok.final_end_id] = False
    ban1, ban2 = ban1.to(device), ban2.to(device)
    limit = model.cfg.max_seq_len
    while any(s < 3 for s in stage):
        live = [i for i, s in enumerate(stage) if s < 3]
        L = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), L), tok.pad_token_id, dtype=torch.long)
        for r, i in enumerate(live):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
        logits = model.decode(img_tokens[live], ids.to(device))
        for r, i in enumerate(live):
            nl = logits[r, len(seqs[i]) - 1].float()
            nl = nl.masked_fill(ban1 if stage[i] == 1 else ban2,
                                float('-inf'))
            nxt = int(torch.argmax(nl).item())
            counts[i] += 1
            if stage[i] == 1:
                if nxt == tok.think_end_id:
                    seqs[i] += [tok.think_end_id, tok.final_start_id]
                    stage[i], counts[i] = 2, 0
                    continue
                traces[i].append(nxt)
                seqs[i].append(nxt)
                if counts[i] >= max_trace or len(seqs[i]) >= limit - 4:
                    seqs[i] += [tok.think_end_id, tok.final_start_id]
                    stage[i], counts[i] = 2, 0
            else:
                if nxt == tok.final_end_id:
                    stage[i] = 3
                    continue
                answers[i].append(nxt)
                seqs[i].append(nxt)
                if counts[i] >= max_answer or len(seqs[i]) >= limit - 1:
                    stage[i] = 3
    return list(zip(traces, answers))


def predict(model: ToyVLM, tok: Tokenizer, frame: np.ndarray,
            prompt_words: list, max_trace: int, max_answer: int) -> tuple:
    """One frame (uint8 [128, 128, 3]) + prompt words -> (trace words,
    answer words), greedy. Unknown prompt words become <UNK> and are
    counted in tok.n_unk."""
    ids = tok.tokenize_words(prompt_words, True)
    fr = torch.from_numpy(np.ascontiguousarray(frame)).unsqueeze(0)
    (tr, an), = greedy_decode(model, tok, fr, [ids], max_trace, max_answer)
    return tok.decode_words(tr), tok.decode_words(an)


def save_checkpoint(path: str, model: ToyVLM, tok: Tokenizer, extra: dict) -> None:
    raw = getattr(model, '_orig_mod', model)
    torch.save({"config": raw.cfg.to_dict(), "vocab": tok.vocab,
                "state_dict": raw.state_dict(), **extra}, path)


def load_checkpoint(path: str, device: str) -> tuple:
    """-> (model on device in eval mode, tokenizer, checkpoint dict). The
    vocabulary travels with the checkpoint; a config/vocab mismatch fails."""
    ck = torch.load(path, map_location=device, weights_only=False)
    tok = Tokenizer(ck["vocab"])
    cfg = ModelConfig(**ck["config"])
    if cfg.vocab_size != tok.get_vocab_size() or \
            cfg.img_token_id != tok.img_token_id:
        raise ValueError(f"{path}: config does not match its vocabulary")
    model = ToyVLM(cfg)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, tok, ck
