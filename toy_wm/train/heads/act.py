"""act_mini — CVAE + transformer chunk decoder (fidelity: ACT code,
verbatim-verified). Masked L1 + kl_weight * KL (KL summed over latent
dims, batch-meaned — policy.py:30/kl_divergence); CVAE encoder sees
(proprio, action chunk) and NOT images (detr_vae, faithful); z = ZEROS
at inference (detr_vae.py:113, faithful); latent dim 32 (hardcoded in
reference). Decoder queries cross-attend to keypoint tokens from both
frames + proprio + z (the small-world analog of ACT's image-feature
cross-attention)."""

import torch
import torch.nn as nn


class ACTHead(nn.Module):
    def __init__(self, act_dim: int, horizon: int, num_kp: int, d_model: int,
                 nhead: int, num_layers: int, ffn_dim: int, latent_dim: int,
                 kl_weight: float):
        super().__init__()
        self.horizon = horizon
        self.latent_dim = latent_dim
        self.kl_weight = kl_weight

        # CVAE encoder: tokens [CLS, proprio, a_1..a_H]
        self.enc_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.enc_prop = nn.Linear(4, d_model)
        self.enc_act = nn.Linear(act_dim, d_model)
        self.enc_pos = nn.Parameter(torch.zeros(1, horizon + 2, d_model) * 0.0)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=ffn_dim, batch_first=True,
            dropout=0.0)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        self.latent_proj = nn.Linear(d_model, 2 * latent_dim)

        # decoder memory: keypoint tokens (2 frames) + proprio + z
        self.kp_in = nn.Linear(2, d_model)
        self.kp_emb = nn.Parameter(torch.zeros(1, 2 * num_kp, d_model))
        self.mem_prop = nn.Linear(4, d_model)
        self.z_in = nn.Linear(latent_dim, d_model)
        self.queries = nn.Parameter(torch.zeros(1, horizon, d_model))
        dec_layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward=ffn_dim, batch_first=True,
            dropout=0.0)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers)
        self.out = nn.Linear(d_model, act_dim)

        nn.init.normal_(self.enc_cls, std=0.02)
        nn.init.normal_(self.enc_pos, std=0.02)
        nn.init.normal_(self.kp_emb, std=0.02)
        nn.init.normal_(self.queries, std=0.02)

    def _decode(self, feats: dict, proprio: torch.Tensor,
                z: torch.Tensor) -> torch.Tensor:
        B = proprio.shape[0]
        kp = torch.cat([feats["kp_t"], feats["kp_tm1"]], dim=1)      # [B,2K,2]
        mem = torch.cat([
            self.kp_in(kp) + self.kp_emb,
            self.mem_prop(proprio)[:, None],
            self.z_in(z)[:, None],
        ], dim=1)
        h = self.decoder(self.queries.expand(B, -1, -1), mem)
        return self.out(h)                                            # [B,H,3]

    def loss(self, feats: dict, proprio: torch.Tensor, chunks: torch.Tensor,
             valid: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        B = chunks.shape[0]
        tokens = torch.cat([
            self.enc_cls.expand(B, -1, -1),
            self.enc_prop(proprio)[:, None],
            self.enc_act(chunks),
        ], dim=1) + self.enc_pos
        cls = self.encoder(tokens)[:, 0]
        mu, logvar = self.latent_proj(cls).chunk(2, dim=-1)
        std = (0.5 * logvar).exp()
        eps = torch.randn(std.shape, generator=gen, device=std.device)
        z = mu + std * eps
        a_hat = self._decode(feats, proprio, z)
        l1 = (torch.abs(chunks - a_hat) * valid[..., None]).sum() / \
            (valid.sum() * chunks.shape[-1]).clamp(min=1)
        kld = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(1).mean()
        return l1 + self.kl_weight * kld

    @torch.no_grad()
    def sample(self, feats: dict, proprio: torch.Tensor) -> torch.Tensor:
        z = torch.zeros((proprio.shape[0], self.latent_dim),
                        device=proprio.device)                # z=0, faithful
        return self._decode(feats, proprio, z).clamp(-1, 1)
