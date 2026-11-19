"""Object-structured predictor (R9 amendment #14), shared by the pixel world
model `slots` (amendment #28, toy_wm/wm/model.py SlotsWorldModel) and the
state-oracle probe's `slots` / `slots_rel` arches
(research/artifacts/r9d_oracle.py, an evaluation reference).

Six entities: 0 effector (gripper), 1-4 the four colour slots (colour id
c at entity 1 + c), 5 the pedestal. The latent is one flat vector of
LATENT = 6 * 64 + 6 + 1 = 391 numbers:
  [0 : 384]    six 64-wide tokens, entity-major, each multiplied by its
               presence (an absent entity's token is zero);
  [384 : 390]  presence of the six entities (effector and pedestal 1);
  [390]        pedestal x, normalised (x / 32 - 1).
A step leaves the last SIDE = 7 entries unchanged.

One control step = ROUNDS = 2 rounds of message passing, weights per round:
for each ordered pair (receiver, sender), sender present and not the
receiver, a message MLP(receiver token, sender token [, rel]) -> 256 -> 256
-> 128; messages summed at the receiver; then token <- (token + MLP(token,
summed messages, action) -> 256 -> 256 -> 64) * presence. The same two
MLPs serve every pair and entity. Read-out: head_eff on the effector token
-> (x, z, latched); head_slot (shared) on each colour-slot token -> (x, z);
laid out as toy_wm/wm/state.py (slot c at [2c, 2c+1], then the effector).

`rel` (the oracle's `slots_rel` only) also hands the message MLP the
sender's position relative to the receiver, read by the heads from the
current tokens (the pedestal at its latent x on the ground line).

SlotStep is a mixin for a torch Module: its parameters are set directly on
the host module (`rounds`, `head_eff`, `head_slot`), so the oracle's state
dict keys are those its checkpoints were written with.
"""

import torch
import torch.nn as nn

from toy_wm.wm.state import POS_SCALE
from toy_wm.world.scenes4 import N_OBJ_COLORS

ACT_DIM = 3                       # executed action (dx, dz, grip)
N_ENT = 2 + N_OBJ_COLORS          # effector, four colour slots, pedestal = 6
TOK = 64                          # token width
TOK_HIDDEN = 256                  # hidden width of the message and node MLPs
MSG = 128                         # message width
ROUNDS = 2                        # message-passing rounds per control step
REL = 6                           # relative-geometry numbers per pair (rel)
HEAD_HIDDEN = 64                  # hidden width of the read-out heads
LATENT = N_ENT * TOK + N_ENT + 1  # tokens, presence, pedestal x = 391
SIDE = N_ENT + 1                  # the last entries a step leaves unchanged
PED_ENT = N_ENT - 1               # entity index of the pedestal


def mlp(*dims: int) -> nn.Sequential:
    """Linear layers with ReLU between them, none after the last."""
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class _Round(nn.Module):
    """One message-passing round: the edge and node MLPs (amendment #14)."""

    def __init__(self, rel: int):
        super().__init__()
        self.edge = mlp(2 * TOK + rel, TOK_HIDDEN, TOK_HIDDEN, MSG)
        self.node = mlp(TOK + MSG + ACT_DIM, TOK_HIDDEN, TOK_HIDDEN, TOK)


def assemble_latent(tok: torch.Tensor, pres: torch.Tensor,
                    ped_x: torch.Tensor) -> torch.Tensor:
    """tok [N, 6, 64] (not yet masked), pres [N, 6], ped_x [N, 1] -> the
    latent [N, LATENT] with every token multiplied by its presence."""
    if tok.shape[1:] != (N_ENT, TOK) or pres.shape != (tok.shape[0], N_ENT) \
            or ped_x.shape != (tok.shape[0], 1):
        raise ValueError(f"assemble_latent: tok {tuple(tok.shape)}, pres "
                         f"{tuple(pres.shape)}, ped_x {tuple(ped_x.shape)}")
    tok = tok * pres[..., None]
    return torch.cat([tok.flatten(1), pres, ped_x], dim=-1)


class SlotStep:
    """Mixin: the structured step, read-out and latent layout. The host is
    a torch Module that calls _build_slot_step(rel) in its constructor."""

    def _build_slot_step(self, rel: bool) -> None:
        self.rel = rel
        self.rounds = nn.ModuleList([_Round(REL if rel else 0)
                                     for _ in range(ROUNDS)])
        self.head_eff = mlp(TOK, HEAD_HIDDEN, 3)
        self.head_slot = mlp(TOK, HEAD_HIDDEN, 2)          # shared by the four slots
        # pairs are formed by broadcasting over all 6 x 6 (no indexing: its
        # backward is slow); a receiver's own entry is masked out with the
        # absent senders
        self.register_buffer("other", 1.0 - torch.eye(N_ENT), persistent=False)

    def predictor_modules(self) -> nn.Module:
        """The dynamics part (for parameter counts): the rounds."""
        return self.rounds

    def _split(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[-1] != LATENT:
            raise ValueError(f"latent {tuple(z.shape)} is not [..., {LATENT}]")
        return z[..., :N_ENT * TOK].reshape(*z.shape[:-1], N_ENT, TOK)

    def readout(self, z: torch.Tensor) -> torch.Tensor:
        """z [..., 391] -> [..., 11]: slot (x, z) at [2c, 2c+1], then
        effector x, z, latched."""
        tok = self._split(z)
        slots = self.head_slot(tok[..., 1:1 + N_OBJ_COLORS, :])
        return torch.cat([slots.flatten(-2), self.head_eff(tok[..., 0, :])],
                         dim=-1)

    def _rel(self, tok: torch.Tensor, ped_x: torch.Tensor) -> torch.Tensor:
        """[B, 6, 6, REL] (receiver, sender): sender minus receiver position
        in world units d, as d/32, tanh(d/8), tanh(d/2) (x and z of each)."""
        eff = self.head_eff(tok[:, 0])[:, :2]
        slots = self.head_slot(tok[:, 1:1 + N_OBJ_COLORS])
        ped = torch.cat([ped_x, torch.full_like(ped_x, -1.0)], dim=-1)
        p = torch.cat([eff[:, None], slots, ped[:, None]], dim=1)  # [B, 6, 2]
        d = (p[:, None] - p[:, :, None]) * POS_SCALE              # [B, 6, 6, 2]
        return torch.cat([d / POS_SCALE, torch.tanh(d / 8.0),
                          torch.tanh(d / 2.0)], dim=-1)

    def step_once(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """One control step: two rounds of message passing; the last 7
        entries of z stay. actions [B, 1, 3] raw executed."""
        if actions.dim() != 3 or actions.shape[1:] != (1, ACT_DIM) \
                or actions.shape[0] != z.shape[0]:
            raise ValueError(f"step_once: actions {tuple(actions.shape)} "
                             f"must be [{z.shape[0]}, 1, {ACT_DIM}]")
        tok = self._split(z)
        pres = z[:, N_ENT * TOK:N_ENT * TOK + N_ENT]
        ped_x = z[:, N_ENT * TOK + N_ENT:]
        act = actions[:, 0][:, None].expand(-1, N_ENT, -1)
        send = (pres[:, None] * self.other)[..., None]   # [B, 6, 6, 1]
        for rnd in self.rounds:
            parts = [tok[:, :, None].expand(-1, -1, N_ENT, -1),
                     tok[:, None].expand(-1, N_ENT, -1, -1)]
            if self.rel:
                parts.append(self._rel(tok, ped_x))
            agg = (rnd.edge(torch.cat(parts, dim=-1)) * send).sum(2)
            tok = (tok + rnd.node(torch.cat([tok, agg, act], dim=-1))) \
                * pres[..., None]
        return torch.cat([tok.flatten(1), pres, ped_x], dim=-1)
