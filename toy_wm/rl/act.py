"""The one acting rule, shared by the trainer and the deploy RLPolicy
(EXPO-FT diff §2.3 at d=0): OTF argmax over {N base windows} ∪ {N edited
windows} of min-2 TARGET Q, deterministic given seeds.

Seed paths per (tag, scene seed path SP, replan r):
  base draws  sample/{tag}/{SP}/{r}/{i}      (toy_wm/rl/base.py)
  edit noise  edit/{tag}/{SP}/{r}            [N,24] N(0,1), train only
  head pair   redq/{tag}/{SP}/{r}            2 distinct of n_heads
At deploy the edit is the MEAN (beta * tanh(mu)): no exploration noise.
"""

import torch

from toy_wm.rl.nets import WIN_D, candidates, head_pair_from_path, \
    noise_from_path, otf_value
from toy_wm.train.dataset import norm_pixels, norm_proprio


def edit_path(tag: str, seed_path: str, replan: int) -> str:
    return f"edit/{tag}/{seed_path}/{replan}"


def redq_path(tag: str, seed_path: str, replan: int) -> str:
    return f"redq/{tag}/{seed_path}/{replan}"


@torch.no_grad()
def act_batch(agent, frames_t, frames_tm1, proprio, draws: torch.Tensor,
              tag: str, seed_paths: list, replans: list, sample_edits: bool,
              device: str, edit_scale: float) -> tuple:
    """frames_* uint8 [B,64,64,3]; proprio raw [B,4]; draws [B,N,8,3] on
    device. -> (chosen continuous windows [B,8,3], idx [B], q [B],
    n_candidates)."""
    B, N = draws.shape[0], draws.shape[1]
    obs_t = norm_pixels(torch.as_tensor(frames_t).to(device))
    obs_tm1 = norm_pixels(torch.as_tensor(frames_tm1).to(device))
    prop = norm_proprio(torch.as_tensor(proprio).to(device))
    enc_tg, pf_tg = agent.critic_target.encode(obs_t, obs_tm1, prop)
    if agent.actor is not None:
        enc_on, pf_on = agent.critic.encode(obs_t, obs_tm1, prop)
        eps = None
        if sample_edits:
            eps = torch.stack([noise_from_path(edit_path(tag, sp, r), (N, WIN_D))
                               for sp, r in zip(seed_paths, replans)]).to(device)
    else:
        enc_on = pf_on = eps = None
    cands = candidates(agent, enc_on, pf_on, draws, eps, edit_scale)
    pairs = torch.tensor([head_pair_from_path(redq_path(tag, sp, r),
                                              agent.n_heads)
                          for sp, r in zip(seed_paths, replans)],
                         dtype=torch.long, device=device)
    idx, val, _qm = otf_value(agent, enc_tg, pf_tg, cands, pairs)
    chosen = cands[torch.arange(B, device=device), idx]
    return chosen, idx, val, cands.shape[1]
