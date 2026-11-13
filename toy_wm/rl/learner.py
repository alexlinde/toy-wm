"""R6 learner steps (EXPO-FT diff §2.4 Eq. 8-9 at d=0; schedule VII-E4).

Update call = `utd` critic steps on fresh minibatches -> 1 actor step on the
LAST critic minibatch (EXPO Alg. 1) -> 1 alpha step.

Critic minibatches: 50/50 demo/online once both exist (else all from the
non-empty one).

Critic loss: MSE of every online head to
    y = r + gamma^k (1 - terminal) * max_{a in OTF(s')} min2_target Q(s', a)
where OTF(s') = the CACHED base draws at s' ∪ clip(draw + edit) with edits
SAMPLED from the CURRENT actor at s' (frozen-base draw cache, design §8.2:
no diffusion decoding inside a backup). Entropy is not in the backup (RT).

Actor loss (Eq. 8): -E[ mean_10 Q_online(s, exec_st(clip(w + edit))) -
alpha * log pi(edit | s, w) ], w = ONE of the N cached BASE windows at s
(draws_t), chosen uniformly per sample with the learner's seeded RNG —
the actor's acting-time input distribution (amended 2026-11-07; NOT the
executed window, which is often an already-edited argmax pick, nor a demo
action).
Mean over all 10 ONLINE heads: REDQ's policy objective (EXPO inherits REDQ;
the diff does not say min vs mean for the actor).
"""

import numpy as np
import torch

from toy_wm.rl.nets import WIN_D, candidates, clip_window, exec_window, \
    exec_window_st, min2, td_target
from toy_wm.rl.replay import fetch_batch, h2d


class Learner:
    def __init__(self, agent, device: str, lr: float, batch: int, utd: int,
                 gamma: float, tau: float, target_entropy: float,
                 gen: torch.Generator):
        self.agent = agent
        self.device = device
        self.batch = batch
        self.utd = utd
        self.gamma = gamma
        self.tau = tau
        self.target_entropy = target_entropy
        self.gen = gen
        self.opt_critic = torch.optim.Adam(agent.critic.parameters(), lr=lr)
        if agent.actor is not None:
            self.opt_actor = torch.optim.Adam(agent.actor.parameters(), lr=lr)
            self.opt_alpha = torch.optim.Adam([agent.log_alpha], lr=lr)
        else:
            self.opt_actor = None
            self.opt_alpha = None
        self.n_critic = 0
        self.n_actor = 0

    # -------------------------------------------------------------- batches

    def _parts(self, online, demo, n: int) -> list:
        """-> [(replay, idx)] for n rows: online half first,
        then demo (index draws in this order from the seeded generator)."""
        has_on = online is not None and len(online) > 0
        has_demo = demo is not None and len(demo) > 0
        if has_on and has_demo:
            h = n // 2
            idx_on = online.sample_idx(n - h, self.gen)
            idx_d = demo.sample_idx(h, self.gen)
            return [(online, idx_on), (demo, idx_d)]
        src = online if has_on else demo
        if src is None or len(src) == 0:
            raise RuntimeError("learner has no data to sample")
        return [(src, src.sample_idx(n, self.gen))]

    def sample(self, online, demo) -> dict:
        """One critic minibatch: one device-resident gather over all parts
        (replay.fetch_batch)."""
        return fetch_batch(self._parts(online, demo, self.batch), self.device)

    def _pick_draw(self, draws_t: torch.Tensor) -> tuple:
        """One base window per sample, uniform over N (seeded).
        draws_t [B,N,8,3] -> (windows [B,8,3], index [B])."""
        B, N = draws_t.shape[0], draws_t.shape[1]
        j = h2d(torch.randint(N, (B,), generator=self.gen), draws_t.device)
        return draws_t[torch.arange(B, device=draws_t.device), j], j

    def _pair(self, B: int) -> torch.Tensor:
        perm = torch.randperm(self.agent.n_heads, generator=self.gen)[:2]
        return h2d(perm, self.device).unsqueeze(0).expand(B, 2)

    def _eps(self, shape: tuple) -> torch.Tensor:
        return h2d(torch.randn(shape, generator=self.gen), self.device)

    # -------------------------------------------------------------- steps

    @torch.no_grad()
    def target_value(self, b: dict) -> torch.Tensor:
        ag = self.agent
        B, N = b["draws_n"].shape[0], b["draws_n"].shape[1]
        enc_tg, pf_tg = ag.critic_target.encode(b["obs_n"], b["obs_nm1"],
                                                b["prop_n"])
        if ag.actor is not None:
            enc_on, pf_on = ag.critic.encode(b["obs_n"], b["obs_nm1"],
                                             b["prop_n"])
            eps = self._eps((B, N, WIN_D))
        else:
            enc_on = pf_on = eps = None
        cands = candidates(ag, enc_on, pf_on, b["draws_n"], eps, 1.0)
        q_all = ag.critic_target.q_values(enc_tg, pf_tg, exec_window(cands))
        v = min2(q_all, self._pair(B)).max(dim=1).values
        return td_target(b["r"], b["k"], b["terminal"], self.gamma, v)

    def critic_step(self, b: dict) -> torch.Tensor:
        """-> the detached loss (0-d, on device; no host sync here)."""
        ag = self.agent
        y = self.target_value(b)
        enc, pf = ag.critic.encode(b["obs_t"], b["obs_tm1"], b["prop_t"])
        q = ag.critic.q_values(enc, pf, exec_window(b["window"]).unsqueeze(1))
        loss = ((q.squeeze(-1) - y.unsqueeze(0)) ** 2).mean()
        self.opt_critic.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_critic.step()
        ag.polyak(self.tau)
        self.n_critic += 1
        return loss.detach()

    def actor_terms(self, b: dict) -> tuple:
        """-> (rl loss, logp [B]) — differentiable in the actor only."""
        ag = self.agent
        with torch.no_grad():
            enc, pf = ag.critic.encode(b["obs_t"], b["obs_tm1"], b["prop_t"])
        base_w, _j = self._pick_draw(b["draws_t"])
        B = base_w.shape[0]
        w = base_w.reshape(B, WIN_D)
        edit, logp = ag.actor.sample(enc, pf, w, self._eps((B, WIN_D)), ag.beta)
        cand = exec_window_st(clip_window((w + edit).reshape(base_w.shape)))
        q = ag.critic.q_values(enc, pf, cand.unsqueeze(1)).squeeze(-1)  # [H,B]
        alpha = ag.log_alpha.exp().detach()
        return (alpha * logp - q.mean(0)).mean(), logp

    def actor_alpha_step(self, b: dict) -> dict:
        ag = self.agent
        loss, logp = self.actor_terms(b)
        out = {"actor_rl": float(loss.detach())}
        self.opt_actor.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_actor.step()
        a_loss = -(ag.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        a_loss.backward()
        self.opt_alpha.step()
        self.n_actor += 1
        out["alpha"] = float(ag.log_alpha.detach().exp())
        out["entropy"] = float(-logp.detach().mean())
        return out

    def update_call(self, online, demo) -> dict:
        losses = []
        b = None
        for _ in range(self.utd):
            b = self.sample(online, demo)
            losses.append(self.critic_step(b))
        # one host read per update call (== mean of per-step float(loss))
        out = {"critic_loss": float(np.mean(torch.stack(losses).tolist()))}
        if self.agent.actor is not None:
            out.update(self.actor_alpha_step(b))
        return out
