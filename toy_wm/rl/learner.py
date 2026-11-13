"""R6 learner steps (EXPO-FT diff §2.4 Eq. 8-9 at d=0; schedule VII-E4;
ACCRUE Eq. 4-5 for the carry anchor).

Update call = `utd` critic steps on fresh minibatches -> 1 actor step on the
CURRENT-STAGE rows of the LAST critic minibatch (EXPO Alg. 1) [+ lambda *
anchor on a SEPARATE memory minibatch of the same size, 1:1] -> 1 alpha
step.

Critic minibatches: current stage = 50/50 demo/online once both exist
(else all from the non-empty one). CARRY MODE (amended 2026-11-07, user
gate via the coordinator): critic minibatches are 1:1 current-stage rows
and retained prior-stage memory rows (same TD loss, the memory's own
cached draws_n) — we deploy argmax over critic-scored candidates, so the
critic must keep old families' values. Actor RL objective: current-stage
rows only (ACCRUE).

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
action). The ACCRUE anchor follows the same input rule: targets are cached
for all N base windows at each memory state; each anchor sample uses one,
chosen uniformly.
Mean over all 10 ONLINE heads: REDQ's policy objective (EXPO inherits REDQ;
the diff does not say min vs mean for the actor).
"""

import time

import numpy as np
import torch

from toy_wm.rl.nets import WIN_D, candidates, clip_window, exec_window, \
    exec_window_st, min2, td_target
from toy_wm.rl.replay import fetch_batch, h2d


class Learner:
    def __init__(self, agent, device: str, lr: float, batch: int, utd: int,
                 gamma: float, tau: float, target_entropy: float,
                 gen: torch.Generator, anchor_lambda: float, memory,
                 anchor_targets, timers):
        self.agent = agent
        self.timers = timers
        self.device = device
        self.batch = batch
        self.utd = utd
        self.gamma = gamma
        self.tau = tau
        self.target_entropy = target_entropy
        self.gen = gen
        self.anchor_lambda = anchor_lambda
        self.memory = memory               # carry: prior-stage Replay
        self.anchor_targets = anchor_targets
        if (memory is None) != (anchor_targets is None):
            raise ValueError("carry mode needs both memory and anchor targets")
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

    def _current_parts(self, online, demo, n: int) -> list:
        """-> [(replay, idx)] for n current-stage rows: online half first,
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

    def sample(self, online, demo) -> tuple:
        """-> (critic minibatch, n_current). Rows [0, n_current) are
        current-stage; in carry mode the remaining batch//2 rows are
        retained prior-stage memory transitions (1:1). One device-resident
        gather over all parts (replay.fetch_batch)."""
        if self.memory is None:
            parts = self._current_parts(online, demo, self.batch)
            return fetch_batch(parts, self.device), self.batch
        n_mem = self.batch // 2
        n_cur = self.batch - n_mem
        parts = self._current_parts(online, demo, n_cur)
        parts.append((self.memory, self.memory.sample_idx(n_mem, self.gen)))
        return fetch_batch(parts, self.device), n_cur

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

    def anchor_loss(self, mb: dict, idx: np.ndarray, j: torch.Tensor) -> torch.Tensor:
        """ACCRUE Eq. 4: || mean_edit_current(s, w) - cached target ||^2
        (squared L2 over the 24-d edit, mean over the minibatch); w = base
        window j of memory row idx."""
        ag = self.agent
        with torch.no_grad():
            enc, pf = ag.critic.encode(mb["obs_t"], mb["obs_tm1"], mb["prop_t"])
        B = idx.shape[0]
        ar = torch.arange(B, device=mb["draws_t"].device)
        w = mb["draws_t"][ar, j].reshape(B, WIN_D)
        cur = ag.actor.mean_edit(enc, pf, w, ag.beta)
        tgt = self.anchor_targets[h2d(torch.from_numpy(idx),
                                      self.anchor_targets.device),
                                  j.to(self.anchor_targets.device)]
        return ((cur - tgt) ** 2).sum(-1).mean()

    def actor_alpha_step(self, b: dict) -> dict:
        ag = self.agent
        loss, logp = self.actor_terms(b)
        out = {"actor_rl": float(loss.detach())}
        if self.memory is not None:
            n = b["draws_t"].shape[0]
            idx = self.memory.sample_idx(n, self.gen)
            j = torch.randint(self.memory.n_draws, (n,), generator=self.gen)
            la = self.anchor_loss(self.memory.batch(idx, self.device), idx,
                                  h2d(j, self.device))
            loss = loss + self.anchor_lambda * la
            out["anchor"] = float(la.detach())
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
        n_cur = 0
        for _ in range(self.utd):
            t0 = time.perf_counter()
            b, n_cur = self.sample(online, demo)
            t0 = self.timers.fine("batch_fetch", t0)
            losses.append(self.critic_step(b))
            self.timers.fine("critic_step", t0)
        # one host read per update call (== mean of per-step float(loss))
        out = {"critic_loss": float(np.mean(torch.stack(losses).tolist()))}
        if self.agent.actor is not None:
            t0 = time.perf_counter()
            out.update(self.actor_alpha_step({k: v[:n_cur]
                                              for k, v in b.items()}))
            self.timers.fine("actor_alpha_step", t0)
        return out


@torch.no_grad()
def cache_anchor_targets(agent, memory, device: str, chunk: int,
                         prev_beta: float) -> torch.Tensor:
    """Before the carry run trains: target[j, i] = the PREVIOUS actor's
    deterministic edit prev_beta * tanh(mu_prev(s_j, base window i at s_j))
    for every memory row j and each of its N base windows (the freshly
    loaded actor IS the previous actor; prev_beta = the beta it was trained
    and deployed with). Fixed for the whole carry run (ACCRUE Eq. 3).
    -> [M, N, 24] on device."""
    outs = []
    N = memory.n_draws
    for s in range(0, len(memory), chunk):
        idx = np.arange(s, min(s + chunk, len(memory)))
        mb = memory.batch(idx, device)
        B = len(idx)
        enc, pf = agent.critic.encode(mb["obs_t"], mb["obs_tm1"], mb["prop_t"])
        e = enc.unsqueeze(1).expand(B, N, enc.shape[-1]).reshape(B * N, -1)
        p = pf.unsqueeze(1).expand(B, N, pf.shape[-1]).reshape(B * N, -1)
        w = mb["draws_t"].reshape(B * N, WIN_D)
        outs.append(agent.actor.mean_edit(e, p, w, prev_beta).reshape(B, N, WIN_D))
    if not outs:
        return torch.zeros((0, N, WIN_D), device=device)
    return torch.cat(outs)
