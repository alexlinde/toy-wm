"""F4 timeout investigation (R7 amendment #8 follow-up): run the RL deploy
policy on a suite with ONE deploy-rule variant and log per-replan critic
diagnostics. Eval-only; patches RLPolicy._replan in-process, repo untouched.
usage (repo root): python3 f4_ablate.py <variant> <diag.jsonl> <collect args...>
variants: full | base_only | edit_only | draw0 | sampled | allheads |
nogrip (edit dx,dz only) | griponly | half (edit x0.5) | nodz | dxonly"""
import json, sys
import numpy as np
import torch

VARIANT, DIAG = sys.argv[1], sys.argv[2]
sys.argv = ["collect"] + sys.argv[3:]
sys.path.insert(0, ".")
import toy_wm.data.collect as C
import toy_wm.rl.policy as P
from toy_wm.rl.act import edit_path, redq_path
from toy_wm.rl.base import draw_prefix
from toy_wm.rl.nets import WIN_D, candidates, clip_window, exec_window, \
    head_pair_from_path, noise_from_path
from toy_wm.train.dataset import norm_pixels, norm_proprio

assert VARIANT in ("full", "base_only", "edit_only", "draw0", "sampled", "allheads",
                   "nogrip", "griponly", "half", "dzonly", "dxonly",
                   "q25", "q75", "smooth", "jitter")
OUT = open(DIAG, "a")


@torch.no_grad()
def _replan(self, frame, proprio):
    prev = self.prev_frame if self.prev_frame is not None else frame
    r, ag, dev = self.replan_count, self.agent, self.device
    draws = self.base.draws(frame[None], prev[None], proprio[None],
                            [draw_prefix(self.tag, self.seed_path, r)])
    N = draws.shape[1]
    obs_t = norm_pixels(torch.as_tensor(frame[None]).to(dev))
    obs_tm1 = norm_pixels(torch.as_tensor(prev[None]).to(dev))
    prop = norm_proprio(torch.as_tensor(proprio[None]).to(dev))
    enc_tg, pf_tg = ag.critic_target.encode(obs_t, obs_tm1, prop)
    enc_on, pf_on = ag.critic.encode(obs_t, obs_tm1, prop)
    eps = None
    if VARIANT == "sampled":
        eps = noise_from_path(edit_path(self.tag, self.seed_path, r),
                              (N, WIN_D))[None].to(dev)
    cands = candidates(ag, enc_on, pf_on, draws, eps, 1.0)     # [1,2N,8,3]
    if VARIANT in ("nogrip", "griponly", "half", "dzonly", "dxonly",
                   "q25", "q75", "smooth", "jitter"):
        w = draws.reshape(N, WIN_D)
        ed = ag.actor.mean_edit(enc_on.expand(N, -1), pf_on.expand(N, -1), w,
                                ag.beta).reshape(1, N, 8, 3).clone()
        if VARIANT == "nogrip":
            ed[..., 2] = 0.0
        elif VARIANT == "griponly":
            ed[..., :2] = 0.0
        elif VARIANT == "half":
            ed = ed * 0.5
        elif VARIANT == "dzonly":
            ed[..., 0] = 0.0
            ed[..., 2] = 0.0
        elif VARIANT == "dxonly":
            ed[..., 1:] = 0.0
        elif VARIANT == "q25":
            ed = ed * 0.25
        elif VARIANT == "q75":
            ed = ed * 0.75
        elif VARIANT == "smooth":      # per-window mean edit: bias kept, within-window variation removed
            ed = ed.mean(dim=2, keepdim=True).expand_as(ed).clone()
        elif VARIANT == "jitter":      # within-window variation kept, per-window mean removed
            ed = ed - ed.mean(dim=2, keepdim=True)
        cands = torch.cat([draws, clip_window(draws + ed)], dim=1)
    ex_all = exec_window(cands)
    q_all = ag.critic_target.q_values(enc_tg, pf_tg, ex_all)[:, 0]   # [H,2N]
    pa, pb = head_pair_from_path(redq_path(self.tag, self.seed_path, r),
                                 ag.n_heads)
    qm = torch.minimum(q_all[pa], q_all[pb])                   # deploy score
    sel = q_all.mean(0) if VARIANT == "allheads" else qm.clone()
    if VARIANT == "base_only":
        sel[N:] = -float("inf")
    if VARIANT == "edit_only":
        sel[:N] = -float("inf")
    idx = 0 if VARIANT == "draw0" else int(sel.argmax())
    ex = ex_all[0, idx].cpu().numpy().astype(np.float32)
    # diagnostics
    e = ex_all[0]                                              # [2N,8,3]
    net = e[..., :2].sum(1)                                    # net dxz per cand
    netn = net.norm(dim=-1)
    path = e[..., :2].norm(dim=-1).sum(1)                      # path length
    grip = e[..., 2].mean(1)
    gflip = (e[:, 1:, 2] != e[:, :-1, 2]).float().sum(1)
    qmean = q_all.mean(0)
    sc = C._POLICY_SCENE.get("scene")
    rec = {"sh": C.scene_hash_of(sc), "r": r, "idx": idx, "edited": idx >= N,
           "q_sel": float(qm[idx]), "q_max": float(qm.max()),
           "q_mean": float(qm.mean()), "q_std": float(qm.std()),
           "q_min": float(qm.min()),
           "qb_mean": float(qm[:N].mean()), "qe_mean": float(qm[N:].mean()),
           "qall_sel": float(qmean[idx]), "qall_max": float(qmean.max()),
           "qall_std": float(qmean.std()),
           "head_std_sel": float(q_all[:, idx].std()),
           "head_std_avg": float(q_all.std(0).mean()),
           "agree": int(qmean.argmax()) == int(qm.argmax()),
           "net_sel": float(netn[idx]), "net_b_med": float(netn[:N].median()),
           "net_e_med": float(netn[N:].median()),
           "net_sel_xy": [float(net[idx, 0]), float(net[idx, 1])],
           "net_b_mean_xy": [float(net[:N, 0].mean()), float(net[:N, 1].mean())],
           "net_b_std_xy": [float(net[:N, 0].std()), float(net[:N, 1].std())],
           "path_sel": float(path[idx]), "path_b_med": float(path[:N].median()),
           "grip_sel": float(grip[idx]), "grip_b_mean": float(grip[:N].mean()),
           "gflip_sel": float(gflip[idx]), "gflip_b_mean": float(gflip[:N].mean()),
           "corr_q_net": float(torch.corrcoef(torch.stack([qm, netn]))[0, 1]),
           "edit_abs": float((cands[0, N:] - draws[0]).abs().mean()),
           "edit_mean_xyz": [float(x) for x in (cands[0, N:] - draws[0]).mean((0, 1))],
           "edit_abs_xyz": [float(x) for x in (cands[0, N:] - draws[0]).abs().mean((0, 1))],
           "edit_t_xyz": (cands[0, N:] - draws[0]).mean(0).cpu().numpy().round(4).tolist(),
           "base_mean_t_xyz": draws[0].mean(0).cpu().numpy().round(3).tolist(),
           "gripflip_all": float((ex_all[0, N:, :, 2] != ex_all[0, :N, :, 2]).float().sum(1).mean()),
           "gripflip_sel": (float((ex_all[0, idx, :, 2] != ex_all[0, idx - N, :, 2]).float().sum()) if idx >= N else 0.0),
           "grip_on_to_off": float(((ex_all[0, :N, :, 2] > 0.5) & (ex_all[0, N:, :, 2] < 0.5)).float().sum(1).mean()),
           "grip_off_to_on": float(((ex_all[0, :N, :, 2] < 0.5) & (ex_all[0, N:, :, 2] > 0.5)).float().sum(1).mean()),
           "sel_exec": ex.round(3).tolist(),
           "proprio": [float(x) for x in proprio]}
    OUT.write(json.dumps(rec) + "\n")
    OUT.flush()
    self.last_q = float(qm[idx])
    self.replan_count += 1
    self.buffer = [ex[i] for i in range(ex.shape[0])]


P.RLPolicy._replan = _replan
C.main()
