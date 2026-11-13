"""Shared fixtures for the R6 RL tests (tiny, CPU, seeded)."""

import json
import os

import torch

from toy_wm.rl.replay import Replay
from toy_wm.rl.trainer import RunConfig, RunLog, run
from toy_wm.train.model import PolicyModel, config_for, config_to_dict
from toy_wm.world.families import FAMILIES


def make_tiny_base(path: str, trunk: str) -> str:
    """A randomly initialized (seeded) token-free dp base, saved like a
    trainer checkpoint (ema_state present). trunk: ssm | ssm_aux."""
    torch.manual_seed(1234)
    model = PolicyModel(config_for("dp", 16, trunk, "none"))
    sd = model.state_dict()
    torch.save({"arm": "dp", "config": config_to_dict(model.cfg),
                "model_state": sd, "ema_state": sd}, path)
    return path


def make_tiny_corpus(out_dir: str, n: int) -> str:
    """n push-teacher demo episodes in the R3 corpus format."""
    from toy_wm.data.collect import _POLICY_SCENE, collect_scene
    from toy_wm.world.constants import CONSTANTS
    from toy_wm.world.scenes import demo_scene
    os.makedirs(out_dir, exist_ok=True)
    _POLICY_SCENE["sampler"] = "ddpm100"
    _POLICY_SCENE["noise_salt"] = ""
    rows = []
    for i in range(n):
        sc = demo_scene("test/rl_corpus", i, "A", CONSTANTS, frozenset())
        ep_id, sh, res = collect_scene(sc, "teacher:push_v1", 0.0, out_dir,
                                       True, "", None, None, None)
        rows.append({"episode_id": ep_id, "seed_path": sc.seed_path,
                     "scene_hash": sh, "band": "A", "success": res.success,
                     "termination": res.termination, "T": res.T})
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump({"episodes": rows}, f)
    return out_dir


def replay_from_arrays(a: dict, name: str) -> Replay:
    """Synthetic Replay from column arrays (test fixture; frames are not
    deduplicated, seed path = the row's episode id)."""
    n_draws = int(a["draws_n"].shape[1])
    rep = Replay(n_draws, name)
    for j in range(int(a["r"].shape[0])):
        ft = rep.add_frame(a["obs_t"][j])
        ftm1 = rep.add_frame(a["obs_tm1"][j])
        fn = rep.add_frame(a["obs_n"][j])
        fnm1 = rep.add_frame(a["obs_nm1"][j])
        rep.add(ft, ftm1, a["prop_t"][j], a["window"][j], float(a["r"][j]),
                int(a["k"][j]), bool(a["terminal"][j]),
                bool(a["truncated"][j]), fn, fnm1, a["prop_n"][j],
                a["draws_t"][j], a["draws_n"][j],
                FAMILIES[int(a["family"][j])], int(a["replan"][j]),
                f"memory/{int(a['episode'][j])}")
    return rep


def tiny_cfg(base: str, out: str, tag: str, beta: float, demos: tuple,
             env_steps: int, start_episodes: int, mix: tuple) -> RunConfig:
    return RunConfig(
        base=base, out=out, run_tag=tag, device="cpu", env_steps=env_steps,
        n_envs=2, workers=0, n_draws=3, beta=beta, mix=mix, demos=demos,
        demo_episodes=-1, gamma=0.99, tau=5e-3, lr=3e-4, batch=8, utd=2,
        update_every=4, start_episodes=start_episodes, alpha0=0.01,
        target_entropy=-12.0, n_heads=4, hidden=16, layers=2,
        save_every=10 ** 9, log_every=1000, deploy_edit_scale=1.0, timeout_terminal=False,
        recovery_frac=0.0)


def run_tiny(cfg: RunConfig) -> tuple:
    os.makedirs(cfg.out, exist_ok=True)
    log = RunLog(os.path.join(cfg.out, "log.jsonl"), False)
    try:
        return run(cfg, log)
    finally:
        log.close()
