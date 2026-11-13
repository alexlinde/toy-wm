"""R6 RL driver (design 2026-11-07_r6_design.md §3-§4; machinery in
toy_wm/rl/). Arms by flags:
  A1 SELECT   --beta 0        (critic only; argmax over the N base draws)
  A2 EDIT     --beta 0.1      (critic + edit actor; base frozen)
  A2-carry    --beta 0.3 --carry-from <phase-1 ckpt_final.pt>
              --anchor-lambda 1 --memory-episodes 100 --mix tf1:1
              --demos none    (ACCRUE: critic on current-stage data only)

Outputs under --out: log.jsonl (truncated at start; stage markers; LAST
line is the sentinel R6_RL_DONE | R6_RL_FAILED: <reason>), episodes.jsonl
(every completed training episode incl. executed actions -> replayable for
the 20+20 video protocol), ckpt_<env_steps>.pt every --save-every env steps
+ ckpt_final.pt, each with a sibling .memory.npz (last N episodes per
family = the carry-mode anchor memory), summary.json (counts + per-
component timing).

Design-pinned hyperparameters carry their design values as argparse
defaults; run-identity args are required.
"""

import argparse
import os
import sys
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R6 outcome-reward RL run")
    p.add_argument("--base", required=True,
                   help="frozen dp base checkpoint (EMA weights used)")
    p.add_argument("--out", required=True)
    p.add_argument("--run-tag", required=True,
                   help="seed root for every RNG stream + rl6/<fam>/<tag> "
                        "scene namespace (e.g. a2_s0)")
    p.add_argument("--device", required=True, help="cpu | cuda:0")
    p.add_argument("--env-steps", type=int, required=True,
                   help="budget in control steps (design: 500000)")
    p.add_argument("--n-envs", type=int, required=True)
    p.add_argument("--workers", type=int, required=True,
                   help="env worker processes (0 = in-process)")
    p.add_argument("--beta", type=float, required=True,
                   help="edit scale; 0 disables edits (arm A1 SELECT)")
    p.add_argument("--mix", required=True,
                   help="per-episode family mixture, e.g. "
                        "f2:0.5,f1:0.25,f3:0.25")
    p.add_argument("--demos", required=True,
                   help="prior data FAM:DIR,... (R3 corpora) or 'none'")
    p.add_argument("--demo-episodes", type=int, required=True,
                   help="episodes per corpus, first N in collection order; "
                        "-1 = all")
    p.add_argument("--carry-from", required=True,
                   help="previous R6 checkpoint to carry (ACCRUE) or 'none'")
    p.add_argument("--n-draws", type=int, default=32)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=5e-3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--utd", type=int, default=20)
    p.add_argument("--update-every", type=int, default=25,
                   help="K: one update call per K online transitions")
    p.add_argument("--start-episodes", type=int, default=10)
    p.add_argument("--alpha0", type=float, default=0.01)
    p.add_argument("--target-entropy", type=float, default=-12.0)
    p.add_argument("--n-heads", type=int, default=10)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--save-every", type=int, default=50000)
    p.add_argument("--memory-episodes", type=int, default=100,
                   help="N: last-N episodes per family saved with each "
                        "checkpoint and read back in carry mode")
    p.add_argument("--anchor-lambda", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=50,
                   help="progress log line every this many lockstep ticks")
    p.add_argument("--fine-timers", type=int, choices=[0, 1], default=0,
                   help="1 = per-critic-step timing breakdown (forces 2 GPU "
                        "syncs per step; profiling only)")
    p.add_argument("--threads", type=int, default=0,
                   help="torch intra-op threads in the learner process "
                        "(0 = leave torch's choice)")
    p.add_argument("--deploy-edit-scale", type=float, default=1.0,
                   help="deploy-time multiplier on the edit; recorded in "
                        "the checkpoint's agent_meta, no effect on training")
    p.add_argument("--timeout-terminal", type=int, choices=[0, 1], default=0,
                   help="1 = a t_max cutoff is stored terminal with r=0 "
                        "(online and failed prior episodes), not truncated")
    p.add_argument("--recovery-frac", type=float, default=0.0,
                   help="share of f2/f4 RL episodes started from near-miss "
                        "scenes (0 <= x <= 1)")
    return p


def config_from_args(a):
    from toy_wm.rl.trainer import RunConfig, parse_mix, parse_pairs
    demos = () if a.demos == "none" else parse_pairs(a.demos, "--demos")
    for _f, d in demos:
        if not os.path.isfile(os.path.join(d, "index.json")):
            raise FileNotFoundError(f"--demos corpus without index.json: {d}")
    if not os.path.isfile(a.base):
        raise FileNotFoundError(a.base)
    if not 0.0 <= a.recovery_frac <= 1.0:
        raise ValueError(f"--recovery-frac must be in [0, 1]: {a.recovery_frac}")
    carry = "" if a.carry_from == "none" else a.carry_from
    if carry and not os.path.isfile(carry):
        raise FileNotFoundError(carry)
    return RunConfig(
        base=a.base, out=a.out, run_tag=a.run_tag, device=a.device,
        env_steps=a.env_steps, n_envs=a.n_envs, workers=a.workers,
        n_draws=a.n_draws, beta=a.beta, mix=parse_mix(a.mix), demos=demos,
        demo_episodes=a.demo_episodes, gamma=a.gamma, tau=a.tau, lr=a.lr,
        batch=a.batch, utd=a.utd, update_every=a.update_every,
        start_episodes=a.start_episodes, alpha0=a.alpha0,
        target_entropy=a.target_entropy, n_heads=a.n_heads, hidden=a.hidden,
        layers=a.layers, save_every=a.save_every,
        memory_episodes=a.memory_episodes, carry_from=carry,
        anchor_lambda=a.anchor_lambda, log_every=a.log_every,
        fine_timers=bool(a.fine_timers),
        deploy_edit_scale=a.deploy_edit_scale,
        timeout_terminal=bool(a.timeout_terminal),
        recovery_frac=a.recovery_frac)


def main() -> int:
    a = build_parser().parse_args()
    os.makedirs(a.out, exist_ok=True)
    from toy_wm.rl.trainer import SENT_DONE, SENT_FAILED, RunLog, run
    log = RunLog(os.path.join(a.out, "log.jsonl"), True)
    try:
        if a.threads > 0:
            import torch
            torch.set_num_threads(a.threads)
        log.event("argv", {"argv": sys.argv})
        cfg = config_from_args(a)
        run(cfg, log)
    except BaseException as e:   # ERR path must emit the sentinel
        log.event("error", {"traceback": traceback.format_exc()})
        log.sentinel(f"{SENT_FAILED}: {type(e).__name__}: {e}")
        log.close()
        return 1
    log.stage("done")
    log.sentinel(SENT_DONE)
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
