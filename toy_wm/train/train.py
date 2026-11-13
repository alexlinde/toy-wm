"""R1 trainer CLI (design §5). All value-bearing args required. Prints the
val-split composition on every run (LEARNINGS A8). Fixed-length training;
checkpoints are monitoring artifacts, the FINAL checkpoint (EMA for
dp_mini) is the evaluated one — no model selection (fidelity diff D7)."""

import argparse
import json
import os
import sys
import time

import torch

from toy_wm.data.rollout import rollout
from toy_wm.train.dataset import NULL_INSTR, instr_ids, load_corpus_ext
from toy_wm.train.model import (PolicyModel, config_for, config_from_dict,
                                config_to_dict)
from toy_wm.train.policy import CheckpointPolicy
from toy_wm.util import dep_versions, git_sha
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH
from toy_wm.world.rng import seed_from_path
from toy_wm.world.scenes import load_suite

MASK63 = (1 << 63) - 1


class EMA:
    """DP-faithful EMA: decay_t = min(0.9999, 1 - (1+step)^-0.75)."""

    def __init__(self, model: torch.nn.Module):
        self.shadow = {k: v.detach().clone()
                       for k, v in model.state_dict().items()}

    def update(self, model: torch.nn.Module, step: int) -> None:
        decay = min(0.9999, 1.0 - (1.0 + step) ** -0.75)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    self.shadow[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
                else:
                    self.shadow[k].copy_(v)


def eval_model_bundle(model: PolicyModel, ema, device: str, suite_path: str,
                      tag: str) -> dict:
    """Dev-suite rollout with the would-be-final (EMA) weights."""
    eval_model = PolicyModel(model.cfg).to(device)
    eval_model.load_state_dict(ema.shadow)
    eval_model.eval()
    suite = load_suite(suite_path)
    succ = 0
    from toy_wm.data.collect import any_scene_from_dict
    for rec in suite["scenes"]:
        scene = any_scene_from_dict(rec["scene"])
        sp = f"{tag}/{scene.seed_path}"
        policy = CheckpointPolicy(eval_model, device, sp,
                                  eval_model.cfg.horizon // 2, "ddpm100", "",
                                  instr_ids(rec["scene"]))
        res = rollout(scene, policy, CONSTANTS, 0.0, scene.seed_path, False,
                      None, None)
        succ += int(res.success)
    return {"suite": suite["suite_name"], "successes": succ,
            "n": len(suite["scenes"])}


def val_loss(model: PolicyModel, val_ds, batch: int, device: str,
             seed64: int) -> float:
    gen_idx = torch.Generator().manual_seed((seed64 + 2) & MASK63)
    gen_loss = torch.Generator(device=device).manual_seed((seed64 + 3) & MASK63)
    model.eval()
    losses = []
    with torch.no_grad():
        order = torch.randperm(val_ds.n_samples, generator=gen_idx)
        for i in range(0, min(val_ds.n_samples, 2048), batch):
            idx = order[i:i + batch].to(val_ds.frame_t.device)
            losses.append(float(model.loss(val_ds.batch(idx), gen_loss)))
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser(description="toy-wm R1 trainer")
    p.add_argument("--arm", required=True, choices=["dp"])
    p.add_argument("--demos", required=True,
                   help="famId:dir[,famId:dir...] e.g. 0:runs/c_push,1:runs/c2")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dev-suite", required=True)
    p.add_argument("--val-episodes", type=int, required=True)
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--horizon", type=int, required=True,
                   help="T_p; deploy executes T_p/2 (chunk lever a)")
    p.add_argument("--trunk", default="ssm",
                   choices=["ssm", "ssm_aux"],
                   help="R4.5 trunk variant (design §3)")
    p.add_argument("--instr", default="none",
                   choices=["none", "late", "film", "filmg"],
                   help="instruction tokens: none = marker-era model (no "
                        "instruction input); late = embeddings concatenated "
                        "to the head cond; film = late + FiLM of the trunk "
                        "conv stack")
    p.add_argument("--init-ckpt", default="",
                   help="R6: init model+EMA from this ckpt (fresh optimizer); "
                        "refuses an arch/config mismatch")
    p.add_argument("--lr-schedule", default="cosine",
                   choices=["cosine", "constant"],
                   help="constant = linear warmup then flat lr (R6 SFT)")
    p.add_argument("--train-only-demos", default="",
                   help="famId:dir[,...] corpora whose successes go to "
                        "train ONLY (never val); R6 own rollouts")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    seed64 = seed_from_path(f"train/{a.arm}/{a.seed}")
    torch.manual_seed(seed64 & MASK63)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    demo_specs = []
    for part in a.demos.split(","):
        fam, d = part.split(":", 1)
        demo_specs.append((fam if fam == "instr" else int(fam), d))
    train_only = []
    for part in (a.train_only_demos.split(",") if a.train_only_demos else []):
        fam, d = part.split(":", 1)
        train_only.append((fam if fam == "instr" else int(fam), d))
    train_ds, val_ds, report = load_corpus_ext(demo_specs, train_only,
                                               a.horizon, a.val_episodes,
                                               a.device)
    print("VAL-SPLIT COMPOSITION (A8):", json.dumps(report, indent=1),
          flush=True)

    cfg = config_for(a.arm, a.horizon, a.trunk, a.instr)
    model = PolicyModel(cfg).to(a.device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    print(f"arm={a.arm} trunk={a.trunk} instr={a.instr} "
          f"params={n_params/1e6:.2f}M train_samples="
          f"{train_ds.n_samples} val_samples={val_ds.n_samples}", flush=True)
    if a.instr != "none":
        # fail before training, not at the first dev eval: an instruction
        # model can only be rolled out on scenes that bind an instruction
        bad = [r["scene"].get("scene_id") for r in load_suite(a.dev_suite)[
            "scenes"] if tuple(instr_ids(r["scene"])) == NULL_INSTR]
        if bad:
            raise SystemExit(f"--instr {a.instr}: dev suite {a.dev_suite} has "
                             f"{len(bad)} scenes with no instruction "
                             f"(e.g. {bad[0]}); use an F4 dev suite")
    null = torch.tensor(NULL_INSTR, device=train_ds.instr.device)
    n_null = int((train_ds.instr == null).all(1).sum())
    print(f"instr ids: {train_ds.n_samples - n_null}/{train_ds.n_samples} "
          "train samples carry an instruction (the rest all-NULL)",
          flush=True)

    init_ema = None
    if a.init_ckpt:
        init = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        if config_to_dict(config_from_dict(init["config"])) != config_to_dict(cfg) \
                or init["arm"] != a.arm:
            raise SystemExit(f"--init-ckpt config/arch mismatch: ckpt "
                             f"{init['arm']} {init['config']} vs requested "
                             f"{a.arm} {config_to_dict(cfg)}")
        model.load_state_dict(init["model_state"])
        init_ema = init["ema_state"]
        print(f"init from {a.init_ckpt} (step {init['step']})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.95, 0.999),
                            weight_decay=1e-6)
    import math

    def lr_lambda(step):
        if step < a.warmup:
            return (step + 1) / a.warmup
        if a.lr_schedule == "constant":
            return 1.0
        t = (step - a.warmup) / max(1, a.steps - a.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = EMA(model)
    if init_ema is not None:
        # init ckpt was loaded to CPU; the shadow must live on the model's
        # device (R6 A3 crash 2026-11-07: cuda model vs cpu shadow).
        ema.shadow = {k: v.detach().clone().to(a.device)
                      for k, v in init_ema.items()}

    gen_idx = torch.Generator().manual_seed(seed64 & MASK63)
    gen_loss = torch.Generator(device=a.device).manual_seed((seed64 + 1) & MASK63)

    log_path = os.path.join(a.out, "log.jsonl")
    ckpt_steps = [a.steps // 3, 2 * a.steps // 3, a.steps]
    t0 = time.time()
    running = []
    model.train()
    with open(log_path, "a") as logf:
        # run header (manifest row): the model config incl. instr mode
        logf.write(json.dumps({"run": {"argv": sys.argv,
                                       "config": config_to_dict(cfg)}}) + "\n")
        logf.flush()
        for step in range(1, a.steps + 1):
            idx = torch.randint(train_ds.n_samples, (a.batch,),
                                generator=gen_idx).to(train_ds.frame_t.device)
            loss = model.loss(train_ds.batch(idx), gen_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update(model, step)
            running.append(float(loss))

            if step % 500 == 0 or step == a.steps:
                row = {"step": step, "train_loss": sum(running) / len(running),
                       "lr": sched.get_last_lr()[0],
                       "wall_s": round(time.time() - t0, 1)}
                running = []
                if step % 2000 == 0 or step == a.steps:
                    row["val_loss"] = val_loss(model, val_ds, a.batch,
                                               a.device, seed64)
                logf.write(json.dumps(row) + "\n")
                logf.flush()
                print(row, flush=True)

            if step in ckpt_steps:
                dev = eval_model_bundle(model, ema, a.device, a.dev_suite,
                                        f"dev/{a.arm}/{a.seed}/{step}")
                print({"step": step, "dev": dev}, flush=True)
                logf.write(json.dumps({"step": step, "dev": dev}) + "\n")
                logf.flush()
                ckpt = {
                    "arm": a.arm, "config": config_to_dict(cfg),
                    "model_state": model.state_dict(),
                    "ema_state": ema.shadow,
                    "step": step, "argv": sys.argv,
                    "corpus_report": report,
                    "code_git_sha": git_sha(os.path.dirname(os.path.dirname(
                        os.path.dirname(os.path.abspath(__file__))))),
                    "constants_hash": CONSTANTS_HASH,
                    "versions": {**dep_versions(), "torch": torch.__version__},
                    "dev_result": dev,
                }
                torch.save(ckpt, os.path.join(a.out, f"ckpt_{step:06d}.pt"))

    final = os.path.join(a.out, f"ckpt_{a.steps:06d}.pt")
    print(f"DONE arm={a.arm} seed={a.seed} final={final} "
          f"wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
