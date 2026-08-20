"""D3 fallback (R1 design §7, fidelity diff D3): re-evaluate the act_mini
checkpoints deployed full-chunk open-loop (execute all T_p=16 before
replanning) — ACT's own deploy protocol — before any diagnosis of the
arm. Exec-side only; no retraining."""

import argparse
import json
import os

import torch

from toy_wm.data.rollout import rollout
from toy_wm.eval.truth import aggregate, scene_row
from toy_wm.train.model import PolicyModel, config_from_dict
from toy_wm.train.policy import CheckpointPolicy
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import load_suite, scene_from_dict


def main():
    p = argparse.ArgumentParser(description="act full-chunk fallback eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--exec-horizon", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    ckpt = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    model = PolicyModel(config_from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["ema_state"] if ckpt.get("ema_state") is not None
                          else ckpt["model_state"])
    suite = load_suite(a.suite)
    rows = []
    for rec in suite["scenes"]:
        scene = scene_from_dict(rec["scene"])
        policy = CheckpointPolicy(model, a.device,
                                  f"fallback/{scene.seed_path}",
                                  a.exec_horizon)
        res = rollout(scene, policy, CONSTANTS, 0.0, scene.seed_path, False)
        rows.append(scene_row(rec["scene"], rec["scene_hash"], res))
    out = {"ckpt": a.ckpt, "exec_horizon": a.exec_horizon,
           "suite_hash": suite["suite_hash"], "rows": rows,
           "aggregate": aggregate(rows)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(a.ckpt, "exec_horizon", a.exec_horizon, "->",
          out["aggregate"]["overall"]["successes"], "/",
          out["aggregate"]["overall"]["n"])


if __name__ == "__main__":
    main()
