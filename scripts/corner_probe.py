"""Token-suppression probe on synthetic corner states (R3 amendment #4b,
exploratory diagnostic — NOT a pre-registered read).

Constructs push2-family states where stage 1 is done and the second
object is pinned against a wall (extraction requires grip: effector
r=3 + half-width 4 > the 5 u wall gap), then evaluates a united
checkpoint under different task tokens. Question: does the pick token
unlock the grip skill that the push2 token suppresses?
"""

import argparse
import json

import numpy as np

from toy_wm.data.rollout import rollout
from toy_wm.train.policy import CheckpointPolicy
from toy_wm.world.constants import CONSTANTS
from toy_wm.world.scenes import ObjectSpec, object_half_width
from toy_wm.world.scenes2 import Scene2Spec


def corner_scenes(c):
    """12 synthetic states: side x shapes x goal distance."""
    out = []
    i = 0
    for side in ("L", "R"):
        for sh_done, sh_wall in (("block", "block"), ("block", "ball"),
                                 ("ball", "block")):
            for g_dist in (18.0, 26.0):
                half = object_half_width(sh_wall, c)
                if side == "L":
                    x_wall = c.wall_x_lo + half
                    g1 = x_wall + g_dist
                else:
                    x_wall = c.wall_x_hi - half
                    g1 = x_wall - g_dist
                # stage-1 object parked AT its goal, well clear of the wall
                x_done = 32.0 if side == "L" else 30.0
                g0 = x_done
                out.append(Scene2Spec(
                    scene_id=f"corner_{i}", seed_path=f"corner/{i}",
                    objects=(ObjectSpec(shape=sh_done, color_idx=0,
                                        x0=x_done),
                             ObjectSpec(shape=sh_wall, color_idx=1,
                                        x0=x_wall)),
                    goals=((0, g0), (1, g1)), band="X",
                    eff_x0=32.0, eff_z0=36.0))
                i += 1
    return out


def main():
    p = argparse.ArgumentParser(description="corner token probe")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--tokens", required=True,
                   help="comma list, e.g. 1,2,3 (push2, pick, NULL)")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    c = CONSTANTS
    scenes = corner_scenes(c)
    results = {}
    for tok in [int(t) for t in a.tokens.split(",")]:
        rows = []
        for s in scenes:
            policy = CheckpointPolicy.from_file(a.ckpt, a.device,
                                                s.seed_path, "null", tok,
                                                None, None, "ddpm100", "")
            res = rollout(s, policy, c, 0.0, s.seed_path, False)
            gripped = bool(np.any(res.proprio[:, 3] > 0.5))
            wall_half = object_half_width(s.objects[1].shape, c)
            x1 = float(res.priv_state[-1, 2 + 5 * 1])
            escaped = (x1 > c.wall_x_lo + wall_half + 2.0) and \
                      (x1 < c.wall_x_hi - wall_half - 2.0)
            rows.append({"scene": s.scene_id, "success": res.success,
                         "gripped": gripped, "escaped": escaped,
                         "final_x1": round(x1, 2)})
        agg = {
            "success": sum(r["success"] for r in rows),
            "gripped": sum(r["gripped"] for r in rows),
            "escaped": sum(r["escaped"] for r in rows),
            "n": len(rows),
        }
        results[str(tok)] = {"agg": agg, "rows": rows}
        print(f"token={tok}: success={agg['success']}/{agg['n']} "
              f"gripped={agg['gripped']} escaped={agg['escaped']}")
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
