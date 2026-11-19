"""R9 amendment #22 gate check for collected arranged-start runs.

usage: uv run python research/artifacts/r9k_arrange_gates.py --dir RUN_DIR [--dir ...] --out FILE.json

Per run directory (a collector output with index.json): episodes,
successes, success rate, skipped counts (from index.json counts), whether
the arrangement holds at step 0 in EVERY successful episode (recomputed
from priv_state[0] and the scene dict, not from the episode's meta), and
the wall-leak ids and count (successful episodes in which any body's
centre x is ever < wall_x_lo + half-width - 0.5 or > wall_x_hi -
half-width + 0.5), each leak classified held / effector / free from
proprio's latch flag and the geometry; the same for timeouts (listed
separately); median / p95 / max of the successes' final distance to the
destination centre and of T. priv_state layout (World.priv_state):
[eff_x, eff_z] then per body [x, z, 0.0, vx, vz]; proprio [eff_x, eff_z,
grip_cmd_prev, latched]."""

import argparse
import json
import os
import sys

import numpy as np

from toy_wm.data.rollout import ARRANGE_STACK_DX, ARRANGE_STACK_DZ, ARRANGE_WALL_TOUCH
from toy_wm.data.schema import read_episode
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.scenes import object_half_width
from toy_wm.world.scenes4 import scene4_from_dict


def body(priv_row, i):
    k = 2 + 5 * i
    return float(priv_row[k]), float(priv_row[k + 1])


def holds_at_step0(kind, scene, priv0) -> bool:
    ti = scene.target_idx
    oi = 1 - ti
    wt = object_half_width(scene.objects[ti].shape, C)
    tx, tz = body(priv0, ti)
    ox, oz = body(priv0, oi)
    if kind == "wall":
        return (abs(tx - (C.wall_x_lo + wt)) <= ARRANGE_WALL_TOUCH
                or abs(tx - (C.wall_x_hi - wt)) <= ARRANGE_WALL_TOUCH)
    if kind == "top":
        return abs(tx - ox) < ARRANGE_STACK_DX and tz - oz > ARRANGE_STACK_DZ
    if kind == "under":
        return abs(tx - ox) < ARRANGE_STACK_DX and oz - tz > ARRANGE_STACK_DZ
    if kind == "occupied":
        dest = scene.ped_x if scene.goal_kind == "ped" else scene.goal_x
        return abs(ox - dest) <= C.tol_success
    raise ValueError(f"unknown arrangement kind {kind!r}")


def leak_events(scene, priv, proprio):
    """Every (step, body) at which a body's centre x is outside
    [wall_x_lo + w - 0.5, wall_x_hi - w + 0.5], each classified by what the
    gripper does at that step: 'held' (latched flag set and this body is
    the better radial fit to the latch geometry, centre distance about
    size + effector_radius), 'effector' (not held but within 1 u of the
    effector's surface), else 'free'."""
    out = []
    for i, spec in enumerate(scene.objects):
        w = object_half_width(spec.shape, C)
        xs = priv[:, 2 + 5 * i]
        bad = np.nonzero((xs < C.wall_x_lo + w - 0.5)
                         | (xs > C.wall_x_hi - w + 0.5))[0]
        for t in bad:
            ex, ez = float(priv[t, 0]), float(priv[t, 1])
            dist = float(np.hypot(priv[t, 2 + 5 * i] - ex,
                                  priv[t, 3 + 5 * i] - ez))
            fit = abs(dist - (w + C.effector_radius))
            latched = bool(proprio[t, 3] > 0.5)
            others = []
            for j, sp in enumerate(scene.objects):
                if j != i:
                    wj = object_half_width(sp.shape, C)
                    dj = float(np.hypot(priv[t, 2 + 5 * j] - ex,
                                        priv[t, 3 + 5 * j] - ez))
                    others.append(abs(dj - (wj + C.effector_radius)))
            if latched and all(fit < o for o in others):
                cls = "held"
            elif dist <= w + C.effector_radius + 1.0:
                cls = "effector"
            else:
                cls = "free"
            out.append((int(t), i, cls))
    return out


def held_series(scene, priv, proprio):
    """Held body per step (-1 = none): the latch flag is set and the body
    is the better radial fit to the latch geometry (centre distance to the
    effector about size + effector_radius). Also returns the misfit of the
    held body per step (nan where none)."""
    T = len(priv)
    held = np.full(T, -1, dtype=int)
    fit = np.full(T, np.nan)
    ws = [object_half_width(sp.shape, C) for sp in scene.objects]
    for t in range(T):
        if proprio[t, 3] <= 0.5:
            continue
        errs = [abs(float(np.hypot(priv[t, 2 + 5 * i] - priv[t, 0],
                                   priv[t, 3 + 5 * i] - priv[t, 1]))
                    - (ws[i] + C.effector_radius))
                for i in range(len(ws))]
        i = int(np.argmin(errs))
        held[t] = i
        fit[t] = errs[i]
    return held, fit


HELD_MIN_STEPS = 3         # "held" for the lifted / untouched metrics
GRAB_FIT = 1.0             # clean grab: |centre distance - (size + r)| <= this
REST_SLACK = 0.5           # below-ground: centre z < rest height - this


def stats(v):
    if not v:
        return None
    a = np.asarray(v, dtype=float)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "max": float(a.max())}


def check_dir(d: str) -> dict:
    with open(os.path.join(d, "index.json")) as f:
        index = json.load(f)
    rows = index["episodes"]
    n_succ = n_hold = 0
    kinds = set()
    bad_hold = []
    leaks = []            # one record per leaking episode (success or not)
    final_d, lengths = [], []
    other_lifted, untouched, grab_ok, grab_bad, grab_n = [], [], 0, [], 0
    below = []
    for r in rows:
        arrays, meta = read_episode(os.path.join(d, r["episode_id"] + ".npz"))
        scene = scene4_from_dict(meta["scene"])
        # a set collected without --arrange (the "as generated" set) has
        # no arrangement to hold; a mix of both in one directory is an error
        kind = meta["arrange"]["kind"] if "arrange" in meta else None
        kinds.add(kind)
        if len(kinds) > 1:
            raise ValueError(f"{d}: mixed arrangement kinds {kinds}")
        priv = arrays["priv_state"]
        ev = leak_events(scene, priv, arrays["proprio"])
        if ev:
            first = min(ev)
            leaks.append({"episode_id": r["episode_id"],
                          "success": bool(r["success"]),
                          "first_step": first[0], "body": first[1],
                          "class_first": first[2],
                          "classes": sorted({e[2] for e in ev}),
                          "n_steps": len({e[0] for e in ev})})
        if not r["success"]:
            continue
        n_succ += 1
        ti = scene.target_idx
        held, fit = held_series(scene, priv, arrays["proprio"])
        if int(np.sum(held == 1 - ti)) >= HELD_MIN_STEPS:
            other_lifted.append(r["episode_id"])
        if int(np.sum(held == ti)) < HELD_MIN_STEPS:
            untouched.append(r["episode_id"])
        first = np.nonzero(held == ti)[0]
        if len(first):
            grab_n += 1
            if fit[first[0]] <= GRAB_FIT:
                grab_ok += 1
            else:
                grab_bad.append(r["episode_id"])
        for i, sp in enumerate(scene.objects):
            rest = C.ground_z + object_half_width(sp.shape, C)
            if np.any(priv[:, 3 + 5 * i] < rest - REST_SLACK):
                below.append(r["episode_id"])
                break
        if kind is None or holds_at_step0(kind, scene, priv[0]):
            n_hold += 1
        else:
            bad_hold.append(r["episode_id"])
        dest = scene.ped_x if scene.goal_kind == "ped" else scene.goal_x
        final_d.append(abs(float(priv[-1, 2 + 5 * scene.target_idx]) - dest))
        lengths.append(int(r["T"]))
    succ_leaks = [x for x in leaks if x["success"]]
    split = {}
    for x in succ_leaks:
        split[x["class_first"]] = split.get(x["class_first"], 0) + 1
    counts = index["counts"]
    return {"dir": d, "kinds": sorted(str(k) for k in kinds), "episodes": len(rows),
            "successes": n_succ,
            "timeouts": len(rows) - n_succ,
            "success_rate": (n_succ / len(rows)) if rows else None,
            "skipped_arrange": counts.get("skipped_arrange"),
            "skipped_indices": counts.get("skipped_indices"),
            "arrangement_holds_all_successful": n_hold == n_succ,
            "arrangement_holds_count": n_hold,
            "arrangement_fail_ids": bad_hold,
            "wall_leak_count": len(succ_leaks),
            "wall_leak_ids": [x["episode_id"] for x in succ_leaks],
            "wall_leak_split_first_class": split,
            "wall_leaks_successful": succ_leaks,
            "wall_leaks_timeouts": [x for x in leaks if not x["success"]],
            "final_dist_to_destination_successes": stats(final_d),
            "T_successes": stats(lengths),
            "other_lifted_count": len(other_lifted),
            "other_lifted_frac": (len(other_lifted) / n_succ) if n_succ else None,
            "clean_grab_count": grab_ok, "clean_grab_of": grab_n,
            "clean_grab_frac": (grab_ok / grab_n) if grab_n else None,
            "clean_grab_fail_ids": grab_bad,
            "untouched_success_count": len(untouched),
            "untouched_success_ids": untouched,
            "below_ground_count": len(below), "below_ground_ids": below}


def main():
    p = argparse.ArgumentParser(description="R9 #22 arranged-start gate check")
    p.add_argument("--dir", action="append", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = [check_dir(d) for d in a.dir]
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for r in res:
        print(f"{r['dir']}: {r['successes']}/{r['episodes']} success "
              f"({r['success_rate']:.3f}), skips {r['skipped_arrange']}, "
              f"arrangement holds (all successful): "
              f"{r['arrangement_holds_all_successful']}, "
              f"wall leaks (successes): {r['wall_leak_count']} "
              f"{r['wall_leak_split_first_class']}, in timeouts: "
              f"{len(r['wall_leaks_timeouts'])}; final dist "
              f"{r['final_dist_to_destination_successes']}; T "
              f"{r['T_successes']}; other lifted {r['other_lifted_count']}"
              f"/{r['successes']}, clean grab {r['clean_grab_count']}/"
              f"{r['clean_grab_of']}, untouched {r['untouched_success_count']},"
              f" below ground {r['below_ground_count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
