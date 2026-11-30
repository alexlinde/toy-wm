"""The counterfactual set ("E-branch"): the same moment, several action
sequences.

  uv run python -m toy_wm.wm.branch \
      --sets teach:runs/r9/e_teach,pol:DIR,pert:DIR --per-set 500 \
      --min-per-regime 300 --branch-len 16 --seed-path suite/r9/branch \
      --out runs/r9/e_branch

Anchors (episode, t): 1 <= t, t + branch_len <= T, no shake impulse at a
step in [t, t + branch_len). Drawn with the in-repo PCG32 from the seed
path, at most one per episode, stratified so every anchor regime (free /
contact / carry, judged at t) has at least --min-per-regime over the set.

Each anchor is reached by REPLAYING the episode in the simulator from its
scene: executed actions for steps 0..t-1, the episode's shake schedule
applied exactly as the collector applies it (before the world step). The
replayed priv_state / proprio must equal the stored rows 0..t within
REPLAY_TOL or the anchor is refused (more than 1% refused raises). From
the anchor, five branch_len-step action sequences run on deep copies of
the anchor world, without shakes:
  b0 recorded   the episode's next executed actions (must reproduce the
                stored rows t..t+branch_len: asserted);
  b1 hold       zero motion, grip command = the one in force at t
                (World.grip_cmd_prev, i.e. proprio[t, 2]);
  b2 grip flip  recorded motion, grip command inverted at every step
                (World.step latches on grip > 0.5: g -> 0 if g > 0.5
                else 1, as the burst perturbation flips it);
  b3 mirror     recorded with dx negated;
  b4 transplant the b0 actions of another anchor (seeded derangement).

branch.npz keeps MODEL INPUTS (obs_t, obs_tm1, proprio, actions) apart
from TRUTH (start_xz, mid_xz, end_xz, end_proprio; from the simulator,
EVALUATION ONLY, never a model input) and bookkeeping (colour_ids, set_id,
regime, t, episode ids).
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

from toy_wm.data.collect import any_scene_from_dict
from toy_wm.data.rollout import _apply_shake
from toy_wm.data.schema import read_episode
from toy_wm.wm.state import CHUNK
from toy_wm.wm.windows import (REGIME_ID, anchor_regime, branch_pairs,
                               episode_paths, parse_sets, shake_steps)
from toy_wm.world.constants import CONSTANTS, CONSTANTS_HASH, WORLD_VERSION
from toy_wm.world.rng import rng_for
from toy_wm.world.world import World

REPLAY_TOL = 1e-4
MAX_REFUSED_FRAC = 0.01
BRANCHES = ("recorded", "hold", "grip_flip", "mirror", "transplant")
ANCHOR_REGIMES = ("free", "contact", "carry")     # REGIME_ID codes 0..2
# stratification order: rarest regime first
DRAW_ORDER = ("carry", "contact", "free")


# ------------------------------------------------------------ episode side

def exec_actions_of(arrays: dict) -> np.ndarray:
    """The EXECUTED actions: exec_actions when the episode was perturbed,
    else actions (they are then what was executed)."""
    a = arrays["exec_actions"] if "exec_actions" in arrays \
        else arrays["actions"]
    return np.asarray(a, dtype=np.float32)


def check_episode(meta: dict, who: str) -> None:
    """Refuse episodes this tool cannot replay faithfully."""
    if meta["world_version"] != WORLD_VERSION or \
            meta["constants_hash"] != CONSTANTS_HASH:
        raise ValueError(f"{who}: world {meta['world_version']} / constants "
                         f"{meta['constants_hash'][:12]} != current "
                         f"{WORLD_VERSION} / {CONSTANTS_HASH[:12]}")
    if "takeover_t" in meta:
        raise ValueError(f"{who}: takeover segment; not replayable from "
                         "its scene")
    if len(meta["scene"]["objects"]) != 2:
        raise ValueError(f"{who}: expected 2 objects")


def episode_candidates(arrays: dict, meta: dict,
                       branch_len: int) -> tuple:
    """(ts int64 [K], regime codes int64 [K]) of the eligible anchors of
    one episode: 1 <= t, t + branch_len <= T, no shake impulse in
    [t, t + branch_len). Regime judged at t (anchor_regime)."""
    T = int(meta["T"])
    n_obj = len(meta["scene"]["objects"])
    ps = np.asarray(arrays["priv_state"], dtype=np.float64)
    prop = np.asarray(arrays["proprio"], dtype=np.float64)
    if ps.shape[0] != T + 1 or prop.shape[0] != T + 1:
        raise ValueError("episode_candidates: rows != T + 1")
    shakes = np.array(shake_steps(meta), dtype=np.int64)
    ts, regs = [], []
    for t in range(1, T - branch_len + 1):
        if np.any((shakes >= t) & (shakes < t + branch_len)):
            continue
        obj = ps[t, 2:].reshape(n_obj, 5)[:, 0:2]
        ts.append(t)
        regs.append(REGIME_ID[anchor_regime(prop[t, 3], prop[t, :2], obj)])
    return np.array(ts, dtype=np.int64), np.array(regs, dtype=np.int64)


# --------------------------------------------------------------- the draw

def shuffled(n: int, rng) -> list:
    """Fisher-Yates permutation of range(n) on the PCG32 stream."""
    p = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randbelow(i + 1)
        p[i], p[j] = p[j], p[i]
    return p


def derangement(n: int, rng) -> list:
    """Sattolo's algorithm: a uniformly random single n-cycle, hence a
    permutation with no fixed points (n >= 2)."""
    if n < 2:
        raise ValueError(f"derangement: n = {n} < 2")
    p = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randbelow(i)
        p[i], p[j] = p[j], p[i]
    return p


def regime_availability(cands: list) -> dict:
    """Episodes offering each anchor regime, for one set's candidates."""
    return {r: int(sum(1 for _ts, rg in cands
                       if np.any(rg == REGIME_ID[r])))
            for r in ANCHOR_REGIMES}


def draw_anchors(sets_cands: list, per_set: int, min_per_regime: int,
                 seed_path: str) -> list:
    """sets_cands: [(set_name, [(ts, regs) per episode])]. Returns
    [(set_idx, ep_idx, t, regime_code)] sorted by (set_idx, ep_idx).

    Per set, episodes are visited in a seeded shuffled order
    (rng_for(seed_path/name/order)); a pick inside an episode is uniform
    over its candidates of the wanted regime (rng_for(seed_path/name/
    pick)). Pass 1: per set and regime (rarest first), up to
    ceil(min_per_regime / n_sets) anchors. Pass 2: any regime still short
    over the whole set takes more from sets with room left. Pass 3: every
    set is filled to per_set with anchors uniform over all candidates of
    its unused episodes. Raises when a set cannot reach per_set or a
    regime cannot reach min_per_regime (with the availability counts)."""
    n_sets = len(sets_cands)
    base = -(-min_per_regime // n_sets)
    state = []
    for name, cands in sets_cands:
        state.append({
            "name": name, "cands": cands,
            "order": shuffled(len(cands), rng_for(f"{seed_path}/{name}/order")),
            "pick": rng_for(f"{seed_path}/{name}/pick"),
            "used": set(), "chosen": []})

    def take(st, reg_code, limit):
        got = 0
        for e in st["order"]:
            if got >= limit or len(st["chosen"]) >= per_set:
                break
            if e in st["used"]:
                continue
            ts, rg = st["cands"][e]
            if reg_code is None:
                idx = np.arange(ts.size)
            else:
                idx = np.flatnonzero(rg == reg_code)
            if idx.size == 0:
                continue
            k = int(idx[st["pick"].randbelow(idx.size)])
            st["used"].add(e)
            st["chosen"].append((e, int(ts[k]), int(rg[k])))
            got += 1
        return got

    for st in state:
        for r in DRAW_ORDER:
            take(st, REGIME_ID[r], base)

    def counts():
        c = {r: 0 for r in ANCHOR_REGIMES}
        for st in state:
            for _e, _t, g in st["chosen"]:
                c[ANCHOR_REGIMES[g]] += 1
        return c

    for r in DRAW_ORDER:
        short = min_per_regime - counts()[r]
        for st in state:
            if short <= 0:
                break
            short -= take(st, REGIME_ID[r], short)
    for st in state:
        take(st, None, per_set)

    avail = {st["name"]: regime_availability(st["cands"]) for st in state}
    for st in state:
        if len(st["chosen"]) < per_set:
            raise RuntimeError(
                f"draw_anchors: set {st['name']} has only "
                f"{len(st['chosen'])} anchors (need {per_set}); episodes "
                f"with any candidate: "
                f"{sum(1 for ts, _ in st['cands'] if ts.size)}")
    c = counts()
    bad = {r: n for r, n in c.items() if n < min_per_regime}
    if bad:
        raise RuntimeError(
            f"draw_anchors: regime quota {min_per_regime} not met: drawn "
            f"{c}; episodes offering each regime per set: {avail}")
    out = []
    for si, st in enumerate(state):
        for e, t, g in sorted(st["chosen"]):
            out.append((si, e, t, g))
    return out


# --------------------------------------------------------------- simulator

def replay_to(scene_dict: dict, exec_actions: np.ndarray, shake: list,
              t: int) -> tuple:
    """Replay steps 0..t-1 from the scene: shake impulses of step s are
    applied before the world step at s (rollout._run_steps). Returns
    (world at t, priv rows float32 [t+1, D], proprio rows float32
    [t+1, 4])."""
    world = World(any_scene_from_dict(scene_dict), CONSTANTS)
    priv = [world.priv_state()]
    prop = [world.proprio()]
    for s in range(t):
        if shake:
            _apply_shake(world, shake, s)
        world.step(exec_actions[s])
        priv.append(world.priv_state())
        prop.append(world.proprio())
    return world, np.stack(priv), np.stack(prop)


def run_branch(world: World, actions: np.ndarray) -> tuple:
    """Run `actions` [L, 3] on a deep copy of `world` (no shakes). Returns
    (priv rows float32 [L+1, D] from the anchor on, proprio rows float32
    [L+1, 4])."""
    w = copy.deepcopy(world)
    priv = [w.priv_state()]
    prop = [w.proprio()]
    for a in actions:
        w.step(a)
        priv.append(w.priv_state())
        prop.append(w.proprio())
    return np.stack(priv), np.stack(prop)


def branch_actions(rec: np.ndarray, grip_cmd: float,
                   transplant: np.ndarray) -> np.ndarray:
    """float32 [5, L, 3] in BRANCHES order from the recorded executed
    actions rec [L, 3], the grip command in force at the anchor and the
    transplanted anchor's recorded actions."""
    rec = np.asarray(rec, dtype=np.float32)
    if rec.shape != transplant.shape or rec.ndim != 2 or rec.shape[1] != 3:
        raise ValueError(f"branch_actions: shapes {rec.shape} "
                         f"{transplant.shape}")
    if grip_cmd not in (0.0, 1.0):
        raise ValueError(f"branch_actions: grip command {grip_cmd!r}")
    hold = np.zeros_like(rec)
    hold[:, 2] = grip_cmd
    flip = rec.copy()
    flip[:, 2] = np.where(rec[:, 2] > 0.5, 0.0, 1.0)
    mirror = rec.copy()
    mirror[:, 0] = -rec[:, 0]
    return np.stack([rec, hold, flip, mirror,
                     np.asarray(transplant, dtype=np.float32)])


def obj_xz(priv: np.ndarray) -> np.ndarray:
    """priv rows [..., 2 + 5 n] -> object (x, z) [..., n, 2]."""
    priv = np.asarray(priv)
    n = (priv.shape[-1] - 2) // 5
    return priv[..., 2:].reshape(priv.shape[:-1] + (n, 5))[..., 0:2]


# -------------------------------------------------------------------- build

def build(sets: list, per_set: int, min_per_regime: int, branch_len: int,
          seed_path: str) -> tuple:
    """-> (arrays dict for branch.npz, report dict for branch.json)."""
    if branch_len < CHUNK:
        raise ValueError(f"branch_len {branch_len} < CHUNK {CHUNK}")
    paths_by_set = []
    sets_cands = []
    for name, d in sets:
        paths = episode_paths(d)
        cands = []
        for p in paths:
            arrays, meta = read_episode(p)
            check_episode(meta, p)
            cands.append(episode_candidates(arrays, meta, branch_len))
        paths_by_set.append(paths)
        sets_cands.append((name, cands))
        print(f"{name}: {len(paths)} episodes, "
              f"{sum(ts.size for ts, _ in cands)} candidate anchors, "
              f"availability {regime_availability(cands)}", flush=True)

    drawn = draw_anchors(sets_cands, per_set, min_per_regime, seed_path)

    rows = []
    refused = []
    max_diff = 0.0
    max_b0_diff = 0.0
    max_obs_diff = 0
    for si, e, t, g in drawn:
        path = paths_by_set[si][e]
        arrays, meta = read_episode(path)
        ex = exec_actions_of(arrays)
        shake = meta["shake"]["schedule"] if "shake" in meta else None
        world, priv, prop = replay_to(meta["scene"], ex, shake, t)
        diff = max(float(np.abs(priv - arrays["priv_state"][:t + 1]).max()),
                   float(np.abs(prop - arrays["proprio"][:t + 1]).max()))
        max_diff = max(max_diff, diff)
        if diff > REPLAY_TOL:
            refused.append({"set": sets[si][0], "episode": path, "t": t,
                            "diff": diff})
            continue
        frame = world.render_obs()
        max_obs_diff = max(max_obs_diff, int(np.abs(
            frame.astype(np.int16) - arrays["obs"][t].astype(np.int16)).max()))
        # keep only what the set needs (frames of whole episodes would
        # not fit in memory)
        rows.append({"si": si, "e": e, "t": t, "g": g, "path": path,
                     "world": world,
                     "rec": ex[t:t + branch_len].copy(),
                     "obs_t": arrays["obs"][t].copy(),
                     "obs_tm1": arrays["obs"][t - 1].copy(),
                     "proprio_t": arrays["proprio"][t].copy(),
                     "priv_cont": arrays["priv_state"][t:t + branch_len + 1]
                     .copy(),
                     "prop_cont": arrays["proprio"][t:t + branch_len + 1]
                     .copy(),
                     "colours": [o["color_idx"]
                                 for o in meta["scene"]["objects"]],
                     "heldout": bool(meta["heldout"])})
        if len(rows) % 100 == 0:
            print(f"replayed {len(rows)} / {len(drawn)}", flush=True)

    if len(refused) > MAX_REFUSED_FRAC * len(drawn):
        raise RuntimeError(f"{len(refused)} of {len(drawn)} anchors refused "
                           f"(> {MAX_REFUSED_FRAC:.0%}): {refused[:5]}")
    reg_counts = {r: sum(1 for x in rows if x["g"] == REGIME_ID[r])
                  for r in ANCHOR_REGIMES}
    if any(n < min_per_regime for n in reg_counts.values()):
        raise RuntimeError(f"after refusals the regime quota "
                           f"{min_per_regime} is not met: {reg_counts}")

    n = len(rows)
    perm = derangement(n, rng_for(f"{seed_path}/transplant"))
    L = branch_len
    recs = [x["rec"] for x in rows]
    A = {
        "obs_t": np.zeros((n,) + rows[0]["obs_t"].shape, np.uint8),
        "obs_tm1": np.zeros((n,) + rows[0]["obs_t"].shape, np.uint8),
        "proprio": np.zeros((n, 4), np.float32),
        "actions": np.zeros((n, len(BRANCHES), L, 3), np.float32),
        "start_xz": np.zeros((n, 2, 2), np.float32),
        "mid_xz": np.zeros((n, len(BRANCHES), 2, 2), np.float32),
        "end_xz": np.zeros((n, len(BRANCHES), 2, 2), np.float32),
        "end_proprio": np.zeros((n, len(BRANCHES), 4), np.float32),
        "colour_ids": np.zeros((n, 2), np.int64),
        "set_id": np.zeros(n, np.int64),
        "regime": np.zeros(n, np.int64),
        "t": np.zeros(n, np.int64),
        "episode_index": np.zeros(n, np.int64),
        "episode_id": np.array([os.path.basename(x["path"])[:-4]
                                for x in rows]),
        "transplant_from": np.array(perm, dtype=np.int64),
        "heldout": np.zeros(n, bool),
    }
    for i, x in enumerate(rows):
        t = x["t"]
        w = x["world"]
        acts = branch_actions(recs[i], float(w.grip_cmd_prev), recs[perm[i]])
        A["obs_t"][i] = x["obs_t"]
        A["obs_tm1"][i] = x["obs_tm1"]
        A["proprio"][i] = x["proprio_t"]
        A["actions"][i] = acts
        A["start_xz"][i] = obj_xz(w.priv_state())
        for b in range(len(BRANCHES)):
            priv, prop = run_branch(w, acts[b])
            A["mid_xz"][i, b] = obj_xz(priv[CHUNK])
            A["end_xz"][i, b] = obj_xz(priv[L])
            A["end_proprio"][i, b] = prop[L]
            if b == 0:
                d0 = max(float(np.abs(priv - x["priv_cont"]).max()),
                         float(np.abs(prop - x["prop_cont"]).max()))
                max_b0_diff = max(max_b0_diff, d0)
                if d0 > REPLAY_TOL:
                    raise AssertionError(
                        f"b0 does not reproduce the recorded continuation: "
                        f"{x['path']} t={t} diff {d0}")
        A["colour_ids"][i] = x["colours"]
        A["set_id"][i] = x["si"]
        A["regime"][i] = x["g"]
        A["t"][i] = t
        A["episode_index"][i] = x["e"]
        A["heldout"][i] = x["heldout"]
        if (i + 1) % 250 == 0:
            print(f"branched {i + 1} / {n}", flush=True)

    rep = {
        "argv": sys.argv,
        "sets": [{"name": nm, "dir": d} for nm, d in sets],
        "branches": list(BRANCHES),
        "regimes": list(ANCHOR_REGIMES),
        "branch_len": L, "mid_step": CHUNK, "seed_path": seed_path,
        "per_set": per_set, "min_per_regime": min_per_regime,
        "n_anchors": n, "n_drawn": len(drawn),
        "counts": {nm: {r: int(np.sum((A["set_id"] == si)
                                      & (A["regime"] == REGIME_ID[r])))
                        for r in ANCHOR_REGIMES}
                   for si, (nm, _d) in enumerate(sets)},
        "counts_regime": reg_counts,
        "availability": {nm: regime_availability(c)
                         for nm, c in sets_cands},
        "refused": refused,
        "replay_tol": REPLAY_TOL,
        "max_replay_diff": max_diff,
        "max_b0_continuation_diff": max_b0_diff,
        "max_anchor_frame_pixel_diff": max_obs_diff,
        "alternatives": {},
    }
    for b in range(1, len(BRANCHES)):
        tp = branch_pairs(A["end_xz"][:, 0], A["end_xz"][:, b])
        per_reg = {}
        for r in ANCHOR_REGIMES:
            m = A["regime"] == REGIME_ID[r]
            per_reg[r] = {"distinct": int(tp["distinct"][m].sum()),
                          "same": int(tp["same"][m].sum())}
        rep["alternatives"][BRANCHES[b]] = {
            "distinct": int(tp["distinct"].sum()),
            "distinct_object_cases": int(tp["obj_distinct"].sum()),
            "same": int(tp["same"].sum()),
            "neither": int(n - tp["distinct"].sum() - tp["same"].sum()),
            "by_regime": per_reg}
    return A, rep


def main():
    p = argparse.ArgumentParser(description="counterfactual set builder")
    p.add_argument("--sets", required=True, help="name:DIR[,name:DIR...]")
    p.add_argument("--per-set", type=int, required=True)
    p.add_argument("--min-per-regime", type=int, required=True)
    p.add_argument("--branch-len", type=int, required=True)
    p.add_argument("--seed-path", required=True)
    p.add_argument("--out", required=True, help="output directory")
    a = p.parse_args()
    if a.per_set < 1 or a.min_per_regime < 0 or a.branch_len < 1:
        p.error("--per-set >= 1, --min-per-regime >= 0, --branch-len >= 1")
    sets = parse_sets(a.sets)
    A, rep = build(sets, a.per_set, a.min_per_regime, a.branch_len,
                   a.seed_path)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "branch.npz"), **A)
    with open(os.path.join(a.out, "branch.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in (
        "n_anchors", "counts", "counts_regime", "max_replay_diff",
        "max_b0_continuation_diff", "max_anchor_frame_pixel_diff")},
        indent=1))
    for b, s in rep["alternatives"].items():
        print(f"{b:>11}: distinct {s['distinct']}, same {s['same']}, "
              f"neither {s['neither']}")
    print(f"refused {len(rep['refused'])} -> {a.out}")


if __name__ == "__main__":
    main()
