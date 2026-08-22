"""Two-stage scenes for R2 push_push_v1 (R2 design §1, §3).

Scene2Spec: exactly 2 objects, both targets, each with its own goal.
Bands by TOTAL push distance. The draw order below is contract-pinned
for the web port (same rule as scenes.py, amendment #3 lineage):
shapes(2), d1, d2, direction1, direction2, x1, x2-placement, goal
feasibility checks, effector x, effector z.
"""

import hashlib
import json

import numpy as np
from dataclasses import asdict, dataclass

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import grid_uniform, rng_for
from toy_wm.world.scenes import (MIN_GAP, SHAPES, ObjectSpec,
                                 object_half_width)

# Bands by total push distance d1+d2; per-stage d in [8, 22).
# Bands re-pinned by feasibility (R2 amendment #1): both-orders
# conflict-free corridors in a 64 u arena cap d1+d2 at ~30 u (the
# separation must cover the DESCEND point: 8 (approach offset)
# + 3 (effector) + 4 (object half) + 1 margin = 16; with sep=16 the
# both-orders cap is D <= 24 (re-derived after the graze-launch trace).
BANDS2 = {"A": (16.0, 19.0), "B": (19.0, 22.0), "C": (22.0, 24.0)}
STAGE_D_LO, STAGE_D_HI = 8.0, 16.0

# Feasibility margins (same reasoning as scenes.py X_TARGET_NEAR/X_GOAL_FAR:
# ~8 u approach clearance inside the effector clamp on the push side,
# overshoot room on the goal side).
X_NEAR = 14.0
X_FAR = 12.0
MARKER_GAP = 4.0   # min |goal_i - goal_j| and |goal_i - other object|
# Path-conflict clearance (design §3 "two corridors"): each stage's push
# corridor [min(x,g)-CORR, max(x,g)+CORR] must exclude the OTHER object's
# start AND goal, in BOTH orders (the seed-order corpus visits both), or
# the teacher plows through a parked/waiting object.
CORR = 16.0


@dataclass(frozen=True)
class Scene2Spec:
    scene_id: str
    seed_path: str
    objects: tuple      # tuple[ObjectSpec, ObjectSpec]
    goals: tuple        # tuple[(target_idx, goal_x), (target_idx, goal_x)]
    band: str
    eff_x0: float
    eff_z0: float


def scene2_to_dict(s: Scene2Spec) -> dict:
    d = asdict(s)
    d["objects"] = [asdict(o) for o in s.objects]
    d["goals"] = [list(g) for g in s.goals]
    d["v"] = 2
    return d


def scene2_from_dict(d: dict) -> Scene2Spec:
    return Scene2Spec(
        scene_id=d["scene_id"], seed_path=d["seed_path"],
        objects=tuple(ObjectSpec(**o) for o in d["objects"]),
        goals=tuple((g[0], g[1]) for g in d["goals"]),
        band=d["band"], eff_x0=d["eff_x0"], eff_z0=d["eff_z0"],
    )


def scene2_hash(s: Scene2Spec) -> str:
    blob = json.dumps(scene2_to_dict(s), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def goals_of(scene) -> tuple:
    """Adapter: goal list for either scene type."""
    if hasattr(scene, "goals"):
        return scene.goals
    return ((scene.target_idx, scene.goal_x),)


def _feasible(x: float, direction: int, d: float) -> bool:
    """Same margin rule as scenes.py: approach side needs X_NEAR from its
    wall, goal side needs X_FAR."""
    goal = x + direction * d
    if direction == 1:
        return x >= X_NEAR and goal <= 64.0 - X_FAR
    return x <= 64.0 - X_NEAR and goal >= X_FAR


def generate_scene2(seed_path: str, band: str, c: PhysicsConstants) -> Scene2Spec:
    """CONSTRUCTIVE layout sampling (R2 amendment #1): the feasible set is
    too thin for rejection sampling. Two layout families, conflict-free in
    BOTH orders by construction:
      outward: A pushes LEFT from the left side, B pushes RIGHT from the
               right side (always feasible for D <= 23.75)
      same:    both push one direction, B's course entirely beyond A's
               goal (feasible for D <= 21.75; breaks the 'outer objects push
               outward' shortcut)
    Mirror coin reflects x -> 64-x (grid-exact); role coin assigns colors
    to layout roles so color never correlates with position.
    Contract draw order: shapes(2), D, d1, role, layout(when D<=21.75),
    mirror, xA, xB, eff_x, eff_z.
    """
    if band not in BANDS2:
        raise ValueError(f"unknown band {band!r}")
    rng = rng_for(seed_path)
    t_lo, t_hi = BANDS2[band]

    for _attempt in range(50):
        shapes = [rng.choice(SHAPES), rng.choice(SHAPES)]
        D = grid_uniform(rng, t_lo, t_hi)
        d1_lo = max(STAGE_D_LO, D - (STAGE_D_HI - 0.25))
        d1_hi = min(STAGE_D_HI - 0.25, D - STAGE_D_LO)
        d1 = grid_uniform(rng, d1_lo, d1_hi + 0.25)
        d2 = D - d1
        role = rng.choice((0, 1))          # which color takes the A role
        use_same = D <= 21.75 and rng.randbelow(2) == 1
        mirror = rng.choice((1, -1))

        wA = object_half_width(shapes[role], c)
        wB = object_half_width(shapes[1 - role], c)
        dA = d1 if role == 0 else d2
        dB = d2 if role == 0 else d1
        sep = max(CORR + 0.25, wA + wB + MIN_GAP + 0.25)

        if use_same:
            # rightward frame: A course [xA, xA+dA], B beyond A's goal
            xa_hi = 52.0 - dB - sep - dA
            if xa_hi < 14.0:
                continue
            xA = grid_uniform(rng, 14.0, xa_hi + 0.25)
            gA = xA + dA
            xB = grid_uniform(rng, gA + sep, 52.0 - dB + 0.25)
            gB = xB + dB
        else:
            # outward: A pushes LEFT from the left, B pushes RIGHT
            xa_hi = 52.0 - dB - sep
            if xa_hi < 12.0 + dA:
                continue
            xA = grid_uniform(rng, 12.0 + dA, xa_hi + 0.25)
            gA = xA - dA
            xB = grid_uniform(rng, xA + sep, 52.0 - dB + 0.25)
            gB = xB + dB

        if mirror == -1:
            xA, gA, xB, gB = 64.0 - xA, 64.0 - gA, 64.0 - xB, 64.0 - gB

        # safety post-checks (should never fire; kept for the loop contract)
        if abs(gA - gB) < MARKER_GAP or abs(xA - xB) < wA + wB + MIN_GAP:
            continue

        if role == 0:
            x0, g0, x1, g1 = xA, gA, xB, gB
        else:
            x0, g0, x1, g1 = xB, gB, xA, gA

        eff_x0 = grid_uniform(rng, c.eff_x_lo + 2, c.eff_x_hi - 2)
        eff_z0 = grid_uniform(rng, 28.0, 44.0)

        objects = (ObjectSpec(shape=shapes[0], color_idx=0, x0=x0),
                   ObjectSpec(shape=shapes[1], color_idx=1, x0=x1))
        return Scene2Spec(
            scene_id=seed_path.replace("/", "_"),
            seed_path=seed_path,
            objects=objects,
            goals=((0, g0), (1, g1)),
            band=band,
            eff_x0=eff_x0,
            eff_z0=eff_z0,
        )
    raise RuntimeError(f"scene2 generation failed for {seed_path} band {band}")


def build_suite2(name: str, scenes_per_band: int, c: PhysicsConstants) -> dict:
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    scenes = []
    for band in sorted(BANDS2):
        for i in range(scenes_per_band):
            sp = f"suite/{name}/{band}/{i}"
            s = generate_scene2(sp, band, c)
            scenes.append({"scene": scene2_to_dict(s),
                           "scene_hash": scene2_hash(s)})
    suite_hash = hashlib.sha256(
        json.dumps([r["scene_hash"] for r in scenes]).encode()).hexdigest()
    return {
        "suite_name": name, "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH, "task_family": "push_push_v1",
        "bands": {k: list(v) for k, v in sorted(BANDS2.items())},
        "scenes_per_band": scenes_per_band, "scenes": scenes,
        "suite_hash": suite_hash,
    }


def demo_scene2(namespace: str, index: int, band: str, c: PhysicsConstants,
                suite_hashes: frozenset) -> Scene2Spec:
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    s = generate_scene2(f"{namespace}/{band}/{index}", band, c)
    if scene2_hash(s) in suite_hashes:
        raise RuntimeError(f"demo scene {s.seed_path} collides with a suite")
    return s


def recovery_scene2(namespace: str, index: int, band: str,
                    c: PhysicsConstants,
                    suite_hashes: frozenset) -> Scene2Spec:
    """R3 amendment #4a: a boundary-state spawn — one object already AT
    its goal, the other 3-8 u short of its own. Teacher demos from these
    states cover the 'finish the last nudge / re-engage' region that
    clean demos leave thin (71% of R3 F2 failure mass). Extra contract
    draws AFTER the base scene: done-slot, offset, side."""
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    from dataclasses import replace
    from toy_wm.world.scenes import object_half_width
    seed_path = f"{namespace}/{band}/{index}"
    base = generate_scene2(seed_path, band, c)
    rng = rng_for(seed_path + "/recovery")
    done = rng.randbelow(2)
    short = 1 - done
    offset = grid_uniform(rng, 3.0, 8.25)
    side = rng.choice((1, -1))
    goal = dict(base.goals)
    x_done = goal[done]
    x_short = goal[short] + side * offset
    w_d = object_half_width(base.objects[done].shape, c)
    w_s = object_half_width(base.objects[short].shape, c)
    if abs(x_done - x_short) < w_d + w_s + 1.0:
        x_short = goal[short] - side * offset
    x_short = float(np.clip(x_short, c.wall_x_lo + w_s + 1.0,
                            c.wall_x_hi - w_s - 1.0))
    objs = list(base.objects)
    objs[done] = replace(objs[done], x0=x_done)
    objs[short] = replace(objs[short], x0=x_short)
    s = Scene2Spec(scene_id=base.scene_id + "_rec",
                   seed_path=seed_path, objects=tuple(objs),
                   goals=base.goals, band=band,
                   eff_x0=base.eff_x0, eff_z0=base.eff_z0)
    if scene2_hash(s) in suite_hashes:
        raise RuntimeError(f"recovery scene {seed_path} collides with a suite")
    return s
