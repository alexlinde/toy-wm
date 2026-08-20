"""Scene specs, band-stratified seeded generation, content hashing (design §6).

Scene generation is the CROSS-LANGUAGE SEED CONTRACT (amendment #3): all
randomness flows through the in-repo PCG32 (toy_wm/world/rng.py, twin of
toy-cot's) using integer draws only, with positions derived on the 0.25-u
grid — a web frontend implementing rng.py's ~30 lines reproduces every
scene from its seed path. The DRAW ORDER inside generate_scene is part of
that contract: do not reorder draws without an amendment.
"""

import hashlib
import json
from dataclasses import asdict, dataclass

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import grid_uniform, rng_for

# Bands by push distance d = |goal_x - x_target0| (design §6; C capped at 38
# by approach-clearance feasibility — amendment #1).
BANDS = {"A": (8.0, 16.0), "B": (16.0, 28.0), "C": (28.0, 38.0)}

# Target/goal margins: the teacher needs ~8 u behind the target (contact
# clearance + effector radius) inside the effector clamp box, and the goal
# needs overshoot-recovery room on its far side.
X_TARGET_NEAR = 14.0   # min distance of target center from the approach-side wall region
X_GOAL_FAR = 12.0      # min distance of goal from the far wall region

SHAPES = ("ball", "block")
# Fixed palette indices: object i always gets color index i (design §1).
N_COLORS = 3

MIN_GAP = 3.0        # between objects, and object-to-wall
# Distractor centers excluded from the push corridor +/- this. 16 u so a
# distractor's EDGE (half-width 4) clears the teacher's descend point
# (contact_dist + clearance + effector radius behind the target).
CORRIDOR_CLEAR = 16.0


@dataclass(frozen=True)
class ObjectSpec:
    shape: str        # "ball" | "block"
    color_idx: int
    x0: float         # center x; z0 is analytic rest height


@dataclass(frozen=True)
class SceneSpec:
    scene_id: str
    seed_path: str
    objects: tuple    # tuple[ObjectSpec, ...]
    target_idx: int
    goal_x: float
    band: str
    eff_x0: float
    eff_z0: float


def scene_to_dict(s: SceneSpec) -> dict:
    d = asdict(s)
    d["objects"] = [asdict(o) for o in s.objects]
    return d


def scene_from_dict(d: dict) -> SceneSpec:
    objs = tuple(ObjectSpec(**o) for o in d["objects"])
    return SceneSpec(
        scene_id=d["scene_id"], seed_path=d["seed_path"], objects=objs,
        target_idx=d["target_idx"], goal_x=d["goal_x"], band=d["band"],
        eff_x0=d["eff_x0"], eff_z0=d["eff_z0"],
    )


def scene_hash(s: SceneSpec) -> str:
    blob = json.dumps(scene_to_dict(s), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def object_half_width(shape: str, c: PhysicsConstants) -> float:
    if shape == "ball":
        return c.ball_radius
    if shape == "block":
        return c.block_half
    raise ValueError(f"unknown shape {shape!r}")


def rest_z(shape: str, c: PhysicsConstants) -> float:
    return c.ground_z + object_half_width(shape, c)


def generate_scene(seed_path: str, band: str, c: PhysicsConstants) -> SceneSpec:
    """Rejection-sample one legal scene for `band`, deterministically from seed_path."""
    if band not in BANDS:
        raise ValueError(f"unknown band {band!r}")
    rng = rng_for(seed_path)
    d_lo, d_hi = BANDS[band]
    x_lo = c.wall_x_lo + MIN_GAP
    x_hi = c.wall_x_hi - MIN_GAP

    for _attempt in range(1000):
        # Contract draw order (amendment #3): n_objects, shapes, target,
        # direction, d, x_t, distractor xs, effector x, effector z.
        n_objects = rng.randint(1, 3)
        shapes = [rng.choice(SHAPES) for _ in range(n_objects)]
        target_idx = rng.randbelow(n_objects)

        # Target position and goal first (they define the corridor).
        # Feasibility margins: approach side needs X_TARGET_NEAR, goal side
        # needs X_GOAL_FAR (mirrored by direction).
        direction = rng.choice((1, -1))
        d = grid_uniform(rng, d_lo, d_hi)
        if direction == 1:
            t_lo, t_hi = X_TARGET_NEAR, (64.0 - X_GOAL_FAR) - d
        else:
            t_lo, t_hi = X_GOAL_FAR + d, 64.0 - X_TARGET_NEAR
        if t_hi <= t_lo:
            continue
        x_t = grid_uniform(rng, t_lo, t_hi)
        goal_x = x_t + direction * d

        corridor_lo = min(x_t, goal_x) - CORRIDOR_CLEAR
        corridor_hi = max(x_t, goal_x) + CORRIDOR_CLEAR

        xs = [None] * n_objects
        xs[target_idx] = x_t
        ok = True
        for i in range(n_objects):
            if i == target_idx:
                continue
            w_i = object_half_width(shapes[i], c)
            placed = False
            for _try in range(50):
                xi = grid_uniform(rng, x_lo + w_i, x_hi - w_i)
                if corridor_lo <= xi <= corridor_hi:
                    continue
                gaps_ok = True
                for j, xj in enumerate(xs):
                    if xj is None:
                        continue
                    w_j = object_half_width(shapes[j], c)
                    if abs(xi - xj) < w_i + w_j + MIN_GAP:
                        gaps_ok = False
                        break
                if gaps_ok:
                    xs[i] = xi
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if not ok:
            continue

        eff_x0 = grid_uniform(rng, c.eff_x_lo + 2, c.eff_x_hi - 2)
        eff_z0 = grid_uniform(rng, 28.0, 44.0)

        # Grid values are exact 0.25 multiples: no rounding needed or wanted.
        objects = tuple(
            ObjectSpec(shape=shapes[i], color_idx=i, x0=xs[i])
            for i in range(n_objects)
        )
        return SceneSpec(
            scene_id=seed_path.replace("/", "_"),
            seed_path=seed_path,
            objects=objects,
            target_idx=target_idx,
            goal_x=goal_x,
            band=band,
            eff_x0=eff_x0,
            eff_z0=eff_z0,
        )
    raise RuntimeError(f"scene generation failed for {seed_path} band {band}")


def build_suite(name: str, scenes_per_band: int, c: PhysicsConstants) -> dict:
    """Suite = band definitions (first-class) + derived scene census (design §6)."""
    scenes = []
    for band in sorted(BANDS):
        for i in range(scenes_per_band):
            sp = f"suite/{name}/{band}/{i}"
            s = generate_scene(sp, band, c)
            scenes.append({"scene": scene_to_dict(s), "scene_hash": scene_hash(s)})
    suite_hash = hashlib.sha256(
        json.dumps([r["scene_hash"] for r in scenes]).encode()
    ).hexdigest()
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    return {
        "suite_name": name,
        "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH,
        "bands": {k: list(v) for k, v in sorted(BANDS.items())},
        "scenes_per_band": scenes_per_band,
        "scenes": scenes,
        "suite_hash": suite_hash,
    }


def load_suite(path: str) -> dict:
    with open(path) as f:
        suite = json.load(f)
    from toy_wm.world.constants import CONSTANTS_HASH
    if suite["constants_hash"] != CONSTANTS_HASH:
        raise ValueError(
            f"suite {path} was built under constants {suite['constants_hash'][:12]}, "
            f"current constants are {CONSTANTS_HASH[:12]} — regenerate or amend"
        )
    return suite


def demo_scene(namespace: str, index: int, band: str, c: PhysicsConstants,
               suite_hashes: frozenset) -> SceneSpec:
    """Demo-corpus scene from a non-suite namespace; refuses suite collisions."""
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    s = generate_scene(f"{namespace}/{band}/{index}", band, c)
    if scene_hash(s) in suite_hashes:
        raise RuntimeError(f"demo scene {s.seed_path} collides with a suite scene")
    return s
