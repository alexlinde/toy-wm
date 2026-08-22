"""R4.5 binding-ladder scenes (design §2): tile goals, no markers.

T1 (tile1): 1 object + 1 tile (+ flank pedestal static) — landmark
goal, ~zero binding load. Contract draw order: shape, side, ped_x,
tile_pick, tile_x, d, direction, (obj x from tile), eff_x, eff_z.
T2 (tile2): 2 objects + 2 tiles, FIXED color convention red->tile_a
(yellow), green->tile_b (magenta); conjunctive. Contract draw order:
shapes(2), side, ped_x, tile_lo, tile_hi, swap, obj_x0, obj_x1
(rejection), eff_x, eff_z.

Recovery spawns (§2b): near-miss (object 3-8 u off its goal) and
wall-pinned (object at the NON-pedestal wall rest; pinned at the
pedestal-side wall would tangle the pick approach with the pedestal
shadow). Extra draws AFTER the base scene: which-object, mode, side /
offset, other-object done-bit (T2).
"""

import hashlib
import json
from dataclasses import asdict, dataclass, replace

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import grid_uniform, rng_for
from toy_wm.world.scenes import SHAPES, ObjectSpec, object_half_width
from toy_wm.world.scenes4 import (OBJ_MUTUAL_GAP, OBJ_PED_CLEAR,
                                  OBJ_TILE_CLEAR, OBJ_X_HI, OBJ_X_LO,
                                  PED_FLANK, TILE_MIN_SEP, TILE_PED_SEP)

# Bands by (mean) push distance, PER TASK — both capped by the flank
# layout's usable span (~27 u). T2's two-object placement compresses
# the achievable mean distance (empirical p5-p95 = 6.4-18.3, measured
# at build over 4k layout draws); T1 reaches ~26.
BANDS45_T1 = {"A": (8.0, 14.0), "B": (14.0, 20.0), "C": (20.0, 26.0)}
# T2's mean distance is STRUCTURALLY BIMODAL (mutual-gap + tile-sep
# coupling: both objects land near their tiles or both far — measured
# at build: 59/0/55 layouts in [5,10)/[10,15)/[15,20]). Bands follow
# the real modes: A = near mode; B/C split the far mode.
BANDS45_T2 = {"A": (5.0, 10.0), "B": (15.0, 18.0), "C": (18.0, 20.5)}
BANDS45 = BANDS45_T1          # shared A/B/C key vocabulary


@dataclass(frozen=True)
class Scene45Spec:
    scene_id: str
    seed_path: str
    task: str                 # tile1 | tile2
    objects: tuple
    tile_xa: float            # yellow; T1: the single tile lives here
    tile_xb: object           # magenta; None for T1
    ped_x: float
    goals: tuple              # ((obj_idx, tile_x), ...)
    band: str
    eff_x0: float
    eff_z0: float

    @property
    def goal_kind(self) -> str:
        return "tile"

    @property
    def marker(self) -> bool:
        return False


def scene45_to_dict(s: Scene45Spec) -> dict:
    d = asdict(s)
    d["objects"] = [asdict(o) for o in s.objects]
    d["goals"] = [list(g) for g in s.goals]
    d["v"] = 45
    return d


def scene45_from_dict(d: dict) -> Scene45Spec:
    return Scene45Spec(
        scene_id=d["scene_id"], seed_path=d["seed_path"], task=d["task"],
        objects=tuple(ObjectSpec(**o) for o in d["objects"]),
        tile_xa=d["tile_xa"], tile_xb=d["tile_xb"], ped_x=d["ped_x"],
        goals=tuple((g[0], g[1]) for g in d["goals"]), band=d["band"],
        eff_x0=d["eff_x0"], eff_z0=d["eff_z0"])


def scene45_hash(s: Scene45Spec) -> str:
    blob = json.dumps(scene45_to_dict(s), sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _flank(rng, c):
    side = rng.choice((1, -1))
    if side == 1:
        ped_x = grid_uniform(rng, PED_FLANK[0], PED_FLANK[1] + 0.25)
        span = (ped_x + TILE_PED_SEP, 52.0)
        ozone = (max(OBJ_X_LO, ped_x + OBJ_PED_CLEAR), OBJ_X_HI)
    else:
        ped_x = grid_uniform(rng, 64.0 - PED_FLANK[1],
                             64.0 - PED_FLANK[0] + 0.25)
        span = (12.0, ped_x - TILE_PED_SEP)
        ozone = (OBJ_X_LO, min(OBJ_X_HI, ped_x - OBJ_PED_CLEAR))
    return side, ped_x, span, ozone


def generate_scene45(seed_path: str, task: str, band: str,
                     c: PhysicsConstants) -> Scene45Spec:
    if band not in BANDS45:
        raise ValueError(f"unknown band {band!r}")
    if task not in ("tile1", "tile2"):
        raise ValueError(f"unknown task {task!r}")
    rng = rng_for(seed_path)
    d_lo, d_hi = (BANDS45_T1 if task == "tile1" else BANDS45_T2)[band]

    for _attempt in range(1500):
        if task == "tile1":
            shape = rng.choice(SHAPES)
            side, ped_x, (t_lo, t_hi), (o_lo, o_hi) = _flank(rng, c)
            tile_pick = rng.randbelow(2)      # 0 = yellow slot, 1 = magenta
            tile_x = grid_uniform(rng, t_lo, t_hi + 0.25)
            d = grid_uniform(rng, d_lo, d_hi)
            direction = rng.choice((1, -1))
            x0 = tile_x - direction * d
            w = object_half_width(shape, c)
            if x0 < o_lo or x0 > o_hi:
                continue
            if abs(x0 - tile_x) < OBJ_TILE_CLEAR:
                continue
            eff_x0 = grid_uniform(rng, c.eff_x_lo + 2, c.eff_x_hi - 2)
            eff_z0 = grid_uniform(rng, 28.0, 44.0)
            # a None slot means "this tile absent"; the drawn slot fixes
            # the single tile's color identity (yellow vs magenta)
            return Scene45Spec(
                scene_id=seed_path.replace("/", "_"), seed_path=seed_path,
                task=task,
                objects=(ObjectSpec(shape=shape, color_idx=0, x0=x0),),
                tile_xa=tile_x if tile_pick == 0 else None,
                tile_xb=tile_x if tile_pick == 1 else None,
                ped_x=ped_x,
                goals=((0, tile_x),), band=band,
                eff_x0=eff_x0, eff_z0=eff_z0)
        # ---- tile2 ----
        shapes = (rng.choice(SHAPES), rng.choice(SHAPES))
        side, ped_x, (t_lo, t_hi), (o_lo, o_hi) = _flank(rng, c)
        if t_hi - t_lo < TILE_MIN_SEP:
            continue
        tile_lo = grid_uniform(rng, t_lo, t_hi - TILE_MIN_SEP + 0.25)
        tile_hi = grid_uniform(rng, tile_lo + TILE_MIN_SEP, t_hi + 0.25)
        swap = rng.randbelow(2) == 1
        tile_xa, tile_xb = (tile_hi, tile_lo) if swap else (tile_lo, tile_hi)
        xs = []
        ok = True
        for i in range(2):
            placed = False
            for _try in range(50):
                x = grid_uniform(rng, o_lo, o_hi + 0.25)
                if abs(x - tile_xa) < OBJ_TILE_CLEAR:
                    continue
                if abs(x - tile_xb) < OBJ_TILE_CLEAR:
                    continue
                if xs and abs(x - xs[0]) < OBJ_MUTUAL_GAP:
                    continue
                xs.append(x)
                placed = True
                break
            if not placed:
                ok = False
                break
        if not ok:
            continue
        total_d = abs(xs[0] - tile_xa) + abs(xs[1] - tile_xb)
        if not (d_lo <= total_d / 2.0 <= d_hi):
            continue
        eff_x0 = grid_uniform(rng, c.eff_x_lo + 2, c.eff_x_hi - 2)
        eff_z0 = grid_uniform(rng, 28.0, 44.0)
        return Scene45Spec(
            scene_id=seed_path.replace("/", "_"), seed_path=seed_path,
            task=task,
            objects=(ObjectSpec(shape=shapes[0], color_idx=0, x0=xs[0]),
                     ObjectSpec(shape=shapes[1], color_idx=1, x0=xs[1])),
            tile_xa=tile_xa, tile_xb=tile_xb, ped_x=ped_x,
            goals=((0, tile_xa), (1, tile_xb)), band=band,
            eff_x0=eff_x0, eff_z0=eff_z0)
    raise RuntimeError(f"scene45 generation failed for {seed_path} {task}")


def recovery_scene45(seed_path: str, task: str, band: str,
                     c: PhysicsConstants) -> Scene45Spec:
    """Boundary-state spawn (§2b): near-miss or wall-pinned start."""
    base = generate_scene45(seed_path, task, band, c)
    rng = rng_for(seed_path + "/recovery")
    which = rng.randbelow(len(base.objects))
    mode = rng.choice(("miss", "pin"))
    goal = dict(base.goals)[which]
    w = object_half_width(base.objects[which].shape, c)
    if mode == "miss":
        offset = grid_uniform(rng, 3.0, 8.25)
        sidec = rng.choice((1, -1))
        x = goal + sidec * offset
        x = min(max(x, c.wall_x_lo + w + 1.0), c.wall_x_hi - w - 1.0)
    else:
        # pinned at the NON-pedestal wall
        if base.ped_x < 32.0:
            x = c.wall_x_hi - w
        else:
            x = c.wall_x_lo + w
    objs = list(base.objects)
    objs[which] = replace(objs[which], x0=x)
    if task == "tile2":
        other = 1 - which
        if rng.randbelow(2) == 1:      # other already delivered
            objs[other] = replace(objs[other],
                                  x0=dict(base.goals)[other])
        min_gap = object_half_width(objs[0].shape, c) \
            + object_half_width(objs[1].shape, c) + 1.0
        if abs(objs[0].x0 - objs[1].x0) < min_gap:
            objs[which] = replace(objs[which],
                                  x0=min(max(x + 10.0,
                                             c.wall_x_lo + w + 1.0),
                                         c.wall_x_hi - w - 1.0))
    return Scene45Spec(
        scene_id=base.scene_id + "_rec", seed_path=seed_path, task=task,
        objects=tuple(objs), tile_xa=base.tile_xa, tile_xb=base.tile_xb,
        ped_x=base.ped_x, goals=base.goals, band=band,
        eff_x0=base.eff_x0, eff_z0=base.eff_z0)


def build_suite45(name: str, task: str, scenes_per_band: int,
                  c: PhysicsConstants) -> dict:
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    rows = []
    for band in sorted(BANDS45):
        for i in range(scenes_per_band):
            sp = f"suite/{name}/{band}/{i}"
            s = generate_scene45(sp, task, band, c)
            rows.append({"scene": scene45_to_dict(s),
                         "scene_hash": scene45_hash(s)})
    suite_hash = hashlib.sha256(
        json.dumps([r["scene_hash"] for r in rows]).encode()).hexdigest()
    bands = BANDS45_T1 if task == "tile1" else BANDS45_T2
    return {"suite_name": name, "world_version": WORLD_VERSION,
            "constants_hash": CONSTANTS_HASH, "task_family": task,
            "bands": {k: list(v) for k, v in sorted(bands.items())},
            "scenes_per_band": scenes_per_band, "scenes": rows,
            "suite_hash": suite_hash}


def demo_scene45(namespace: str, index: int, band: str, task: str,
                 c: PhysicsConstants, suite_hashes: frozenset,
                 recovery: bool) -> Scene45Spec:
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    gen = recovery_scene45 if recovery else generate_scene45
    s = gen(f"{namespace}/{band}/{index}", task, band, c)
    if scene45_hash(s) in suite_hashes:
        raise RuntimeError(f"demo scene {s.seed_path} collides with a suite")
    return s
