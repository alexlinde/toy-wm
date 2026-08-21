"""F3 pick_place scenes (R3 design §3): 1 target + 0-1 distractor + the
pedestal. Goal = place the target ON the pedestal at ped_x. Contract
draw order (web twin): shape, distractor?, d, direction, ped_x-derived
target x, distractor x, eff x, eff z. Bands by carry distance."""

import hashlib
import json
from dataclasses import asdict, dataclass

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import grid_uniform, rng_for
from toy_wm.world.scenes import (MIN_GAP, SHAPES, ObjectSpec,
                                 object_half_width)

BANDS3 = {"A": (8.0, 16.0), "B": (16.0, 28.0), "C": (28.0, 38.0)}
# margins: pedestal fully inside walls with slack; target reachable
PED_X_LO, PED_X_HI = 14.0, 50.0
TARGET_X_LO, TARGET_X_HI = 12.0, 52.0
CLEAR = 16.0   # distractor clearance from target descend zone
PED_CLEAR = 12.0  # distractor clearance from pedestal


@dataclass(frozen=True)
class Scene3Spec:
    scene_id: str
    seed_path: str
    objects: tuple
    target_idx: int
    ped_x: float
    band: str
    eff_x0: float
    eff_z0: float

    @property
    def goal_x(self) -> float:
        return self.ped_x

    @property
    def goals(self) -> tuple:
        return ((self.target_idx, self.ped_x),)


def scene3_to_dict(s: Scene3Spec) -> dict:
    d = asdict(s)
    d["objects"] = [asdict(o) for o in s.objects]
    d["v"] = 3
    return d


def scene3_from_dict(d: dict) -> Scene3Spec:
    return Scene3Spec(
        scene_id=d["scene_id"], seed_path=d["seed_path"],
        objects=tuple(ObjectSpec(**o) for o in d["objects"]),
        target_idx=d["target_idx"], ped_x=d["ped_x"], band=d["band"],
        eff_x0=d["eff_x0"], eff_z0=d["eff_z0"],
    )


def scene3_hash(s: Scene3Spec) -> str:
    blob = json.dumps(scene3_to_dict(s), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def generate_scene3(seed_path: str, band: str, c: PhysicsConstants) -> Scene3Spec:
    if band not in BANDS3:
        raise ValueError(f"unknown band {band!r}")
    rng = rng_for(seed_path)
    d_lo, d_hi = BANDS3[band]

    for _attempt in range(200):
        shape = rng.choice(SHAPES)
        with_distractor = rng.randbelow(2) == 1
        d = grid_uniform(rng, d_lo, d_hi)
        direction = rng.choice((1, -1))
        ped_x = grid_uniform(rng, PED_X_LO, PED_X_HI + 0.25)
        x_t = ped_x - direction * d
        w_t = object_half_width(shape, c)
        if x_t < TARGET_X_LO or x_t > TARGET_X_HI:
            continue
        # target must not start inside/against the pedestal
        if abs(x_t - ped_x) < c.ped_half_w + w_t + MIN_GAP:
            continue

        objects = [ObjectSpec(shape=shape, color_idx=0, x0=x_t)]
        if with_distractor:
            dshape = rng.choice(SHAPES)
            w_d = object_half_width(dshape, c)
            placed = False
            for _try in range(50):
                xd = grid_uniform(rng, 2.0 + MIN_GAP + w_d,
                                  62.0 - MIN_GAP - w_d + 0.25)
                if abs(xd - x_t) < CLEAR:
                    continue
                if abs(xd - ped_x) < c.ped_half_w + w_d + PED_CLEAR:
                    continue
                objects.append(ObjectSpec(shape=dshape, color_idx=1, x0=xd))
                placed = True
                break
            if not placed:
                continue

        eff_x0 = grid_uniform(rng, c.eff_x_lo + 2, c.eff_x_hi - 2)
        eff_z0 = grid_uniform(rng, 28.0, 44.0)
        return Scene3Spec(
            scene_id=seed_path.replace("/", "_"),
            seed_path=seed_path,
            objects=tuple(objects),
            target_idx=0,
            ped_x=ped_x,
            band=band,
            eff_x0=eff_x0,
            eff_z0=eff_z0,
        )
    raise RuntimeError(f"scene3 generation failed for {seed_path} band {band}")


def build_suite3(name: str, scenes_per_band: int, c: PhysicsConstants) -> dict:
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    scenes = []
    for band in sorted(BANDS3):
        for i in range(scenes_per_band):
            sp = f"suite/{name}/{band}/{i}"
            s = generate_scene3(sp, band, c)
            scenes.append({"scene": scene3_to_dict(s),
                           "scene_hash": scene3_hash(s)})
    suite_hash = hashlib.sha256(
        json.dumps([r["scene_hash"] for r in scenes]).encode()).hexdigest()
    return {
        "suite_name": name, "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH, "task_family": "pick_place_v1",
        "bands": {k: list(v) for k, v in sorted(BANDS3.items())},
        "scenes_per_band": scenes_per_band, "scenes": scenes,
        "suite_hash": suite_hash,
    }


def demo_scene3(namespace: str, index: int, band: str, c: PhysicsConstants,
                suite_hashes: frozenset) -> Scene3Spec:
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    s = generate_scene3(f"{namespace}/{band}/{index}", band, c)
    if scene3_hash(s) in suite_hashes:
        raise RuntimeError(f"demo scene {s.seed_path} collides with a suite")
    return s
