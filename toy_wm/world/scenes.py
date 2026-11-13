"""Scene basics shared by the F4 / F4x2 generators (toy_wm/world/scenes4.py):
object specs, shape geometry, the suite loader.

Scene generation is the CROSS-LANGUAGE SEED CONTRACT: all randomness flows
through the in-repo PCG32 (toy_wm/world/rng.py, twin of toy-cot's) using
integer draws only, with positions derived on the 0.25-u grid. The DRAW
ORDER inside generate_scene4 is part of that contract: do not reorder
draws without an amendment.
"""

import json
from dataclasses import dataclass

from toy_wm.world.constants import PhysicsConstants

SHAPES = ("ball", "block")


@dataclass(frozen=True)
class ObjectSpec:
    shape: str        # "ball" | "block"
    color_idx: int
    x0: float         # center x; z0 is analytic rest height


def object_half_width(shape: str, c: PhysicsConstants) -> float:
    if shape == "ball":
        return c.ball_radius
    if shape == "block":
        return c.block_half
    raise ValueError(f"unknown shape {shape!r}")


def rest_z(shape: str, c: PhysicsConstants) -> float:
    return c.ground_z + object_half_width(shape, c)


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
