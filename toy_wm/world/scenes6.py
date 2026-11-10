"""R6 teacher-free scene families (R6 design §5): TF1 "compose" and TF2
"stack". No teacher exists for either; success is a symmetric predicate
(eval/truth.py TF1Tracker / TF2Tracker). Existing physics only — no
constants change. Scalar integer-draw math on the in-repo PCG32 so the
web twin (deferred to rung close) is a mechanical port.

Contract draw orders (pinned by tests/test_scenes6.py golden vectors):
  TF1: attempt loop of { shape_order, ped_obj, ped_x, marker_x, then
       x_a, x_b each with <=50 placement retries }
       then eff_x, eff_z (after the accepted attempt).
  TF2: attempt loop of { x_a, x_b } then eff_x, eff_z.
Both draw eff_x/eff_z exactly like every other family.

Cue semantics (documented, not a predicate input):
  TF1 renders TWO goal markers: object `ped_obj` is cued to the pedestal
  top (elevated marker, as in F3) and the other object to the ground
  marker (as in F1). The predicate is symmetric: either object may go to
  either goal. The cue is a hint that the base's F1/F3 skills can read.
  TF2 renders NO goal cue (marker=False); `goals` is a rollout-diagnostic
  pseudo-goal only and is NOT exposed in ObservableState (obs_goals=False).
"""

import hashlib
import json
from dataclasses import asdict, dataclass

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import grid_uniform, rng_for
from toy_wm.world.scenes import MIN_GAP, ObjectSpec, object_half_width

BAND6 = "T"            # single band: the TF families have no distance bands
PED_X_LO, PED_X_HI = 14.0, 50.0
MARKER_X_LO, MARKER_X_HI = 12.0, 52.0
MARKER_PED_CLEAR = 16.0   # |marker_x - ped_x| minimum (ground object clears ped)
MARKER_OBJ_CLEAR = 8.0    # no object starts within 8 u of the marker x
OBJ_X_LO, OBJ_X_HI = 9.0, 55.0   # wall + MIN_GAP + half-width 4
OBJ_OBJ_GAP = 12.0        # TF1/TF2 start separation (effector can top-grip)
STACK_GAP = 14.0          # TF2 start separation (> stack tolerance, room)


@dataclass(frozen=True)
class Scene6TF1:
    scene_id: str
    seed_path: str
    objects: tuple     # (block, ball) in a drawn order; color_idx = index
    ped_obj: int       # index cued to the pedestal
    ped_x: float
    marker_x: float
    band: str
    eff_x0: float
    eff_z0: float

    @property
    def tf_kind(self) -> str:
        return "tf1"

    @property
    def goals(self) -> tuple:
        return ((self.ped_obj, self.ped_x), (1 - self.ped_obj, self.marker_x))


@dataclass(frozen=True)
class Scene6TF2:
    scene_id: str
    seed_path: str
    objects: tuple     # two blocks
    band: str
    eff_x0: float
    eff_z0: float

    @property
    def tf_kind(self) -> str:
        return "tf2"

    @property
    def marker(self) -> bool:
        return False

    @property
    def obs_goals(self) -> bool:
        return False

    @property
    def goals(self) -> tuple:
        # rollout-diagnostic pseudo-goal ONLY: "block 0 over block 1's
        # initial x". Never rendered, never in ObservableState.
        return ((0, self.objects[1].x0),)


def scene6_to_dict(s) -> dict:
    d = asdict(s)
    d["objects"] = [asdict(o) for o in s.objects]
    d["v"] = 6
    d["kind"] = s.tf_kind
    return d


def scene6_from_dict(d: dict):
    objs = tuple(ObjectSpec(**o) for o in d["objects"])
    if d["kind"] == "tf1":
        return Scene6TF1(
            scene_id=d["scene_id"], seed_path=d["seed_path"], objects=objs,
            ped_obj=d["ped_obj"], ped_x=d["ped_x"], marker_x=d["marker_x"],
            band=d["band"], eff_x0=d["eff_x0"], eff_z0=d["eff_z0"])
    if d["kind"] == "tf2":
        return Scene6TF2(
            scene_id=d["scene_id"], seed_path=d["seed_path"], objects=objs,
            band=d["band"], eff_x0=d["eff_x0"], eff_z0=d["eff_z0"])
    raise ValueError(f"unknown scene6 kind {d.get('kind')!r}")


def scene6_hash(s) -> str:
    blob = json.dumps(scene6_to_dict(s), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def generate_tf1(seed_path: str, c: PhysicsConstants) -> Scene6TF1:
    rng = rng_for(seed_path)
    for _attempt in range(2000):
        order = rng.randbelow(2)           # 0: (block, ball); 1: (ball, block)
        shapes = ("block", "ball") if order == 0 else ("ball", "block")
        ped_obj = rng.randbelow(2)
        ped_x = grid_uniform(rng, PED_X_LO, PED_X_HI + 0.25)
        marker_x = grid_uniform(rng, MARKER_X_LO, MARKER_X_HI + 0.25)
        if abs(marker_x - ped_x) < MARKER_PED_CLEAR:
            continue
        # per-object placement retries (scenes3 pattern): draw x_i until
        # it clears the pedestal, the marker, and the earlier object
        xs = []
        for i in range(2):
            w = object_half_width(shapes[i], c)
            placed = False
            for _try in range(50):
                x = grid_uniform(rng, OBJ_X_LO, OBJ_X_HI + 0.25)
                if abs(x - ped_x) < c.ped_half_w + w + MIN_GAP:
                    continue
                if abs(x - marker_x) < MARKER_OBJ_CLEAR:
                    continue
                if i == 1 and abs(x - xs[0]) < OBJ_OBJ_GAP:
                    continue
                xs.append(x)
                placed = True
                break
            if not placed:
                break
        if len(xs) < 2:
            continue
        x_a, x_b = xs
        eff_x0 = grid_uniform(rng, c.eff_x_lo + 2, c.eff_x_hi - 2)
        eff_z0 = grid_uniform(rng, 28.0, 44.0)
        return Scene6TF1(
            scene_id=seed_path.replace("/", "_"), seed_path=seed_path,
            objects=(ObjectSpec(shape=shapes[0], color_idx=0, x0=x_a),
                     ObjectSpec(shape=shapes[1], color_idx=1, x0=x_b)),
            ped_obj=ped_obj, ped_x=ped_x, marker_x=marker_x, band=BAND6,
            eff_x0=eff_x0, eff_z0=eff_z0)
    raise RuntimeError(f"tf1 generation failed for {seed_path}")


def generate_tf2(seed_path: str, c: PhysicsConstants) -> Scene6TF2:
    rng = rng_for(seed_path)
    for _attempt in range(2000):
        x_a = grid_uniform(rng, OBJ_X_LO, OBJ_X_HI + 0.25)
        x_b = grid_uniform(rng, OBJ_X_LO, OBJ_X_HI + 0.25)
        if abs(x_a - x_b) < STACK_GAP:
            continue
        eff_x0 = grid_uniform(rng, c.eff_x_lo + 2, c.eff_x_hi - 2)
        eff_z0 = grid_uniform(rng, 28.0, 44.0)
        return Scene6TF2(
            scene_id=seed_path.replace("/", "_"), seed_path=seed_path,
            objects=(ObjectSpec(shape="block", color_idx=0, x0=x_a),
                     ObjectSpec(shape="block", color_idx=1, x0=x_b)),
            band=BAND6, eff_x0=eff_x0, eff_z0=eff_z0)
    raise RuntimeError(f"tf2 generation failed for {seed_path}")


def generate_scene6(kind: str, seed_path: str, c: PhysicsConstants):
    if kind == "tf1":
        return generate_tf1(seed_path, c)
    if kind == "tf2":
        return generate_tf2(seed_path, c)
    raise ValueError(f"unknown scene6 kind {kind!r}")


def build_suite6(name: str, kind: str, n_scenes: int,
                 c: PhysicsConstants) -> dict:
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    scenes = []
    for i in range(n_scenes):
        s = generate_scene6(kind, f"suite/{name}/{BAND6}/{i}", c)
        scenes.append({"scene": scene6_to_dict(s),
                       "scene_hash": scene6_hash(s)})
    suite_hash = hashlib.sha256(
        json.dumps([r["scene_hash"] for r in scenes]).encode()).hexdigest()
    return {
        "suite_name": name, "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH, "task_family": f"{kind}_v1",
        "bands": {BAND6: []}, "scenes_per_band": n_scenes, "scenes": scenes,
        "suite_hash": suite_hash,
    }


def demo_scene6(kind: str, namespace: str, index: int, c: PhysicsConstants,
                suite_hashes: frozenset):
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    s = generate_scene6(kind, f"{namespace}/{BAND6}/{index}", c)
    if scene6_hash(s) in suite_hashes:
        raise RuntimeError(f"rl scene {s.seed_path} collides with a suite")
    return s
