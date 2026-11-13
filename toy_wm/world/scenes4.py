"""F4 commanded scenes (R4 design §2): 2 objects + 2 tiles + pedestal,
ALL candidate goals visible, task specified only by a bound instruction
(object slot x goal slot = 6 per scene). Contract draw order (web twin):
shapes(2), tile_xa, tile_xb, ped_x, obj_x0, obj_x1, eff_x, eff_z, each
with pinned rejection rules. Object slot IS color: 0 = red, 1 = green.
R7 amendment #12 near-miss starts (recovery_scene4): base scene unchanged,
then extra draws from rng_for(seed_path + "/recovery"): ped mode (always),
then <=50 x (side, offset in REC4_OFFSET) for the TARGET object only.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, replace

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import grid_uniform, rng_for
from toy_wm.world.scenes import SHAPES, ObjectSpec, object_half_width

GOALS4 = ("tile_a", "tile_b", "ped")      # goal-slot order (token ids)
INSTRUCTIONS4 = tuple((o, g) for o in (0, 1) for g in GOALS4)
# the held-out combination (R4 design §2): green -> magenta tile
HELDOUT_COMBO = (1, "tile_b")

TILE_MIN_SEP = 13.0          # centers; half_w 5 -> >=3 u edge gap
TILE_PED_SEP = 14.0          # ped_half + tile_half + 3
PED_FLANK = (14.0, 20.0)     # pedestal takes a FLANK slot (mirrored):
# a middle pedestal leaves no legal object zone (yield ~0.3%); flanked,
# yield is ~54%. Push approach zones then always face away from it.
OBJ_X_LO, OBJ_X_HI = 9.0, 55.0
OBJ_TILE_CLEAR = 6.0         # object start clear of tile centers
OBJ_PED_CLEAR = 13.0         # object start clear of pedestal center
OBJ_MUTUAL_GAP = 17.0        # centers: approach offset (8) + contact
# reach (7) + margin — guarantees the ped-away pick approach point is
# always clear of the other object (the scenes3 CLEAR rule, restored)


@dataclass(frozen=True)
class Scene4Spec:
    scene_id: str
    seed_path: str
    objects: tuple            # 2 ObjectSpec; slot i has color_idx i
    tile_xa: float
    tile_xb: float
    ped_x: float
    eff_x0: float
    eff_z0: float


@dataclass(frozen=True)
class Task4Spec:
    """A Scene4 with one bound instruction — what collect/eval run on."""
    scene_id: str
    seed_path: str
    objects: tuple
    tile_xa: float
    tile_xb: float
    ped_x: float
    eff_x0: float
    eff_z0: float
    obj_slot: int             # 0 | 1
    goal_slot: str            # tile_a | tile_b | ped

    @property
    def target_idx(self) -> int:
        return self.obj_slot

    @property
    def goal_kind(self) -> str:
        return "ped" if self.goal_slot == "ped" else "tile"

    @property
    def goal_x(self) -> float:
        if self.goal_slot == "tile_a":
            return self.tile_xa
        if self.goal_slot == "tile_b":
            return self.tile_xb
        return self.ped_x

    @property
    def goals(self) -> tuple:
        return ((self.obj_slot, self.goal_x),)

    @property
    def instr_id(self) -> int:
        return self.obj_slot * 3 + GOALS4.index(self.goal_slot)

    @property
    def band(self) -> str:
        """Stratum label = the instruction cell (replaces distance bands
        for F4; per-cell aggregates come free through truth tables)."""
        return f"o{self.obj_slot}_{self.goal_slot}"


def bind_instruction(s: Scene4Spec, obj_slot: int,
                     goal_slot: str) -> Task4Spec:
    if obj_slot not in (0, 1) or goal_slot not in GOALS4:
        raise ValueError(f"bad instruction ({obj_slot}, {goal_slot})")
    return Task4Spec(
        scene_id=f"{s.scene_id}__{obj_slot}_{goal_slot}",
        seed_path=s.seed_path, objects=s.objects, tile_xa=s.tile_xa,
        tile_xb=s.tile_xb, ped_x=s.ped_x, eff_x0=s.eff_x0,
        eff_z0=s.eff_z0, obj_slot=obj_slot, goal_slot=goal_slot)


# ---- F4x2: two bound instructions ("put X on Y, then Z on W") ----------
# Ordered cells: object A -> goal ga, then the OTHER object -> gb != ga.
# 2 first-objects x 3 x 2 = 12; same Scene4 scenes, no new draws.
INSTRUCTIONS4X2 = tuple(((o, ga), (1 - o, gb)) for o in (0, 1)
                        for ga in GOALS4 for gb in GOALS4 if gb != ga)
# the held-out pairing (object 1 -> tile_b) never enters training
CELLS2_TRAINED = tuple(p for p in INSTRUCTIONS4X2 if HELDOUT_COMBO not in p)
CELLS2_HELDOUT = tuple(p for p in INSTRUCTIONS4X2 if HELDOUT_COMBO in p)


def cell2_label(pairs) -> str:
    """Stratum label of an ordered two-pair cell, e.g. o0_tile_a+o1_ped
    ("+" not ">": the label is used on shell command lines)."""
    return "+".join(f"o{o}_{g}" for o, g in pairs)


def cell2_from_label(label: str) -> tuple:
    for p in INSTRUCTIONS4X2:
        if cell2_label(p) == label:
            return p
    raise ValueError(f"unknown F4x2 cell {label!r}")


@dataclass(frozen=True)
class Task4x2Spec:
    """A Scene4 with TWO bound instructions, executed in `pairs` order."""
    scene_id: str
    seed_path: str
    objects: tuple
    tile_xa: float
    tile_xb: float
    ped_x: float
    eff_x0: float
    eff_z0: float
    pairs: tuple              # ((obj_slot, goal_slot), (obj_slot, goal_slot))

    def pair_goal_x(self, k: int) -> float:
        g = self.pairs[k][1]
        if g == "tile_a":
            return self.tile_xa
        if g == "tile_b":
            return self.tile_xb
        return self.ped_x

    def pair_kind(self, k: int) -> str:
        """'ped' (place on the pedestal) | 'tile' (ground tile)."""
        return "ped" if self.pairs[k][1] == "ped" else "tile"

    @property
    def goals(self) -> tuple:
        return tuple((o, self.pair_goal_x(k))
                     for k, (o, _g) in enumerate(self.pairs))

    @property
    def band(self) -> str:
        return cell2_label(self.pairs)


def bind_instructions2(s: Scene4Spec, pairs) -> Task4x2Spec:
    pairs = tuple(tuple(p) for p in pairs)
    if len(pairs) != 2 or any(len(p) != 2 for p in pairs):
        raise ValueError(f"F4x2 needs exactly two (obj, goal) pairs: {pairs}")
    for o, g in pairs:
        if isinstance(o, bool) or o not in (0, 1) or g not in GOALS4:
            raise ValueError(f"bad instruction ({o!r}, {g!r})")
    if pairs[0][0] == pairs[1][0]:
        raise ValueError(f"F4x2 objects must be distinct: {pairs}")
    if pairs[0][1] == pairs[1][1]:
        raise ValueError(f"F4x2 destinations must be distinct: {pairs}")
    sid = s.scene_id + "".join(f"__{o}_{g}" for o, g in pairs)
    return Task4x2Spec(
        scene_id=sid, seed_path=s.seed_path, objects=s.objects,
        tile_xa=s.tile_xa, tile_xb=s.tile_xb, ped_x=s.ped_x,
        eff_x0=s.eff_x0, eff_z0=s.eff_z0,
        pairs=((int(pairs[0][0]), pairs[0][1]),
               (int(pairs[1][0]), pairs[1][1])))


# Serialized scene dicts of bound tasks carry `"marker": false` (the retired
# goal-marker flag). It stays in the serialization, in its original key
# position, because the scene hashes and the committed suite files embed it.
MARKER_KEY = "marker"


def scene4_to_dict(s) -> dict:
    d = asdict(s)
    if isinstance(s, (Task4Spec, Task4x2Spec)):
        items = []
        for k, v in d.items():
            items.append((k, v))
            if k in ("goal_slot", "pairs"):
                items.append((MARKER_KEY, False))
        d = dict(items)
    d["objects"] = [asdict(o) for o in s.objects]
    d["v"] = 4
    if isinstance(s, Task4x2Spec):
        d["pairs"] = [[o, g] for o, g in s.pairs]
    if hasattr(s, "band"):
        d["band"] = s.band
    return d


def _check_marker_false(d: dict) -> None:
    """Stored task dicts carry marker == False (goal markers are retired);
    a marker scene, or a task dict without the key, is refused."""
    if d[MARKER_KEY] is not False:
        raise ValueError(f"scene {d['scene_id']}: marker scenes are retired "
                         f"(marker={d[MARKER_KEY]!r})")


def scene4_from_dict(d: dict) -> "Scene4Spec | Task4Spec | Task4x2Spec":
    objs = tuple(ObjectSpec(**o) for o in d["objects"])
    base = dict(scene_id=d["scene_id"], seed_path=d["seed_path"],
                objects=objs, tile_xa=d["tile_xa"], tile_xb=d["tile_xb"],
                ped_x=d["ped_x"], eff_x0=d["eff_x0"], eff_z0=d["eff_z0"])
    if "pairs" in d:
        if "obj_slot" in d:
            raise ValueError("scene dict has both pairs and obj_slot")
        # validate through the one constructor; keep the stored id
        _check_marker_false(d)
        return replace(bind_instructions2(Scene4Spec(**base), d["pairs"]),
                       scene_id=d["scene_id"])
    if "obj_slot" in d:
        _check_marker_false(d)
        return Task4Spec(**base, obj_slot=d["obj_slot"],
                         goal_slot=d["goal_slot"])
    return Scene4Spec(**base)


def scene4_hash(s) -> str:
    blob = json.dumps(scene4_to_dict(s), sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def generate_scene4(seed_path: str, c: PhysicsConstants) -> Scene4Spec:
    """Feasibility for ALL SIX instructions by construction (§2).
    Contract draw order: shapes(2), side, ped_x, tile_lo, tile_hi,
    tile swap bit, obj_x0, obj_x1 (50-try rejection each), eff_x, eff_z.
    """
    rng = rng_for(seed_path)
    for _attempt in range(300):
        shapes = (rng.choice(SHAPES), rng.choice(SHAPES))
        side = rng.choice((1, -1))          # 1 = pedestal on the left
        if side == 1:
            ped_x = grid_uniform(rng, PED_FLANK[0], PED_FLANK[1] + 0.25)
            t_lo, t_hi = ped_x + TILE_PED_SEP, 52.0
        else:
            ped_x = grid_uniform(rng, 64.0 - PED_FLANK[1],
                                 64.0 - PED_FLANK[0] + 0.25)
            t_lo, t_hi = 12.0, ped_x - TILE_PED_SEP
        tile_lo = grid_uniform(rng, t_lo, t_hi - TILE_MIN_SEP + 0.25)
        tile_hi = grid_uniform(rng, tile_lo + TILE_MIN_SEP, t_hi + 0.25)
        swap = rng.randbelow(2) == 1
        tile_xa, tile_xb = (tile_hi, tile_lo) if swap else (tile_lo, tile_hi)
        if side == 1:
            o_lo, o_hi = max(OBJ_X_LO, ped_x + OBJ_PED_CLEAR), OBJ_X_HI
        else:
            o_lo, o_hi = OBJ_X_LO, min(OBJ_X_HI, ped_x - OBJ_PED_CLEAR)
        xs = []
        ok = True
        for i in range(2):
            w = object_half_width(shapes[i], c)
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
        eff_x0 = grid_uniform(rng, c.eff_x_lo + 2, c.eff_x_hi - 2)
        eff_z0 = grid_uniform(rng, 28.0, 44.0)
        return Scene4Spec(
            scene_id=seed_path.replace("/", "_"),
            seed_path=seed_path,
            objects=(ObjectSpec(shape=shapes[0], color_idx=0, x0=xs[0]),
                     ObjectSpec(shape=shapes[1], color_idx=1, x0=xs[1])),
            tile_xa=tile_xa, tile_xb=tile_xb, ped_x=ped_x,
            eff_x0=eff_x0, eff_z0=eff_z0)
    raise RuntimeError(f"scene4 generation failed for {seed_path}")


def build_suite4(name: str, n_scenes: int, c: PhysicsConstants) -> dict:
    """Census = scene x instruction (all 6 per scene)."""
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    rows = []
    for i in range(n_scenes):
        sp = f"suite/{name}/{i}"
        base = generate_scene4(sp, c)
        for (o, g) in INSTRUCTIONS4:
            t = bind_instruction(base, o, g)
            rows.append({"scene": scene4_to_dict(t),
                         "scene_hash": scene4_hash(t)})
    suite_hash = hashlib.sha256(
        json.dumps([r["scene_hash"] for r in rows]).encode()).hexdigest()
    return {
        "suite_name": name, "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH, "task_family": "commanded_v1",
        "marker": False, "n_scenes": n_scenes,
        "instructions": [[o, g] for o, g in INSTRUCTIONS4],
        "scenes": rows, "suite_hash": suite_hash,
    }


def build_suite4x2(name: str, n_scenes: int, c: PhysicsConstants) -> dict:
    """F4x2 census = scene x ordered cell (all 12 per scene; trained and
    held-out cells both present, distinguishable by band)."""
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    rows = []
    for i in range(n_scenes):
        base = generate_scene4(f"suite/{name}/{i}", c)
        for pairs in INSTRUCTIONS4X2:
            t = bind_instructions2(base, pairs)
            rows.append({"scene": scene4_to_dict(t),
                         "scene_hash": scene4_hash(t)})
    suite_hash = hashlib.sha256(
        json.dumps([r["scene_hash"] for r in rows]).encode()).hexdigest()
    return {
        "suite_name": name, "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH, "task_family": "commanded2_v1",
        "marker": False, "n_scenes": n_scenes,
        "cells": [cell2_label(p) for p in INSTRUCTIONS4X2],
        "cells_heldout": [cell2_label(p) for p in CELLS2_HELDOUT],
        "scenes": rows, "suite_hash": suite_hash,
    }


def build_suite4_rec(name: str, n_scenes: int, c: PhysicsConstants) -> dict:
    """Near-miss recovery census: scene x instruction rows built with
    recovery_scene4; infeasible (scene, instruction) pairs are skipped."""
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    rows = []
    for i in range(n_scenes):
        sp = f"suite/{name}/{i}"
        for (o, g) in INSTRUCTIONS4:
            try:
                scene = recovery_scene4(sp, o, g, c)
            except RecoveryInfeasible:
                continue
            t = bind_instruction(scene, o, g)
            rows.append({"scene": scene4_to_dict(t),
                         "scene_hash": scene4_hash(t)})
    suite_hash = hashlib.sha256(
        json.dumps([r["scene_hash"] for r in rows]).encode()).hexdigest()
    return {
        "suite_name": name, "world_version": WORLD_VERSION,
        "constants_hash": CONSTANTS_HASH, "task_family": "commanded_v1",
        "marker": False, "n_scenes": n_scenes, "recovery": True,
        "n_rows": len(rows),
        "instructions": [[o, g] for o, g in INSTRUCTIONS4],
        "scenes": rows, "suite_hash": suite_hash,
    }


def demo_scene4(namespace: str, index: int, c: PhysicsConstants,
                suite_hashes: frozenset) -> Scene4Spec:
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    s = generate_scene4(f"{namespace}/{index}", c)
    if scene4_hash(s) in suite_hashes:
        raise RuntimeError(f"demo scene {s.seed_path} collides with a suite")
    return s


# ---- R7 amendment #12: near-miss recovery starts -------------------------
REC4_OFFSET = (3.25, 8.0)   # near-miss offset from the goal centre, u (tol_success = 3.0)
REC4_PED_MODES = ("on", "beside")


class RecoveryInfeasible(RuntimeError):
    """No legal near-miss position for this (scene, instruction): the
    wall or the other object blocks all 50 draws (~4% of draws, mostly
    ped "beside"). Collectors skip the index; nothing else is caught."""


def recovery_scene4(seed_path: str, obj_slot: int, goal_slot: str,
                    c: PhysicsConstants) -> Scene4Spec:
    """Base scene (unchanged) with the target object left 3.25-8 u from
    its goal. Draw order after the base: ped mode (always drawn; used only
    for ped goals), then up to 50 x (side, offset)."""
    if obj_slot not in (0, 1) or goal_slot not in GOALS4:
        raise ValueError(f"bad instruction ({obj_slot}, {goal_slot})")
    base = generate_scene4(seed_path, c)
    rng = rng_for(seed_path + "/recovery")
    mode = rng.choice(REC4_PED_MODES)
    target, other = base.objects[obj_slot], base.objects[1 - obj_slot]
    w = object_half_width(target.shape, c)
    w_other = object_half_width(other.shape, c)
    goal_x = {"tile_a": base.tile_xa, "tile_b": base.tile_xb,
              "ped": base.ped_x}[goal_slot]
    for _try in range(50):
        side = rng.choice((1, -1))
        offset = grid_uniform(rng, REC4_OFFSET[0], REC4_OFFSET[1] + 0.25)
        if goal_slot != "ped" or mode == "on":
            x = goal_x + side * offset
        else:
            open_side = 1 if base.ped_x < 32.0 else -1
            x = base.ped_x + open_side * (
                c.ped_half_w + w + (offset - REC4_OFFSET[0]) + 0.25)
        if not (c.wall_x_lo + w + 1.0 <= x <= c.wall_x_hi - w - 1.0):
            continue
        if abs(x - other.x0) < w + w_other + 1.0:
            continue
        if (goal_slot != "ped" or mode == "beside") \
                and abs(x - base.ped_x) < c.ped_half_w + w:
            continue
        objs = list(base.objects)
        objs[obj_slot] = replace(target, x0=x)
        return replace(base, objects=tuple(objs),
                       scene_id=base.scene_id + "_rec")
    raise RecoveryInfeasible(
        f"recovery_scene4: no legal near-miss for {seed_path} "
        f"({obj_slot}, {goal_slot})")


def demo_recovery4(namespace: str, index: int, obj_slot: int,
                   goal_slot: str, c: PhysicsConstants,
                   suite_hashes: frozenset) -> Scene4Spec:
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    s = recovery_scene4(f"{namespace}/{index}", obj_slot, goal_slot, c)
    if scene4_hash(s) in suite_hashes:
        raise RuntimeError(f"demo scene {s.seed_path} collides with a suite")
    return s
