"""F4 commanded scenes (R4 design §2), generalised in place to the wider
colour family at world v5 (R8 design amendment #5): 2 objects + 2 tiles +
pedestal, ALL candidate goals visible, task specified only by a bound
instruction (object slot x goal slot = 6 per scene). Geometry, slots,
binding, teachers and trackers are slot-based; colour is scene content.

Colours (world v5): each scene draws two DISTINCT object colours of 4
(0 red, 1 green, 2 blue, 3 pink; ObjectSpec.color_idx) and two DISTINCT
tile colours of 4 (0 yellow, 1 magenta, 2 cyan, 3 brown;
Scene4Spec.tile_colors, for tile_a then tile_b). A bound instruction's
PAIRING is (object colour id, destination id), destination id = the goal
tile's colour id (0-3) or DEST_PED (4) for the pedestal: 20 pairings, of
which NEVER_TRAINED (4) never enter training data.

CONTRACT DRAW ORDER (generate_scene4; web twin), from rng_for(seed_path):
  per attempt (<= GEN4_MAX_ATTEMPTS): shape0, shape1, side, ped_x,
    tile_lo, tile_hi, tile swap bit, obj_x0 (<= 50 tries), obj_x1
    (<= 50 tries);
  after an accepted attempt: eff_x, eff_z, then the object colours, then
    the tile colours, each pair as c0 = randbelow(4),
    c1 = (c0 + 1 + randbelow(3)) % 4 (no rejection).
All geometry draws come first and are F4's, so a seed path's geometry is
what world v4 gave it except where the v5 constants (OBJ_TILE_CLEAR 7)
change a rejection.

Near-miss starts (R7 amendment #12; v5: recovery_scene4): base scene
unchanged, then extra draws from rng_for(seed_path + "/recovery"): up to
50 x (side, offset in REC4_OFFSET) for the TARGET object only. A pedestal
goal's near-miss is always BESIDE the pedestal (the v4 "on" mode is
retired: an object resting on the pedestal is finished at v5).

Wildcard instructions (R8 amendment #29, pilot BIND arm G; demo data
only, no suite or web twin): base scene unchanged, then ONE draw from
rng_for(seed_path + "/any"): randbelow(2), 0 -> "obj" (any object -> D),
1 -> "dest" (O -> any tile). The scene is bound to the RESOLVED pairing
(TaskAnySpec, resolve_wildcard), which carries the wildcard kind.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, replace

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import grid_uniform, rng_for
from toy_wm.world.scenes import SHAPES, ObjectSpec, object_half_width

GOALS4 = ("tile_a", "tile_b", "ped")      # goal-slot order
INSTRUCTIONS4 = tuple((o, g) for o in (0, 1) for g in GOALS4)

# ---- colours and pairings (world v5, R8 amendment #5) --------------------
OBJ_COLOR_NAMES = ("red", "green", "blue", "pink")       # object colour ids
TILE_COLOR_NAMES = ("yellow", "magenta", "cyan", "brown")  # tile colour ids
N_OBJ_COLORS = len(OBJ_COLOR_NAMES)
N_TILE_COLORS = len(TILE_COLOR_NAMES)
DEST_PED = N_TILE_COLORS                  # destination id of the pedestal
DEST_NAMES = TILE_COLOR_NAMES + ("ped",)  # by destination id
N_DESTS = len(DEST_NAMES)
PAIRINGS = tuple((o, d) for o in range(N_OBJ_COLORS) for d in range(N_DESTS))
# never-trained pairings: one per object colour, on four different
# destinations (green -> magenta is R7c's held-out pairing, kept)
NEVER_TRAINED = ((1, 1), (0, 2), (2, DEST_PED), (3, 0))


def pair_label(pair) -> str:
    """Shell-safe label of a pairing, e.g. red-cyan, green-ped."""
    o, d = pair
    return f"{OBJ_COLOR_NAMES[o]}-{DEST_NAMES[d]}"


PAIR_LABELS = tuple(pair_label(p) for p in PAIRINGS)


def pair_from_label(label: str) -> tuple:
    if label not in PAIR_LABELS:
        raise ValueError(f"unknown pairing label {label!r}")
    return PAIRINGS[PAIR_LABELS.index(label)]


def is_heldout(pair) -> bool:
    """True iff the (object colour id, destination id) pairing is one of
    the NEVER_TRAINED pairings."""
    pair = tuple(pair)
    if pair not in PAIRINGS:
        raise ValueError(f"not a pairing: {pair!r}")
    return pair in NEVER_TRAINED


def _two_distinct4(rng) -> tuple:
    """Two distinct ids of 4: c0 = randbelow(4), c1 = (c0+1+randbelow(3))%4
    (contract; no rejection)."""
    c0 = rng.randbelow(4)
    c1 = (c0 + 1 + rng.randbelow(3)) % 4
    return c0, c1


def _dest_id(tile_colors: tuple, goal_slot: str) -> int:
    if goal_slot == "tile_a":
        return tile_colors[0]
    if goal_slot == "tile_b":
        return tile_colors[1]
    if goal_slot == "ped":
        return DEST_PED
    raise ValueError(f"bad goal slot {goal_slot!r}")


def _check_colors(s) -> None:
    """Object colours: two distinct of N_OBJ_COLORS; tile colours: two
    distinct of N_TILE_COLORS. Anything else raises."""
    oc = tuple(o.color_idx for o in s.objects)
    tc = tuple(s.tile_colors)
    for ids, n, what in ((oc, N_OBJ_COLORS, "object"),
                         (tc, N_TILE_COLORS, "tile")):
        if len(ids) != 2 or len(set(ids)) != 2 or any(
                isinstance(c, bool) or not isinstance(c, int)
                or not 0 <= c < n for c in ids):
            raise ValueError(f"scene {s.scene_id}: bad {what} colours {ids!r}")


TILE_MIN_SEP = 13.0          # centers; half_w 5 -> >=3 u edge gap
TILE_PED_SEP = 14.0          # ped_half + tile_half + 3
PED_FLANK = (14.0, 20.0)     # pedestal takes a FLANK slot (mirrored):
# a middle pedestal leaves no legal object zone (yield ~0.3%); flanked,
# yield is ~54%. Push approach zones then always face away from it.
OBJ_X_LO, OBJ_X_HI = 9.0, 55.0
OBJ_TILE_CLEAR = 7.0         # object start clear of tile centers (v5:
# tol_success 5 + 2 u, R8 amendment #5)
# attempts per scene before generate_scene4 gives up. v5 (OBJ_TILE_CLEAR
# 7) accepts ~2.5% of attempts (v4: ~8%), so v4's cap of 300 failed ~1 seed
# in 2,000; raising the cap changes no scene that generated under it.
GEN4_MAX_ATTEMPTS = 2000
OBJ_PED_CLEAR = 13.0         # object start clear of pedestal center
OBJ_MUTUAL_GAP = 17.0        # centers: approach offset (8) + contact
# reach (7) + margin — guarantees the ped-away pick approach point is
# always clear of the other object (the scenes3 CLEAR rule, restored)


@dataclass(frozen=True)
class Scene4Spec:
    scene_id: str
    seed_path: str
    objects: tuple            # 2 ObjectSpec; color_idx = object colour id
    tile_xa: float
    tile_xb: float
    tile_colors: tuple        # (tile_a colour id, tile_b colour id)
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
    tile_colors: tuple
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
    def pair(self) -> tuple:
        """The colour pairing (object colour id, destination id)."""
        return (self.objects[self.obj_slot].color_idx,
                _dest_id(self.tile_colors, self.goal_slot))

    @property
    def band(self) -> str:
        """Stratum label = the pairing label (e.g. red-cyan, green-ped);
        per-pairing aggregates come free through truth tables."""
        return pair_label(self.pair)

    @property
    def heldout(self) -> bool:
        return is_heldout(self.pair)


def bind_instruction(s: Scene4Spec, obj_slot: int,
                     goal_slot: str) -> Task4Spec:
    if obj_slot not in (0, 1) or goal_slot not in GOALS4:
        raise ValueError(f"bad instruction ({obj_slot}, {goal_slot})")
    return Task4Spec(
        scene_id=f"{s.scene_id}__{obj_slot}_{goal_slot}",
        seed_path=s.seed_path, objects=s.objects, tile_xa=s.tile_xa,
        tile_xb=s.tile_xb, tile_colors=s.tile_colors, ped_x=s.ped_x,
        eff_x0=s.eff_x0, eff_z0=s.eff_z0, obj_slot=obj_slot,
        goal_slot=goal_slot)


def scene_pairings(s) -> tuple:
    """The scene's six slot-instructions in INSTRUCTIONS4 order, each as
    ((obj_slot, goal_slot), pairing)."""
    return tuple(((o, g), (s.objects[o].color_idx, _dest_id(s.tile_colors, g)))
                 for o, g in INSTRUCTIONS4)


# ---- F4x2: two bound instructions ("put X on Y, then Z on W") ----------
# Ordered cells: object A -> goal ga, then the OTHER object -> gb != ga.
# 2 first-objects x 3 x 2 = 12; same Scene4 scenes, no new draws. A cell
# is held out in a scene iff either of its two pairings is never-trained.
INSTRUCTIONS4X2 = tuple(((o, ga), (1 - o, gb)) for o in (0, 1)
                        for ga in GOALS4 for gb in GOALS4 if gb != ga)


def cell2_pairings(s, pairs) -> tuple:
    """The two colour pairings of an ordered slot cell in scene s."""
    return tuple((s.objects[o].color_idx, _dest_id(s.tile_colors, g))
                 for o, g in pairs)


def cell2_label(pairings) -> str:
    """Stratum label of an ordered two-pairing cell, e.g.
    red-cyan+green-ped ("+" not ">": the label is used on shell command
    lines)."""
    return "+".join(pair_label(p) for p in pairings)


@dataclass(frozen=True)
class Task4x2Spec:
    """A Scene4 with TWO bound instructions, executed in `pairs` order."""
    scene_id: str
    seed_path: str
    objects: tuple
    tile_xa: float
    tile_xb: float
    tile_colors: tuple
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
    def pairings(self) -> tuple:
        """The two colour pairings, in instruction order."""
        return cell2_pairings(self, self.pairs)

    @property
    def band(self) -> str:
        return cell2_label(self.pairings)

    @property
    def heldout(self) -> bool:
        return any(is_heldout(p) for p in self.pairings)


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
        tile_xa=s.tile_xa, tile_xb=s.tile_xb, tile_colors=s.tile_colors,
        ped_x=s.ped_x, eff_x0=s.eff_x0, eff_z0=s.eff_z0,
        pairs=((int(pairs[0][0]), pairs[0][1]),
               (int(pairs[1][0]), pairs[1][1])))


# ---- wildcard instructions (R8 amendment #29, pilot BIND arm G) ---------
# "obj": "put ANY object on D" — D is a drawn goal slot; the resolved
# object is the slot whose start x is nearer D's x (tie -> slot 0).
# "dest": "put O on ANY tile" — O is a drawn object slot; the resolved
# goal is the tile whose centre is nearer O's start x (tie -> tile_a).
# The bound scene is the RESOLVED (obj_slot, goal_slot): teacher, method
# rule, success rule, band / heldout and grounded aux targets are those
# of the resolved pairing; only the instruction ids carry the wildcard
# (dataset.instr_ids: OBJ_NULL or DEST_NULL in the wildcard's place).
WILD_KINDS = ("obj", "dest")


def wild_kind(seed_path: str) -> str:
    """The wildcard kind of a seed path: one randbelow(2) from its own
    stream rng_for(seed_path + "/any") (the scene draws are untouched)."""
    return WILD_KINDS[rng_for(seed_path + "/any").randbelow(2)]


def nearest_object_slot(s, goal_slot: str) -> int:
    """The object slot whose start x is nearer the goal slot's x (tie ->
    slot 0)."""
    gx = {"tile_a": s.tile_xa, "tile_b": s.tile_xb, "ped": s.ped_x}[goal_slot]
    d0, d1 = (abs(o.x0 - gx) for o in s.objects)
    return 0 if d0 <= d1 else 1


def nearest_tile_slot(s, obj_slot: int) -> str:
    """The tile slot whose centre is nearer the object's start x (tie ->
    tile_a)."""
    x = s.objects[obj_slot].x0
    return "tile_a" if abs(s.tile_xa - x) <= abs(s.tile_xb - x) else "tile_b"


def resolve_wildcard(s, wild: str, obj_slot: int, goal_slot: str) -> tuple:
    """The resolved (obj_slot, goal_slot) of a wildcard over a drawn
    instruction: "obj" keeps the drawn goal and takes the nearer object;
    "dest" keeps the drawn object and takes the nearer tile."""
    if obj_slot not in (0, 1) or goal_slot not in GOALS4:
        raise ValueError(f"bad instruction ({obj_slot}, {goal_slot})")
    if wild == "obj":
        return nearest_object_slot(s, goal_slot), goal_slot
    if wild == "dest":
        return obj_slot, nearest_tile_slot(s, obj_slot)
    raise ValueError(f"bad wildcard kind {wild!r} (one of {WILD_KINDS})")


@dataclass(frozen=True)
class TaskAnySpec(Task4Spec):
    """A Task4Spec bound to the RESOLVED pairing of a wildcard
    instruction; `wild` ("obj" | "dest") says which half of the
    instruction was "any". Everything but the instruction ids is the
    resolved Task4Spec's. Construction checks that the slots are what the
    resolution rule gives for this geometry."""
    wild: str

    def __post_init__(self):
        if self.wild not in WILD_KINDS:
            raise ValueError(f"scene {self.scene_id}: bad wildcard kind "
                             f"{self.wild!r} (one of {WILD_KINDS})")
        if self.obj_slot not in (0, 1) or self.goal_slot not in GOALS4:
            raise ValueError(f"scene {self.scene_id}: bad instruction "
                             f"({self.obj_slot!r}, {self.goal_slot!r})")
        want = resolve_wildcard(self, self.wild, self.obj_slot,
                                self.goal_slot)
        if want != (self.obj_slot, self.goal_slot):
            raise ValueError(f"scene {self.scene_id}: wildcard {self.wild!r}"
                             f" resolves to {want}, not the stored "
                             f"({self.obj_slot}, {self.goal_slot!r})")


def bind_wildcard(s: Scene4Spec, wild: str, obj_slot: int,
                  goal_slot: str) -> TaskAnySpec:
    """Bind the wildcard `wild` over the drawn instruction (obj_slot,
    goal_slot) to its resolved pairing."""
    o, g = resolve_wildcard(s, wild, obj_slot, goal_slot)
    return TaskAnySpec(
        scene_id=f"{s.scene_id}__{o}_{g}__any{wild}",
        seed_path=s.seed_path, objects=s.objects, tile_xa=s.tile_xa,
        tile_xb=s.tile_xb, tile_colors=s.tile_colors, ped_x=s.ped_x,
        eff_x0=s.eff_x0, eff_z0=s.eff_z0, obj_slot=o, goal_slot=g,
        wild=wild)


SCENE_DICT_V = 5             # scene-dict format (world v5: colour fields)


def scene4_to_dict(s) -> dict:
    d = asdict(s)
    d["objects"] = [asdict(o) for o in s.objects]
    d["tile_colors"] = list(s.tile_colors)
    d["v"] = SCENE_DICT_V
    if isinstance(s, Task4x2Spec):
        d["pairs"] = [[o, g] for o, g in s.pairs]
    if isinstance(s, (Task4Spec, Task4x2Spec)):
        d["band"] = s.band
        d["heldout"] = s.heldout
    return d


def _check_labels(t, d: dict) -> "Task4Spec | Task4x2Spec":
    """A stored task dict's band and heldout must be what its colours and
    slots give (both keys required)."""
    if d["band"] != t.band or d["heldout"] is not t.heldout:
        raise ValueError(f"scene {d['scene_id']}: stored band/heldout "
                         f"({d['band']!r}, {d['heldout']!r}) != derived "
                         f"({t.band!r}, {t.heldout!r})")
    return t


def scene4_from_dict(d: dict) -> "Scene4Spec | Task4Spec | Task4x2Spec":
    """Strict: a v5 dict with every field (missing fields raise KeyError,
    an older format or inconsistent colours / labels raise ValueError). A
    dict with `wild` loads as a TaskAnySpec (its resolved slots are
    re-checked against the resolution rule)."""
    if d["v"] != SCENE_DICT_V:
        raise ValueError(f"scene {d['scene_id']}: scene dict v={d['v']!r}; "
                         f"only world-v5 scenes (v={SCENE_DICT_V}) load")
    objs = tuple(ObjectSpec(**o) for o in d["objects"])
    base = dict(scene_id=d["scene_id"], seed_path=d["seed_path"],
                objects=objs, tile_xa=d["tile_xa"], tile_xb=d["tile_xb"],
                tile_colors=tuple(d["tile_colors"]), ped_x=d["ped_x"],
                eff_x0=d["eff_x0"], eff_z0=d["eff_z0"])
    _check_colors(Scene4Spec(**base))
    if "wild" in d:
        if "pairs" in d or "obj_slot" not in d:
            raise ValueError(f"scene {d['scene_id']}: a wildcard needs one "
                             "bound instruction (obj_slot/goal_slot, no "
                             "pairs)")
        return _check_labels(TaskAnySpec(**base, obj_slot=d["obj_slot"],
                                         goal_slot=d["goal_slot"],
                                         wild=d["wild"]), d)
    if "pairs" in d:
        if "obj_slot" in d:
            raise ValueError("scene dict has both pairs and obj_slot")
        # validate through the one constructor; keep the stored id
        return _check_labels(replace(
            bind_instructions2(Scene4Spec(**base), d["pairs"]),
            scene_id=d["scene_id"]), d)
    if "obj_slot" in d:
        return _check_labels(Task4Spec(**base, obj_slot=d["obj_slot"],
                                       goal_slot=d["goal_slot"]), d)
    return Scene4Spec(**base)


def scene4_hash(s) -> str:
    blob = json.dumps(scene4_to_dict(s), sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def generate_scene4(seed_path: str, c: PhysicsConstants) -> Scene4Spec:
    """Feasibility for ALL SIX instructions by construction (§2).
    Contract draw order: see the module docstring (geometry first, then
    object colours, then tile colours)."""
    rng = rng_for(seed_path)
    for _attempt in range(GEN4_MAX_ATTEMPTS):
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
        obj_c = _two_distinct4(rng)          # world v5: appended draws
        tile_c = _two_distinct4(rng)
        return Scene4Spec(
            scene_id=seed_path.replace("/", "_"),
            seed_path=seed_path,
            objects=(ObjectSpec(shape=shapes[0], color_idx=obj_c[0],
                                x0=xs[0]),
                     ObjectSpec(shape=shapes[1], color_idx=obj_c[1],
                                x0=xs[1])),
            tile_xa=tile_xa, tile_xb=tile_xb, tile_colors=tile_c,
            ped_x=ped_x, eff_x0=eff_x0, eff_z0=eff_z0)
    raise RuntimeError(f"scene4 generation failed for {seed_path}")


def _suite_header(name: str, n_scenes: int, family: str) -> dict:
    from toy_wm.world.constants import CONSTANTS_HASH, WORLD_VERSION
    return {"suite_name": name, "world_version": WORLD_VERSION,
            "constants_hash": CONSTANTS_HASH, "task_family": family,
            "n_scenes": n_scenes,
            "never_trained": [pair_label(p) for p in NEVER_TRAINED]}


def _row(t) -> dict:
    return {"scene": scene4_to_dict(t), "scene_hash": scene4_hash(t)}


def _suite_hash(rows: list) -> str:
    return hashlib.sha256(
        json.dumps([r["scene_hash"] for r in rows]).encode()).hexdigest()


def build_suite4(name: str, n_scenes: int, c: PhysicsConstants) -> dict:
    """Census = scene x instruction (all 6 per scene); each row's scene
    dict carries its pairing label (band) and heldout flag."""
    rows = []
    for i in range(n_scenes):
        base = generate_scene4(f"suite/{name}/{i}", c)
        for (o, g) in INSTRUCTIONS4:
            rows.append(_row(bind_instruction(base, o, g)))
    return {**_suite_header(name, n_scenes, "commanded_v1"),
            "instructions": [[o, g] for o, g in INSTRUCTIONS4],
            "scenes": rows, "suite_hash": _suite_hash(rows)}


def build_suite4x2(name: str, n_scenes: int, c: PhysicsConstants) -> dict:
    """F4x2 census = scene x ordered slot cell (all 12 per scene; trained
    and held-out cells both present, told apart by each row's heldout
    flag)."""
    rows = []
    for i in range(n_scenes):
        base = generate_scene4(f"suite/{name}/{i}", c)
        for pairs in INSTRUCTIONS4X2:
            rows.append(_row(bind_instructions2(base, pairs)))
    return {**_suite_header(name, n_scenes, "commanded2_v1"),
            "cells": [[[o, g] for o, g in p] for p in INSTRUCTIONS4X2],
            "scenes": rows, "suite_hash": _suite_hash(rows)}


def build_suite4_rec(name: str, n_scenes: int, c: PhysicsConstants) -> dict:
    """Near-miss recovery census: scene x instruction rows built with
    recovery_scene4; infeasible (scene, instruction) pairs are skipped."""
    rows = []
    for i in range(n_scenes):
        sp = f"suite/{name}/{i}"
        for (o, g) in INSTRUCTIONS4:
            try:
                scene = recovery_scene4(sp, o, g, c)
            except RecoveryInfeasible:
                continue
            rows.append(_row(bind_instruction(scene, o, g)))
    return {**_suite_header(name, n_scenes, "commanded_v1"),
            "recovery": True, "n_rows": len(rows),
            "instructions": [[o, g] for o, g in INSTRUCTIONS4],
            "scenes": rows, "suite_hash": _suite_hash(rows)}


def demo_scene4(namespace: str, index: int, c: PhysicsConstants,
                suite_hashes: frozenset) -> Scene4Spec:
    if namespace.startswith("suite"):
        raise ValueError("demo namespaces must not start with 'suite'")
    s = generate_scene4(f"{namespace}/{index}", c)
    if scene4_hash(s) in suite_hashes:
        raise RuntimeError(f"demo scene {s.seed_path} collides with a suite")
    return s


# ---- R7 amendment #12: near-miss recovery starts (v5: amendment #5) ------
REC4_OFFSET = (7.0, 12.0)   # near-miss offset from the goal centre, u
# (tol_success = 5.0: starts begin >= 2 u beyond the finish tolerance)


class RecoveryInfeasible(RuntimeError):
    """No legal near-miss position for this (scene, instruction): the
    wall, the pedestal or the other object blocks all 50 draws.
    Collectors skip the index; nothing else is caught."""


def recovery_scene4(seed_path: str, obj_slot: int, goal_slot: str,
                    c: PhysicsConstants) -> Scene4Spec:
    """Base scene (unchanged) with the target object left REC4_OFFSET
    (7-12 u) from its tile goal, or beside the pedestal (on its open
    side, 0-5 u + 0.25 clear of its flank) for a pedestal goal; never on
    the pedestal. Draw order after the base: up to 50 x (side, offset)."""
    if obj_slot not in (0, 1) or goal_slot not in GOALS4:
        raise ValueError(f"bad instruction ({obj_slot}, {goal_slot})")
    base = generate_scene4(seed_path, c)
    rng = rng_for(seed_path + "/recovery")
    target, other = base.objects[obj_slot], base.objects[1 - obj_slot]
    w = object_half_width(target.shape, c)
    w_other = object_half_width(other.shape, c)
    goal_x = {"tile_a": base.tile_xa, "tile_b": base.tile_xb,
              "ped": base.ped_x}[goal_slot]
    for _try in range(50):
        side = rng.choice((1, -1))
        offset = grid_uniform(rng, REC4_OFFSET[0], REC4_OFFSET[1] + 0.25)
        if goal_slot != "ped":
            x = goal_x + side * offset
        else:
            open_side = 1 if base.ped_x < 32.0 else -1
            x = base.ped_x + open_side * (
                c.ped_half_w + w + (offset - REC4_OFFSET[0]) + 0.25)
        if not (c.wall_x_lo + w + 1.0 <= x <= c.wall_x_hi - w - 1.0):
            continue
        if abs(x - other.x0) < w + w_other + 1.0:
            continue
        if abs(x - base.ped_x) < c.ped_half_w + w:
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
