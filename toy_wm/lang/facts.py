"""Single-frame scene facts and the single-frame done rule (R8 amendment #9;
stacking, R9 amendment #44).

System 2 sees one frame, so its labels are what one frame shows:
positions, colours, shapes, what rests on what, whether the grip is
closed and what it holds. Everything here is built from an episode's
scene dict and state arrays; it is LABEL-SIDE ONLY (priv_state never
reaches the model's input).

Held. The engine latches the body with the smallest effector separation
<= latch_gap when the grip closes (Engine.latch_update), and proprio[3]
(`latched`) records that a latch exists, not which body. The held body is
identified per latched run by replaying the engine's own choice: for a run
starting at frame s > 0 the latch was decided at the start of control step
s - 1 on the positions in priv_state[s - 1], so held = argmin separation
there (ties to the later index, as the engine's `<=` loop does). A run that
starts at frame 0 (a takeover segment that begins mid-carry) has no
decision frame; it takes argmin separation at frame 0. See held_track.

Resting (Z_REST_SLACK is the one constant added here; it is the 0.5 u
slack truth.make_tracker already uses for the pedestal's min_z), checked
in this order, the first that holds:
  floor     not held, z <= ground_z + half + Z_REST_SLACK;
  pedestal  not held, |x - ped_x| <= ped_half_w + half (the engine's
            inflated pedestal footprint) and
            top - Z_REST_SLACK <= z <= top + Z_REST_SLACK,
            top = ground_z + ped_height + half. The lower bound is
            PlaceTracker's min_z; the upper bound is added so that a body
            falling past the top is not "resting" (no speed term: speed is
            not visible in one frame);
  a tile    on the floor and |x - tile_x| <= tol_success (tiles are >= 13 u
            apart, so at most one tile qualifies);
  the other object (resting_on = the BASE's colour, an object colour;
            object and tile colour names are disjoint)
            not held, the base is a block and truth.rests_on (|x - x_base|
            <= block_half, |z - (z_base + half_base + half)| <= 0.5): the
            geometry of truth's StackTracker, one implementation, without
            its speed term (as for the pedestal). A ball is never a base
            (world v6: nothing rests on a ball);
  air       anything else (held, falling, wedged against the pedestal side
            above the ground, perched off-centre on the other object).

Destinations: a tile colour, `pedestal`, or an object colour (= on that
object, the stack destination of amendment #44).

Delivered (`delivered`, geometric): |x_obj - x_dest| <= tol_success, not
held, and resting_on == the destination (a tile colour: resting on the
floor within tol_success of it; `pedestal`: resting on its top; an object
colour: resting on that object, which already asks |dx| <= block_half <
tol_success). Used for resting_on, the "where" question and what-now's
clause status.

Done (`finished`, the DONE task's label; R8 coordinator revision of #11):
delivered AND let go of: the effector's surface is at least CLEAR_GAP from
the object's (effector_separation, the engine's formula). The same rule
for a stack clause.
"""

from dataclasses import dataclass

import numpy as np

from toy_wm.eval.truth import rests_on
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.scenes import object_half_width
from toy_wm.world.scenes4 import OBJ_COLOR_NAMES, TILE_COLOR_NAMES

# slack on rest heights, u (= truth.make_tracker's pedestal min_z slack)
Z_REST_SLACK = 0.5
# float32 slack on the latch-gap test when replaying the engine's choice
# from priv_state (stored as float32; the engine runs in float64)
LATCH_F32_EPS = 1e-3

# finished needs the effector this far from the object's surface, u: 1 u =
# 2 px, the smallest gap the 128 px observation shows
CLEAR_GAP = 1.0

PEDESTAL = "pedestal"
FLOOR = "floor"
AIR = "air"


@dataclass(frozen=True)
class SceneInfo:
    """The per-episode constant part of a frame: what the scene dict says."""
    shapes: tuple          # per object slot: "ball" | "block"
    colours: tuple         # per object slot: object colour name
    tile_x: tuple          # (tile_a x, tile_b x)
    tile_colours: tuple    # (tile_a colour name, tile_b colour name)
    ped_x: float


@dataclass(frozen=True)
class ObjFact:
    slot: int
    colour: str
    shape: str
    x: float
    z: float
    held: bool
    resting_on: str        # floor | pedestal | <tile colour name> |
                           # <object colour name> (on that object) | air


@dataclass(frozen=True)
class TileFact:
    colour: str
    x: float


@dataclass(frozen=True)
class EffectorFact:
    x: float
    z: float
    grip_closed: bool


@dataclass(frozen=True)
class Facts:
    objects: tuple         # ObjFact per object slot
    tiles: tuple           # TileFact for tile_a, tile_b
    ped_x: float
    effector: EffectorFact


def scene_info(scene: dict) -> SceneInfo:
    """SceneInfo of a world-v5 scene dict (episode meta['scene']). Fields
    are read strictly: a missing key raises KeyError, bad ids ValueError."""
    objs = scene["objects"]
    if len(objs) != 2:
        raise ValueError(f"expected 2 objects, got {len(objs)}")
    shapes, colours = [], []
    for o in objs:
        if o["shape"] not in ("ball", "block"):
            raise ValueError(f"bad shape {o['shape']!r}")
        ci = o["color_idx"]
        if isinstance(ci, bool) or not 0 <= ci < len(OBJ_COLOR_NAMES):
            raise ValueError(f"bad object colour id {ci!r}")
        shapes.append(o["shape"])
        colours.append(OBJ_COLOR_NAMES[ci])
    tc = scene["tile_colors"]
    if len(tc) != 2 or len(set(tc)) != 2 or not all(
            0 <= t < len(TILE_COLOR_NAMES) for t in tc):
        raise ValueError(f"bad tile colours {tc!r}")
    if len(set(colours)) != 2:
        raise ValueError(f"object colours not distinct: {colours}")
    return SceneInfo(shapes=tuple(shapes), colours=tuple(colours),
                     tile_x=(float(scene["tile_xa"]), float(scene["tile_xb"])),
                     tile_colours=(TILE_COLOR_NAMES[tc[0]],
                                   TILE_COLOR_NAMES[tc[1]]),
                     ped_x=float(scene["ped_x"]))


def effector_separation(c: PhysicsConstants, eff_x: float, eff_z: float,
                        shape: str, x: float, z: float) -> float:
    """Surface separation effector <-> body (negative = overlap); the
    engine's Engine.separation formula on explicit coordinates."""
    if shape == "ball":
        dx = eff_x - x
        dz = eff_z - z
        return (dx * dx + dz * dz) ** 0.5 - (c.effector_radius + c.ball_radius)
    if shape != "block":
        raise ValueError(f"unknown shape {shape!r}")
    ax = abs(eff_x - x) - c.block_half
    az = abs(eff_z - z) - c.block_half
    qx = ax if ax > 0.0 else 0.0
    qz = az if az > 0.0 else 0.0
    outside = (qx * qx + qz * qz) ** 0.5
    inside = ax if ax > az else az
    if inside > 0.0:
        inside = 0.0
    return (outside if outside > 0.0 else inside) - c.effector_radius


def _seps(c: PhysicsConstants, info: SceneInfo, row) -> list:
    return [effector_separation(c, float(row[0]), float(row[1]), sh,
                                float(row[2 + 5 * i]), float(row[3 + 5 * i]))
            for i, sh in enumerate(info.shapes)]


def _latch_choice(c: PhysicsConstants, info: SceneInfo, row,
                  limit: float) -> int:
    """The engine's latch_update choice on one state row: the smallest
    separation <= limit, ties to the later index; -1 if none."""
    best, best_sep = -1, limit
    for i, s in enumerate(_seps(c, info, row)):
        if s <= best_sep:
            best, best_sep = i, s
    return best


def held_track(c: PhysicsConstants, info: SceneInfo, priv: np.ndarray,
               proprio: np.ndarray) -> np.ndarray:
    """int8 [T+1]: the held object slot per frame, -1 when nothing is held.
    Latched runs come from proprio[:, 3]; the body is identified as in the
    module docstring. Raises if a run's decision frame shows no body
    within latch_gap (an engine/recording mismatch)."""
    n = len(priv)
    if len(proprio) != n:
        raise ValueError(f"priv {n} rows vs proprio {len(proprio)}")
    latched = proprio[:, 3] > 0.5
    out = np.full(n, -1, dtype=np.int8)
    t = 0
    while t < n:
        if not latched[t]:
            t += 1
            continue
        s = t
        while t < n and latched[t]:
            t += 1
        if s > 0:
            who = _latch_choice(c, info, priv[s - 1],
                                c.latch_gap + LATCH_F32_EPS)
            if who < 0:
                raise ValueError(f"latch at frame {s} but no body within "
                                 f"latch_gap at frame {s - 1}")
        else:
            seps = _seps(c, info, priv[0])
            who = int(np.argmin(seps))
        out[s:t] = who
    return out


def _resting_on(c: PhysicsConstants, info: SceneInfo, i: int, priv_row,
                held: bool) -> str:
    """Resting state of object slot i in the state row (module
    docstring)."""
    if held:
        return AIR
    x, z = float(priv_row[2 + 5 * i]), float(priv_row[3 + 5 * i])
    half = object_half_width(info.shapes[i], c)
    if z <= c.ground_z + half + Z_REST_SLACK:
        for tx, tc in zip(info.tile_x, info.tile_colours):
            if abs(x - tx) <= c.tol_success:
                return tc
        return FLOOR
    top = c.ground_z + c.ped_height + half
    if abs(x - info.ped_x) <= c.ped_half_w + half and \
            top - Z_REST_SLACK <= z <= top + Z_REST_SLACK:
        return PEDESTAL
    b = 1 - i
    if info.shapes[b] == "block" and rests_on(c, priv_row, i, b, half,
                                              c.block_half):
        return info.colours[b]
    return AIR


def frame_facts(c: PhysicsConstants, info: SceneInfo, priv_row,
                grip_closed: bool, held_idx: int) -> Facts:
    """Facts of one frame: priv_row = priv_state[t]; grip_closed =
    proprio[t, 2] > 0.5 (the command the renderer paints orange);
    held_idx = held_track(...)[t]."""
    if held_idx not in (-1, 0, 1):
        raise ValueError(f"bad held_idx {held_idx!r}")
    objs = []
    xs = [float(priv_row[2 + 5 * i]) for i in range(len(info.shapes))]
    zs = [float(priv_row[3 + 5 * i]) for i in range(len(info.shapes))]
    for i in range(len(info.shapes)):
        held = held_idx == i
        objs.append(ObjFact(slot=i, colour=info.colours[i],
                            shape=info.shapes[i], x=xs[i], z=zs[i], held=held,
                            resting_on=_resting_on(c, info, i, priv_row,
                                                   held)))
    tiles = tuple(TileFact(colour=tc, x=tx)
                  for tx, tc in zip(info.tile_x, info.tile_colours))
    return Facts(objects=tuple(objs), tiles=tiles, ped_x=info.ped_x,
                 effector=EffectorFact(x=float(priv_row[0]),
                                       z=float(priv_row[1]),
                                       grip_closed=bool(grip_closed)))


def dest_x(facts: Facts, dest: str) -> float:
    """x of a destination word: a present tile colour, 'pedestal' or a
    present object colour (on that object)."""
    if dest == PEDESTAL:
        return facts.ped_x
    for t in facts.tiles:
        if t.colour == dest:
            return t.x
    for o in facts.objects:
        if o.colour == dest:
            return o.x
    raise ValueError(f"destination {dest!r} not in this frame")


def is_stack_dest(dest: str) -> bool:
    """True iff the destination word names an object (a stack clause)."""
    return dest in OBJ_COLOR_NAMES


def obj_by_colour(facts: Facts, colour: str) -> ObjFact:
    for o in facts.objects:
        if o.colour == colour:
            return o
    raise ValueError(f"object colour {colour!r} not in this frame")


def distance(facts: Facts, obj: ObjFact, dest: str) -> float:
    return abs(obj.x - dest_x(facts, dest))


def delivered(c: PhysicsConstants, facts: Facts, obj: ObjFact,
              dest: str) -> bool:
    """The single-frame done rule (module docstring); for a stack clause
    (dest = an object colour) the object rests on that object."""
    if distance(facts, obj, dest) > c.tol_success or obj.held:
        return False
    return obj.resting_on == dest


def clearance(c: PhysicsConstants, facts: Facts, obj: ObjFact) -> float:
    """Surface gap effector <-> object in this frame (negative = overlap)."""
    return effector_separation(c, facts.effector.x, facts.effector.z,
                               obj.shape, obj.x, obj.z)


def finished(c: PhysicsConstants, facts: Facts, obj: ObjFact,
             dest: str) -> bool:
    """The DONE label: delivered and the effector clear of the object by
    at least CLEAR_GAP (module docstring)."""
    return delivered(c, facts, obj, dest) and \
        clearance(c, facts, obj) >= CLEAR_GAP


def episode_facts(c: PhysicsConstants, scene: dict, priv: np.ndarray,
                  proprio: np.ndarray) -> list:
    """Facts for every frame of one episode."""
    info = scene_info(scene)
    held = held_track(c, info, priv, proprio)
    return [frame_facts(c, info, priv[t], bool(proprio[t, 2] > 0.5),
                        int(held[t])) for t in range(len(priv))]
