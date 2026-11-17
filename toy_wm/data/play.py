"""play:v1 — a seeded random interaction policy (R9 amendment #5).

NOT a teacher and never imitated: it exists only to produce varied,
physically rich episodes (pushes, grabs, lifts, carries, drops, throws,
stacks) for world-model training. It reads ONLY ObservableState (the
teacher input contract) but, unlike a teacher, keeps internal state
across steps (its PCG32 stream and the current segment), the way a
checkpoint policy does. One instance per episode; its stream is
rng_for("play/" + seed_path), so a seed path and the same observed
states reproduce the same actions exactly.

SEGMENTS. The policy acts in segments of LEN_LO..LEN_HI = 4..20 control
steps (targeted kinds — reach_side, grab, stack, reach_dest — run at
least TARGET_LEN_MIN = 14, so they usually get there). The segment
CONTEXT at its first step is `latched` (s.latched) or `free`. The KIND
is drawn from the context's weights (percent):
             reach_side  grab|stack  reach_point  reach_dest  hold
  free           25          25          25           10        15
  latched         5          20          35           25        15
(in the latched row the grab slot is `stack`).
  reach_side  — target beside object `obj` on the drawn side (flipped
                when that side point is outside the effector box or over
                the pedestal), at the object's centre height - 1 + 0.5*jz
                (ground contact for a resting object). A wrong-side
                effector first rises to a hover HOVER_CLEAR = 3 u above
                contact, crosses, descends; once beside it (within 1.5 u)
                and below its top, the target moves INTO the object
                (PUSH_REACH = 12 u past it), so the rest of the segment
                pushes it.
  grab        — target the touching position above `obj` (x jitter
                0.25*jx, GRAB_PRESS = 0.5 u below contact so it presses),
                via the hover height when not above it; grip OPEN until
                there (within ARRIVE_U = 0.75 u) or the segment's first
                half is over, then CLOSED. The engine latches the nearest
                object within latch_gap (0.5 u) of the effector surface
                at any step the grip is closed and nothing is latched, so
                closing on contact latches. Speed at least
                GRAB_SPEED_MIN = 0.7.
  stack       — latched only: carry the held object (the one nearest the
                effector surface) so its bottom lands on the OTHER
                object's top; when there, release with probability
                P_STACK_RELEASE = 60 %.
  reach_point — a uniform point of the effector box (0.25-u grid).
  reach_dest  — above a destination the observable state shows (each
                goal's goal_x and the pedestal; the non-goal tile is not
                in ObservableState) at 1 + 0.5*jz u above its surface
                plus the hang (effector radius, or the held object's
                bottom when latched), x jittered by jx u; when
                latched, release on arrival with probability
                P_DEST_RELEASE = 50 % (drops onto the pedestal / a tile).
  hold        — no motion.
In a latched context reach_side and stack aim at the non-held object.
GRIP. grab, stack and reach_dest arrival as above. In a latched segment
the grip stays closed, except that with probability P_RELEASE = 33 % it
opens at a uniform step of the segment (carried objects are dropped
mid-motion, so throws occur). In a free segment the grip is closed with
probability P_CLOSED = 50 % (P_CLOSED_AFTER_GRAB = 70 % right after a
grab segment that did not latch), and with probability P_TOGGLE = 20 %
it toggles at a uniform step 1..length-1.
MOTION. a = (target - effector) / max_step, scaled down (direction kept)
so that no component exceeds the segment speed SPEED_LO + SPEED_STEP*k,
k uniform in 0..SPEED_TICKS (0.3..1.0 of the action range): full speed
until within one step of the target, then exactly onto it. Targets are
clamped to the effector box.

PINNED DRAW ORDER (every segment draws all fourteen, used or not):
  length randint(LEN_LO, LEN_HI); kind randbelow(100); speed tick
  randint(0, SPEED_TICKS); obj randbelow(n_obj) (latched reach_side /
  stack: index into the non-held objects, mod their count); side
  randbelow(2); jx randint(-4, 4); jz randint(0, 8); px randbelow(nx);
  pz randbelow(nz); dest randbelow(n_dest); grip randbelow(100);
  release step randbelow(length) (drawn length); toggle randbelow(100);
  toggle step randint(1, length - 1) (drawn length).

TASK-FREE ROLLOUT. rollout._run_steps never stops this policy on its
tracker: a play episode always runs t_max steps and is never a success
(termination "timeout"); an accidental finish (e.g. an object held still
over the goal tile for hold_steps) is not an event here.

Phase and stage are PHASE_NONE / 255 on every step.
"""

import numpy as np

from toy_wm.teachers.base import PHASE_NONE, Policy
from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import GRID, rng_for
from toy_wm.world.world import ObservableState

PLAY_VERSION = "play_v1"
KINDS = ("reach_side", "grab", "reach_point", "reach_dest", "hold")
KIND_STACK = "stack"                     # the grab slot when latched
KIND_W_FREE = (25, 25, 25, 10, 15)       # percent, KINDS order
KIND_W_LATCHED = (5, 20, 35, 25, 15)
LEN_LO, LEN_HI = 4, 20
SPEED_LO, SPEED_STEP, SPEED_TICKS = 0.3, 0.05, 14
GRAB_SPEED_MIN = 0.7
P_CLOSED = 50
P_CLOSED_AFTER_GRAB = 70
P_TOGGLE = 20
P_RELEASE = 33
P_STACK_RELEASE = 60
P_DEST_RELEASE = 50
TARGETED = ("reach_side", "grab", KIND_STACK, "reach_dest")
TARGET_LEN_MIN = 14   # targeted kinds: length = max(drawn, this)
HOVER_CLEAR = 3.0     # u above an object's contact height for crossings
GRAB_PRESS = 0.5      # u below top contact (the effector presses down)
ARRIVE_U = 0.75       # |delta| per axis that counts as "there"
PUSH_REACH = 12.0     # u: push target beyond the object's far face
JX_U = 0.5            # u per jx tick (grab x jitter, dest x jitter * 2)
JZ_U = 0.5            # u per jz tick (side height, dest hover)

assert sum(KIND_W_FREE) == 100 and sum(KIND_W_LATCHED) == 100


def _gap(o, ex: float, ez: float, r: float) -> float:
    """Surface separation effector<->observed object (engine.separation's
    geometry, from ObservableState fields only)."""
    if o.shape == "ball":
        return float(np.hypot(ex - o.x, ez - o.z)) - (r + o.size)
    ax = abs(ex - o.x) - o.size
    az = abs(ez - o.z) - o.size
    out = float(np.hypot(max(ax, 0.0), max(az, 0.0)))
    inside = min(max(ax, az), 0.0)
    return (out if out > 0.0 else inside) - r


def _pick(draw: int, weights: tuple) -> int:
    acc = 0
    for i, w in enumerate(weights):
        acc += w
        if draw < acc:
            return i
    raise ValueError(f"kind draw {draw} outside the weights {weights}")


class PlayPolicy(Policy):
    version = PLAY_VERSION

    def __init__(self, c: PhysicsConstants, seed_path: str):
        if not seed_path:
            raise ValueError("PlayPolicy needs a seed path")
        self.c = c
        self.rng = rng_for("play/" + seed_path)
        self.nx = int(round((c.eff_x_hi - c.eff_x_lo) / GRID)) + 1
        self.nz = int(round((c.eff_z_hi - c.eff_z_lo) / GRID)) + 1
        self.seg = None
        self.prev_kind = None
        self.kinds_drawn = []      # (kind, length) per segment: diagnostics

    # -- segment start -------------------------------------------------

    def _new_segment(self, s: ObservableState) -> dict:
        c, rng = self.c, self.rng
        n_obj = len(s.objects)
        dests = []
        for g in s.goals:
            dests.append(g.goal_x)
        if s.ped_x is not None:
            dests.append(s.ped_x)
        if not dests or n_obj < 1:
            raise ValueError("play: the observable state shows no "
                             "destination or no object")
        length = rng.randint(LEN_LO, LEN_HI)
        kind_draw = rng.randbelow(100)
        speed_tick = rng.randint(0, SPEED_TICKS)
        obj = rng.randbelow(n_obj)
        side = 1.0 if rng.randbelow(2) == 1 else -1.0
        jx = rng.randint(-4, 4)
        jz = rng.randint(0, 8)
        px = rng.randbelow(self.nx)
        pz = rng.randbelow(self.nz)
        dest = rng.randbelow(len(dests))
        grip_draw = rng.randbelow(100)
        release_step = rng.randbelow(length)
        toggle_draw = rng.randbelow(100)
        toggle_step = rng.randint(1, length - 1)

        latched = s.latched > 0.5
        after_grab = self.prev_kind == "grab" and not latched
        kind = KINDS[_pick(kind_draw, KIND_W_LATCHED if latched
                           else KIND_W_FREE)]
        if kind == "grab" and latched:
            kind = KIND_STACK
        speed = SPEED_LO + SPEED_STEP * speed_tick
        if kind == "grab":
            speed = max(speed, GRAB_SPEED_MIN)
        held = self._held(s) if latched else None
        if kind == KIND_STACK and n_obj < 2:
            kind = "reach_point"
        if kind in TARGETED:
            length = max(length, TARGET_LEN_MIN)
        if latched and kind in (KIND_STACK, "reach_side") and n_obj > 1:
            # the other object: obj indexes the non-held ones
            others = [o.index for o in s.objects if o.index != held]
            obj = others[obj % len(others)]
        if kind == "reach_side" and not self._side_ok(s, obj, side):
            # a side point outside the box or over the pedestal flips
            side = -side
        seg = {"kind": kind, "length": length, "step": 0, "speed": speed,
               "obj": obj, "side": side, "jx": jx, "jz": jz,
               "px": c.eff_x_lo + GRID * px, "pz": c.eff_z_lo + GRID * pz,
               "dest_x": dests[dest], "latched0": latched,
               "pushing": False, "arrived": False}
        if kind in ("grab", KIND_STACK):
            seg["grip"] = None                  # decided per step
        elif latched:
            seg["grip"] = 1.0
            seg["switch"] = release_step if grip_draw < P_RELEASE else None
            # reach_dest: also release on arrival (drops onto the pedestal)
            seg["dest_release"] = (kind == "reach_dest"
                                   and toggle_draw < P_DEST_RELEASE)
        else:
            p = P_CLOSED_AFTER_GRAB if after_grab else P_CLOSED
            seg["grip"] = 1.0 if grip_draw < p else 0.0
            seg["switch"] = toggle_step if toggle_draw < P_TOGGLE else None
        seg["stack_release"] = grip_draw < P_STACK_RELEASE
        self.prev_kind = kind
        self.kinds_drawn.append((kind, length))
        return seg

    # -- helpers -------------------------------------------------------

    def _held(self, s: ObservableState):
        """Index of the held object: the one nearest the effector surface
        (the latch keeps it within latch_gap of contact)."""
        r = self.c.effector_radius
        best, gbest = None, None
        for o in s.objects:
            g = _gap(o, s.effector_x, s.effector_z, r)
            if gbest is None or g < gbest:
                best, gbest = o.index, g
        return best

    def _side_ok(self, s: ObservableState, obj: int, side: float) -> bool:
        """The side point of object obj is inside the effector box and not
        over the pedestal (where the effector cannot get low)."""
        c = self.c
        o = s.objects[obj]
        sx = o.x + side * (o.size + c.effector_radius + 0.5)
        if not c.eff_x_lo <= sx <= c.eff_x_hi:
            return False
        if s.ped_x is not None and abs(sx - s.ped_x) < c.ped_half_w \
                + c.effector_radius and o.z < c.ground_z + c.ped_height:
            return False
        return True

    def _hang(self, s: ObservableState) -> float:
        """How far below the effector centre the lowest point of the
        effector-plus-held-object assembly reaches (effector radius when
        nothing is held)."""
        r = self.c.effector_radius
        if s.latched < 0.5:
            return r
        o = s.objects[self._held(s)]
        return max(r, s.effector_z - (o.z - o.size))

    def _safe_carry(self, s: ObservableState, tx: float, tz: float) -> tuple:
        """Held (or about to latch: the nearest object, within latch_gap,
        under a closed grip): the engine moves a held object rigidly with
        the effector and skips its ground, wall and pedestal contacts, so
        a target that drives it into a static (or presses the other object
        into one) sinks it there. Keep the held object inside the walls
        and its bottom on or above everything under it (ground, pedestal
        top, the other object's top); a low held object whose path crosses
        the pedestal or the other object rises over it first."""
        c = self.c
        hi_ = self._held(s)
        o = s.objects[hi_]
        ex, ez = s.effector_x, s.effector_z
        off_x = o.x - ex
        off_b = ez - (o.z - o.size)        # effector above the held bottom
        tx = min(max(tx, c.wall_x_lo + o.size - off_x),
                 c.wall_x_hi - o.size - off_x)
        obstacles = []                     # (centre x, half-width, top)
        if s.ped_x is not None:
            obstacles.append((s.ped_x, c.ped_half_w,
                              c.ground_z + c.ped_height))
        for q in s.objects:
            if q.index != hi_:
                obstacles.append((q.x, q.size, q.z + q.size))
        floor = c.ground_z
        lo, hi = sorted((o.x, tx + off_x))
        for (qx, qw, qtop) in obstacles:
            span = qw + o.size
            if abs(tx + off_x - qx) < span:
                floor = max(floor, qtop)
            crosses = lo < qx + span and hi > qx - span
            if crosses and o.z - o.size < qtop + 0.5:
                return ex, qtop + off_b + 1.0
        return tx, max(tz, floor + off_b)

    def _push_stop(self, s: ObservableState, o, dirn: float) -> float:
        """Effector x at which a push of object o in direction dirn (+-1)
        stops: when o, and anything at its height between it and the
        face, would be packed against the wall (or the pedestal face, for
        a low object) — the engine resolves walls before the effector and
        object pairs, so pushing on would sink them into the static."""
        c = self.c
        face = c.wall_x_hi if dirn > 0 else c.wall_x_lo
        ped_top = c.ground_z + c.ped_height
        if s.ped_x is not None and o.z - o.size < ped_top \
                and (s.ped_x - o.x) * dirn > 0:
            pf = s.ped_x - dirn * c.ped_half_w
            if (face - pf) * dirn > 0:
                face = pf
        used = 0.0
        for q in s.objects:
            if q.index != o.index and (q.x - o.x) * dirn > 0 \
                    and (face - q.x) * dirn > 0 \
                    and abs(q.z - o.z) < q.size + o.size:
                used += 2.0 * q.size
        limit = face - dirn * (o.size + used)
        return limit - dirn * (o.size + c.effector_radius)

    def _via_hover(self, s: ObservableState, tx: float, tz: float,
                   hover_z: float, ok_x: float) -> tuple:
        """Reach (tx, tz), first rising to hover_z when the effector is
        low and more than ok_x away horizontally."""
        ex, ez = s.effector_x, s.effector_z
        if abs(ex - tx) > ok_x:
            if ez < hover_z - ARRIVE_U:
                return ex, hover_z
            return tx, max(tz, hover_z)
        return tx, tz

    def _target(self, s: ObservableState, seg: dict) -> tuple:
        c = self.c
        ex, ez = s.effector_x, s.effector_z
        r = c.effector_radius
        kind = seg["kind"]
        if kind == "hold":
            return ex, ez
        if kind == "reach_point":
            return seg["px"], seg["pz"]
        if kind == "reach_dest":
            dx = seg["dest_x"]
            top = c.ground_z + c.ped_height if (
                s.ped_x is not None and dx == s.ped_x) else c.ground_z
            tx = dx + 2.0 * JX_U * seg["jx"]
            tz = top + self._hang(s) + 1.0 + JZ_U * seg["jz"]
            if abs(ex - tx) <= ARRIVE_U and abs(ez - tz) <= ARRIVE_U:
                seg["arrived"] = True
            return tx, tz
        o = s.objects[seg["obj"]]
        if kind == "reach_side":
            side = seg["side"]
            low = o.z - 1.0 + JZ_U * seg["jz"]
            sx = o.x + side * (o.size + r + 0.5)
            hover = o.z + o.size + r + HOVER_CLEAR
            push_x = o.x - side * (o.size + PUSH_REACH)
            stop_x = self._push_stop(s, o, -side)
            if (push_x - stop_x) * -side > 0:
                push_x = stop_x
            if seg["pushing"]:
                return push_x, low
            right_side = (ex - o.x) * side >= o.size + r - 0.5
            if not right_side:
                if ez < hover - ARRIVE_U:
                    return ex, hover
                return sx, hover
            if abs(ex - sx) <= 2.0 * ARRIVE_U and ez <= o.z + o.size:
                # beside it, below its top: push (still descending to low)
                seg["pushing"] = True
                return push_x, low
            return sx, low
        top = o.z + o.size
        if kind == "grab":
            tx = o.x + JX_U * seg["jx"] * 0.5
            tz = top + r - GRAB_PRESS
            hover = top + r + HOVER_CLEAR
            if abs(ex - tx) <= ARRIVE_U and ez - (top + r) <= ARRIVE_U:
                seg["arrived"] = True
            return self._via_hover(s, tx, tz, hover, 1.0)
        # stack: the held assembly's bottom onto the other object's top
        hang = self._hang(s)
        tx = o.x
        tz = top + hang + 0.25
        hover = top + hang + HOVER_CLEAR
        if abs(ex - tx) <= ARRIVE_U and abs(ez - tz) <= ARRIVE_U:
            seg["arrived"] = True
        return self._via_hover(s, tx, tz, hover, 1.0)

    def _grip(self, s: ObservableState, seg: dict) -> float:
        kind = seg["kind"]
        if kind == "grab":
            closed = seg["arrived"] or seg["step"] >= seg["length"] // 2
            return 1.0 if closed else 0.0
        if kind == KIND_STACK:
            if seg["arrived"] and seg["stack_release"]:
                seg["released"] = True
            return 0.0 if seg.get("released") else 1.0
        g = seg["grip"]
        if seg["switch"] is not None and seg["step"] >= seg["switch"]:
            g = 1.0 - g
        if seg.get("dest_release") and seg["arrived"]:
            g = 0.0
        return g

    # -- act -----------------------------------------------------------

    def act(self, s: ObservableState) -> tuple:
        c = self.c
        if self.seg is None or self.seg["step"] >= self.seg["length"]:
            self.seg = self._new_segment(s)
        seg = self.seg
        tx, tz = self._target(s, seg)
        grip = self._grip(s, seg)
        # the engine latches at the START of a closed-grip step, so guard
        # the step that latches as well as every carrying step
        if grip > 0.5 and (s.latched > 0.5 or _gap(
                s.objects[self._held(s)], s.effector_x, s.effector_z,
                c.effector_radius) <= c.latch_gap):
            tx, tz = self._safe_carry(s, tx, tz)
        tx = min(max(tx, c.eff_x_lo), c.eff_x_hi)
        tz = min(max(tz, c.eff_z_lo), c.eff_z_hi)
        a = np.array([(tx - s.effector_x) / c.max_step,
                      (tz - s.effector_z) / c.max_step], dtype=np.float64)
        m = float(np.max(np.abs(a)))
        if m > seg["speed"]:
            a *= seg["speed"] / m
        seg["step"] += 1
        out = np.array([a[0], a[1], grip], dtype=np.float32)
        out[0] = float(np.clip(out[0], -1.0, 1.0))
        out[1] = float(np.clip(out[1], -1.0, 1.0))
        return out, PHASE_NONE, 255
