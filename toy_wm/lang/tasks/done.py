"""DONE: `is <colour> on <destination>` -> yes / no, without a trace. The label
is facts.finished: delivered, and the effector at least CLEAR_GAP clear of the
object."""

from toy_wm.world.constants import PhysicsConstants
from toy_wm.lang.facts import (Facts, PEDESTAL, clearance, delivered,
                               distance, finished, is_stack_dest)
from toy_wm.lang.tasks.common import Sample, _pick, pair_heldout


# evaluation strata of done frames; u
CONTACT_CLASSES = ("clear", "contact", "not_delivered")
DONE_BANDS = ("le3_rest", "le3_other", "3-3.5", "3.5-5", "5-6.5", "6.5-7",
              "gt7")


def done_band(dist: float, label: bool) -> str:
    """Evaluation band of a done candidate. Within 3 u, 'le3_rest' is the
    resting-and-released case (= delivered, since 3 < tol_success)."""
    if dist <= 3.0:
        return "le3_rest" if label else "le3_other"
    if dist <= 3.5:
        return "3-3.5"
    if dist <= 5.0:
        return "3.5-5"
    if dist <= 6.5:
        return "5-6.5"
    if dist <= 7.0:
        return "6.5-7"
    return "gt7"


def contact_class(c: PhysicsConstants, facts: Facts, o, dest: str) -> str:
    """Second done stratum: clear (delivered, effector >= CLEAR_GAP away:
    label yes) / contact (delivered, effector within the gap: label no) /
    not_delivered (label no)."""
    if not delivered(c, facts, o, dest):
        return "not_delivered"
    return "clear" if finished(c, facts, o, dest) else "contact"


def done_dests(facts: Facts, o) -> tuple:
    """The four destination words asked of object o, in done-code order:
    tile_a, tile_b, the pedestal, the other object (a stack clause)."""
    other = facts.objects[1 - o.slot].colour
    return tuple(t.colour for t in facts.tiles) + (PEDESTAL, other)


def done_candidates(c: PhysicsConstants, facts: Facts) -> list:
    """All eight (object slot, destination word, distance, finished,
    delivered) of a frame: both objects x (two tile colours, pedestal,
    the other object)."""
    out = []
    for o in facts.objects:
        for dest in done_dests(facts, o):
            out.append((o.slot, dest, distance(facts, o, dest),
                        finished(c, facts, o, dest),
                        delivered(c, facts, o, dest)))
    return out


def done_sample(c: PhysicsConstants, facts: Facts, obj_slot: int,
                dest: str) -> Sample:
    """`is <colour> on <dest>` -> yes iff finished (delivered and let go
    of); dest may be the other object's colour (a stack clause)."""
    o = facts.objects[obj_slot]
    d = distance(facts, o, dest)
    label = finished(c, facts, o, dest)
    return Sample(kind="done", prompt=("is", o.colour, "on", dest),
                  trace=None, answer=("yes" if label else "no",),
                  meta={"obj": o.colour, "dest": dest, "distance": d,
                        "label": label, "band": done_band(d, label),
                        "contact": contact_class(c, facts, o, dest),
                        "clearance": clearance(c, facts, o),
                        "held": o.held, "resting_on": o.resting_on,
                        "stack": is_stack_dest(dest),
                        "pair_heldout": pair_heldout(o.colour, dest)})


def gen_done(c: PhysicsConstants, facts: Facts, rng) -> Sample:
    """Uniform over the frame's eight candidates (data.py stratifies by
    label, distance and contact over the corpus with done_candidates)."""
    slot, dest = _pick(rng, done_candidates(c, facts))[:2]
    return done_sample(c, facts, slot, dest)
