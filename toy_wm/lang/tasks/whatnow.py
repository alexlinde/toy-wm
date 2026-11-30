"""WHAT NOW: a canonical prompt `<colour> on <dest>` [`then <colour> on <dest>`]
-> the first clause not yet delivered, or `done`."""

from toy_wm.world.constants import PhysicsConstants
from toy_wm.lang.facts import Facts, PEDESTAL, delivered, is_stack_dest
from toy_wm.lang.tasks.common import (CANNOT, DONE, MAX_CLAUSES, NONE,
                                      OBJ_COLOURS, Sample, THEN, TILE_COLOURS,
                                      _pick, enumeration, pair_heldout)
from toy_wm.lang.tasks.grounding import legality


# outcome classes: the first clause is not done / the first is done and the
# second is not / every clause is done / a named colour is absent
WHATNOW_OUTCOMES = ("clause1", "clause2", "done", "none")


def canonical_prompt(pairs) -> tuple:
    """The fixed instruction template: `<colour> on <dest>` [`then
    <colour> on <dest>`]."""
    out = []
    for k, (oc, dw) in enumerate(pairs):
        if k:
            out.append(THEN)
        out += [oc, "on", dw]
    return tuple(out)


def whatnow_from_pairs(c: PhysicsConstants, facts: Facts, pairs) -> Sample:
    """What now on a canonical prompt (module docstring): `none` iff a
    named colour is not in this frame (the trace names the first absent
    one); else `cannot` if a stack clause is not allowed (legality); else
    the first clause whose `delivered` is false, or `done`."""
    pairs = tuple(tuple(p) for p in pairs)
    if not 1 <= len(pairs) <= MAX_CLAUSES:
        raise ValueError(f"what now takes 1..{MAX_CLAUSES} clauses, got "
                         f"{len(pairs)}")
    trace = enumeration(facts)
    objs = {o.colour: o for o in facts.objects}
    tiles = {t.colour for t in facts.tiles}
    absent = None
    for oc, dw in pairs:
        for w in (oc, dw):
            if absent is None and w != PEDESTAL and w not in objs \
                    and w not in tiles:
                absent = w
    first = None
    step, reason = (None, None) if absent is not None else \
        legality(facts, pairs)
    if absent is not None:
        trace += [absent, "is", NONE, "."]
        answer, outcome = (NONE,), "none"
    elif reason is not None:
        trace += step
        answer, outcome = (CANNOT,), "cannot"
    else:
        for k, (oc, dw) in enumerate(pairs):
            d = delivered(c, facts, objs[oc], dw)
            trace += [oc, "on", dw, "is"] + ([] if d else ["not"]) + [
                DONE, "."]
            if not d:
                first = k
                break
        answer = pairs[first] if first is not None else (DONE,)
        outcome = WHATNOW_OUTCOMES[first] if first is not None else "done"
    return Sample(
        kind="whatnow", prompt=canonical_prompt(pairs), trace=tuple(trace),
        answer=tuple(answer),
        meta={"n_clauses": len(pairs), "outcome": outcome,
              "stack": any(is_stack_dest(p[1]) for p in pairs),
              "pairs": [list(p) for p in pairs],
              "pair_heldout": any(
                  p[0] in OBJ_COLOURS and (p[1] == PEDESTAL
                                           or p[1] in TILE_COLOURS)
                  and pair_heldout(*p) for p in pairs)})


def gen_whatnow(c: PhysicsConstants, facts: Facts, rng, targets,
                bad_clause: int) -> Sample:
    """A canonical what-now sample on `targets` (1 or 2 (object colour,
    destination word) pairs, in order); bad_clause = -1, or the index of
    the clause whose object colour or tile colour (a place clause; for a
    stack clause its target or base colour: uniform among the colours of
    that kind absent from this frame) is replaced so that the answer is
    `none`. Which targets to ask about (and so the outcome class) is the
    caller's draw: data.py stratifies over the corpus."""
    targets = [tuple(t) for t in targets]
    if not 1 <= len(targets) <= MAX_CLAUSES:
        raise ValueError(f"bad what-now targets {targets!r}")
    if bad_clause != -1:
        if not 0 <= bad_clause < len(targets):
            raise ValueError(f"bad_clause {bad_clause} for {len(targets)} "
                             "clauses")
        oc, dw = targets[bad_clause]
        present_o = {o.colour for o in facts.objects}
        present_t = {t.colour for t in facts.tiles}
        swaps = [(x, dw) for x in OBJ_COLOURS if x not in present_o]
        if is_stack_dest(dw):
            swaps += [(oc, x) for x in OBJ_COLOURS if x not in present_o]
        else:
            swaps += [(oc, x) for x in TILE_COLOURS if x not in present_t]
        targets[bad_clause] = _pick(rng, swaps)
    return whatnow_from_pairs(c, facts, targets)
