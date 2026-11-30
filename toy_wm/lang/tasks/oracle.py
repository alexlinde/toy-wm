"""Answers worked out from the words by the rules themselves: the reference
the tests compare with, and `--lang-ckpt oracle` of toy_wm.lang.system."""

from toy_wm.world.constants import PhysicsConstants
from toy_wm.lang.facts import Facts, PEDESTAL
from toy_wm.lang.tasks.common import (ALL_DEST_KINDS, MAX_CLAUSES, NONE,
                                      OBJ_COLOURS, OBJ_REF_KINDS, PREPS,
                                      Sample, THEN, TILE_COLOURS, VERBS)
from toy_wm.lang.tasks.grounding import (dest_phrasings,
                                         grounding_from_clauses,
                                         obj_phrasings)
from toy_wm.lang.tasks.done import done_sample
from toy_wm.lang.tasks.whatnow import whatnow_from_pairs


def parse_clause(words) -> tuple:
    """Inverse of clause_words over the closed phrasings: -> (verb,
    obj_kind, ophrase, prep, dest_kind, dphrase); None if the words are not
    a clause this generator can emit. ORACLE-SIDE ONLY: the loop never
    parses the user's words."""
    words = tuple(words)
    if len(words) < 4 or words[0] not in VERBS:
        return None
    for i in range(2, len(words) - 1):
        if words[i] not in PREPS:
            continue
        op, dp = words[1:i], words[i + 1:]
        ok = next((k for k in OBJ_REF_KINDS if op in obj_phrasings(k)), None)
        dk = next((k for k in ALL_DEST_KINDS if dp in dest_phrasings(k)),
                  None)
        if ok is not None and dk is not None:
            return (words[0], ok, op, words[i], dk, dp)
    return None


def _split_then(words) -> list:
    parts, cur = [], []
    for w in words:
        if w == THEN:
            parts.append(cur)
            cur = []
        else:
            cur.append(w)
    parts.append(cur)
    return parts


def parse_clauses(words) -> list:
    """Clauses of a `then`-joined prompt; None if any part does not parse."""
    out = [parse_clause(p) for p in _split_then(words)]
    if not 1 <= len(out) <= MAX_CLAUSES or any(cl is None for cl in out):
        return None
    return out


def parse_canonical(words) -> list:
    """Pairs of a canonical what-now prompt; None if it is not one."""
    out = []
    for p in _split_then(words):
        if len(p) != 3 or p[1] != "on" or p[0] not in OBJ_COLOURS or not (
                p[2] == PEDESTAL or p[2] in TILE_COLOURS
                or p[2] in OBJ_COLOURS):
            return None
        out.append((p[0], p[2]))
    return out if 1 <= len(out) <= MAX_CLAUSES else None


def oracle_grounding(facts: Facts, words) -> Sample:
    """The grounding sample a perfect System 2 would produce for these
    words in this frame; words that do not parse answer `none`."""
    clauses = parse_clauses(words)
    if clauses is None:
        return Sample(kind="grounding", prompt=tuple(words), trace=None,
                      answer=(NONE,), meta={"parsed": False})
    return grounding_from_clauses(facts, clauses)


def oracle_whatnow(c: PhysicsConstants, facts: Facts, words) -> Sample:
    """What now for a canonical prompt in this frame; anything else
    answers `none`."""
    pairs = parse_canonical(words)
    if pairs is None:
        return Sample(kind="whatnow", prompt=tuple(words), trace=None,
                      answer=(NONE,), meta={"parsed": False})
    return whatnow_from_pairs(c, facts, pairs)


def oracle_done(c: PhysicsConstants, facts: Facts, words) -> Sample:
    """The done answer (finished) for `is <colour> on <destination>` in
    this frame (the destination may be an object colour); an absent
    object or destination answers `no`."""
    words = tuple(words)
    if len(words) != 4 or words[0] != "is" or words[2] != "on":
        raise ValueError(f"not a done prompt: {words}")
    colour, dest = words[1], words[3]
    slot = next((o.slot for o in facts.objects if o.colour == colour), None)
    present = dest == PEDESTAL or any(t.colour == dest for t in facts.tiles) \
        or any(o.colour == dest for o in facts.objects)
    if slot is None or not present:
        return Sample(kind="done", prompt=words, trace=None, answer=("no",),
                      meta={"present": False})
    return done_sample(c, facts, slot, dest)
