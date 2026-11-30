"""GROUNDING: an instruction in words -> (object colour, destination), one or
two clauses. Phrasings, their resolution in a frame, what is allowed, and the
sample generators.

STACK LEGALITY (`legality`). Clauses are checked in prompt order; the first
failure gives the trace step and the answer `cannot`:
  the base is the target itself      `<colour> twice .`
  the base is a ball                 `<base colour> is a ball .`
  two clauses not of the one allowed form "A on a tile or the pedestal,
  then B on A"                       `<base colour> not first .`
`none` (a named thing is not in the scene) takes precedence over `cannot`."""

from toy_wm.lang.facts import Facts, PEDESTAL, is_stack_dest
from toy_wm.lang.tasks.common import (CANNOT, CANON_SHAPE, HELDOUT_COMBOS,
                                      HELDOUT_STACK_COMBOS, INVALID_PERMILLE,
                                      MAX_CLAUSES, MAX_TRIES, NONE,
                                      OBJ_COLOURS, OBJ_KIND_OF_DEST, PREPS,
                                      SHAPE_WORDS, Sample, THEN, TILE_COLOURS,
                                      TRAIN_COMBOS, TRAIN_STACK_COMBOS, VERBS,
                                      _pick, enumeration, pair_heldout, ux)


def obj_phrasings(kind: str) -> list:
    if kind == "colour":
        return [("the", c, "one") for c in OBJ_COLOURS]
    if kind == "colour_shape":
        return [("the", c, s) for c in OBJ_COLOURS for s in SHAPE_WORDS]
    if kind == "shape":
        return [("the", s) for s in SHAPE_WORDS]
    if kind == "position":
        return ([("the", "left", "one"), ("the", "right", "one")]
                + [("the", m, s) for m in ("leftmost", "rightmost")
                   for s in SHAPE_WORDS])
    raise ValueError(f"unknown object-reference kind {kind!r}")


def dest_phrasings(kind: str) -> list:
    if kind in OBJ_KIND_OF_DEST:
        return obj_phrasings(OBJ_KIND_OF_DEST[kind])
    if kind == "colour":
        return [("the", c, "tile") for c in TILE_COLOURS]
    if kind == "pedestal":
        return [("the", "pedestal")]
    if kind == "position":
        return [("the", w, "tile")
                for w in ("left", "right", "leftmost", "rightmost")]
    if kind == "ped_relative":
        return [("the", "tile", "nearest", "the", "pedestal"),
                ("the", "tile", "farthest", "from", "the", "pedestal")]
    raise ValueError(f"unknown destination-reference kind {kind!r}")


def _extreme(items, key, side: str):
    """The unique item minimising (left) / maximising (right) key; None if
    empty or the extreme is tied."""
    if not items:
        return None
    ks = sorted(items, key=key, reverse=(side == "right"))
    if len(ks) > 1 and key(ks[0]) == key(ks[1]):
        return None
    return ks[0]


def resolve_obj(facts: Facts, kind: str, phrase: tuple):
    """Object colour the phrase picks out in this frame, or None."""
    objs = facts.objects
    if kind == "colour":
        m = [o for o in objs if o.colour == phrase[1]]
    elif kind == "colour_shape":
        m = [o for o in objs if o.colour == phrase[1]
             and o.shape == CANON_SHAPE[phrase[2]]]
    elif kind == "shape":
        m = [o for o in objs if o.shape == CANON_SHAPE[phrase[1]]]
    elif kind == "position":
        side = {"left": "left", "leftmost": "left", "right": "right",
                "rightmost": "right"}[phrase[1]]
        pool = list(objs) if phrase[2] == "one" else [
            o for o in objs if o.shape == CANON_SHAPE[phrase[2]]]
        e = _extreme(pool, lambda o: ux(o.x), side)
        m = [e] if e is not None else []
    else:
        raise ValueError(f"unknown object-reference kind {kind!r}")
    return m[0].colour if len(m) == 1 else None


def resolve_dest(facts: Facts, kind: str, phrase: tuple):
    """Destination word ('pedestal', a tile colour, or an object colour
    for an object destination kind) or None."""
    if kind in OBJ_KIND_OF_DEST:
        return resolve_obj(facts, OBJ_KIND_OF_DEST[kind], phrase)
    tiles = facts.tiles
    if kind == "colour":
        m = [t for t in tiles if t.colour == phrase[1]]
        return m[0].colour if len(m) == 1 else None
    if kind == "pedestal":
        return PEDESTAL
    if kind == "position":
        side = "left" if phrase[1] in ("left", "leftmost") else "right"
        e = _extreme(list(tiles), lambda t: ux(t.x), side)
    elif kind == "ped_relative":
        p = ux(facts.ped_x)
        side = "left" if phrase[2] == "nearest" else "right"
        e = _extreme(list(tiles), lambda t: abs(ux(t.x) - p), side)
    else:
        raise ValueError(f"unknown destination-reference kind {kind!r}")
    return e.colour if e is not None else None


class Unphraseable(ValueError):
    """No clause of the requested split picks out the requested pair in
    this frame (e.g. a pedestal destination under the held-out
    combinations, none of which has a pedestal reference kind)."""


def _split_combos(split: str) -> tuple:
    if split == "train":
        return TRAIN_COMBOS
    if split == "heldout_refs":
        return HELDOUT_COMBOS
    raise ValueError(f"unknown split {split!r}")


def _split_stack_combos(split: str) -> tuple:
    if split == "train":
        return TRAIN_STACK_COMBOS
    if split == "heldout_refs":
        return HELDOUT_STACK_COMBOS
    raise ValueError(f"unknown split {split!r}")


def is_stack_clause(clause: tuple) -> bool:
    return clause[4] in OBJ_KIND_OF_DEST


def phrase_for_pair(facts: Facts, rng, split: str, pair: tuple) -> tuple:
    """A clause (verb, obj_kind, ophrase, prep, dest_kind, dphrase) of the
    split's reference combinations that resolves, in this frame, to exactly
    `pair` = (object colour, destination word): a uniform draw over the
    feasible (combo, object phrasing, destination phrasing), then verb,
    prep. A destination word that is an object colour (a stack pair, the
    same object twice included) draws from the split's stack combinations.
    Raises Unphraseable when no combination of the split can refer to the
    pair here."""
    oc, dw = pair
    combos = (_split_stack_combos(split) if is_stack_dest(dw)
              else _split_combos(split))
    possible = []
    for ok, dk in combos:
        ov = [p for p in obj_phrasings(ok) if resolve_obj(facts, ok, p) == oc]
        dv = [p for p in dest_phrasings(dk)
              if resolve_dest(facts, dk, p) == dw]
        if ov and dv:
            possible.append((ok, dk, ov, dv))
    if not possible:
        raise Unphraseable(f"no {split} reference picks out {pair}")
    ok, dk, ov, dv = _pick(rng, possible)
    op, dp = _pick(rng, ov), _pick(rng, dv)
    verb, prep = _pick(rng, VERBS), _pick(rng, PREPS)
    return (verb, ok, op, prep, dk, dp)


def invalid_clause(facts: Facts, rng, split: str) -> tuple:
    """A place clause of the split's combinations that does NOT pick out
    one object and one destination here (absent colour, wrong shape for
    the colour, a shape held by both or no object, a tied or empty
    position reference)."""
    return _invalid_clause(facts, rng, _split_combos(split))


def invalid_stack_clause(facts: Facts, rng, split: str) -> tuple:
    """invalid_clause over the split's stack combinations (one of the two
    object phrases does not pick out one object)."""
    return _invalid_clause(facts, rng, _split_stack_combos(split))


def _invalid_clause(facts: Facts, rng, combos: tuple) -> tuple:
    for _ in range(MAX_TRIES):
        ok, dk = _pick(rng, combos)
        ov, oi, dv, di = [], [], [], []
        for p in obj_phrasings(ok):
            (ov if resolve_obj(facts, ok, p) else oi).append(p)
        for p in dest_phrasings(dk):
            (dv if resolve_dest(facts, dk, p) else di).append(p)
        sides = [s for s, opts in (("obj", oi), ("dest", di)) if opts]
        if not sides:
            continue
        side = _pick(rng, sides)
        op = _pick(rng, oi) if side == "obj" else _pick(rng, ov or oi)
        dp = _pick(rng, di) if side == "dest" else _pick(rng, dv or di)
        verb, prep = _pick(rng, VERBS), _pick(rng, PREPS)
        return (verb, ok, op, prep, dk, dp)
    raise Unphraseable("no invalid clause after MAX_TRIES draws")


def clause_words(clause: tuple) -> tuple:
    verb, _ok, op, prep, _dk, dp = clause
    return (verb,) + tuple(op) + (prep,) + tuple(dp)


def clauses_prompt(clauses) -> tuple:
    """Clause words joined by `then`, in order."""
    out = []
    for k, cl in enumerate(clauses):
        if k:
            out.append(THEN)
        out += clause_words(cl)
    return tuple(out)


def pairs_answer(pairs) -> tuple:
    """Grounding answer words: `<colour> <dest>` [`then <colour> <dest>`]."""
    out = []
    for k, (oc, dw) in enumerate(pairs):
        if k:
            out.append(THEN)
        out += [oc, dw]
    return tuple(out)


def legality(facts: Facts, pairs) -> tuple:
    """STACK LEGALITY (module docstring) of resolved pairs whose colours
    are all present: (reason step words, reason) of the first failing
    stack clause, or (None, None) when allowed."""
    pairs = [tuple(p) for p in pairs]
    shape = {o.colour: o.shape for o in facts.objects}
    for k, (oc, dw) in enumerate(pairs):
        if not is_stack_dest(dw):
            continue
        if dw == oc:
            return [oc, "twice", "."], "twice"
        if shape[dw] != "block":
            return [dw, "is", "a", "ball", "."], "ball"
        if len(pairs) == 2 and (k == 0 or pairs[0][0] != dw):
            return [dw, "not", "first", "."], "order"
    return None, None


def grounding_from_clauses(facts: Facts, clauses) -> Sample:
    """The deterministic part of a grounding sample: every clause's
    resolution steps (module docstring); `none` if any clause fails to
    resolve; else `cannot` with legality's reason step if a stack clause
    is not allowed. Two place clauses that resolve to a shared object or
    destination are answered as resolved (the generator never emits
    them)."""
    clauses = tuple(clauses)
    if not 1 <= len(clauses) <= MAX_CLAUSES:
        raise ValueError(f"grounding takes 1..{MAX_CLAUSES} clauses, got "
                         f"{len(clauses)}")
    trace = enumeration(facts)
    pairs, resolved = [], True
    for _verb, ok, op, _prep, dk, dp in clauses:
        oc = resolve_obj(facts, ok, op)
        dw = resolve_dest(facts, dk, dp)
        trace += list(op) + ["is", oc if oc else NONE, "."]
        if dk != "pedestal":
            trace += list(dp) + ["is", dw if dw else NONE, "."]
        if oc is None or dw is None:
            resolved = False
        else:
            pairs.append((oc, dw))
    reason = None
    if not resolved:
        gold, answer = "none", (NONE,)
    else:
        step, reason = legality(facts, pairs)
        if reason is not None:
            trace += step
            gold, answer = "cannot", (CANNOT,)
        else:
            gold, answer = "pairs", pairs_answer(pairs)
    valid = gold == "pairs"
    combos = [(cl[1], cl[4]) for cl in clauses]
    return Sample(
        kind="grounding", prompt=clauses_prompt(clauses), trace=tuple(trace),
        answer=answer,
        meta={"n_clauses": len(clauses),
              "combos": [f"{o}+{d}" for o, d in combos],
              "combo_heldout": any(cb in HELDOUT_COMBOS
                                   or cb in HELDOUT_STACK_COMBOS
                                   for cb in combos),
              "valid": valid,
              "stack": any(is_stack_clause(cl) for cl in clauses),
              "gold": gold, "refusal": reason,
              "pairs": [list(p) for p in pairs] if valid else [],
              "pair_heldout": valid and any(pair_heldout(*p)
                                            for p in pairs)})


def frame_cells(facts: Facts) -> list:
    """Ordered two-clause pair cells of a frame: distinct objects and
    distinct destinations (12)."""
    dests = [t.colour for t in facts.tiles] + [PEDESTAL]
    pairs = [(o.colour, d) for o in facts.objects for d in dests]
    return [(a, b) for a in pairs for b in pairs
            if a[0] != b[0] and a[1] != b[1]]


def stack_pairs(facts: Facts) -> list:
    """Allowed single stack pairs of a frame: (target colour, base colour),
    the base a block, the target the other object."""
    return [(t.colour, b.colour) for t in facts.objects
            for b in facts.objects if t is not b and b.shape == "block"]


def stack_cells(facts: Facts) -> list:
    """The allowed two-clause form "A on a tile or the pedestal, then B on
    A" (A a block): ((A, dest), (B, A)) cells of a frame."""
    dests = [t.colour for t in facts.tiles] + [PEDESTAL]
    return [((a, d), (b, a)) for b, a in stack_pairs(facts) for d in dests]


def order_refusal_cells(facts: Facts) -> list:
    """Two-clause cells with at least one allowed single stack pair that
    are not of the allowed form (legality's `order` reason): a stack
    first, or a second stack clause whose base is not the first clause's
    object."""
    dests = [t.colour for t in facts.tiles] + [PEDESTAL]
    place = [(o.colour, d) for o in facts.objects for d in dests]
    stack = stack_pairs(facts)
    legal = set(stack_cells(facts))
    allp = place + stack
    return [(a, b) for a in allp for b in allp
            if a != b and (a in stack or b in stack) and (a, b) not in legal]


def refusal_pairs(facts: Facts) -> dict:
    """Single stack pairs that are refused, by reason: `twice` (an object
    on itself) and `ball` (the base is a ball; only when the frame has
    one)."""
    out = {"twice": [(o.colour, o.colour) for o in facts.objects]}
    ball = [(t.colour, b.colour) for t in facts.objects
            for b in facts.objects if t is not b and b.shape == "ball"]
    if ball:
        out["ball"] = ball
    return out


def gen_grounding(facts: Facts, rng, split: str, two_permille: int,
                  stack_permille: int, refusal_permille: int) -> Sample:
    """split 'train' draws only TRAIN_COMBOS (TRAIN_STACK_COMBOS for stack
    clauses); 'heldout_refs' only the held-out ones (per clause).
    stack_permille / 1000 of samples involve a stack clause
    (gen_stack_grounding; with stack_permille 0 no draw is spent on it, so
    the place samples do not depend on it). Place samples:
    two_permille / 1000 have two clauses (a uniform cell of frame_cells,
    distinct objects and destinations). INVALID_PERMILLE of samples are
    invalid by construction (one clause, chosen uniformly, does not
    resolve)."""
    if stack_permille and rng.randbelow(1000) < stack_permille:
        return gen_stack_grounding(facts, rng, split, two_permille,
                                   refusal_permille)
    combos = _split_combos(split)
    want_invalid = rng.randbelow(1000) < INVALID_PERMILLE
    two = rng.randbelow(1000) < two_permille
    for _ in range(MAX_TRIES):
        if two:
            cell = _pick(rng, frame_cells(facts))
            bad = rng.randbelow(2) if want_invalid else -1
            try:
                clauses = [invalid_clause(facts, rng, split) if k == bad
                           else phrase_for_pair(facts, rng, split, pr)
                           for k, pr in enumerate(cell)]
            except Unphraseable:
                continue
            return grounding_from_clauses(facts, clauses)
        ok, dk = _pick(rng, combos)
        ov, oi, dv, di = [], [], [], []
        for p in obj_phrasings(ok):
            (ov if resolve_obj(facts, ok, p) else oi).append(p)
        for p in dest_phrasings(dk):
            (dv if resolve_dest(facts, dk, p) else di).append(p)
        if not want_invalid:
            if not ov or not dv:
                continue
            op, dp = _pick(rng, ov), _pick(rng, dv)
        else:
            sides = [s for s, opts in (("obj", oi), ("dest", di)) if opts]
            if not sides:
                continue
            side = _pick(rng, sides)
            op = _pick(rng, oi) if side == "obj" else _pick(rng, ov or oi)
            dp = _pick(rng, di) if side == "dest" else _pick(rng, dv or di)
        verb, prep = _pick(rng, VERBS), _pick(rng, PREPS)
        return grounding_from_clauses(facts, [(verb, ok, op, prep, dk, dp)])
    raise RuntimeError("gen_grounding: no sample after MAX_TRIES draws")


def gen_stack_grounding(facts: Facts, rng, split: str, two_permille: int,
                        refusal_permille: int) -> Sample:
    """A grounding sample with a stack clause. INVALID_PERMILLE: one
    clause does not resolve (`none`); else refusal_permille / 1000 are
    refused (`cannot`); else allowed. two_permille / 1000 have two
    clauses: allowed = a stack_cells cell, refused = an
    order_refusal_cells cell; one clause: allowed = a stack_pairs pair,
    refused = a refusal_pairs pair (reason uniform among those the frame
    has, then the pair uniform). A frame without a block has no allowed
    stack: its samples are one-clause and refused (unless invalid)."""
    want_invalid = rng.randbelow(1000) < INVALID_PERMILLE
    want_refusal = not want_invalid and \
        rng.randbelow(1000) < refusal_permille
    two = rng.randbelow(1000) < two_permille
    if not stack_pairs(facts):
        two, want_refusal = False, not want_invalid
    for _ in range(MAX_TRIES):
        try:
            if two:
                cell = _pick(rng, order_refusal_cells(facts) if want_refusal
                             else stack_cells(facts))
                bad = rng.randbelow(2) if want_invalid else -1
                clauses = []
                for k, pr in enumerate(cell):
                    if k != bad:
                        clauses.append(phrase_for_pair(facts, rng, split, pr))
                    elif is_stack_dest(pr[1]):
                        clauses.append(invalid_stack_clause(facts, rng, split))
                    else:
                        clauses.append(invalid_clause(facts, rng, split))
                return grounding_from_clauses(facts, clauses)
            if want_invalid:
                clause = invalid_stack_clause(facts, rng, split)
            elif want_refusal:
                by_reason = refusal_pairs(facts)
                reason = _pick(rng, sorted(by_reason))
                clause = phrase_for_pair(facts, rng, split,
                                         _pick(rng, by_reason[reason]))
            else:
                clause = phrase_for_pair(facts, rng, split,
                                         _pick(rng, stack_pairs(facts)))
            return grounding_from_clauses(facts, [clause])
        except Unphraseable:
            continue
    raise RuntimeError("gen_stack_grounding: no sample after MAX_TRIES "
                       "draws")
