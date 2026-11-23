"""Sample generators for System 2 (R8 amendments #9, #11; stacking and two
more question types, R9 amendment #44): GROUNDING (with a trace), DONE (no
trace), QUESTIONS (with a trace) and WHAT NOW (with a trace; one or two
instruction clauses joined by `then`).

Each generator is a pure function of (constants, facts, an in-repo PCG32
SceneRandom) and returns a Sample: prompt words, trace words or None,
answer words (<= 5), a kind and metadata for stratified evaluation. Every
draw is an integer draw (randbelow), so a (seed path, facts) pair always
gives the same sample.

Positions are whole units: ux(x) = floor(x + 0.5), clipped to 0..63.
Every position-dependent resolution (left / right / leftmost / rightmost,
nearest / farthest, which is left) compares ux values, so traces state
everything the answer depends on; a tie in ux is unresolvable (`none`).

TRACE GRAMMAR (traced tasks):
  enumeration = objects left to right, then tiles left to right, then the
  pedestal; ties in ux break by colour name:
    <colour> <block|ball> at <n> .   (per object)
    <colour> tile at <n> .           (per tile)
    pedestal at <n> .
  then:
    grounding  one or two clauses joined by `then`; per clause, in order:
                 <object phrase> is <colour|none> .
                 <destination phrase> is <dest colour|none> .  (not for
                 `the pedestal`, which needs no resolution)
               (a phrase is copied verbatim from the prompt). A
               destination is a tile, the pedestal, or an OBJECT (a stack
               clause: "on the green block"; its resolution is the base
               object's colour). Answer `<colour> <dest>` [`then <colour>
               <dest>`], `none` if any clause does not resolve; else, if a
               stack clause is not allowed (legality, below), one reason
               step and the answer `cannot`.
    questions  one step per type, see question_sample.
    what now   canonical prompt `<colour> on <dest>` [`then <colour> on
               <dest>`] (dest = a tile colour, `pedestal` or an object
               colour; built by the loop from the grounding answer). If a
               named colour is not in the frame: `<colour> is none .` (the
               first absent one, in prompt order) and answer `none`; else
               a not-allowed stack clause gives its reason step and
               `cannot` (never generated: the loop only asks grounded,
               allowed prompts); else per clause, up to and including the
               first not-delivered one:
                 <colour> on <dest> is done .  |  ... is not done .
               Answer: that clause's `<colour> <dest>`, or `done`.
  done has no trace; its label is facts.finished (delivered and the
  effector at least CLEAR_GAP clear of the object), a stack clause
  included (`is <colour> on <object colour>`).

STACK LEGALITY (amendment #44; `legality`). Clauses are checked in prompt
order, the first failure gives the step and the answer `cannot`:
  the base is the target itself      `<colour> twice .`
  the base is a ball                 `<base colour> is a ball .`
  two clauses not of the one allowed form "A on a tile or the pedestal,
  then B on A"                       `<base colour> not first .`
`none` (a named thing is not in the scene) takes precedence over `cannot`.
"""

import math
from dataclasses import dataclass

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.scenes4 import (DEST_PED, NEVER_TRAINED, OBJ_COLOR_NAMES,
                                  TILE_COLOR_NAMES)
from toy_wm.lang.facts import (AIR, FLOOR, PEDESTAL, Facts, clearance,
                               delivered, distance, finished, is_stack_dest,
                               obj_by_colour)

OBJ_COLOURS = OBJ_COLOR_NAMES                    # red green blue pink
TILE_COLOURS = TILE_COLOR_NAMES                  # yellow magenta cyan brown
ALL_COLOURS = OBJ_COLOURS + TILE_COLOURS
SHAPE_WORDS = ("block", "cube", "ball")          # cube = block
SHAPE_PLURALS = {"block": "blocks", "cube": "cubes", "ball": "balls"}
CANON_SHAPE = {"block": "block", "cube": "block", "ball": "ball"}
VERBS = ("put", "move", "place", "push")
PREPS = ("on", "onto", "to")
MAX_UX = 63
MAX_ANSWER_WORDS = 5             # <colour> <dest> then <colour> <dest>

KINDS = ("grounding", "done", "question", "whatnow")

# ---- grounding ------------------------------------------------------------
OBJ_REF_KINDS = ("colour", "colour_shape", "shape", "position")
# destination reference kinds of a tile / the pedestal (a PLACE clause)
DEST_REF_KINDS = ("colour", "pedestal", "position", "ped_relative")
# destination reference kinds that name an object (a STACK clause,
# amendment #44): the object reference kinds, as destinations
OBJ_DEST_KINDS = ("obj_colour", "obj_colour_shape", "obj_shape",
                  "obj_position")
OBJ_KIND_OF_DEST = dict(zip(OBJ_DEST_KINDS, OBJ_REF_KINDS))
ALL_DEST_KINDS = DEST_REF_KINDS + OBJ_DEST_KINDS
# language hold-out: these (object-ref kind, destination-ref kind)
# combinations never appear in training samples (amendment #9)
HELDOUT_COMBOS = (("shape", "position"), ("position", "ped_relative"),
                  ("colour_shape", "ped_relative"), ("position", "colour"))
TRAIN_COMBOS = tuple((o, d) for o in OBJ_REF_KINDS for d in DEST_REF_KINDS
                     if (o, d) not in HELDOUT_COMBOS)
# the same for stack clauses (amendment #44): 4 of the 16 held out
HELDOUT_STACK_COMBOS = (("shape", "obj_position"), ("position", "obj_colour"),
                        ("colour_shape", "obj_shape"),
                        ("colour", "obj_colour_shape"))
TRAIN_STACK_COMBOS = tuple((o, d) for o in OBJ_REF_KINDS
                           for d in OBJ_DEST_KINDS
                           if (o, d) not in HELDOUT_STACK_COMBOS)
SPLITS = ("train", "heldout_refs")
# share of grounding samples whose words are made not to pick out one
# object and one destination (per mille; brief: ~15%)
INVALID_PERMILLE = 150
NONE = "none"
# the refusal answer: every named thing is present, but the stack asked
# for is not allowed (STACK LEGALITY in the module docstring)
CANNOT = "cannot"
REFUSAL_REASONS = ("twice", "ball", "order")
MAX_TRIES = 200

# ---- questions ------------------------------------------------------------
QTYPES_OLD = ("exist_is", "exist_see", "colour_of_shape", "shape_of_colour",
              "where", "holding", "count", "which_left")
QTYPES_NEW = ("what_on", "is_on")             # amendment #44
QTYPES = QTYPES_OLD + QTYPES_NEW
# question types whose answer depends on what rests on what (data.py may
# ask them on frames where one object rests on the other)
LOCATION_QTYPES = ("where", "what_on", "is_on")
THINGS = ("block", "cube", "ball", "tile")

# ---- what now (amendment #11; canonical prompts) ---------------------------
THEN = "then"
DONE = "done"
# outcome classes: the first clause is not done / the first is done and the
# second is not / every clause is done / a named colour is absent
WHATNOW_OUTCOMES = ("clause1", "clause2", "done", "none")
MAX_CLAUSES = 2

# ---- done strata (evaluation; u) --------------------------------------------
CONTACT_CLASSES = ("clear", "contact", "not_delivered")
DONE_BANDS = ("le3_rest", "le3_other", "3-3.5", "3.5-5", "5-6.5", "6.5-7",
              "gt7")


@dataclass(frozen=True)
class Sample:
    kind: str
    prompt: tuple
    trace: object          # tuple of words | None (no <THINK> content)
    answer: tuple
    meta: dict


def ux(x: float) -> int:
    """Whole-unit position: floor(x + 0.5) clipped to 0..63."""
    return min(MAX_UX, max(0, int(math.floor(x + 0.5))))


def _pick(rng, seq):
    if not seq:
        raise ValueError("pick from empty sequence")
    return seq[rng.randbelow(len(seq))]


def declared_words() -> frozenset:
    """Every word any generator can emit (prompt, trace or answer); the
    vocabulary is built from this set (vocab.Tokenizer.from_words)."""
    w = set(ALL_COLOURS) | set(SHAPE_WORDS) | set(SHAPE_PLURALS.values())
    w |= set(VERBS) | set(PREPS)
    w |= {"the", "a", "one", "tile", "pedestal", "robot", "gripper",
          "floor", "held", "air", "left", "right", "leftmost", "rightmost",
          "nearest", "farthest", "from", "at", "is", "of", "in", ".",
          "yes", "no", "none", "nothing", "two", "there", "can", "you",
          "see", "what", "colour", "shape", "where", "holding", "how",
          "many", "which", "or", "number", "neither", THEN, DONE, "not",
          CANNOT, "twice", "first"}
    w |= {str(n) for n in range(MAX_UX + 1)}
    return frozenset(w)


def pair_heldout(obj_colour: str, dest: str) -> bool:
    """True iff (object colour, destination word) is a never-trained
    policy pairing (scenes4.NEVER_TRAINED). Stack pairings are all trained
    (amendment #44)."""
    if is_stack_dest(dest):
        return False
    o = OBJ_COLOURS.index(obj_colour)
    d = DEST_PED if dest == PEDESTAL else TILE_COLOURS.index(dest)
    return (o, d) in NEVER_TRAINED


# ---- enumeration ------------------------------------------------------------

def enumeration(facts: Facts) -> list:
    out = []
    for o in sorted(facts.objects, key=lambda o: (ux(o.x), o.colour)):
        out += [o.colour, o.shape, "at", str(ux(o.x)), "."]
    for t in sorted(facts.tiles, key=lambda t: (ux(t.x), t.colour)):
        out += [t.colour, "tile", "at", str(ux(t.x)), "."]
    out += ["pedestal", "at", str(ux(facts.ped_x)), "."]
    return out


# ---- grounding: phrasings and resolution ------------------------------------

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
    the place samples are exactly the pre-#44 ones). Place samples:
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


# ---- done -------------------------------------------------------------------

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


# ---- questions ----------------------------------------------------------------

def _has_obj(facts: Facts, colour: str, shape_word: str) -> bool:
    return any(o.colour == colour and o.shape == CANON_SHAPE[shape_word]
               for o in facts.objects)


def _exists(facts: Facts, colour: str, thing: str) -> bool:
    if thing == "tile":
        return any(t.colour == colour for t in facts.tiles)
    return _has_obj(facts, colour, thing)


def _where_state(facts: Facts, o) -> tuple:
    """(trace words, answer words) of where object o is."""
    if o.held:
        return ["held"], ["held"]
    if o.resting_on == PEDESTAL:
        return ["on", "pedestal"], [PEDESTAL]
    if o.resting_on == FLOOR:
        return ["on", "floor"], [FLOOR]
    if o.resting_on == AIR:
        return ["in", "air"], [AIR]
    if is_stack_dest(o.resting_on):
        b = obj_by_colour(facts, o.resting_on)
        return ["on", b.colour, b.shape], [b.colour, b.shape]
    return ["on", o.resting_on, "tile"], [o.resting_on]


def _on_refs() -> list:
    """Every `what is on` / `is ... on` destination reference: (words,
    kind, key): the pedestal, each tile colour, each object colour x shape
    word; key = the resting_on value that is "on" it."""
    out = [(("the", "pedestal"), "pedestal", PEDESTAL)]
    out += [(("the", tc, "tile"), "tile", tc) for tc in TILE_COLOURS]
    out += [(("the", oc, s), "obj", oc) for oc in OBJ_COLOURS
            for s in SHAPE_WORDS]
    return out


def _on_ref_present(facts: Facts, words: tuple, kind: str) -> bool:
    if kind == "pedestal":
        return True
    if kind == "tile":
        return any(t.colour == words[1] for t in facts.tiles)
    return _has_obj(facts, words[1], words[2])


def _subject(facts: Facts, colour: str, shape_word: str):
    m = [o for o in facts.objects if o.colour == colour
         and o.shape == CANON_SHAPE[shape_word]]
    return m[0] if m else None


def _question(qtype: str, prompt: list, step: list, answer: list,
              facts: Facts) -> Sample:
    return Sample(kind="question", prompt=tuple(prompt),
                  trace=tuple(enumeration(facts) + step), answer=tuple(answer),
                  meta={"qtype": qtype})


def question_sample(facts: Facts, rng, qtype: str) -> Sample:
    """One question of type qtype."""
    objs = facts.objects
    if qtype in ("exist_is", "exist_see"):
        combos = [(c, t) for c in ALL_COLOURS for t in THINGS]
        want_yes = rng.randbelow(2) == 1
        pool = [ct for ct in combos if _exists(facts, *ct) == want_yes]
        colour, thing = _pick(rng, pool)
        lead = (["is", "there", "a"] if qtype == "exist_is"
                else ["can", "you", "see", "a"])
        yes = _exists(facts, colour, thing)
        step = (["there", "is", "a", colour, thing, "."] if yes
                else ["there", "is", "no", colour, thing, "."])
        return _question(qtype, lead + [colour, thing], step,
                         ["yes" if yes else "no"], facts)
    if qtype == "colour_of_shape":
        s = _pick(rng, SHAPE_WORDS)
        m = [o for o in objs if o.shape == CANON_SHAPE[s]]
        ans = NONE if not m else (m[0].colour if len(m) == 1 else "two")
        return _question(qtype, ["what", "colour", "is", "the", s],
                         ["the", s, "is", ans, "."], [ans], facts)
    if qtype == "shape_of_colour":
        col = _pick(rng, OBJ_COLOURS)
        m = [o for o in objs if o.colour == col]
        ans = m[0].shape if m else NONE
        return _question(qtype, ["what", "shape", "is", "the", col, "one"],
                         ["the", col, "one", "is", ans, "."], [ans], facts)
    if qtype == "where":
        refs = [(c, n) for c in OBJ_COLOURS for n in SHAPE_WORDS + ("one",)]

        def target(ref):
            col, n = ref
            m = [o for o in objs if o.colour == col
                 and (n == "one" or o.shape == CANON_SHAPE[n])]
            return m[0] if m else None
        good = [r for r in refs if target(r) is not None]
        bad = [r for r in refs if target(r) is None]
        ref = _pick(rng, good) if rng.randbelow(4) < 3 else _pick(rng, bad)
        o = target(ref)
        if o is None:
            words, ans = [NONE], [NONE]
        else:
            words, ans = _where_state(facts, o)
        return _question(qtype, ["where", "is", "the", ref[0], ref[1]],
                         ["the", ref[0], ref[1], "is"] + words + ["."],
                         ans, facts)
    if qtype == "holding":
        subj = _pick(rng, ("robot", "gripper"))
        h = [o for o in objs if o.held]
        if h:
            step, ans = ["holding", h[0].colour, h[0].shape, "."], [
                h[0].colour, h[0].shape]
        else:
            step, ans = ["holding", "nothing", "."], ["nothing"]
        return _question(qtype, ["what", "is", "the", subj, "holding"],
                         step, ans, facts)
    if qtype == "count":
        s = _pick(rng, SHAPE_WORDS)
        n = str(sum(1 for o in objs if o.shape == CANON_SHAPE[s]))
        pl = SHAPE_PLURALS[s]
        return _question(qtype, ["how", "many", pl],
                         ["number", "of", pl, "is", n, "."], [n], facts)
    if qtype == "which_left":
        present = [(o.colour, o.x) for o in objs] + [
            (t.colour, t.x) for t in facts.tiles]
        i = rng.randbelow(len(present))
        j = (i + 1 + rng.randbelow(len(present) - 1)) % len(present)
        (a, xa), (b, xb) = present[i], present[j]
        if ux(xa) == ux(xb):
            step, ans = ["neither", "is", "left", "."], NONE
        elif ux(xa) < ux(xb):
            step, ans = [a, "is", "left", "of", b, "."], a
        else:
            step, ans = [b, "is", "left", "of", a, "."], b
        return _question(qtype, ["which", "is", "left", a, "or", b], step,
                         [ans], facts)
    if qtype == "what_on":
        return _what_on(facts, rng)
    if qtype == "is_on":
        return _is_on(facts, rng)
    raise ValueError(f"unknown question type {qtype!r}")


def _what_on(facts: Facts, rng) -> Sample:
    """`what is on <the pedestal | the <tile colour> tile | the <colour>
    <shape>>`. As `where`: 3 in 4 ask a present thing, else an absent
    one (trace `<ref> is none .`, answer `none`). A present thing: half
    ask one with something resting on it (when the frame has one), half
    one with nothing. Trace `on <ref> is <answer> .`; answer: the object
    resting on it (`<colour> <shape>`), `nothing`, or `two` when both
    objects rest on it (as colour_of_shape answers an ambiguous shape)."""
    refs = _on_refs()
    present = [r for r in refs if _on_ref_present(facts, r[0], r[1])]
    absent = [r for r in refs if not _on_ref_present(facts, r[0], r[1])]

    def on_it(r):
        return [o for o in facts.objects if o.resting_on == r[2]]
    if rng.randbelow(4) < 3:
        want_some = rng.randbelow(2) == 1
        pool = [r for r in present if bool(on_it(r)) == want_some] or present
        words, kind, _key = r = _pick(rng, pool)
        m = on_it(r)
        ans = (["nothing"] if not m else
               [m[0].colour, m[0].shape] if len(m) == 1 else ["two"])
        step = ["on"] + list(words) + ["is"] + ans + ["."]
        akind = "nothing" if not m else "one" if len(m) == 1 else "two"
    else:
        words, kind, _key = _pick(rng, absent)
        ans, step, akind = [NONE], list(words) + ["is", NONE, "."], "none"
    return Sample(kind="question", prompt=("what", "is", "on") + tuple(words),
                  trace=tuple(enumeration(facts) + step), answer=tuple(ans),
                  meta={"qtype": "what_on", "on_kind": kind,
                        "answer_kind": akind})


def _is_on(facts: Facts, rng) -> Sample:
    """`is the <colour> <shape> on <the pedestal | the <tile colour> tile |
    the <colour> <shape>>` (subject and destination colours differ). As
    `where`: 3 in 4 ask a present subject and destination, yes and no
    balanced as exist_is balances them (the wanted answer first, then a
    pair with it; the other answer when the frame has none), trace the
    subject's `where` step (`the <colour> <shape> is <state> .`), answer
    yes iff it rests on that destination; else the subject or destination
    is absent: `<the first absent one> is none .`, answer `none`."""
    refs = _on_refs()
    subs = [(oc, s) for oc in OBJ_COLOURS for s in SHAPE_WORDS]
    combos = [(sb, r) for sb in subs for r in refs
              if not (r[1] == "obj" and r[0][1] == sb[0])]

    def present(cb):
        return _subject(facts, *cb[0]) is not None and \
            _on_ref_present(facts, cb[1][0], cb[1][1])

    def yes(cb):
        return _subject(facts, *cb[0]).resting_on == cb[1][2]
    if rng.randbelow(4) < 3:
        good = [cb for cb in combos if present(cb)]
        want_yes = rng.randbelow(2) == 1
        pool = [cb for cb in good if yes(cb) == want_yes] or good
        (oc, sw), (words, kind, _key) = cb = _pick(rng, pool)
        ok = yes(cb)
        st, _a = _where_state(facts, _subject(facts, oc, sw))
        step = ["the", oc, sw, "is"] + st + ["."]
        ans = ["yes" if ok else "no"]
    else:
        (oc, sw), (words, kind, _key) = _pick(
            rng, [cb for cb in combos if not present(cb)])
        if _subject(facts, oc, sw) is None:
            step = ["the", oc, sw, "is", NONE, "."]
        else:
            step = list(words) + ["is", NONE, "."]
        ans = [NONE]
    return Sample(kind="question",
                  prompt=("is", "the", oc, sw, "on") + tuple(words),
                  trace=tuple(enumeration(facts) + step), answer=tuple(ans),
                  meta={"qtype": "is_on", "dest_kind": kind,
                        "answer_kind": ans[0]})


def draw_qtype(rng, new_permille: int) -> str:
    """new_permille / 1000 of questions are of the new types (QTYPES_NEW,
    uniform), the rest uniform over QTYPES_OLD; with new_permille 0 no draw
    is spent on the choice (the pre-#44 draw)."""
    if new_permille and rng.randbelow(1000) < new_permille:
        return _pick(rng, QTYPES_NEW)
    return _pick(rng, QTYPES_OLD)


def gen_question(facts: Facts, rng, new_permille: int) -> Sample:
    """A question of a type drawn by draw_qtype."""
    return question_sample(facts, rng, draw_qtype(rng, new_permille))


# ---- what now (canonical prompts) ------------------------------------------------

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


# ---- answering from words (the oracle System 2; tests and --lang-ckpt oracle)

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
