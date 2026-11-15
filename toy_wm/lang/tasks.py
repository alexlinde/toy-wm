"""Sample generators for System 2 (R8 amendments #9, #11): GROUNDING (with
a trace), DONE (no trace), QUESTIONS (with a trace) and WHAT NOW (with a
trace; one or two instruction clauses joined by `then`).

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
                 <destination phrase> is <tile colour|none> .  (not for
                 `the pedestal`, which needs no resolution)
               (a phrase is copied verbatim from the prompt). Answer
               `<colour> <dest>` [`then <colour> <dest>`], `none` if any
               clause does not resolve.
    questions  one step per type, see _question_* below.
    what now   canonical prompt `<colour> on <dest>` [`then <colour> on
               <dest>`] (dest = a tile colour or `pedestal`; built by the
               loop from the grounding answer). If a named colour is not
               in the frame: `<colour> is none .` (the first absent one,
               in prompt order) and answer `none`; else per clause, up to
               and including the first not-delivered one:
                 <colour> on <dest> is done .  |  ... is not done .
               Answer: that clause's `<colour> <dest>`, or `done`.
  done has no trace; its label is facts.finished (delivered and the
  effector at least CLEAR_GAP clear of the object).
"""

import math
from dataclasses import dataclass

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.scenes4 import (DEST_PED, NEVER_TRAINED, OBJ_COLOR_NAMES,
                                  TILE_COLOR_NAMES)
from toy_wm.lang.facts import (AIR, FLOOR, PEDESTAL, Facts, clearance,
                               delivered, distance, finished)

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
DEST_REF_KINDS = ("colour", "pedestal", "position", "ped_relative")
# language hold-out: these (object-ref kind, destination-ref kind)
# combinations never appear in training samples (amendment #9)
HELDOUT_COMBOS = (("shape", "position"), ("position", "ped_relative"),
                  ("colour_shape", "ped_relative"), ("position", "colour"))
TRAIN_COMBOS = tuple((o, d) for o in OBJ_REF_KINDS for d in DEST_REF_KINDS
                     if (o, d) not in HELDOUT_COMBOS)
SPLITS = ("train", "heldout_refs")
# share of grounding samples whose words are made not to pick out one
# object and one destination (per mille; brief: ~15%)
INVALID_PERMILLE = 150
NONE = "none"
MAX_TRIES = 200

# ---- questions ------------------------------------------------------------
QTYPES = ("exist_is", "exist_see", "colour_of_shape", "shape_of_colour",
          "where", "holding", "count", "which_left")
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
          "many", "which", "or", "number", "neither", THEN, DONE, "not"}
    w |= {str(n) for n in range(MAX_UX + 1)}
    return frozenset(w)


def pair_heldout(obj_colour: str, dest: str) -> bool:
    """True iff (object colour, destination word) is a never-trained
    policy pairing (scenes4.NEVER_TRAINED)."""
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
    """Destination word ('pedestal' or a tile colour) or None."""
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


def phrase_for_pair(facts: Facts, rng, split: str, pair: tuple) -> tuple:
    """A clause (verb, obj_kind, ophrase, prep, dest_kind, dphrase) of the
    split's reference combinations that resolves, in this frame, to exactly
    `pair` = (object colour, destination word): a uniform draw over the
    feasible (combo, object phrasing, destination phrasing), then verb,
    prep. Raises Unphraseable when no combination of the split can refer
    to the pair here."""
    combos = _split_combos(split)
    oc, dw = pair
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
    """A clause of the split's combinations that does NOT pick out one
    object and one destination here (absent colour, wrong shape for the
    colour, a shape held by both or no object, a tied or empty position
    reference)."""
    combos = _split_combos(split)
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
    raise Unphraseable(f"no invalid {split} clause after MAX_TRIES draws")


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


def grounding_from_clauses(facts: Facts, clauses) -> Sample:
    """The deterministic part of a grounding sample: every clause's
    resolution steps (module docstring); `none` if any clause fails to
    resolve. Two clauses that resolve to a shared object or destination
    are answered as resolved (the generator never emits them)."""
    clauses = tuple(clauses)
    if not 1 <= len(clauses) <= MAX_CLAUSES:
        raise ValueError(f"grounding takes 1..{MAX_CLAUSES} clauses, got "
                         f"{len(clauses)}")
    trace = enumeration(facts)
    pairs, valid = [], True
    for _verb, ok, op, _prep, dk, dp in clauses:
        oc = resolve_obj(facts, ok, op)
        dw = resolve_dest(facts, dk, dp)
        trace += list(op) + ["is", oc if oc else NONE, "."]
        if dk != "pedestal":
            trace += list(dp) + ["is", dw if dw else NONE, "."]
        if oc is None or dw is None:
            valid = False
        else:
            pairs.append((oc, dw))
    combos = [(cl[1], cl[4]) for cl in clauses]
    return Sample(
        kind="grounding", prompt=clauses_prompt(clauses), trace=tuple(trace),
        answer=pairs_answer(pairs) if valid else (NONE,),
        meta={"n_clauses": len(clauses),
              "combos": [f"{o}+{d}" for o, d in combos],
              "combo_heldout": any(cb in HELDOUT_COMBOS for cb in combos),
              "valid": valid,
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


def gen_grounding(facts: Facts, rng, split: str, two_permille: int) -> Sample:
    """split 'train' draws only TRAIN_COMBOS; 'heldout_refs' only
    HELDOUT_COMBOS (per clause). two_permille / 1000 of samples have two
    clauses (a uniform cell of frame_cells, distinct objects and
    destinations). INVALID_PERMILLE of samples are invalid by construction
    (one clause, chosen uniformly, does not resolve)."""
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


def done_candidates(c: PhysicsConstants, facts: Facts) -> list:
    """All six (object slot, destination word, distance, finished,
    delivered) of a frame: both objects x (two tile colours + pedestal)."""
    out = []
    for o in facts.objects:
        for dest in tuple(t.colour for t in facts.tiles) + (PEDESTAL,):
            out.append((o.slot, dest, distance(facts, o, dest),
                        finished(c, facts, o, dest),
                        delivered(c, facts, o, dest)))
    return out


def done_sample(c: PhysicsConstants, facts: Facts, obj_slot: int,
                dest: str) -> Sample:
    """`is <colour> on <dest>` -> yes iff finished (delivered and let go
    of)."""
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
                        "pair_heldout": pair_heldout(o.colour, dest)})


def gen_done(c: PhysicsConstants, facts: Facts, rng) -> Sample:
    """Uniform over the frame's six candidates (data.py stratifies by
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


def _where_state(o) -> list:
    if o.held:
        return ["held"], "held"
    if o.resting_on == PEDESTAL:
        return ["on", "pedestal"], PEDESTAL
    if o.resting_on == FLOOR:
        return ["on", "floor"], FLOOR
    if o.resting_on == AIR:
        return ["in", "air"], AIR
    return ["on", o.resting_on, "tile"], o.resting_on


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
            words, ans = [NONE], NONE
        else:
            words, ans = _where_state(o)
        return _question(qtype, ["where", "is", "the", ref[0], ref[1]],
                         ["the", ref[0], ref[1], "is"] + words + ["."],
                         [ans], facts)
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
    raise ValueError(f"unknown question type {qtype!r}")


def gen_question(facts: Facts, rng) -> Sample:
    """A question of a uniformly drawn type."""
    return question_sample(facts, rng, _pick(rng, QTYPES))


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
    one); else the first clause whose `delivered` is false, or `done`."""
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
    if absent is not None:
        trace += [absent, "is", NONE, "."]
        answer, outcome = (NONE,), "none"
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
              "pairs": [list(p) for p in pairs],
              "pair_heldout": any(
                  p[0] in OBJ_COLOURS and (p[1] == PEDESTAL
                                           or p[1] in TILE_COLOURS)
                  and pair_heldout(*p) for p in pairs)})


def gen_whatnow(c: PhysicsConstants, facts: Facts, rng, targets,
                bad_clause: int, avoid_never_trained: bool) -> Sample:
    """A canonical what-now sample on `targets` (1 or 2 (object colour,
    destination word) pairs, in order); bad_clause = -1, or the index of
    the clause whose object colour or tile colour (uniform among the
    colours of that kind absent from this frame) is replaced so that the
    answer is `none` (avoid_never_trained: the replacement pair is then
    never a never-trained pairing, so a `none` prompt cannot carry one).
    Which targets to ask about (and so the outcome
    class) is the caller's draw: data.py stratifies over the corpus."""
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
        swaps = [(x, dw) for x in OBJ_COLOURS if x not in present_o] + \
            [(oc, x) for x in TILE_COLOURS if x not in present_t]
        if avoid_never_trained:
            swaps = [s for s in swaps if not pair_heldout(*s)]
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
        dk = next((k for k in DEST_REF_KINDS if dp in dest_phrasings(k)),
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
                p[2] == PEDESTAL or p[2] in TILE_COLOURS):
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
    this frame; an absent object or destination answers `no`."""
    words = tuple(words)
    if len(words) != 4 or words[0] != "is" or words[2] != "on":
        raise ValueError(f"not a done prompt: {words}")
    colour, dest = words[1], words[3]
    slot = next((o.slot for o in facts.objects if o.colour == colour), None)
    present = dest == PEDESTAL or any(t.colour == dest for t in facts.tiles)
    if slot is None or not present:
        return Sample(kind="done", prompt=words, trace=None, answer=("no",),
                      meta={"present": False})
    return done_sample(c, facts, slot, dest)
