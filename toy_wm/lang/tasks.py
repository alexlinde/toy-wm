"""Sample generators for System 2 (R8 amendment #9): GROUNDING (with a
trace), DONE (no trace) and QUESTIONS (with a trace).

Each generator is a pure function of (constants, facts, an in-repo PCG32
SceneRandom) and returns a Sample: prompt words, trace words or None,
answer words (<= 3), a kind and metadata for stratified evaluation. Every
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
  then the resolution steps:
    grounding  <object phrase> is <colour|none> .
               <destination phrase> is <tile colour|none> .  (not for
               `the pedestal`, which needs no resolution)
               (a phrase is copied verbatim from the prompt)
    questions  one step per type, see _question_* below.
"""

import math
from dataclasses import dataclass

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.scenes4 import (DEST_PED, NEVER_TRAINED, OBJ_COLOR_NAMES,
                                  TILE_COLOR_NAMES)
from toy_wm.lang.facts import (AIR, FLOOR, PEDESTAL, Facts, delivered,
                               distance)

OBJ_COLOURS = OBJ_COLOR_NAMES                    # red green blue pink
TILE_COLOURS = TILE_COLOR_NAMES                  # yellow magenta cyan brown
ALL_COLOURS = OBJ_COLOURS + TILE_COLOURS
SHAPE_WORDS = ("block", "cube", "ball")          # cube = block
SHAPE_PLURALS = {"block": "blocks", "cube": "cubes", "ball": "balls"}
CANON_SHAPE = {"block": "block", "cube": "block", "ball": "ball"}
VERBS = ("put", "move", "place", "push")
PREPS = ("on", "onto", "to")
MAX_UX = 63
MAX_ANSWER_WORDS = 3

KINDS = ("grounding", "done", "question")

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

# ---- done bands (evaluation strata; u) -------------------------------------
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
          "many", "which", "or", "number", "neither"}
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


def grounding_from_refs(facts: Facts, verb: str, obj_kind: str, ophrase: tuple,
                        prep: str, dest_kind: str, dphrase: tuple) -> Sample:
    """The deterministic part: prompt, trace and answer for chosen words."""
    oc = resolve_obj(facts, obj_kind, ophrase)
    dw = resolve_dest(facts, dest_kind, dphrase)
    trace = enumeration(facts)
    trace += list(ophrase) + ["is", oc if oc else NONE, "."]
    if dest_kind != "pedestal":
        trace += list(dphrase) + ["is", dw if dw else NONE, "."]
    valid = oc is not None and dw is not None
    answer = (oc, dw) if valid else (NONE,)
    combo = (obj_kind, dest_kind)
    return Sample(
        kind="grounding",
        prompt=(verb,) + tuple(ophrase) + (prep,) + tuple(dphrase),
        trace=tuple(trace), answer=answer,
        meta={"obj_kind": obj_kind, "dest_kind": dest_kind,
              "combo_heldout": combo in HELDOUT_COMBOS, "valid": valid,
              "pair_heldout": pair_heldout(oc, dw) if valid else False})


def gen_grounding(facts: Facts, rng, split: str) -> Sample:
    """split 'train' draws only TRAIN_COMBOS; 'heldout_refs' only
    HELDOUT_COMBOS. INVALID_PERMILLE of samples are invalid by construction
    (absent colour, wrong shape for the colour, a shape held by both or no
    object, a tied or empty position reference)."""
    if split == "train":
        combos = TRAIN_COMBOS
    elif split == "heldout_refs":
        combos = HELDOUT_COMBOS
    else:
        raise ValueError(f"unknown split {split!r}")
    want_invalid = rng.randbelow(1000) < INVALID_PERMILLE
    for _ in range(MAX_TRIES):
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
        return grounding_from_refs(facts, verb, ok, op, prep, dk, dp)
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


def done_candidates(c: PhysicsConstants, facts: Facts) -> list:
    """All six (object slot, destination word, distance, label) of a frame:
    both objects x (two tile colours + pedestal)."""
    out = []
    for o in facts.objects:
        for dest in tuple(t.colour for t in facts.tiles) + (PEDESTAL,):
            out.append((o.slot, dest, distance(facts, o, dest),
                        delivered(c, facts, o, dest)))
    return out


def done_sample(c: PhysicsConstants, facts: Facts, obj_slot: int,
                dest: str) -> Sample:
    o = facts.objects[obj_slot]
    d = distance(facts, o, dest)
    label = delivered(c, facts, o, dest)
    return Sample(kind="done", prompt=("is", o.colour, "on", dest),
                  trace=None, answer=("yes" if label else "no",),
                  meta={"obj": o.colour, "dest": dest, "distance": d,
                        "label": label, "band": done_band(d, label),
                        "held": o.held, "resting_on": o.resting_on,
                        "pair_heldout": pair_heldout(o.colour, dest)})


def gen_done(c: PhysicsConstants, facts: Facts, rng) -> Sample:
    """Uniform over the frame's six candidates (data.py stratifies by
    label and distance over the corpus with done_candidates)."""
    slot, dest, _d, _l = _pick(rng, done_candidates(c, facts))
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
