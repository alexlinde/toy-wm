"""What every task shares: the words and reference kinds, the hold-outs, the
Sample a generator returns, and the enumeration every trace starts with.

Positions are whole units: ux(x) = floor(x + 0.5), clipped to 0..63. Every
position-dependent resolution compares ux values, so traces state everything
the answer depends on; a tie in ux is unresolvable (`none`)."""

import math
from dataclasses import dataclass

from toy_wm.world.scenes4 import (DEST_PED, NEVER_TRAINED, OBJ_COLOR_NAMES,
                                  TILE_COLOR_NAMES)
from toy_wm.lang.facts import Facts, PEDESTAL, is_stack_dest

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
# destination reference kinds that name an object (a STACK clause):
# the object reference kinds, as destinations
OBJ_DEST_KINDS = ("obj_colour", "obj_colour_shape", "obj_shape",
                  "obj_position")
OBJ_KIND_OF_DEST = dict(zip(OBJ_DEST_KINDS, OBJ_REF_KINDS))
ALL_DEST_KINDS = DEST_REF_KINDS + OBJ_DEST_KINDS
# language hold-out: these (object-ref kind, destination-ref kind)
# combinations never appear in training samples
HELDOUT_COMBOS = (("shape", "position"), ("position", "ped_relative"),
                  ("colour_shape", "ped_relative"), ("position", "colour"))
TRAIN_COMBOS = tuple((o, d) for o in OBJ_REF_KINDS for d in DEST_REF_KINDS
                     if (o, d) not in HELDOUT_COMBOS)
# the same for stack clauses: 4 of the 16 held out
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

THEN = "then"
DONE = "done"
MAX_CLAUSES = 2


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
    policy pairing (scenes4.NEVER_TRAINED). Stack pairings are all trained."""
    if is_stack_dest(dest):
        return False
    o = OBJ_COLOURS.index(obj_colour)
    d = DEST_PED if dest == PEDESTAL else TILE_COLOURS.index(dest)
    return (o, d) in NEVER_TRAINED


def enumeration(facts: Facts) -> list:
    out = []
    for o in sorted(facts.objects, key=lambda o: (ux(o.x), o.colour)):
        out += [o.colour, o.shape, "at", str(ux(o.x)), "."]
    for t in sorted(facts.tiles, key=lambda t: (ux(t.x), t.colour)):
        out += [t.colour, "tile", "at", str(ux(t.x)), "."]
    out += ["pedestal", "at", str(ux(facts.ped_x)), "."]
    return out
