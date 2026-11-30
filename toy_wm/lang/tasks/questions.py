"""QUESTIONS about the frame; one trace step per type (question_sample)."""

from toy_wm.lang.facts import (AIR, FLOOR, Facts, PEDESTAL, is_stack_dest,
                               obj_by_colour)
from toy_wm.lang.tasks.common import (ALL_COLOURS, CANON_SHAPE, NONE,
                                      OBJ_COLOURS, SHAPE_PLURALS, SHAPE_WORDS,
                                      Sample, TILE_COLOURS, _pick,
                                      enumeration, ux)


QTYPES_OLD = ("exist_is", "exist_see", "colour_of_shape", "shape_of_colour",
              "where", "holding", "count", "which_left")
QTYPES_NEW = ("what_on", "is_on")             # about what rests on what
QTYPES = QTYPES_OLD + QTYPES_NEW
# question types whose answer depends on what rests on what (data.py may
# ask them on frames where one object rests on the other)
LOCATION_QTYPES = ("where", "what_on", "is_on")
THINGS = ("block", "cube", "ball", "tile")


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
    is spent on the choice."""
    if new_permille and rng.randbelow(1000) < new_permille:
        return _pick(rng, QTYPES_NEW)
    return _pick(rng, QTYPES_OLD)


def gen_question(facts: Facts, rng, new_permille: int) -> Sample:
    """A question of a type drawn by draw_qtype."""
    return question_sample(facts, rng, draw_qtype(rng, new_permille))
