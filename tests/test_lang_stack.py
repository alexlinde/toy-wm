"""Language-layer stacking and scene questions on hand-built frames: the resting
state "on the other object", delivered / finished for a stack clause, the
stack grammar (object destinations, the refusal `cannot`), what now and done
with stack clauses, `where` on an object and the what_on / is_on questions,
and the loop's mapping of a stack pair."""

import numpy as np
import pytest

from toy_wm.lang import facts as F
from toy_wm.lang import loop as L
from toy_wm.lang import tasks as T
from toy_wm.lang.tasks.questions import _where_state
from toy_wm.lang.vocab import Tokenizer, prepare_input_sequence
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.rng import rng_for
from toy_wm.world.scenes4 import DEST_OBJ

H = C.block_half                                   # 4 (= ball radius)
GROUND = C.ground_z + H                            # 10: resting on the floor
PED_TOP = C.ground_z + C.ped_height + H            # 16: resting on the pedestal


def _scene(shape0, shape1):
    # slot 0 red, slot 1 green; cyan tile at 20, brown at 40; pedestal 52
    return {"objects": [{"shape": shape0, "color_idx": 0, "x0": 12.0},
                        {"shape": shape1, "color_idx": 1, "x0": 30.0}],
            "tile_xa": 20.0, "tile_xb": 40.0, "tile_colors": [2, 3],
            "ped_x": 52.0}


def _facts(shapes, o0, o1, held=-1, eff=(30.0, 45.0)):
    info = F.scene_info(_scene(*shapes))
    row = np.array([eff[0], eff[1], o0[0], o0[1], 0, 0, 0,
                    o1[0], o1[1], 0, 0, 0], dtype=np.float32)
    return F.frame_facts(C, info, row, held >= 0, held)


BALL_ON_BLOCK = (("block", "ball"), (12.0, GROUND), (13.0, GROUND + 2 * H))


# ---------------------------------------------------------------- facts

def test_resting_on_the_other_object():
    f = _facts(*BALL_ON_BLOCK)
    red, green = f.objects
    assert red.resting_on == "floor" and green.resting_on == "red"
    assert F.delivered(C, f, green, "red")
    assert not F.delivered(C, f, red, "green")       # nothing on a ball
    assert not F.delivered(C, f, green, "green")     # not on itself
    assert F.finished(C, f, green, "red")             # effector far away
    # both blocks, off-centre by exactly block_half: still on it
    f = _facts(("block", "block"), (12.0, GROUND), (16.0, GROUND + 2 * H))
    assert f.objects[1].resting_on == "red"
    assert F.delivered(C, f, f.objects[1], "red")


def test_almost_stacked_is_not_stacked():
    # x off by more than block_half
    f = _facts(("block", "block"), (12.0, GROUND), (16.25, GROUND + 2 * H))
    assert f.objects[1].resting_on == "air"
    assert not F.delivered(C, f, f.objects[1], "red")
    # z off by more than Z_REST_SLACK (above, and sunk)
    for dz in (0.6, -0.6):
        f = _facts(("block", "block"), (12.0, GROUND),
                   (12.0, GROUND + 2 * H + dz))
        assert f.objects[1].resting_on == "air", dz
        assert not F.delivered(C, f, f.objects[1], "red")
    f = _facts(("block", "block"), (12.0, GROUND), (12.0, GROUND + 2 * H + .5))
    assert f.objects[1].resting_on == "red"


def test_held_above_the_base_and_contact():
    f = _facts(("block", "ball"), (12.0, GROUND), (12.0, GROUND + 2 * H),
               held=1, eff=(12.0, GROUND + 3 * H + C.effector_radius))
    assert f.objects[1].held and f.objects[1].resting_on == "air"
    assert not F.delivered(C, f, f.objects[1], "red")
    # released but the effector still touching: delivered, not finished
    f = _facts(("block", "ball"), (12.0, GROUND), (12.0, GROUND + 2 * H),
               eff=(12.0, GROUND + 3 * H + C.effector_radius + 0.5))
    assert F.delivered(C, f, f.objects[1], "red")
    assert not F.finished(C, f, f.objects[1], "red")
    assert T.contact_class(C, f, f.objects[1], "red") == "contact"
    f = _facts(("block", "ball"), (12.0, GROUND), (12.0, GROUND + 2 * H),
               eff=(12.0, GROUND + 3 * H + C.effector_radius + 1.0))
    assert F.finished(C, f, f.objects[1], "red")


def test_base_a_ball_never_stacks():
    f = _facts(("block", "ball"), (13.0, GROUND + 2 * H), (12.0, GROUND))
    assert f.objects[0].resting_on == "air"
    assert not F.delivered(C, f, f.objects[0], "green")


def test_base_on_the_pedestal():
    f = _facts(("block", "ball"), (52.0, PED_TOP), (53.0, PED_TOP + 2 * H))
    red, green = f.objects
    assert red.resting_on == "pedestal" and green.resting_on == "red"
    assert F.delivered(C, f, red, "pedestal")
    assert F.delivered(C, f, green, "red")
    assert not F.delivered(C, f, green, "pedestal")


def test_done_candidates_and_sample():
    f = _facts(*BALL_ON_BLOCK)
    cands = T.done_candidates(C, f)
    assert len(cands) == 8
    assert [(s, d) for s, d, *_ in cands] == [
        (0, "cyan"), (0, "brown"), (0, "pedestal"), (0, "green"),
        (1, "cyan"), (1, "brown"), (1, "pedestal"), (1, "red")]
    s = T.done_sample(C, f, 1, "red")
    assert s.prompt == ("is", "green", "on", "red") and s.answer == ("yes",)
    assert s.meta["stack"] and not s.meta["pair_heldout"]
    assert T.done_sample(C, f, 0, "green").answer == ("no",)
    assert T.oracle_done(C, f, ("is", "green", "on", "red")).answer == ("yes",)
    assert T.oracle_done(C, f, ("is", "green", "on", "blue")).answer == ("no",)


# ---------------------------------------------------------------- grammar

def _clause(verb, op, prep, dp):
    cl = T.parse_clause((verb,) + tuple(op.split()) + (prep,)
                        + tuple(dp.split()))
    assert cl is not None, (op, dp)
    return cl


def test_object_destination_phrases_parse_and_resolve():
    f = _facts(*BALL_ON_BLOCK)
    cl = _clause("put", "the green ball", "on", "the red block")
    assert cl[4] == "obj_colour_shape" and T.is_stack_clause(cl)
    for dp, want in (("the red one", "red"), ("the red cube", "red"),
                     ("the block", "red"), ("the left one", "red"),
                     ("the leftmost block", "red"), ("the right one", "green"),
                     ("the green block", None), ("the blue one", None)):
        dk = next(k for k in T.OBJ_DEST_KINDS
                  if tuple(dp.split()) in T.dest_phrasings(k))
        assert T.resolve_dest(f, dk, tuple(dp.split())) == want, dp
    # the place phrasings are unchanged and never confused with objects
    assert _clause("move", "the red one", "to", "the left tile")[4] == \
        "position"
    assert T.parse_canonical(("green", "on", "red")) == [("green", "red")]
    assert T.parse_canonical(("red", "on", "cyan", "then", "green", "on",
                              "red")) == [("red", "cyan"), ("green", "red")]


def test_stack_grounding_answers_and_traces():
    f = _facts(*BALL_ON_BLOCK)
    enum = T.enumeration(f)
    s = T.grounding_from_clauses(f, [_clause("put", "the green one", "onto",
                                             "the block")])
    assert s.answer == ("green", "red") and s.meta["gold"] == "pairs"
    assert s.trace == tuple(enum + ["the", "green", "one", "is", "green",
                                    ".", "the", "block", "is", "red", "."])
    assert s.meta["stack"] and s.meta["valid"]
    two = T.grounding_from_clauses(f, [
        _clause("put", "the red one", "on", "the cyan tile"),
        _clause("put", "the ball", "on", "the red block")])
    assert two.answer == ("red", "cyan", "then", "green", "red")
    assert L.classify_grounding(two.answer) == (
        "pairs", [("red", "cyan"), ("green", "red")])


@pytest.mark.parametrize("clauses,reason,step", [
    # the base is a ball
    ([("put", "the red block", "on", "the green ball")], "ball",
     ["green", "is", "a", "ball", "."]),
    # the same object twice
    ([("put", "the red block", "on", "the red one")], "twice",
     ["red", "twice", "."]),
    ([("put", "the left one", "on", "the block")], "twice",
     ["red", "twice", "."]),
    # a stack first
    ([("put", "the ball", "on", "the red block"),
      ("put", "the red one", "on", "the cyan tile")], "order",
     ["red", "not", "first", "."]),
    # second clause's base is not the first clause's object
    ([("put", "the ball", "on", "the cyan tile"),
      ("put", "the ball", "on", "the red block")], "order",
     ["red", "not", "first", "."]),
])
def test_refusals(clauses, reason, step):
    f = _facts(*BALL_ON_BLOCK)
    s = T.grounding_from_clauses(f, [_clause(*c) for c in clauses])
    assert s.answer == (T.CANNOT,) and s.meta["gold"] == "cannot"
    assert s.meta["refusal"] == reason and not s.meta["valid"]
    assert list(s.trace[-len(step):]) == step
    assert L.classify_grounding(s.answer) == ("cannot", None)
    assert T.oracle_grounding(f, s.prompt).answer == (T.CANNOT,)


def test_absent_colour_answers_none_before_cannot():
    f = _facts(*BALL_ON_BLOCK)
    for c in (("put", "the pink one", "on", "the green ball"),
              ("put", "the red block", "on", "the blue one"),
              ("put", "the green block", "on", "the red one")):
        s = T.grounding_from_clauses(f, [_clause(*c)])
        assert s.answer == (T.NONE,) and s.meta["gold"] == "none", c


def test_two_blocks_both_ways_and_order_cells():
    f = _facts(("block", "block"), (12.0, GROUND), (30.0, GROUND))
    assert set(T.stack_pairs(f)) == {("red", "green"), ("green", "red")}
    assert len(T.stack_cells(f)) == 6
    for cell in T.stack_cells(f):
        assert T.legality(f, cell) == (None, None)
    cells = T.order_refusal_cells(f)
    assert cells and not set(cells) & set(T.stack_cells(f))
    for cell in cells:
        assert T.legality(f, cell)[1] == "order", cell
    g = _facts(("ball", "ball"), (12.0, GROUND), (30.0, GROUND))
    assert T.stack_pairs(g) == [] and T.order_refusal_cells(g) == []
    assert set(T.refusal_pairs(g)) == {"twice", "ball"}


def test_generators_round_trip_and_close_the_vocabulary():
    words = T.declared_words()
    assert {T.CANNOT, "twice", "first"} <= words
    tok = Tokenizer.from_words(words)
    frames = [_facts(*BALL_ON_BLOCK),
              _facts(("block", "block"), (12.0, GROUND), (30.0, GROUND)),
              _facts(("ball", "ball"), (12.0, GROUND), (30.0, GROUND)),
              _facts(("block", "ball"), (52.0, PED_TOP),
                     (53.0, PED_TOP + 2 * H))]
    seen = set()
    for k, f in enumerate(frames):
        for j in range(150):
            for split in T.SPLITS:
                s = T.gen_grounding(f, rng_for(f"st/{k}/{j}/{split}"), split,
                                    300, 1000, 300)
                assert s.meta["stack"]
                combos = [tuple(x.split("+")) for x in s.meta["combos"]]
                held = T.HELDOUT_COMBOS + T.HELDOUT_STACK_COMBOS
                assert all((cb in held) == (split == "heldout_refs")
                           for cb in combos)
                assert T.oracle_grounding(f, s.prompt) == s
                seen.add((split, s.meta["gold"], s.meta["refusal"],
                          s.meta["n_clauses"]))
                used = set(s.prompt) | set(s.trace) | set(s.answer)
                assert used <= words, used - words
                assert len(s.answer) <= T.MAX_ANSWER_WORDS
                ids = prepare_input_sequence(tok, s.prompt, s.trace,
                                             s.answer)[0]
                assert len(ids) <= 220
    for split in T.SPLITS:
        for want in [("pairs", None, 1), ("pairs", None, 2),
                     ("none", None, 1), ("cannot", "twice", 1),
                     ("cannot", "ball", 1), ("cannot", "order", 2)]:
            assert (split,) + want in seen, (split, want)
    # every train stack combination occurs; no held-out one in training
    combos = set()
    for k, f in enumerate(frames[:2]):
        for j in range(300):
            s = T.gen_grounding(f, rng_for(f"stc/{k}/{j}"), "train", 0,
                                1000, 0)
            combos |= {tuple(x.split("+")) for x in s.meta["combos"]}
    assert combos == set(T.TRAIN_STACK_COMBOS)


def test_place_grounding_unchanged_without_stack():
    """With stack_permille 0 no draw is spent on stacking."""
    f = _facts(*BALL_ON_BLOCK)
    for j in range(50):
        a = T.gen_grounding(f, rng_for(f"pl/{j}"), "train", 300, 0, 300)
        assert not a.meta["stack"] and a.meta["gold"] in ("pairs", "none")


# ---------------------------------------------------------------- what now

def test_whatnow_with_stack_clauses():
    f = _facts(*BALL_ON_BLOCK)
    s = T.whatnow_from_pairs(C, f, [("green", "red")])
    assert s.prompt == ("green", "on", "red") and s.answer == ("done",)
    assert s.trace[-6:] == ("green", "on", "red", "is", "done", ".")
    s = T.whatnow_from_pairs(C, f, [("red", "cyan"), ("green", "red")])
    assert s.answer == ("red", "cyan") and s.meta["outcome"] == "clause1"
    g = _facts(("block", "ball"), (20.0, GROUND), (21.0, GROUND + 2 * H))
    s = T.whatnow_from_pairs(C, g, [("red", "cyan"), ("green", "red")])
    assert s.answer == ("done",) and s.meta["outcome"] == "done"
    g = _facts(("block", "ball"), (20.0, GROUND), (40.0, GROUND))
    s = T.whatnow_from_pairs(C, g, [("red", "cyan"), ("green", "red")])
    assert s.answer == ("green", "red") and s.meta["outcome"] == "clause2"
    assert L.classify_whatnow(s.answer) == ("pair", ("green", "red"))
    s = T.whatnow_from_pairs(C, f, [("green", "blue")])
    assert s.answer == ("none",) and s.trace[-4:] == ("blue", "is", "none",
                                                      ".")
    s = T.whatnow_from_pairs(C, f, [("red", "green")])
    assert s.answer == (T.CANNOT,) and s.meta["outcome"] == "cannot"
    assert L.classify_whatnow(s.answer) == ("cannot", None)
    # a none swap of a stack clause names an absent object colour
    for j in range(20):
        s = T.gen_whatnow(C, f, rng_for(f"wn/{j}"), [("green", "red")], 0)
        assert s.answer == ("none",)
        assert set(s.meta["pairs"][0]) <= set(T.OBJ_COLOURS)
    assert T.oracle_whatnow(C, f, ("green", "on", "red")).answer == ("done",)


# ---------------------------------------------------------------- questions

def _on_key(f, ref):
    """Independent reading of a `what is on` / `is ... on` reference:
    (present, key)."""
    if ref == ("the", "pedestal"):
        return True, "pedestal"
    if ref[2] == "tile":
        return any(t.colour == ref[1] for t in f.tiles), ref[1]
    shape = "ball" if ref[2] == "ball" else "block"
    return any(o.colour == ref[1] and o.shape == shape
               for o in f.objects), ref[1]


def _oracle_new_question(f, p):
    enum = T.enumeration(f)
    if p[:3] == ("what", "is", "on"):
        ref = p[3:]
        present, key = _on_key(f, ref)
        if not present:
            return enum + list(ref) + ["is", "none", "."], ["none"]
        on = [o for o in f.objects if o.resting_on == key]
        ans = (["nothing"] if not on else ["two"] if len(on) == 2
               else [on[0].colour, on[0].shape])
        return enum + ["on"] + list(ref) + ["is"] + ans + ["."], ans
    assert p[:2] == ("is", "the") and p[4] == "on"
    col, sw, ref = p[2], p[3], p[5:]
    shape = "ball" if sw == "ball" else "block"
    subj = next((o for o in f.objects if o.colour == col
                 and o.shape == shape), None)
    present, key = _on_key(f, ref)
    if subj is None:
        return enum + ["the", col, sw, "is", "none", "."], ["none"]
    if not present:
        return enum + list(ref) + ["is", "none", "."], ["none"]
    st, _ = _where_state(f, subj)
    return (enum + ["the", col, sw, "is"] + st + ["."],
            ["yes" if subj.resting_on == key else "no"])


def test_where_on_an_object():
    f = _facts(*BALL_ON_BLOCK)
    seen = set()
    for j in range(80):
        s = T.question_sample(f, rng_for(f"wh/{j}"), "where")
        if s.prompt[3:] in (("green", "ball"), ("green", "one")):
            assert s.answer == ("red", "block")
            assert list(s.trace[-5:]) == ["is", "on", "red", "block", "."]
            seen.add("on")
    assert seen == {"on"}


def test_what_on_and_is_on():
    frames = [_facts(*BALL_ON_BLOCK),
              _facts(("block", "block"), (12.0, GROUND), (30.0, GROUND)),
              _facts(("block", "ball"), (52.0, PED_TOP),
                     (53.0, PED_TOP + 2 * H)),
              # both objects on the pedestal
              _facts(("block", "ball"), (47.0, PED_TOP), (57.0, PED_TOP)),
              # one on each tile
              _facts(("ball", "block"), (20.0, GROUND), (40.0, GROUND))]
    words = T.declared_words()
    seen = set()
    for k, f in enumerate(frames):
        for j in range(120):
            for q in T.QTYPES_NEW:
                s = T.question_sample(f, rng_for(f"nq/{q}/{k}/{j}"), q)
                tr, ans = _oracle_new_question(f, s.prompt)
                assert list(s.answer) == ans, (s, ans)
                assert list(s.trace) == tr, (s.trace, tr)
                assert set(s.prompt) | set(s.trace) | set(s.answer) <= words
                kind = s.meta.get("on_kind") or s.meta["dest_kind"]
                seen.add((q, kind, s.answer if len(s.answer) == 1 else "obj"))
    for want in [("what_on", "pedestal", "obj"), ("what_on", "pedestal",
                                                  ("two",)),
                 ("what_on", "obj", "obj"), ("what_on", "tile", "obj"),
                 ("what_on", "obj", ("nothing",)), ("what_on", "tile",
                                                     ("none",)),
                 ("is_on", "obj", ("yes",)), ("is_on", "obj", ("no",)),
                 ("is_on", "pedestal", ("yes",)), ("is_on", "tile", ("yes",)),
                 ("is_on", "tile", ("no",)), ("is_on", "obj", ("none",))]:
        assert want in seen, want
    # yes and no balanced on the present is_on questions
    f = frames[0]
    ans = [T.question_sample(f, rng_for(f"bal/{j}"), "is_on").answer[0]
           for j in range(800)]
    n_yes, n_no = ans.count("yes"), ans.count("no")
    assert abs(n_yes - n_no) < 0.15 * (n_yes + n_no)
    assert 0.18 < ans.count("none") / len(ans) < 0.32


def test_question_type_draw():
    assert T.QTYPES == T.QTYPES_OLD + T.QTYPES_NEW
    rng = rng_for("qt/0")
    assert {T.draw_qtype(rng, 1000) for _ in range(50)} == set(T.QTYPES_NEW)
    assert {T.draw_qtype(rng, 0) for _ in range(400)} == set(T.QTYPES_OLD)


# ---------------------------------------------------------------- loop

def test_loop_maps_a_stack_pair():
    assert L.pair_ids(("green", "red")).tolist() == [1, DEST_OBJ]
    assert L.pair_ids(("pink", "pedestal")).tolist() == [3, 4]
    assert L.classify_grounding(("green", "red")) == ("pairs",
                                                      [("green", "red")])
    assert L.classify_grounding(("green", "green")) == ("malformed", None)
    assert L.classify_whatnow(("green", "green")) == ("malformed", None)
    assert L.classify_grounding((T.CANNOT,)) == ("cannot", None)
