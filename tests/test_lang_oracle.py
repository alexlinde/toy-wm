"""System 2 generators vs an independent brute-force oracle, on frames of a
small teacher corpus simulated in-process (60 commanded + 20 commanded2
episodes, --bands all; states only — the oracle needs no pixels).

The oracle is written separately from toy_wm/lang/tasks.py: references
are resolved by quantifiers over (object, destination) candidates rather
than by sorting, the enumeration is rebuilt from raw state rows, and the
done label is recomputed from positions, rest heights and the engine's
latched body (recorded from the live engine, not replayed). Stacking: the
corpus also has 20 single and 6 two-instruction stack episodes (--bands
stack); grounding is also asked with stack clauses (object destinations,
the refusal `cannot`) and the questions include what_on / is_on."""

import math

import numpy as np
import pytest

from toy_wm.data import collect
from toy_wm.data.collect import demo_scenes, make_policy
from toy_wm.eval.truth import make_tracker
from toy_wm.lang import facts as F
from toy_wm.lang import tasks as T
from toy_wm.lang.vocab import Tokenizer, prepare_input_sequence
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.rng import rng_for
from toy_wm.world.scenes4 import (NEVER_TRAINED, OBJ_COLOR_NAMES,
                                  TILE_COLOR_NAMES, scene4_to_dict)
from toy_wm.world.world import World

N_FRAMES = 400
COLOURS = set(OBJ_COLOR_NAMES) | set(TILE_COLOR_NAMES)


def _simulate(scene, policy_name):
    collect._POLICY_SCENE["scene"] = scene
    pol = make_policy(policy_name, scene.seed_path, "")
    w = World(scene, C)
    tr = make_tracker(C, scene)
    t_max = C.t_max_two_stage if len(scene.goals) > 1 else C.t_max
    priv, prop, latched = [], [], []
    success = False
    for _ in range(t_max):
        priv.append(w.priv_state())
        prop.append(w.proprio())
        latched.append(-1 if w.latched_idx is None else w.latched_idx)
        w.step(pol.act(w.observable_state())[0])
        if tr.update(w.priv_state()):
            success = True
            break
    priv.append(w.priv_state())
    prop.append(w.proprio())
    latched.append(-1 if w.latched_idx is None else w.latched_idx)
    return np.stack(priv), np.stack(prop), np.array(latched), success


@pytest.fixture(scope="module")
def corpus():
    eps = []
    s1, _ = demo_scenes("commanded", "lang_test/c1", 60, ["all"], frozenset())
    s2, _ = demo_scenes("commanded2", "lang_test/c2", 20, ["all"], frozenset())
    s3, _ = demo_scenes("commanded", "lang_test/c3", 20, ["stack"],
                        frozenset())
    s4, _ = demo_scenes("commanded2", "lang_test/c4", 6, ["stack"],
                        frozenset())
    for sc, pol in [(s, "teacher:auto4_v2") for s in s1 + s3] + \
            [(s, "teacher:auto4x2_v2") for s in s2 + s4]:
        priv, prop, lat, ok = _simulate(sc, pol)
        eps.append({"scene": scene4_to_dict(sc), "task": sc, "priv": priv,
                    "prop": prop, "latched": lat, "success": ok})
    return eps


@pytest.fixture(scope="module")
def frames(corpus):
    """N_FRAMES random (episode, t, facts) — plus every frame's facts."""
    allf = []
    for e in corpus:
        e["facts"] = F.episode_facts(C, e["scene"], e["priv"], e["prop"])
        for t in range(len(e["priv"])):
            allf.append((e, t))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(allf), size=N_FRAMES, replace=False)
    return [(allf[i][0], allf[i][1], allf[i][0]["facts"][allf[i][1]])
            for i in pick]


# ---------------------------------------------------------------- oracle

def _ux(x):
    return min(63, max(0, int(math.floor(x + 0.5))))


def _shape_ok(o, w):
    return o.shape == ("block" if w in ("block", "cube") else "ball")


def oracle_object(f, phrase):
    w = list(phrase[1:])
    objs = list(f.objects)

    def sat(o):
        if len(w) == 2 and w[0] in COLOURS and w[1] == "one":
            return o.colour == w[0]
        if len(w) == 2 and w[0] in COLOURS:
            return o.colour == w[0] and _shape_ok(o, w[1])
        if len(w) == 1:
            return _shape_ok(o, w[0])
        pool = objs if w[1] == "one" else [p for p in objs
                                           if _shape_ok(p, w[1])]
        if o not in pool:
            return False
        others = [p for p in pool if p is not o]
        if w[0] in ("left", "leftmost"):
            return all(_ux(o.x) < _ux(p.x) for p in others)
        return all(_ux(o.x) > _ux(p.x) for p in others)
    m = [o for o in objs if sat(o)]
    return m[0].colour if len(m) == 1 else None


def oracle_dest(f, phrase):
    w = list(phrase[1:])
    if w == ["pedestal"]:
        return "pedestal"
    if w[-1] != "tile" and w[0] != "tile":
        return oracle_object(f, phrase)      # an object destination
    tiles = list(f.tiles)
    p = _ux(f.ped_x)

    def sat(t):
        others = [u for u in tiles if u is not t]
        if w[0] in TILE_COLOR_NAMES:
            return t.colour == w[0]
        if w[0] in ("left", "leftmost"):
            return all(_ux(t.x) < _ux(u.x) for u in others)
        if w[0] in ("right", "rightmost"):
            return all(_ux(t.x) > _ux(u.x) for u in others)
        if w[1] == "nearest":
            return all(abs(_ux(t.x) - p) < abs(_ux(u.x) - p) for u in others)
        return all(abs(_ux(t.x) - p) > abs(_ux(u.x) - p) for u in others)
    m = [t for t in tiles if sat(t)]
    return m[0].colour if len(m) == 1 else None


def oracle_enum(e, t):
    """Scene enumeration rebuilt from the raw scene dict and state row."""
    sc, row = e["scene"], e["priv"][t]
    objs = [(_ux(float(row[2 + 5 * i])), OBJ_COLOR_NAMES[o["color_idx"]],
             o["shape"]) for i, o in enumerate(sc["objects"])]
    tiles = [(_ux(sc["tile_xa"]), TILE_COLOR_NAMES[sc["tile_colors"][0]]),
             (_ux(sc["tile_xb"]), TILE_COLOR_NAMES[sc["tile_colors"][1]])]
    out = []
    for x, col, sh in sorted(objs):
        out += [col, sh, "at", str(x), "."]
    for x, col in sorted(tiles):
        out += [col, "tile", "at", str(x), "."]
    return out + ["pedestal", "at", str(_ux(sc["ped_x"])), "."]


def oracle_on_other(e, t, slot):
    """Resting on the other object (raw state): not held, the other a
    block, centre within 4 u of its centre, height within 0.5 u of
    resting on its top (and not resting on the floor or pedestal)."""
    sc, row = e["scene"], e["priv"][t]
    b = 1 - slot
    if e["latched"][t] == slot or sc["objects"][b]["shape"] != "block":
        return False
    x, z = float(row[2 + 5 * slot]), float(row[3 + 5 * slot])
    xb, zb = float(row[2 + 5 * b]), float(row[3 + 5 * b])
    half = 4.0 if sc["objects"][slot]["shape"] == "block" else C.ball_radius
    on_floor = z <= C.ground_z + half + 0.5
    on_ped = abs(x - sc["ped_x"]) <= C.ped_half_w + half and abs(
        z - (C.ground_z + C.ped_height + half)) <= 0.5
    return not on_floor and not on_ped and abs(x - xb) <= 4.0 and \
        abs(z - (zb + 4.0 + half)) <= 0.5


def oracle_delivered(e, t, slot, dest):
    """Geometric delivery from raw positions and the engine-recorded
    latched body."""
    sc, row = e["scene"], e["priv"][t]
    x, z = float(row[2 + 5 * slot]), float(row[3 + 5 * slot])
    half = 4.0 if sc["objects"][slot]["shape"] == "block" else C.ball_radius
    if e["latched"][t] == slot:
        return False
    if dest in OBJ_COLOR_NAMES:
        return OBJ_COLOR_NAMES[sc["objects"][1 - slot]["color_idx"]] == \
            dest and oracle_on_other(e, t, slot)
    if dest == "pedestal":
        top = C.ground_z + C.ped_height + half
        return abs(x - sc["ped_x"]) <= 5.0 and abs(z - top) <= 0.5
    tx = sc["tile_xa"] if TILE_COLOR_NAMES[sc["tile_colors"][0]] == dest \
        else sc["tile_xb"]
    return abs(x - tx) <= 5.0 and z <= C.ground_z + half + 0.5


def oracle_gap(e, t, slot):
    """Effector <-> object surface gap from the raw state row (circle /
    box distance, written out here independently of facts.py)."""
    sc, row = e["scene"], e["priv"][t]
    ex, ez = float(row[0]), float(row[1])
    x, z = float(row[2 + 5 * slot]), float(row[3 + 5 * slot])
    if sc["objects"][slot]["shape"] == "ball":
        return math.hypot(ex - x, ez - z) - C.effector_radius - C.ball_radius
    dx = abs(ex - x) - C.block_half
    dz = abs(ez - z) - C.block_half
    if dx > 0 or dz > 0:
        d = math.hypot(max(dx, 0.0), max(dz, 0.0))
    else:
        d = max(dx, dz)
    return d - C.effector_radius


def oracle_done(e, t, slot, dest):
    """The DONE label: delivered and the effector >= 1 u clear."""
    return oracle_delivered(e, t, slot, dest) and oracle_gap(e, t,
                                                             slot) >= 1.0


def _split_prompt(p):
    assert p[0] in T.VERBS
    k = next(i for i in range(1, len(p)) if p[i] in T.PREPS)
    return tuple(p[1:k]), tuple(p[k + 1:])


# ---------------------------------------------------------------- tests

def test_held_track_equals_live_engine(corpus):
    n_lat = 0
    for e in corpus:
        info = F.scene_info(e["scene"])
        got = F.held_track(C, info, e["priv"], e["prop"])
        assert list(got) == list(e["latched"])
        n_lat += int((e["latched"] >= 0).sum())
    assert n_lat > 200            # carries happen in this corpus


def test_success_frames_are_delivered(corpus):
    """At a successful episode's end (truth tracker fired), every commanded
    pair is delivered by the single-frame rule."""
    n = 0
    for e in corpus:
        if not e["success"]:
            continue
        f = F.episode_facts(C, e["scene"], e["priv"][-1:], e["prop"][-1:])[0]
        task = e["task"]
        pairs = task.pairs if hasattr(task, "pairs") else (
            (task.obj_slot, task.goal_slot),)
        for slot, goal in pairs:
            dest = ("pedestal" if goal == "ped" else
                    f.objects[1 - slot].colour if goal == "obj" else
                    f.tiles[0 if goal == "tile_a" else 1].colour)
            assert F.delivered(C, f, f.objects[slot], dest), (e["scene"],
                                                              slot, dest)
            n += 1
    assert n >= 60


def _split_clauses(prompt):
    parts, cur = [], []
    for w in prompt:
        if w == "then":
            parts.append(tuple(cur))
            cur = []
        else:
            cur.append(w)
    return parts + [tuple(cur)]


def oracle_refusal(f, pairs):
    """Stack legality written out by cases: the first stack clause that
    names its own object, a ball base, or (two clauses) is not the second
    clause on the first clause's object."""
    shapes = {o.colour: o.shape for o in f.objects}
    for k, (oc, dw) in enumerate(pairs):
        if dw not in OBJ_COLOR_NAMES:
            continue
        if oc == dw:
            return [oc, "twice", "."]
        if shapes[dw] == "ball":
            return [dw, "is", "a", "ball", "."]
        if len(pairs) == 2 and not (k == 1 and pairs[0][0] == dw):
            return [dw, "not", "first", "."]
    return None


def oracle_grounding(e, t, f, prompt):
    trace, pairs, ok = oracle_enum(e, t), [], True
    for words in _split_clauses(prompt):
        op, dp = _split_prompt(words)
        oc, dw = oracle_object(f, op), oracle_dest(f, dp)
        trace += list(op) + ["is", oc or "none", "."]
        if dp != ("the", "pedestal"):
            trace += list(dp) + ["is", dw or "none", "."]
        ok = ok and oc is not None and dw is not None
        pairs.append((oc, dw))
    if not ok:
        return trace, ["none"], pairs
    why = oracle_refusal(f, pairs)
    if why is not None:
        return trace + why, ["cannot"], pairs
    ans = list(pairs[0]) + (["then"] + list(pairs[1]) if len(pairs) > 1
                            else [])
    return trace, ans, pairs


def test_grounding_matches_oracle(frames):
    n_invalid = n = n_two = n_stack = n_cannot = 0
    for k, (e, t, f) in enumerate(frames):
        for split in T.SPLITS:
            s = T.gen_grounding(f, rng_for(f"lt/g/{split}/{k}"), split, 300,
                                200, 300)
            tr, ans, pairs = oracle_grounding(e, t, f, s.prompt)
            assert list(s.answer) == ans, (s, f)
            assert list(s.trace) == tr, (s.trace, tr)
            assert len(s.answer) <= T.MAX_ANSWER_WORDS
            combos = [tuple(x.split("+")) for x in s.meta["combos"]]
            assert len(combos) == s.meta["n_clauses"] == len(pairs)
            held = T.HELDOUT_COMBOS + T.HELDOUT_STACK_COMBOS
            assert all((cb in held) == (split == "heldout_refs")
                       for cb in combos)
            n += 1
            if s.meta["stack"]:
                n_stack += 1
                n_cannot += ans == ["cannot"]
                continue
            if ans != ["none"]:
                ids = [(OBJ_COLOR_NAMES.index(oc),
                        4 if dw == "pedestal" else TILE_COLOR_NAMES.index(dw))
                       for oc, dw in pairs]
                assert s.meta["pair_heldout"] == any(i in NEVER_TRAINED
                                                     for i in ids)
                if len(pairs) == 2:      # distinct objects and destinations
                    assert pairs[0][0] != pairs[1][0]
                    assert pairs[0][1] != pairs[1][1]
            n_invalid += ans == ["none"]
            n_two += len(pairs) == 2
    n_place = n - n_stack
    assert 0.10 <= n_invalid / n_place <= 0.20, n_invalid / n_place
    assert 0.22 <= n_two / n_place <= 0.38, n_two / n_place
    assert 0.14 <= n_stack / n <= 0.26 and n_cannot > 20, (n_stack, n_cannot)


def test_language_holdout_never_in_train_split(frames):
    seen = set()
    for k, (_e, _t, f) in enumerate(frames):
        for j in range(5):
            s = T.gen_grounding(f, rng_for(f"lt/h/{k}/{j}"), "train", 300,
                                300, 300)
            seen |= {tuple(x.split("+")) for x in s.meta["combos"]}
    assert not seen & set(T.HELDOUT_COMBOS + T.HELDOUT_STACK_COMBOS)
    assert seen == set(T.TRAIN_COMBOS + T.TRAIN_STACK_COMBOS)


def test_done_matches_oracle(frames):
    n_yes = n_contact = 0
    for e, t, f in frames:
        for slot, dest, dist, label, deliv in T.done_candidates(C, f):
            assert label == oracle_done(e, t, slot, dest)
            assert deliv == oracle_delivered(e, t, slot, dest)
            s = T.done_sample(C, f, slot, dest)
            assert s.trace is None
            assert s.prompt == ("is", f.objects[slot].colour, "on", dest)
            assert s.answer == (("yes",) if label else ("no",))
            edges = [(3.5, "3-3.5"), (5.0, "3.5-5"), (6.5, "5-6.5"),
                     (7.0, "6.5-7")]
            want = ("le3_rest" if label else "le3_other") if dist <= 3.0 \
                else next((b for hi, b in edges if dist <= hi), "gt7")
            assert s.meta["band"] == want
            want_c = ("not_delivered" if not deliv else
                      "clear" if label else "contact")
            assert s.meta["contact"] == want_c
            n_contact += want_c == "contact"
            assert dist == pytest.approx(abs(
                f.objects[slot].x - (f.ped_x if dest == "pedestal" else
                                     f.objects[1 - slot].x
                                     if dest in OBJ_COLOR_NAMES else
                                     next(u.x for u in f.tiles
                                          if u.colour == dest))))
            n_yes += label
    assert n_yes > 20 and n_contact > 5


def _oracle_question(e, t, f, p):
    objs, tiles = list(f.objects), list(f.tiles)
    if p[:3] == ("is", "there", "a") or p[:4] == ("can", "you", "see", "a"):
        col, thing = p[-2], p[-1]
        yes = (any(u.colour == col for u in tiles) if thing == "tile"
               else any(o.colour == col and _shape_ok(o, thing) for o in objs))
        return (["there", "is", "a" if yes else "no", col, thing, "."],
                ["yes" if yes else "no"])
    if p[:3] == ("what", "colour", "is"):
        m = [o.colour for o in objs if _shape_ok(o, p[4])]
        a = "none" if not m else (m[0] if len(m) == 1 else "two")
        return ["the", p[4], "is", a, "."], [a]
    if p[:3] == ("what", "shape", "is"):
        m = [o.shape for o in objs if o.colour == p[4]]
        a = m[0] if m else "none"
        return ["the", p[4], "one", "is", a, "."], [a]
    if p[0] == "where":
        col, n = p[3], p[4]
        m = [o for o in objs if o.colour == col and (n == "one"
                                                     or _shape_ok(o, n))]
        if not m:
            st, a = ["none"], "none"
        else:
            o = m[0]
            slot = o.slot
            if e["latched"][t] == slot:
                st, a = ["held"], "held"
            else:
                on = [d for d in [u.colour for u in tiles] + ["pedestal"]
                      if oracle_delivered(e, t, slot, d)]
                half = 4.0
                other = objs[1 - slot]
                if on and on[0] != "pedestal":
                    st, a = ["on", on[0], "tile"], on[0]
                elif oracle_on_other(e, t, slot):
                    st, a = ["on", other.colour, other.shape], [
                        other.colour, other.shape]
                elif o.z <= C.ground_z + half + 0.5:
                    st, a = ["on", "floor"], "floor"
                elif abs(o.x - f.ped_x) <= C.ped_half_w + half and abs(
                        o.z - (C.ground_z + C.ped_height + half)) <= 0.5:
                    st, a = ["on", "pedestal"], "pedestal"
                else:
                    st, a = ["in", "air"], "air"
        return ["the", col, n, "is"] + st + ["."], (a if isinstance(a, list)
                                                   else [a])
    if p[:3] == ("what", "is", "on") or (p[:2] == ("is", "the")
                                         and p[4] == "on"):
        return _oracle_on_question(e, t, f, p)
    if p[-1] == "holding":
        h = int(e["latched"][t])
        if h < 0:
            return ["holding", "nothing", "."], ["nothing"]
        o = objs[h]
        return ["holding", o.colour, o.shape, "."], [o.colour, o.shape]
    if p[:2] == ("how", "many"):
        w = {"blocks": "block", "cubes": "cube", "balls": "ball"}[p[2]]
        n = str(sum(_shape_ok(o, w) for o in objs))
        return ["number", "of", p[2], "is", n, "."], [n]
    if p[:3] == ("which", "is", "left"):
        a, b = p[3], p[5]
        xs = {o.colour: _ux(o.x) for o in objs}
        xs.update({u.colour: _ux(u.x) for u in tiles})
        if xs[a] == xs[b]:
            return ["neither", "is", "left", "."], ["none"]
        lo, hi = (a, b) if xs[a] < xs[b] else (b, a)
        return [lo, "is", "left", "of", hi, "."], [lo]
    raise AssertionError(f"unparsed question {p}")


def _oracle_rests_on(e, t, f, o):
    """What object o rests on, from raw state: a tile colour, `pedestal`,
    the other object's colour, or None (floor, held, air)."""
    sc, row, slot = e["scene"], e["priv"][t], o.slot
    if e["latched"][t] == slot:
        return None
    x, z = float(row[2 + 5 * slot]), float(row[3 + 5 * slot])
    if z <= C.ground_z + 4.0 + 0.5:
        return next((u.colour for u in f.tiles
                     if abs(x - u.x) <= C.tol_success), None)
    if abs(x - sc["ped_x"]) <= C.ped_half_w + 4.0 and abs(
            z - (C.ground_z + C.ped_height + 4.0)) <= 0.5:
        return "pedestal"
    return f.objects[1 - slot].colour if oracle_on_other(e, t, slot) \
        else None


def _oracle_ref(f, ref):
    """(present, key) of a pedestal / tile / object reference."""
    if ref == ("the", "pedestal"):
        return True, "pedestal"
    if ref[2] == "tile":
        return any(u.colour == ref[1] for u in f.tiles), ref[1]
    return any(o.colour == ref[1] and _shape_ok(o, ref[2])
               for o in f.objects), ref[1]


def _oracle_on_question(e, t, f, p):
    if p[0] == "what":
        ref = p[3:]
        present, key = _oracle_ref(f, ref)
        if not present:
            return list(ref) + ["is", "none", "."], ["none"]
        on = [o for o in f.objects if _oracle_rests_on(e, t, f, o) == key]
        a = (["nothing"] if not on else ["two"] if len(on) > 1
             else [on[0].colour, on[0].shape])
        return ["on"] + list(ref) + ["is"] + a + ["."], a
    col, sw, ref = p[2], p[3], p[5:]
    subj = [o for o in f.objects if o.colour == col and _shape_ok(o, sw)]
    present, key = _oracle_ref(f, ref)
    if not subj:
        return ["the", col, sw, "is", "none", "."], ["none"]
    if not present:
        return list(ref) + ["is", "none", "."], ["none"]
    where, _a = _oracle_question(e, t, f, ("where", "is", "the", col, sw))
    return where, ["yes" if _oracle_rests_on(e, t, f, subj[0]) == key
                   else "no"]


def test_questions_match_oracle(frames):
    seen = set()
    for k, (e, t, f) in enumerate(frames):
        for q in T.QTYPES:
            s = T.question_sample(f, rng_for(f"lt/q/{q}/{k}"), q)
            step, ans = _oracle_question(e, t, f, s.prompt)
            assert list(s.answer) == ans, (s, ans)
            assert list(s.trace) == oracle_enum(e, t) + step, (s.trace, step)
            assert 1 <= len(s.answer) <= T.MAX_ANSWER_WORDS
            seen.add((q, s.answer))
    # both yes and no, all three counts, held and nothing appear
    for want in [("exist_is", ("yes",)), ("exist_is", ("no",)),
                 ("count", ("0",)), ("count", ("1",)), ("count", ("2",)),
                 ("holding", ("nothing",)), ("where", ("held",)),
                 ("where", ("floor",)), ("colour_of_shape", ("two",)),
                 ("is_on", ("yes",)), ("is_on", ("no",)),
                 ("is_on", ("none",)), ("what_on", ("nothing",)),
                 ("what_on", ("none",))]:
        assert want in seen, want
    # an object resting on the other object is asked about and answered
    assert any(q == "where" and len(a) == 2 for q, a in seen)
    assert any(q == "what_on" and len(a) == 2 for q, a in seen)


def test_vocabulary_closure_and_lengths(frames):
    tok = Tokenizer.from_words(T.declared_words())
    words = set(T.declared_words())
    longest = 0
    for k, (_e, _t, f) in enumerate(frames):
        rng = rng_for(f"lt/v/{k}")
        for s in (T.gen_grounding(f, rng, "train", 500, 300, 300),
                  T.gen_grounding(f, rng, "heldout_refs", 500, 300, 300),
                  T.gen_done(C, f, rng), T.gen_question(f, rng, 300)):
            used = set(s.prompt) | set(s.answer) | set(s.trace or ())
            assert used <= words, used - words
            assert len(s.answer) <= T.MAX_ANSWER_WORDS
            ids = prepare_input_sequence(tok, s.prompt, s.trace, s.answer)[0]
            assert tok.unk_token_id not in ids
            longest = max(longest, len(ids))
    assert tok.n_unk == 0
    assert longest <= 200


def test_generators_are_deterministic(frames):
    _e, _t, f = frames[0]
    for mk in (lambda r: T.gen_grounding(f, r, "train", 300, 300, 300),
               lambda r: T.gen_done(C, f, r),
               lambda r: T.gen_question(f, r, 300)):
        assert mk(rng_for("lt/det")) == mk(rng_for("lt/det"))


# ---------------------------------------------------------------- what now

def _own_pairs(e):
    """The episode's instruction(s) as (colour, destination word)."""
    task = e["task"]
    slots = task.pairs if hasattr(task, "pairs") else (
        (task.obj_slot, task.goal_slot),)
    sc = e["scene"]
    out = []
    for o, g in slots:
        col = OBJ_COLOR_NAMES[sc["objects"][o]["color_idx"]]
        dest = ("pedestal" if g == "ped" else
                OBJ_COLOR_NAMES[sc["objects"][1 - o]["color_idx"]]
                if g == "obj" else TILE_COLOR_NAMES[
                    sc["tile_colors"][0 if g == "tile_a" else 1]])
        out.append((col, dest))
    return out


def oracle_whatnow(e, t, f, prompt):
    """Brute force on a canonical prompt from the raw scene dict and state:
    absent colour -> none; else the first clause oracle_delivered rejects."""
    sc = e["scene"]
    objs = [OBJ_COLOR_NAMES[o["color_idx"]] for o in sc["objects"]]
    tiles = [TILE_COLOR_NAMES[i] for i in sc["tile_colors"]]
    trace = oracle_enum(e, t)
    clauses = _split_clauses(prompt)
    for cl in clauses:
        assert len(cl) == 3 and cl[1] == "on"
    for cl in clauses:
        for w in (cl[0], cl[2]):
            if w != "pedestal" and w not in objs and w not in tiles:
                return trace + [w, "is", "none", "."], ["none"]
    why = oracle_refusal(f, [(cl[0], cl[2]) for cl in clauses])
    if why is not None:
        return trace + why, ["cannot"]
    for oc, _on, dw in clauses:
        ok = oracle_delivered(e, t, objs.index(oc), dw)
        trace += [oc, "on", dw, "is"] + ([] if ok else ["not"]) + [
            "done", "."]
        if not ok:
            return trace, [oc, dw]
    return trace, ["done"]


def _all_pairs(f):
    return [(o.colour, d) for o in f.objects
            for d in [u.colour for u in f.tiles] + ["pedestal"]]


def test_whatnow_matches_oracle(frames):
    """>= 300 frames (two-instruction teacher frames included): the
    episode's own instruction(s) (stack ones included), random valid clause
    pairs, single clauses, clauses naming an absent colour, and allowed
    stack prompts (single and the two-clause form)."""
    seen, n_x2 = {}, 0
    for k, (e, t, f) in enumerate(frames):
        own = _own_pairs(e)
        n_x2 += len(own) == 2
        r = np.random.default_rng(k)
        allp = _all_pairs(f)
        cells = T.frame_cells(f)
        asks = [(tuple(own), -1), ((own[0],), -1),
                (cells[r.integers(len(cells))], -1),
                (cells[r.integers(len(cells))], int(r.integers(2))),
                ((allp[r.integers(len(allp))],), 0)]
        sp, sc2 = T.stack_pairs(f), T.stack_cells(f)
        if sp:
            asks += [((sp[r.integers(len(sp))],), -1),
                     (sc2[r.integers(len(sc2))], -1),
                     (sc2[r.integers(len(sc2))], int(r.integers(2)))]
        for j, (targets, bad) in enumerate(asks):
            s = T.gen_whatnow(C, f, rng_for(f"lt/w/{k}/{j}"), targets, bad)
            tr, ans = oracle_whatnow(e, t, f, s.prompt)
            assert list(s.answer) == ans, (s, ans)
            assert list(s.trace) == tr, (s.trace, tr)
            n_cl = len(_split_clauses(s.prompt))
            assert n_cl == len(targets) == s.meta["n_clauses"]
            pairs = [tuple(p) for p in s.meta["pairs"]]
            if bad < 0:
                assert pairs == list(targets) and ans != ["none"]
                assert s.prompt == T.canonical_prompt(targets)
            else:
                assert ans == ["none"]
            want = ("none" if ans == ["none"] else "done" if ans == ["done"]
                    else "clause1" if tuple(ans) == pairs[0] else "clause2")
            assert s.meta["outcome"] == want
            seen[(n_cl, want)] = seen.get((n_cl, want), 0) + 1
    assert len(frames) >= 300 and n_x2 >= 60, n_x2
    for key in [(1, "clause1"), (1, "done"), (1, "none"), (2, "clause1"),
                (2, "clause2"), (2, "done"), (2, "none")]:
        assert seen.get(key, 0) >= 10, (key, seen)


def test_oracle_answerers_parse_back(frames):
    """tasks.oracle_grounding / oracle_whatnow / oracle_done (the
    --lang-ckpt oracle) answer generated prompts as the generators
    labelled them."""
    for k, (e, _t, f) in enumerate(frames[:120]):
        g = T.gen_grounding(f, rng_for(f"lt/gp/{k}"), "train", 500, 300,
                            300)
        assert T.oracle_grounding(f, g.prompt) == g
        s = T.gen_whatnow(C, f, rng_for(f"lt/wp/{k}"), tuple(_own_pairs(e)),
                          -1)
        assert T.oracle_whatnow(C, f, s.prompt) == s
        assert T.oracle_whatnow(C, f, ("put", "the", "blob")).answer == (
            "none",)
        assert T.oracle_grounding(f, ("put", "the", "blob")).answer == (
            "none",)
        for slot, dest, _d, label, _dv in T.done_candidates(C, f):
            got = T.oracle_done(C, f, ("is", f.objects[slot].colour, "on",
                                       dest))
            assert got.answer == (("yes",) if label else ("no",))


def test_whatnow_vocabulary_closure(frames):
    tok = Tokenizer.from_words(T.declared_words())
    words = set(T.declared_words())
    assert {"then", "done", "not"} <= words
    longest = 0
    for k, (e, _t, f) in enumerate(frames):
        cell = T.frame_cells(f)[k % 12]
        for targets, bad in ((cell, -1), (cell, 1), (tuple(_own_pairs(e)),
                                                     -1)):
            s = T.gen_whatnow(C, f, rng_for(f"lt/wv/{k}"), targets, bad)
            used = set(s.prompt) | set(s.answer) | set(s.trace)
            assert used <= words, used - words
            ids = prepare_input_sequence(tok, s.prompt, s.trace, s.answer)[0]
            assert tok.unk_token_id not in ids
            longest = max(longest, len(ids))
    assert longest <= 200
