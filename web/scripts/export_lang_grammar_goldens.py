"""Language-layer grammar goldens for the web twin (R9 amendment #44:
stacking and the two new question types): web/fixtures/lang_grammar.json.

Independent of any checkpoint (the page's model fixtures, lang_io.json and
lang_loop.json, come from scripts/export_lang_web.py and the checkpoint
it exports). This file pins what the TS grammar twin (web/lib/facts.ts,
phrases.ts, grammar.ts, lang.ts) mirrors:
  vocab     the code's vocabulary (system.tasks_vocab: specials, then
            sorted(tasks.declared_words()); 146 entries at #44)
  grammar   word sets, phrasings, reference kinds and combinations
  frames    hand-built frames (scene, body positions, effector, grip,
            held slot) with Python's facts (resting_on per object)
  cases     per frame: prompt -> trace and answer by the lab's own
            generators: hand-picked grounding prompts (every refusal
            reason, both new destination phrasings) plus draws of
            gen_grounding / gen_stack_grounding (both splits); canonical
            what-now prompts (whatnow_from_pairs, incl. `cannot` and
            `none`); every done candidate (done_sample) and absent
            colours (oracle_done); every question type drawn with
            question_sample.

Run from the repo root:
  uv run python web/scripts/export_lang_grammar_goldens.py
"""
import json
import os

from toy_wm.lang import tasks
from toy_wm.lang.facts import PEDESTAL, frame_facts, scene_info
from toy_wm.lang.system import tasks_vocab
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.rng import rng_for

OUT = os.path.join(os.path.dirname(__file__), "..", "fixtures",
                   "lang_grammar.json")
REST = C.ground_z + 4.0               # a body resting on the floor
ON_BLOCK = REST + 8.0                 # a body resting on a resting block
ON_PED = C.ground_z + C.ped_height + 4.0
FAR = (55.0, 50.0)                    # the effector well clear
N_GROUNDING = 24                      # draws per split per frame
N_QUESTION = 4                        # draws per question type per frame


def frame(name, shapes, colours, tiles, tile_colours, ped_x, bodies,
          eff=FAR, grip=False, held=-1):
    return {"name": name,
            "scene": {"objects": [{"shape": s, "color_idx": c}
                                  for s, c in zip(shapes, colours)],
                      "tile_xa": tiles[0], "tile_xb": tiles[1],
                      "tile_colors": list(tile_colours), "ped_x": ped_x},
            "bodies": [list(b) for b in bodies], "eff": list(eff),
            "grip": grip, "held": held}


FRAMES = [
    # the grammar note's scene: red block, green ball, cyan + brown tiles
    frame("block_ball", ("block", "ball"), (0, 1), (30.0, 46.0), (2, 3),
          14.0, [(36.0, REST), (24.0, REST)]),
    # the green ball resting on the red block, which stands on the cyan
    # tile (the block is on its tile, the ball is on the block)
    frame("ball_on_block", ("block", "ball"), (0, 1), (30.0, 46.0), (2, 3),
          14.0, [(30.0, REST), (31.5, ON_BLOCK)]),
    # two blocks, the blue one on the pink one; the gripper touching it
    frame("block_on_block", ("block", "block"), (2, 3), (24.0, 50.0), (0, 1),
          38.0, [(51.0, ON_BLOCK), (50.0, REST)], eff=(51.0, 25.5)),
    # two balls: nothing can be stacked
    frame("two_balls", ("ball", "ball"), (3, 0), (20.0, 34.0), (1, 2), 50.0,
          [(28.0, REST), (42.0, REST)]),
    # a held block above, a ball on the pedestal
    frame("held_and_ped", ("block", "ball"), (1, 2), (30.0, 46.0), (3, 0),
          14.0, [(40.0, 30.0), (14.5, ON_PED)], eff=(40.0, 37.0), grip=True,
          held=0),
    # both objects on one tile (what is on it: two); a ball off-centre on
    # a block (perched: in air)
    frame("both_on_tile", ("block", "block"), (0, 2), (30.0, 50.0), (3, 2),
          14.0, [(26.0, REST), (34.0, REST)]),
    frame("perched", ("block", "ball"), (3, 1), (24.0, 44.0), (0, 1), 54.0,
          [(32.0, REST), (37.0, ON_BLOCK - 1.0)]),
]


def facts_of(fr):
    info = scene_info(fr["scene"])
    row = [fr["eff"][0], fr["eff"][1]]
    for x, z in fr["bodies"]:
        row += [x, z, 0.0, 0.0, 0.0]
    return frame_facts(C, info, row, fr["grip"], fr["held"])


def hand_grounding(f) -> list:
    """Prompts that show each new form: a stack by both new destination
    phrasings, every refusal reason, the two-clause stack, a `none`."""
    a, b = f.objects
    out = [
        f"put the {a.colour} one on the {b.colour} {b.shape}",
        f"move the {b.colour} {b.shape} onto the {a.colour} one",
        f"place the {a.colour} one on the {a.colour} {a.shape}",     # twice
        f"put the {b.colour} one onto the left one",
        f"push the {a.colour} {a.shape} to the leftmost {b.shape}",
        f"put the {a.colour} one on the pedestal then put the "
        f"{b.colour} {b.shape} on the {a.colour} {a.shape}",
        f"put the {b.colour} {b.shape} on the {a.colour} one then put "
        f"the {a.colour} one on the pedestal",                       # order
        f"put the {a.colour} one on the {f.tiles[0].colour} tile then "
        f"put the {a.colour} one on the {b.colour} one",              # order
        "put the pink cube on the red ball",
    ]
    return [p.split() for p in out]


def whatnow_prompts(f) -> list:
    a, b = f.objects
    t0 = f.tiles[0].colour
    pairs = [[(a.colour, b.colour)], [(b.colour, a.colour)],
             [(a.colour, a.colour)],
             [(a.colour, t0), (b.colour, a.colour)],
             [(b.colour, PEDESTAL), (a.colour, b.colour)],
             [(a.colour, b.colour), (b.colour, t0)],
             [(a.colour, PEDESTAL)], [(b.colour, t0)]]
    absent = next(c for c in tasks.OBJ_COLOURS
                  if c not in (a.colour, b.colour))
    pairs.append([(a.colour, absent)])
    return pairs


def sample_row(fi, kind, s):
    return {"frame": fi, "kind": kind, "prompt": list(s.prompt),
            "trace": list(s.trace) if s.trace is not None else None,
            "answer": list(s.answer),
            "meta": {k: s.meta[k] for k in ("gold", "refusal", "qtype",
                                            "answer_kind", "stack")
                     if k in s.meta}}


def main():
    rows = []
    frames_out = []
    for fi, fr in enumerate(FRAMES):
        f = facts_of(fr)
        frames_out.append({**fr, "resting_on": [o.resting_on
                                                for o in f.objects]})
        seen = set()

        def add(kind, s):
            key = (kind, tuple(s.prompt))
            if key not in seen:
                seen.add(key)
                rows.append(sample_row(fi, kind, s))
        for words in hand_grounding(f):
            add("grounding", tasks.oracle_grounding(f, words))
        for split in tasks.SPLITS:
            rng = rng_for(f"webgrammar/{fr['name']}/grounding/{split}")
            for _ in range(N_GROUNDING):
                try:
                    s = tasks.gen_grounding(f, rng, split, 300, 600, 300)
                except (tasks.Unphraseable, RuntimeError):
                    continue
                add("grounding", s)
        for pairs in whatnow_prompts(f):
            add("whatnow", tasks.whatnow_from_pairs(C, f, pairs))
        for slot, dest, *_ in tasks.done_candidates(C, f):
            add("done", tasks.done_sample(C, f, slot, dest))
        absent = next(c for c in tasks.OBJ_COLOURS
                      if c not in [o.colour for o in f.objects])
        add("done", tasks.oracle_done(C, f, ("is", absent, "on", PEDESTAL)))
        add("done", tasks.oracle_done(C, f, ("is", f.objects[0].colour, "on",
                                             absent)))
        for qt in tasks.QTYPES:
            rng = rng_for(f"webgrammar/{fr['name']}/question/{qt}")
            for _ in range(N_QUESTION):
                add("question", tasks.question_sample(f, rng, qt))
    grammar = {
        "obj_colours": list(tasks.OBJ_COLOURS),
        "tile_colours": list(tasks.TILE_COLOURS),
        "obj_ref_kinds": list(tasks.OBJ_REF_KINDS),
        "dest_ref_kinds": list(tasks.DEST_REF_KINDS),
        "obj_dest_kinds": list(tasks.OBJ_DEST_KINDS),
        "dest_phrasings": {k: [list(p) for p in tasks.dest_phrasings(k)]
                           for k in tasks.ALL_DEST_KINDS},
        "heldout_combos": [list(c) for c in tasks.HELDOUT_COMBOS],
        "heldout_stack_combos": [list(c) for c in tasks.HELDOUT_STACK_COMBOS],
        "cannot": tasks.CANNOT,
        "refusal_reasons": list(tasks.REFUSAL_REASONS),
        "qtypes": list(tasks.QTYPES),
        "declared_words": sorted(tasks.declared_words()),
    }
    with open(OUT, "w") as fh:
        json.dump({"vocab": tasks_vocab(), "grammar": grammar,
                   "frames": frames_out, "cases": rows}, fh,
                  separators=(",", ":"))
    by = {}
    for r in rows:
        k = r["kind"] + "/" + (r["meta"].get("gold")
                               or r["meta"].get("qtype") or r["answer"][0])
        by[k] = by.get(k, 0) + 1
    print(len(tasks_vocab()), "vocab;", len(rows), "cases;",
          [fr["resting_on"] for fr in frames_out])
    print(sorted(by.items()))
    print("refusals:", sorted({r["meta"]["refusal"] for r in rows
                               if r["meta"].get("refusal")}))


main()
