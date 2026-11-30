"""Sample generators for the language layer: GROUNDING (with a trace), DONE (no
trace), QUESTIONS (with a trace) and WHAT NOW (with a trace; one or two
instruction clauses joined by `then`).

Each generator is a pure function of (constants, facts, an in-repo PCG32
SceneRandom) and returns a Sample: prompt words, trace words or None,
answer words (<= 5), a kind and metadata for stratified evaluation. Every
draw is an integer draw (randbelow), so a (seed path, facts) pair always
gives the same sample.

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
               stack clause is not allowed (grounding.legality), one reason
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

Modules: common (words, hold-outs, the Sample), grounding, done, questions,
whatnow, oracle (answers from the rules).
"""

from toy_wm.lang.tasks.common import (ALL_DEST_KINDS, CANNOT, CANON_SHAPE,
                                      DEST_REF_KINDS, DONE, HELDOUT_COMBOS,
                                      HELDOUT_STACK_COMBOS, KINDS,
                                      MAX_ANSWER_WORDS, MAX_CLAUSES, MAX_UX,
                                      NONE, OBJ_COLOURS, OBJ_DEST_KINDS,
                                      OBJ_REF_KINDS, PREPS, REFUSAL_REASONS,
                                      SHAPE_PLURALS, SHAPE_WORDS, SPLITS,
                                      Sample, THEN, TILE_COLOURS,
                                      TRAIN_COMBOS, TRAIN_STACK_COMBOS, VERBS,
                                      declared_words, enumeration)
from toy_wm.lang.tasks.grounding import (Unphraseable, clauses_prompt,
                                         dest_phrasings, frame_cells,
                                         gen_grounding, gen_stack_grounding,
                                         grounding_from_clauses,
                                         invalid_clause, is_stack_clause,
                                         legality, obj_phrasings,
                                         order_refusal_cells, phrase_for_pair,
                                         refusal_pairs, resolve_dest,
                                         stack_cells, stack_pairs)
from toy_wm.lang.tasks.done import (CONTACT_CLASSES, DONE_BANDS,
                                    contact_class, done_candidates,
                                    done_dests, done_sample, gen_done)
from toy_wm.lang.tasks.questions import (LOCATION_QTYPES, QTYPES, QTYPES_NEW,
                                         QTYPES_OLD, THINGS, draw_qtype,
                                         gen_question, question_sample)
from toy_wm.lang.tasks.whatnow import (WHATNOW_OUTCOMES, canonical_prompt,
                                       gen_whatnow, whatnow_from_pairs)
from toy_wm.lang.tasks.oracle import (oracle_done, oracle_grounding,
                                      oracle_whatnow, parse_canonical,
                                      parse_clause)

__all__ = [
    "ALL_DEST_KINDS", "CANNOT", "CANON_SHAPE", "CONTACT_CLASSES",
    "DEST_REF_KINDS", "DONE", "DONE_BANDS", "HELDOUT_COMBOS",
    "HELDOUT_STACK_COMBOS", "KINDS", "LOCATION_QTYPES", "MAX_ANSWER_WORDS",
    "MAX_CLAUSES", "MAX_UX", "NONE", "OBJ_COLOURS", "OBJ_DEST_KINDS",
    "OBJ_REF_KINDS", "PREPS", "QTYPES", "QTYPES_NEW", "QTYPES_OLD",
    "REFUSAL_REASONS", "SHAPE_PLURALS", "SHAPE_WORDS", "SPLITS", "Sample",
    "THEN", "THINGS", "TILE_COLOURS", "TRAIN_COMBOS", "TRAIN_STACK_COMBOS",
    "Unphraseable", "VERBS", "WHATNOW_OUTCOMES", "canonical_prompt",
    "clauses_prompt", "contact_class", "declared_words", "dest_phrasings",
    "done_candidates", "done_dests", "done_sample", "draw_qtype",
    "enumeration", "frame_cells", "gen_done", "gen_grounding",
    "gen_question", "gen_stack_grounding", "gen_whatnow",
    "grounding_from_clauses", "invalid_clause", "is_stack_clause",
    "legality", "obj_phrasings", "oracle_done", "oracle_grounding",
    "oracle_whatnow", "order_refusal_cells", "parse_canonical",
    "parse_clause", "phrase_for_pair", "question_sample", "refusal_pairs",
    "resolve_dest", "stack_cells", "stack_pairs", "whatnow_from_pairs",
]
