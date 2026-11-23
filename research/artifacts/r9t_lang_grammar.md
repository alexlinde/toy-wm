# R9 #44 — language-layer grammar additions (stacking, two question types)

Source of truth: `toy_wm/lang/tasks.py` (generators), `toy_wm/lang/facts.py`
(single-frame rules), `toy_wm/lang/loop.py` (answer -> policy ids). This page
lists only what #44 adds or changes; everything else is as before.

## Vocabulary

Three new words: `cannot` (the refusal answer), `twice`, `first` (refusal
trace steps). Declared words 130 -> 133; vocabulary size (13 specials +
words) 143 -> 146. Every other new prompt/trace/answer reuses existing words.

## Single-frame facts (labels)

New resting state, checked after floor / tile / pedestal and before `air`:
object X rests ON the other object B iff X is not held, B is a **block**,
`|x_X - x_B| <= block_half (4)` and `|z_X - (z_B + 4 + half_X)| <= 0.5`
(StackTracker's x and z conditions, no speed term). `resting_on` = B's colour
(object colour; object and tile colour names are disjoint). Nothing rests on
a ball.

`delivered(X, B)` = resting on B (and not held); `finished` = delivered and
the effector >= 1 u (CLEAR_GAP) from X's surface — the same rule as for tiles.

## Instructions (grounding)

A destination phrase may name an object. Object-destination reference kinds
are the object reference kinds used as destinations:

| dest kind | phrasings |
|---|---|
| `obj_colour` | `the <colour> one` |
| `obj_colour_shape` | `the <colour> <block\|cube\|ball>` |
| `obj_shape` | `the <block\|cube\|ball>` |
| `obj_position` | `the left one`, `the right one`, `the <leftmost\|rightmost> <block\|cube\|ball>` |

Clause = `<verb> <object phrase> <on|onto|to> <destination phrase>` as before
(e.g. `put the green ball on the red block`, `move the left one onto the
block`). Resolution of an object destination = the object it picks out, by the
existing object rules (a tie / no match = `none`).

Phrasing strata (per clause, 16 stack combinations of object kind x object
destination kind):
- unfamiliar (`heldout_refs`), never trained: `shape+obj_position`,
  `position+obj_colour`, `colour_shape+obj_shape`, `colour+obj_colour_shape`;
- trained: the other 12.

Trace: as before, per clause `<object phrase> is <colour|none> .` then
`<destination phrase> is <colour|none> .`; then, only if every phrase
resolved and a stack is not allowed, ONE reason step. Answer:
- allowed: `<colour> <colour>` (target, base), or two-clause
  `<colour> <dest> then <colour> <colour>`;
- a phrase does not resolve (named thing absent / ambiguous): `none`
  (unchanged, takes precedence);
- not allowed: `cannot`.

Allowed forms: one stack clause whose base is a block and is not the target;
two clauses only as **"A on a tile or the pedestal, then B on A"** (A a block,
B the other object). Legality, first failing stack clause in prompt order:

| reason | trace step | example |
|---|---|---|
| base is the target itself | `<colour> twice .` | `put the red block on the red one` |
| base is a ball | `<base colour> is a ball .` | `put the red block on the green ball` |
| two clauses not of the allowed form (a stack first, or the second clause's base is not the first clause's object) | `<base colour> not first .` | `put the ball on the red block then put the red block on the cyan tile` |

Examples (scene: red block, green ball, cyan + brown tiles):
```
place the green one onto the red one     | ... the green one is green . the red one is red .         => green red
move the rightmost cube onto the green ball | ... the rightmost cube is red . the green ball is green . green is a ball . => cannot
move the red one onto the tile farthest from the pedestal then put the green ball on the rightmost block
                                         | ... the green ball is green . the rightmost block is red . => red cyan then green red
```

## Canonical instruction / what now / done

- Canonical: `<object colour> on <object colour>` for a stack clause (e.g.
  `green on red`); two clauses `red on cyan then green on red`.
- What now: unchanged rules with stack clauses (`green on red is done .` /
  `... is not done .`, answer the first undone clause `green red` or `done`);
  an absent colour -> `<colour> is none .` => `none`; a not-allowed canonical
  prompt -> the reason step => `cannot` (never asked by the loop).
- Done: `is <colour> on <object colour>` -> `yes` iff finished (no trace).

## Loop (`loop.py`)

Pair `(colour, object colour)` -> policy ids `[colour id, DEST_OBJ (5)]`.
`cannot` from grounding or what-now ends the episode as a refusal
(`grounding_cannot` / `whatnow_cannot`), like `none`.

## Questions

- `where is the <colour> <shape|one>`: an object resting on the other object
  -> trace `the <colour> <n> is on <base colour> <base shape> .`, answer
  **`<base colour> <base shape>`** (two words, as `holding` answers; a tile
  answers its colour, the pedestal `pedestal`). Previously this state was
  `in air` / `air`.
- NEW `what_on`: `what is on the pedestal` | `what is on the <tile colour>
  tile` | `what is on the <colour> <block|cube|ball>`.
  Trace `on <ref> is <answer> .`; answer `<colour> <shape>` (the object
  resting on it), `nothing`, or `two` (both objects rest on it). An absent
  tile / object (or colour-shape mismatch): trace `<ref> is none .`, answer
  `none`. Draw: 3 in 4 present (half with something on it when the frame has
  one), 1 in 4 absent.
- NEW `is_on`: `is the <colour> <block|cube|ball> on <the pedestal | the
  <tile colour> tile | the <colour> <block|cube|ball>>` (subject and
  destination colours differ). Trace = the subject's `where` step
  (`the <colour> <shape> is <state> .`); answer `yes` iff it rests on that
  destination (resting_on: tile = on the floor within 5 u of it, pedestal =
  on its top, object = the rule above), else `no`. Absent subject or
  destination: trace `<first absent ref> is none .`, answer `none`. Draw:
  3 in 4 present with yes / no balanced (wanted answer first), 1 in 4 absent.
  (Note `is red on green` with no `the` is the done prompt; `is the red
  ball on the green block` is this question.)

## New CLI flags (all required; train and evaluate share them)

| flag | meaning | train | evaluate |
|---|---|---|---|
| `--grounding-stack-permille` | grounding prompts with a stack clause | 250 | forced (pass 250) |
| `--grounding-refusal-permille` | of those, refused (`cannot`) | 250 | 250 |
| `--done-stack-permille` | done samples asking a stack clause | 200 | forced (pass 200) |
| `--whatnow-stack-permille` | what-now samples with stack clauses | 250 | forced (pass 250) |
| `--whatnow-stack-two-permille` | of those, the two-clause form | 300 | 300 |
| `--question-new-permille` | questions of type what_on / is_on | 300 | forced (pass 300) |
| `--question-stacked-permille` | where/what_on/is_on asked on a frame with one object resting on the other | 250 | 500 |

Evaluate only (required): `--n-stack-grounding 4000 --n-stack-done 4000
--n-stack-whatnow 3000 --n-new-question 3000 --n-where-stacked 1000`.
"forced": evaluate draws the existing strata with every #44 knob at 0
(exactly the pre-#44 draws) and the new strata with these shares at 1000;
two-clause share of stack grounding = `--grounding-two-permille`.
The training and validation corpora must contain stack episodes (the stack
done and what-now draws refuse a corpus without stacked yes-candidates).
