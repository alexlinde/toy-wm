# R9 #44: the world model and the chooser for a stack instruction (note for the web twin)

Lab code: `research/artifacts/r9h_chooser.py` (`goal_at`, `stack_goal`, `score_of`,
`read_columns`, `wm_positions`), `scripts/export_wm_web.py`. Tests:
`tests/test_wm_stack.py`.

## What reaches the predictor

Nothing new. The predictor (`slots`) reads frames t and t-1, proprioception and the
executed actions only; it has no instruction or goal input (`toy_wm/wm/model.py`: the
trunk runs with a zero FiLM vector). A stack instruction changes only what the chooser
reads from the forecast and how it scores it. The exported graphs, `<id>_encode.onnx`
(obs_t, obs_tm1, proprio -> z, read) and `<id>_roll.onnx` (z, actions -> z8, read8),
keep the same inputs, outputs and shapes. A stacked state (a ball resting on a block's
top, world v6) is learned from episodes; the read-out layout does not change (colour
c at [2c, 2c+1], effector at [8, 9, 10]; world units = (v + 1) * 32).

## Positions per plan

The chooser now reads six numbers per plan from the 8-step forecast `read8`:

    (obj_x, obj_z, eff_x, eff_z, base_x, base_z)
     = denorm(read8[2*tc], read8[2*tc+1], read8[8], read8[9], read8[2*bc], read8[2*bc+1])

tc = the instructed object's colour id, bc = the OTHER object's colour id (the base of a
stack instruction). For a tile or the pedestal the last two are read but not used.

## Score for a stack instruction (destination id 5, `DEST_OBJ`), exact arithmetic

    half_t = ball_radius if the target is a ball, else block_half
    half_b = block_half                        (the base of a legal stack is a block)
    gx = base_x                                (the FORECAST base, this plan)
    gz = base_z + half_b + half_t              (resting on its top: truth.rests_on's geometry)
    d  = hypot(obj_x - gx, obj_z - gz)
    g  = hypot(eff_x - obj_x, eff_z - obj_z)
    score = (roundHalfEven(d / 0.25) * 0.25, g)
    chosen = argmin over plans of (score[0], score[1], index)

This is the norm of the tile and pedestal scores: they also use the Euclidean distance
to a resting point, hypot(obj_x - goal_x, obj_z - (ground_z [+ ped_height] + half_t)),
rounded to 0.25 u, tie by g. The only difference is that the resting point comes from the
same forecast as the target (the base can move) instead of being a fixed point of the
scene. The scene's `goal_x` for a stack (the base's START x) is never used. Example: a
target 3 u above the base's top scores 3.0; a target on the ground beside a
grounded base, 8 u away, scores hypot(8, 2 * block_half) = hypot(8, 8) = 11.31 -> 11.25
(the vertical gap is 2 * block_half whatever the target's shape); resting on top scores 0.

Placement instructions score exactly as before (bit-identical; frozen cases in
`tests/test_wm_stack.py`). `goal_of` refuses a stack (it has no fixed goal) and the
lab's `kin` forecast refuses a stack (no object-on-object contact). The simulator
reference (`--forecast sim`) scores the same quantity from the simulated future: the
target and the base bodies after the plan's 8 steps in a copy of the world.

## Export changes (`scripts/export_wm_web.py`)

- Graphs: unchanged (same inputs, outputs, shapes).
- `manifest.json` `chooser` gains `positions` (the six names above), `dest_obj: 5` and
  `stack_goal` (a one-line description). Existing fields unchanged.
- `web/fixtures/wm_io.json` rows: `pos_lab` is now [K, 6] (base_x, base_z appended);
  new `base_color`, `goal_kind` ("tile" | "ped" | "obj") and `goals` ([K, 2], the point
  each candidate's score measured to); `goal` is null for a stack row. A fixture with
  stack rows appears only if `--sets` includes stack episodes; the current test
  (`goalOf` on every row) would need the stack branch before such rows are exported.

## What the page needs (web/lib/wm.ts; not edited here)

- `goalOf` returns null for dest 5 today, so the chooser silently stays off for a stack.
  It needs a stack branch: the goal per plan is
  `[base_x, base_z + C.blockHalf + objectHalfWidth(target.shape)]` with base_x, base_z
  from `r.slots[bc]` of that plan's forecast (the base = the object whose colour is not
  `instr[0]`); then `scoreOf` as today on that per-plan goal.
- `chooserPositions` should carry the base slot (six numbers, as the lab).
- Live line for a stack: the chosen plan's predicted horizontal distance from the target
  to the forecast base, `|obj_x - base_x|` of that plan (the measure `goalDistance` uses
  for a tile, so it compares with the read-out's distance), worded
  `predicted N units from the <colour> <shape>` (e.g. "from the green block"); `dest` 5
  needs the base's colour and shape, not a tile name. Optional second number if wanted:
  the height above the resting point, `obj_z - (base_z + half_b + half_t)`; the truth rule
  wants |dx| <= 4 u (block_half) and |dz| <= 0.5 u.
