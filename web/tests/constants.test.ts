import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { E } from "../lib/engine";
import { EXEC_HORIZON } from "../lib/policy";
import * as R from "../lib/raster";
import { C, TILE_COLORS, WORLD_VERSION } from "../lib/scenes";
import * as S4 from "../lib/scenes4";

// Every literal the TS twin mirrors from Python, against the values
// scripts/export_web.py read from the Python modules (fixtures/
// constants.json). A Python-side constant change fails here until the
// twin follows.
const fx = JSON.parse(readFileSync("fixtures/constants.json", "utf8"));
const P = fx.physics;

describe("mirrored constants (Python is the source of truth)", () => {
  it("world version", () => {
    expect(WORLD_VERSION).toBe(fx.world_version);
  });

  it("physics + truth constants (scenes.ts C)", () => {
    const want: Record<keyof typeof C, unknown> = {
      ballRadius: P.ball_radius, blockHalf: P.block_half,
      effectorRadius: P.effector_radius, groundZ: P.ground_z,
      wallXLo: P.wall_x_lo, wallXHi: P.wall_x_hi, effXLo: P.eff_x_lo,
      effXHi: P.eff_x_hi, effZLo: P.eff_z_lo, effZHi: P.eff_z_hi,
      maxStep: P.max_step, tolSuccess: P.tol_success, vSettle: P.v_settle,
      holdSteps: P.hold_steps, tMax: P.t_max,
      tMaxTwoStage: P.t_max_two_stage, gravity: P.gravity, dt: P.dt,
      substeps: P.substeps, latchGap: P.latch_gap, pedHalfW: P.ped_half_w,
      pedHeight: P.ped_height, tileHalfW: P.tile_half_w,
      ballMass: P.ball_mass, blockMass: P.block_mass,
    };
    expect({ ...C }).toEqual(want);
    expect(TILE_COLORS).toEqual(P.tile_colors);
  });

  it("engine constants (engine.ts E)", () => {
    const want: Record<keyof typeof E, unknown> = {
      gravity: P.gravity, dt: P.dt, substeps: P.substeps,
      airDampSub: P.air_damp_sub, muBlockGround: P.mu_block_ground,
      ballRollDecaySub: P.ball_roll_decay_sub, muObjObj: P.mu_obj_obj,
      restitution: P.restitution, vMaxObject: P.v_max_object,
      effectorRadius: P.effector_radius, maxStep: P.max_step,
      latchGap: P.latch_gap, pedHalfW: P.ped_half_w,
      pedHeight: P.ped_height, groundZ: P.ground_z, wallXLo: P.wall_x_lo,
      wallXHi: P.wall_x_hi, effXLo: P.eff_x_lo, effXHi: P.eff_x_hi,
      effZLo: P.eff_z_lo, effZHi: P.eff_z_hi,
    };
    expect({ ...E }).toEqual(want);
  });

  it("raster geometry and palette (raster.ts)", () => {
    const r = fx.raster;
    expect(R.ARENA_U).toBe(r.arena_u);
    expect(R.ARENA_U).toBe(P.arena_size);
    expect(R.OBS_PX).toBe(r.obs_px);
    expect(R.SS).toBe(r.ss);
    expect(R.HI).toBe(r.hi);
    expect(R.COLOR_BG).toEqual(r.color_bg);
    expect(R.COLOR_GROUND).toEqual(r.color_ground);
    expect(R.COLOR_EFFECTOR).toEqual(r.color_effector);
    expect(R.COLOR_EFFECTOR_GRIP).toEqual(r.color_effector_grip);
    expect(R.OBJECT_COLORS).toEqual(r.object_colors);
  });

  it("scene generator, colour vocabulary and pairings (scenes4.ts)", () => {
    const s = fx.scenes4;
    expect(S4.TILE_MIN_SEP).toBe(s.tile_min_sep);
    expect(S4.TILE_PED_SEP).toBe(s.tile_ped_sep);
    expect(S4.PED_FLANK).toEqual(s.ped_flank);
    expect(S4.OBJ_X_LO).toBe(s.obj_x_lo);
    expect(S4.OBJ_X_HI).toBe(s.obj_x_hi);
    expect(S4.OBJ_TILE_CLEAR).toBe(s.obj_tile_clear);
    expect(S4.OBJ_PED_CLEAR).toBe(s.obj_ped_clear);
    expect(S4.OBJ_MUTUAL_GAP).toBe(s.obj_mutual_gap);
    expect(S4.GEN4_MAX_ATTEMPTS).toBe(s.gen4_max_attempts);
    expect(S4.REC4_OFFSET).toEqual(s.rec4_offset);
    expect([...S4.GOALS4]).toEqual(s.goals);
    expect([...S4.PLACE_GOALS4]).toEqual(s.place_goals);
    expect(S4.INSTRUCTIONS4).toEqual(s.instructions);
    expect(S4.INSTRUCTIONS4_STACK).toEqual(s.instructions_stack);
    expect([...S4.OBJ_COLOR_NAMES]).toEqual(s.obj_color_names);
    expect([...S4.TILE_COLOR_NAMES]).toEqual(s.tile_color_names);
    expect(S4.DEST_PED).toBe(s.dest_ped);
    expect(S4.DEST_OBJ).toBe(s.dest_obj);
    expect([...S4.DEST_NAMES]).toEqual(s.dest_names);
    expect(S4.NEVER_TRAINED).toEqual(s.never_trained);
    expect(S4.PAIR_LABELS).toEqual(s.pair_labels);
    expect(S4.N_OBJ_COLORS).toBe(R.OBJECT_COLORS.length);
    expect(S4.N_TILE_COLORS).toBe(TILE_COLORS.length);
  });

  it("instruction ids and the replan protocol", () => {
    expect(S4.INSTR_LEN).toBe(fx.instr.len);
    expect(S4.OBJ_NULL).toBe(fx.instr.obj_null);
    expect(S4.DEST_NULL).toBe(fx.instr.dest_null);
    expect(EXEC_HORIZON).toBe(fx.policy.exec_horizon);
  });
});
