"""Truth golden cases for the stack rule and the loaded-block settle rule
(R9 design #44 / #45; web/fixtures/truth_v6_goldens.json).

Each case: a scene (the fields the TS twin binds instructions on), the
bound instruction(s) as (object slot, goal slot), and a sequence of engine
states (exact doubles: eff_x, eff_z, then per body x, z, vx, vz). The
lab's tracker (eval/truth.py make_tracker; float32 priv_state rows, as
rollout feeds it) is updated on every state; the case records its
per-step condition (`ok`, the tracker's hold > 0 after the update) and
the first step it fired (-1: never). The TS twin
(web/lib/episode.ts CommandTracker / PairsTracker) must give the same
per-step conditions and firing step (tests/truth_v6.test.ts).

Physics cases run the lab Engine (world v6) from a hand-built start with
the gripper parked high up; static cases hold one hand-built state.

Run from the repo root:
  uv run python web/scripts/export_truth_v6_goldens.py
"""
import json
import os

import numpy as np

from toy_wm.eval.truth import make_tracker, settled
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.engine import Engine
from toy_wm.world.scenes import ObjectSpec
from toy_wm.world.scenes4 import (Scene4Spec, bind_instruction,
                                  bind_instructions2, scene4_to_dict)

OUT = os.path.join(os.path.dirname(__file__), "..", "fixtures",
                   "truth_v6_goldens.json")
EFF = (50.0, 50.0)
PED_X = 15.0
TILE_A, TILE_B = 30.0, 48.0
STEPS = 60


def scene(shapes, colours, xs) -> Scene4Spec:
    return Scene4Spec(
        scene_id="truthv6", seed_path="truthv6/0",
        objects=tuple(ObjectSpec(shape=s, color_idx=c, x0=x)
                      for s, c, x in zip(shapes, colours, xs)),
        tile_xa=TILE_A, tile_xb=TILE_B, tile_colors=(2, 3), ped_x=PED_X,
        eff_x0=EFF[0], eff_z0=EFF[1])


def half(shape: str) -> float:
    return C.ball_radius if shape == "ball" else C.block_half


def state_of(e: Engine) -> list:
    out = [e.eff_x, e.eff_z]
    for b in e.bodies:
        out.extend([b.x, b.z, b.vx, b.vz])
    return out


def priv_of(st: list) -> np.ndarray:
    row = [st[0], st[1]]
    for i in range((len(st) - 2) // 4):
        x, z, vx, vz = st[2 + 4 * i: 6 + 4 * i]
        row.extend([x, z, 0.0, vx, vz])
    return np.array(row, dtype=np.float32)


def physics_states(sc: Scene4Spec, zs: list, steps: int) -> list:
    """Bodies at (x0, z) per object, the gripper parked, `steps` idle
    control steps (grip open); the state after each step."""
    objs = [[o.shape, half(o.shape),
             C.ball_mass if o.shape == "ball" else C.block_mass, o.x0, z]
            for o, z in zip(sc.objects, zs)]
    e = Engine(C, objs, sc.eff_x0, sc.eff_z0, sc.ped_x)
    out = []
    for _ in range(steps):
        e.control_step(0.0, 0.0, False)
        out.append(state_of(e))
    return out


def run_case(name: str, sc: Scene4Spec, bound: list, states: list,
             note: str, want_fire: bool) -> dict:
    if len(bound) == 1:
        t = bind_instruction(sc, *bound[0])
    else:
        t = bind_instructions2(sc, tuple(bound))
    tr = make_tracker(C, t)
    ti = bound[0][0]
    old_hold, old_fired = 0, -1
    oks, fired = [], -1
    for k, st in enumerate(states):
        done = tr.update(priv_of(st))
        oks.append(tr.hold > 0)
        if done and fired < 0:
            fired = k
        p = priv_of(st)
        # the pre-#45 rule for a single tile / pedestal target, for the
        # record: the target's full speed test
        old_ok = (len(bound) == 1 and bound[0][1] in ("tile_a", "ped")
                  and tr.dist(p) <= C.tol_success
                  and bool(settled(C, p, ti, None))
                  and (bound[0][1] != "ped" or float(p[3 + 5 * ti])
                       >= C.ground_z + C.ped_height
                       + half(sc.objects[ti].shape) - 0.5))
        old_hold = old_hold + 1 if old_ok else 0
        if old_hold >= C.hold_steps and old_fired < 0:
            old_fired = k
    if (fired >= 0) != want_fire:
        raise SystemExit(f"{name}: tracker fired at {fired}, expected "
                         f"{'a fire' if want_fire else 'none'}")
    return {"name": name, "note": note, "scene": scene4_to_dict(sc),
            "bound": [list(b) for b in bound], "states": states,
            "ok": oks, "fired": fired,
            "fired_pre45_rule": old_fired if len(bound) == 1
            and bound[0][1] != "obj" else None}


def hold(st: list, n: int) -> list:
    return [list(st) for _ in range(n)]


def main():
    cases = []
    hb = half("block")
    hl = half("ball")
    rest_b = C.ground_z + hb
    # 1. stacked success: a ball dropped 2 u off a block's centre comes
    #    to rest on its flat top (world v6); "red ball on the green block"
    sc = scene(("ball", "block"), (0, 1), (22.0, 20.0))
    st = physics_states(sc, [30.0, rest_b], STEPS)
    cases.append(run_case("stack_success", sc, [(0, "obj")], st,
                          "ball dropped 2 u off the block's centre rests "
                          "on it: the stack rule fires", True))
    # 2. block on block, dropped 3 u off centre
    sc = scene(("block", "block"), (2, 3), (43.0, 40.0))
    st = physics_states(sc, [30.0, rest_b], STEPS)
    cases.append(run_case("stack_block_on_block", sc, [(0, "obj")], st,
                          "block dropped 3 u off centre rests on the "
                          "other block", True))
    # 3. almost-stacks (static states): x off by 4.25 at the resting
    #    height; z off by 0.75 above the resting height; exact but the
    #    base slides (|vx| 0.6); exact with |vz| 0.9 (vertical speed is
    #    not used)
    sc = scene(("ball", "block"), (0, 1), (24.0, 20.0))
    top = rest_b + hb + hl
    for name, dx, dz, vxb, vz, fire, note in (
            ("almost_x", 4.25, 0.0, 0.0, 0.0, False,
             "target 4.25 u off the base's centre (> block_half)"),
            ("almost_x_edge", 4.0, 0.0, 0.0, 0.0, True,
             "target exactly block_half off the centre (counts)"),
            ("almost_z", 0.0, 0.75, 0.0, 0.0, False,
             "target 0.75 u above the resting height (> 0.5)"),
            ("almost_z_edge", 0.0, -0.5, 0.0, 0.0, True,
             "target 0.5 u below the resting height (counts)"),
            ("base_sliding", 0.0, 0.0, 0.6, 0.0, False,
             "exact, but the base moves at |vx| 0.6 > v_settle"),
            ("vz_ignored", 0.0, 0.0, 0.0, 0.9, True,
             "exact, |vz| 0.9 on the target: vertical speed is not "
             "used")):
        s0 = [EFF[0], EFF[1], 20.0 + dx, top + dz, 0.0, vz,
              20.0, rest_b, vxb, 0.0]
        cases.append(run_case(name, sc, [(0, "obj")], hold(s0, 15), note,
                              fire))
    # 4. a block delivered to its tile (cyan, tile_a at 30) with a ball
    #    dropped onto it: the loaded block settles by |vx| (#45)
    on_b = rest_b + hb + hl + 0.4      # 0.4 u above resting on a block
    sc = scene(("block", "ball"), (1, 0), (TILE_A, TILE_A + 1.0))
    st = physics_states(sc, [rest_b, on_b], STEPS)
    cases.append(run_case("loaded_block_on_tile", sc, [(0, "tile_a")], st,
                          "a block on its tile with a ball resting on it: "
                          "counts (its settle test is |vx|)", True))
    # the same, to the pedestal
    sc = scene(("block", "ball"), (1, 0), (PED_X, PED_X + 1.0))
    st = physics_states(sc, [C.ground_z + C.ped_height + hb,
                             C.ground_z + C.ped_height + 2 * hb + hl + 0.4],
                        STEPS)
    cases.append(run_case("loaded_block_on_ped", sc, [(0, "ped")], st,
                          "a block on the pedestal with a ball resting on "
                          "it: counts", True))
    # 5. a ball resting on a block that sits on the goal tile: NOT on the
    #    tile (the ball keeps the full speed test; a tile means the floor)
    sc = scene(("ball", "block"), (0, 1), (TILE_A + 1.0, TILE_A))
    st = physics_states(sc, [on_b, rest_b], STEPS)
    cases.append(run_case("ball_on_block_on_tile", sc, [(0, "tile_a")], st,
                          "a ball resting on a block on the goal tile does "
                          "not count for the tile", False))
    # 6. two clauses: block to its tile, then the ball on the block
    sc = scene(("block", "ball"), (1, 0), (TILE_A, TILE_A + 1.5))
    st = physics_states(sc, [rest_b, on_b], STEPS)
    cases.append(run_case("two_clause_stack", sc, [(0, "tile_a"),
                                                   (1, "obj")], st,
                          "block on its tile, then the ball on the block: "
                          "both pairs hold", True))
    with open(OUT, "w") as f:
        json.dump({"steps": STEPS, "cases": cases}, f)
    for c in cases:
        print(c["name"], "fired", c["fired"], "pre-#45 rule",
              c["fired_pre45_rule"])


main()
