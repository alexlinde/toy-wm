"""R6 family registry: one entry point for RL/demo scene sampling.

  FAMILIES                      the five R6 families + F4 (R7 am. #2)
  rl_scene(family, ns, i, c, recovery_frac)
                                scene i of namespace ns (non-suite ns only)
  t_max(family, c)              episode horizon in control steps

f1/f2/f3 use the SAME generators and band sets R3 used for F1 push /
F2 push2 / F3 pick (runs/r3_corpus_*/index.json argv: --bands A,B,C
each; collect.py maps push/push2/pick to demo_scene/demo_scene2/
demo_scene3). Difference from R3: the band is a seeded integer draw from
the index (pinned below), not index % 3, so mixtures are not periodic.
Band draw (contract): rng_for(f"{ns}/{family}/band/{i}").randbelow(3)
indexes "ABC". Scene seed path: f"{ns}/{band}/{i}" (the demo_* form);
TF families use the single band "T".

f4 (R7 amendment #2): the F4 commanded-marker task. Base scene =
scenes4.demo_scene4 (seed path f"{ns}/{i}", the r4 corpus form); the
instruction cell is a seeded draw, uniform over the 5 TRAINED cells
(contract: rng_for(f"{ns}/f4/cell/{i}").randbelow(5) indexes RL_CELLS4;
the held-out combination is excluded); bound with marker=True — the SAME
Task4Spec form build_suite4(..., marker=True) and `collect --task
commanded --marker 1` produce, so World.render_obs draws the goal marker in pixels exactly as
in suite_f4_*_marker_v1 and runs/r4_corpus_marker_xl. scene.band is the
cell label (o{slot}_{goal}).

FAMILIES order is APPEND-ONLY: replay/memory files store a family as
FAMILIES.index(family), so f4 is last (existing carry memories keep
their codes).

Collision check: every call checks the scene hash against all committed
suites in suites/ (cached once per process); for f4 also the BOUND
task's hash (suite rows are bound tasks).

t_max: f1, f3, f4 single-stage -> c.t_max (150; rollout.py's rule for a
single-goal scene, as the F4 suites are evaluated); f2 two-stage ->
c.t_max_two_stage (300); tf1 two sequential placements -> 300; tf2 one
carry-and-stack -> 150 (witness solves it well inside 150; see
tests/test_scenes6.py).
"""

import json
import os

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import rng_for
from toy_wm.world.scenes import demo_scene
from toy_wm.world.scenes2 import demo_scene2, recovery_scene2
from toy_wm.world.scenes3 import demo_scene3
from toy_wm.world.scenes4 import (RecoveryInfeasible, bind_instruction,
                                  demo_scene4, recovery_scene4, scene4_hash)
from toy_wm.world.scenes6 import demo_scene6

FAMILIES = ("f1", "f2", "f3", "tf1", "tf2", "f4")   # append-only
BANDS_RL = ("A", "B", "C")
# F4 RL cells = the 5 TRAINED cells (orchestrator decision 2026-11-10).
# Evidence: runs/r4_corpus_marker_xl (the B*4 corpus) argv --bands
# o0_tile_a,o0_tile_b,o0_ped,o1_tile_a,o1_ped; its 1,500 episode metas
# hold exactly 300 per cell above (all marker=True) and ZERO of
# (1, "tile_b") = scenes4.HELDOUT_COMBO, R4's held-out combination
# (RESULTS: trained /180 + held-out /36). RL, footholds and distil never
# train on the held-out cell; suite_rl6dev_f4_v1 (6 cells) is eval-only.
# Changing this tuple changes the draw contract (golden in test_scenes6).
RL_CELLS4 = ((0, "tile_a"), (0, "tile_b"), (0, "ped"),
             (1, "tile_a"), (1, "ped"))

_SUITE_HASHES = {}


def committed_suite_hashes() -> frozenset:
    if "h" not in _SUITE_HASHES:
        suites_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "suites")
        hashes = set()
        if os.path.isdir(suites_dir):
            for fn in sorted(os.listdir(suites_dir)):
                if fn.endswith(".json"):
                    with open(os.path.join(suites_dir, fn)) as f:
                        hashes.update(r["scene_hash"]
                                      for r in json.load(f)["scenes"])
        _SUITE_HASHES["h"] = frozenset(hashes)
    return _SUITE_HASHES["h"]


def rl_band(family: str, namespace: str, index: int) -> str:
    return BANDS_RL[rng_for(f"{namespace}/{family}/band/{index}").randbelow(3)]


def rl_cell(namespace: str, index: int) -> tuple:
    """F4 instruction cell (obj_slot, goal_slot), uniform over the 5
    trained cells (RL_CELLS4)."""
    return RL_CELLS4[rng_for(f"{namespace}/f4/cell/{index}")
                     .randbelow(len(RL_CELLS4))]


def is_recovery_scene(scene) -> bool:
    """True iff the scene is a near-miss (recovery) start: its generator
    id carries the `_rec` suffix (F4 tasks append `__<slot>_<goal>` after
    it when bound)."""
    return scene.scene_id.split("__")[0].endswith("_rec")


def rl_recovery_draw(family: str, namespace: str, index: int,
                     recovery_frac: float) -> bool:
    """Independent per-episode stream (never touches the scene streams)."""
    return rng_for(f"{namespace}/{family}/rec/{index}").randbelow(10000) \
        < round(recovery_frac * 10000)


def rl_scene(family: str, namespace: str, index: int, c: PhysicsConstants,
             recovery_frac: float):
    """recovery_frac == 0.0 is exactly the plain sampler. > 0: for f4/f2 a
    fraction of episodes start from a near-miss scene (f4: recovery_scene4
    for the same cell, plain scene on RecoveryInfeasible); other families
    ignore it."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if not 0.0 <= recovery_frac <= 1.0:
        raise ValueError(f"recovery_frac must be in [0, 1]: {recovery_frac}")
    hashes = committed_suite_hashes()
    use_rec = recovery_frac > 0.0 and family in ("f4", "f2") \
        and rl_recovery_draw(family, namespace, index, recovery_frac)
    if family == "f4":
        obj_slot, goal_slot = rl_cell(namespace, index)
        base_scene = None
        if use_rec:
            if namespace.startswith("suite"):
                raise ValueError("rl namespaces must not start with 'suite'")
            try:
                base_scene = recovery_scene4(f"{namespace}/{index}",
                                             obj_slot, goal_slot, c)
            except RecoveryInfeasible:
                base_scene = None
        if base_scene is None:
            base_scene = demo_scene4(namespace, index, c, hashes)
        task = bind_instruction(base_scene, obj_slot, goal_slot, True)
        if scene4_hash(task) in hashes:
            raise RuntimeError(f"rl scene {task.scene_id} collides with a "
                               "suite")
        return task
    if family == "tf1" or family == "tf2":
        return demo_scene6(family, namespace, index, c, hashes)
    band = rl_band(family, namespace, index)
    if use_rec:
        return recovery_scene2(namespace, index, band, c, hashes)
    gen = {"f1": demo_scene, "f2": demo_scene2, "f3": demo_scene3}[family]
    return gen(namespace, index, band, c, hashes)


def t_max(family: str, c: PhysicsConstants) -> int:
    if family in ("f1", "f3", "f4", "tf2"):
        return c.t_max
    if family in ("f2", "tf1"):
        return c.t_max_two_stage
    raise ValueError(f"unknown family {family!r}")
