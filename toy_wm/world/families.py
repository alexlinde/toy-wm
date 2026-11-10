"""R6 family registry: one entry point for RL/demo scene sampling.

  FAMILIES                      the five R6 families
  rl_scene(family, ns, i, c)    scene i of namespace ns (non-suite ns only)
  t_max(family, c)              episode horizon in control steps

f1/f2/f3 use the SAME generators and band sets R3 used for F1 push /
F2 push2 / F3 pick (runs/r3_corpus_*/index.json argv: --bands A,B,C
each; collect.py maps push/push2/pick to demo_scene/demo_scene2/
demo_scene3). Difference from R3: the band is a seeded integer draw from
the index (pinned below), not index % 3, so mixtures are not periodic.
Band draw (contract): rng_for(f"{ns}/{family}/band/{i}").randbelow(3)
indexes "ABC". Scene seed path: f"{ns}/{band}/{i}" (the demo_* form);
TF families use the single band "T".

Collision check: every call checks the scene hash against all committed
suites in suites/ (cached once per process).

t_max: f1, f3 single-stage -> c.t_max (150); f2 two-stage ->
c.t_max_two_stage (300); tf1 two sequential placements -> 300; tf2 one
carry-and-stack -> 150 (witness solves it well inside 150; see
tests/test_scenes6.py).
"""

import json
import os

from toy_wm.world.constants import PhysicsConstants
from toy_wm.world.rng import rng_for
from toy_wm.world.scenes import demo_scene
from toy_wm.world.scenes2 import demo_scene2
from toy_wm.world.scenes3 import demo_scene3
from toy_wm.world.scenes6 import demo_scene6

FAMILIES = ("f1", "f2", "f3", "tf1", "tf2")
BANDS_RL = ("A", "B", "C")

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


def rl_scene(family: str, namespace: str, index: int, c: PhysicsConstants):
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    hashes = committed_suite_hashes()
    if family == "tf1" or family == "tf2":
        return demo_scene6(family, namespace, index, c, hashes)
    band = rl_band(family, namespace, index)
    gen = {"f1": demo_scene, "f2": demo_scene2, "f3": demo_scene3}[family]
    return gen(namespace, index, band, c, hashes)


def t_max(family: str, c: PhysicsConstants) -> int:
    if family in ("f1", "f3", "tf2"):
        return c.t_max
    if family in ("f2", "tf1"):
        return c.t_max_two_stage
    raise ValueError(f"unknown family {family!r}")
