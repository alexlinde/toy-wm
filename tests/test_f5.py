"""World v5 (R8 design amendment #5): the colour family generalised in
place — colour draws appended after the geometry, pairings and the
never-trained set, the demos-mode --bands selection, the palette."""

import itertools
import math

import numpy as np
import pytest

import toy_wm.world.scenes4 as s4
from toy_wm.data.collect import check_bands, demo_scenes
from toy_wm.world.constants import CONSTANTS as C
from toy_wm.world.raster import (COLOR_BG, COLOR_EFFECTOR, COLOR_EFFECTOR_GRIP,
                                 COLOR_GROUND, HI, OBJECT_COLORS,
                                 downsample_to_obs)
from toy_wm.world.scenes4 import (DEST_PED, INSTRUCTIONS4, NEVER_TRAINED,
                                  PAIR_LABELS, PAIRINGS, bind_instruction,
                                  generate_scene4, is_heldout, pair_from_label,
                                  pair_label, scene_pairings)
from toy_wm.world.world import World


# ------------------------------------------------------------ colour draws

class _Counting:
    """Wraps a SceneRandom, counting u32 draws (all helpers route through
    next_u32)."""

    def __init__(self, r):
        self.r, self.n = r, 0

    def next_u32(self):
        self.n += 1
        return self.r.next_u32()

    def randbelow(self, n):
        return (self.next_u32() * n) >> 32

    def choice(self, seq):
        return seq[self.randbelow(len(seq))]


def _gen_counting(monkeypatch, sp):
    box = {}
    orig = s4.rng_for

    def rng_for(path):
        box["rng"] = _Counting(orig(path))
        return box["rng"]
    monkeypatch.setattr(s4, "rng_for", rng_for)
    sc = generate_scene4(sp, C)
    monkeypatch.setattr(s4, "rng_for", orig)
    return sc, box["rng"].n


def _geometry(sc):
    return ([(o.shape, o.x0) for o in sc.objects], sc.tile_xa, sc.tile_xb,
            sc.ped_x, sc.eff_x0, sc.eff_z0)


def test_colour_draws_distinct_and_in_range():
    seen_o, seen_t = set(), set()
    for k in range(300):
        sc = generate_scene4(f"test/f5/colours/{k}", C)
        oc = tuple(o.color_idx for o in sc.objects)
        assert len(set(oc)) == 2 and all(0 <= c < 4 for c in oc)
        assert len(set(sc.tile_colors)) == 2
        assert all(0 <= c < 4 for c in sc.tile_colors)
        seen_o.add(oc)
        seen_t.add(sc.tile_colors)
    # every ordered pair of distinct ids occurs (12 of 12)
    assert len(seen_o) == len(seen_t) == 12


def test_colour_draws_come_after_every_geometry_draw(monkeypatch):
    """Removing the four colour draws leaves the geometry unchanged and
    the stream four draws shorter: no geometry draw follows them."""
    for k in range(25):
        sp = f"test/f5/order/{k}"
        sc, n = _gen_counting(monkeypatch, sp)
        monkeypatch.setattr(s4, "_two_distinct4", lambda rng: (0, 1))
        stub, n_stub = _gen_counting(monkeypatch, sp)
        monkeypatch.undo()
        assert _geometry(stub) == _geometry(sc), sp
        assert n_stub == n - 4, sp


def test_colour_draw_formula_and_v4_geometry_golden(monkeypatch):
    """A seed whose geometry the v5 constants do not touch reproduces the
    world-v4 generator's geometry and draw count (pinned from v4 at
    04d2cfc: 18 u32 draws), plus the four appended colour draws:
    c0 = randbelow(4), c1 = (c0 + 1 + randbelow(3)) % 4."""
    sp = "test/f5/order/12"
    sc, n = _gen_counting(monkeypatch, sp)
    assert _geometry(sc) == ([("ball", 27.0), ("ball", 9.5)], 18.0, 34.0,
                             48.0, 15.5, 28.5)
    assert n == 18 + 4
    r = s4.rng_for(sp)
    for _ in range(18):
        r.next_u32()
    want = []
    for _ in range(2):
        c0 = r.randbelow(4)
        want.append((c0, (c0 + 1 + r.randbelow(3)) % 4))
    assert (tuple(o.color_idx for o in sc.objects), sc.tile_colors) == \
        tuple(want) == ((1, 3), (3, 1))


def test_generator_objects_clear_tiles_by_7():
    assert s4.OBJ_TILE_CLEAR == 7.0
    for k in range(200):
        sc = generate_scene4(f"test/f5/clear/{k}", C)
        for o in sc.objects:
            assert abs(o.x0 - sc.tile_xa) >= 7.0
            assert abs(o.x0 - sc.tile_xb) >= 7.0


# --------------------------------------------------------------- pairings

def test_pairings_and_never_trained():
    assert len(PAIRINGS) == 20 and len(set(PAIR_LABELS)) == 20
    assert {pair_label(p) for p in NEVER_TRAINED} == \
        {"green-magenta", "red-cyan", "blue-brown", "pink-yellow"}
    # one per object colour, on the four tile colours; the pedestal is
    # never held out; every object colour trained on 4 destinations and
    # every destination with 3 object colours (the pedestal with 4)
    assert sorted(o for o, _ in NEVER_TRAINED) == [0, 1, 2, 3]
    assert len({d for _, d in NEVER_TRAINED}) == 4
    assert DEST_PED not in {d for _, d in NEVER_TRAINED}
    assert {d for _, d in NEVER_TRAINED} == {0, 1, 2, 3}
    for o in range(4):
        assert sum(1 for p in PAIRINGS if p[0] == o and not is_heldout(p)) \
            == 4
    for d in range(5):
        assert sum(1 for p in PAIRINGS if p[1] == d and not is_heldout(p)) \
            == (4 if d == DEST_PED else 3)
    for p in PAIRINGS:
        assert pair_from_label(pair_label(p)) == p
        assert all(ch.isalnum() or ch == "-" for ch in pair_label(p))
    with pytest.raises(ValueError):
        is_heldout((4, 0))
    with pytest.raises(ValueError):
        pair_from_label("green-tile_b")


def test_task_pair_band_heldout():
    base = generate_scene4("test/f5/pair/0", C)
    for (o, g), pair in scene_pairings(base):
        t = bind_instruction(base, o, g)
        dest = {"tile_a": base.tile_colors[0], "tile_b": base.tile_colors[1],
                "ped": DEST_PED}[g]
        assert t.pair == pair == (base.objects[o].color_idx, dest)
        assert t.band == pair_label(pair)
        assert t.heldout is is_heldout(pair)
    assert [inst for inst, _ in scene_pairings(base)] == list(INSTRUCTIONS4)


# ----------------------------------------------------------- --bands

@pytest.mark.parametrize("kw", ["trained", "heldout"])
def test_bands_keyword_selection_over_500_indices(kw):
    scenes, skipped = demo_scenes("commanded", "test/f5/bands", 500, [kw],
                                  frozenset())
    assert len(scenes) == 500
    assert all(sc.heldout is (kw == "heldout") for sc in scenes)
    if kw == "trained":
        # every scene has a trained instruction: nothing skipped, and
        # episode i is scene <ns>/<i>
        assert skipped == {"no_allowed": 0, "infeasible": 0}
        assert [sc.seed_path for sc in scenes] == \
            [f"test/f5/bands/{i}" for i in range(500)]
    else:
        assert skipped["no_allowed"] > 0 and skipped["infeasible"] == 0
        assert {sc.pair for sc in scenes} == set(NEVER_TRAINED)
    # the pick is allowed[i % len(allowed)] for index i
    for sc in scenes[:50]:
        i = int(sc.seed_path.rsplit("/", 1)[1])
        base = generate_scene4(sc.seed_path, C)
        allowed = [inst for inst, p in scene_pairings(base)
                   if is_heldout(p) is (kw == "heldout")]
        assert (sc.obj_slot, sc.goal_slot) == allowed[i % len(allowed)]


def test_bands_explicit_labels_and_all():
    scenes, skipped = demo_scenes("commanded", "test/f5/bands", 60,
                                  ["pink-brown", "red-ped"], frozenset())
    assert {sc.band for sc in scenes} == {"pink-brown", "red-ped"}
    assert skipped["no_allowed"] > 0
    scenes, skipped = demo_scenes("commanded", "test/f5/bands", 60, ["all"],
                                  frozenset())
    assert skipped["no_allowed"] == 0 and len({sc.band for sc in scenes}) > 10


def test_bands_commanded2_cells():
    for kw in ("trained", "heldout"):
        scenes, _ = demo_scenes("commanded2", "test/f5/bands2", 60, [kw],
                                frozenset())
        assert all(sc.heldout is (kw == "heldout") for sc in scenes)
        for sc in scenes:
            assert sc.band == "+".join(pair_label(p) for p in sc.pairings)
    scenes, _ = demo_scenes("commanded2", "test/f5/bands2", 10, ["all"],
                            frozenset())
    lab = scenes[0].band
    again, _ = demo_scenes("commanded2", "test/f5/bands2", 5, [lab],
                           frozenset())
    assert {sc.band for sc in again} == {lab}


def test_bands_commanded_rec_never_on_pedestal():
    scenes, skipped = demo_scenes("commanded_rec", "test/f5/rec", 40,
                                  ["all"], frozenset())
    for sc in scenes:
        tgt = sc.objects[sc.obj_slot]
        assert abs(tgt.x0 - sc.goal_x) >= s4.REC4_OFFSET[0]
        assert abs(tgt.x0 - sc.ped_x) >= C.ped_half_w + 4.0
    assert skipped["no_allowed"] == 0


def test_check_bands_validation():
    for task, ok in (("commanded", ["trained"]), ("commanded", ["red-ped"]),
                     ("commanded_rec", ["heldout"]),
                     ("commanded2", ["all"]),
                     ("commanded2", ["red-cyan+green-ped"])):
        check_bands(task, ok)
    for task, bad in (("commanded", ["trained", "red-ped"]),
                      ("commanded", ["o0_tile_a"]),
                      ("commanded", ["red-cyan+green-ped"]),
                      ("commanded2", ["red-cyan"]),
                      ("commanded2", ["red-cyan+red-ped"]),      # same object
                      ("commanded2", ["red-cyan+green-cyan"]),   # same dest
                      ("commanded", []), ("nope", ["all"])):
        with pytest.raises(ValueError):
            check_bands(task, bad)


# ---------------------------------------------------------------- palette

PALETTE = {"background": COLOR_BG, "ground_and_pedestal": COLOR_GROUND,
           "effector": COLOR_EFFECTOR, "effector_grip": COLOR_EFFECTOR_GRIP,
           **{f"object_{n}": c for n, c in zip(s4.OBJ_COLOR_NAMES,
                                               OBJECT_COLORS)},
           **{f"tile_{n}": c for n, c in zip(s4.TILE_COLOR_NAMES,
                                             C.tile_colors)}}
MIN_RGB_SEP = 75.0


def test_palette_separable_in_the_observation():
    """Every pair of background, ground (= pedestal, one surface colour),
    effector, effector gripping, 4 object and 4 tile colours is >= 75
    apart in RGB (grip vs the yellow tile: >= 50) as it appears in the 128 px observation (a flat region's
    downsampled value)."""
    assert len(OBJECT_COLORS) == 4 and len(C.tile_colors) == 4
    obs = {}
    for name, col in PALETTE.items():
        img = np.empty((HI, HI, 3), dtype=np.uint8)
        img[:] = np.array(col, dtype=np.uint8)
        obs[name] = tuple(int(v) for v in downsample_to_obs(img)[5, 5])
        assert obs[name] == tuple(col)
    seps = {frozenset((a, b)): math.dist(obs[a], obs[b])
            for a, b in itertools.combinations(obs, 2)}
    # the one exempt pair: grip orange vs the yellow tile (never on the
    # same surface; kept from R4 on)
    exempt = frozenset(("effector_grip", "tile_yellow"))
    assert seps[exempt] >= 50.0, seps[exempt]
    dmin = min(v for k, v in seps.items() if k != exempt)
    assert dmin >= MIN_RGB_SEP, dmin


def test_rendered_scene_uses_scene_colours():
    base = generate_scene4("test/f5/render/0", C)
    t = bind_instruction(base, 0, "tile_a")
    obs = World(t, C).render_obs()
    flat = {tuple(int(v) for v in px) for px in obs.reshape(-1, 3)}
    for o in t.objects:
        assert tuple(OBJECT_COLORS[o.color_idx]) in flat
    for c in t.tile_colors:
        assert tuple(C.tile_colors[c]) in flat
    for c in set(range(4)) - set(t.tile_colors):
        assert tuple(C.tile_colors[c]) not in flat
