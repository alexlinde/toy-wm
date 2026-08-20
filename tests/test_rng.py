"""Golden-vector pin for the cross-language RNG contract (amendment #3).

Vectors verified draw-for-draw identical to toy-cot's rng.py (PCG32
reference implementation, initseq 54) on 2026-08-20, 6 seeds x 1000
draws. If this test fails, the web-frontend contract is broken: fix the
code, never the vectors, unless an amendment says otherwise.
"""

import pytest

from toy_wm.world.rng import (GRID, SceneRandom, grid_uniform, rng_for,
                              seed_from_path)

GOLDEN = {
    0: [1203932051, 3113183783, 2101201694, 4034269462, 2630041435],
    54: [386637303, 2083674117, 1988201895, 2639889321, 1989120851],
    123456789: [2225433366, 773505313, 836987698, 782696607, 1973458049],
}


def test_golden_u32_vectors():
    for seed, expected in GOLDEN.items():
        r = SceneRandom(seed)
        assert [r.next_u32() for _ in range(5)] == expected


def test_seed_from_path_golden():
    assert seed_from_path("suite/dev_v1/A/0") == 9530487435212695198


def test_randbelow_and_randint_bounds():
    r = SceneRandom(7)
    draws = [r.randbelow(3) for _ in range(300)]
    assert set(draws) == {0, 1, 2}
    r2 = SceneRandom(7)
    ints = [r2.randint(5, 7) for _ in range(300)]
    assert set(ints) == {5, 6, 7}


def test_grid_uniform_alignment_and_range():
    r = rng_for("test/grid")
    for _ in range(200):
        v = grid_uniform(r, 14.0, 40.0)
        assert 14.0 <= v < 40.0
        assert (v / GRID) == int(v / GRID)  # exact grid multiple
    with pytest.raises(ValueError):
        grid_uniform(r, 5.0, 5.0)
