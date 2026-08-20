"""Shared deterministic RNG for seeded scene generation (amendment #3).

This is the cross-language contract behind "a seed path reproduces a
scene": a web frontend implementing the same ~30 lines renders the
identical scene from the same seed path. The generator is PCG32
(pcg32_random_r / pcg32_srandom_r, O'Neill 2014 reference
implementation, Apache-2.0/MIT), with the SAME fixed stream constant as
the sibling project toy-cot (rng.py there; web/src/lib/rng.ts is its TS
twin) — the two projects' generators are draw-for-draw identical.

Contract rules (toy-cot's, adopted verbatim):
- The contract draws are INTEGER-ONLY: integer arithmetic is bit-exact
  across languages with zero care required. Scene generation derives
  floats from integer draws by quantization onto power-of-two grids
  (multiples of 0.25 u), which IEEE doubles represent exactly.
- Seeding from a path string: seed64 = first 8 bytes (big-endian) of
  SHA-256(utf8(path)).
- uniform01() is OUTSIDE the strict integer contract (it exists for
  non-contract consumers: random_v1 actions, action noise). It is still
  bit-exact (division by 2^32), but web frontends should not need it.

Change nothing here without updating the web twin and the golden vectors
in tests/test_rng.py.
"""

import hashlib

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1

_PCG_MULT = 6364136223846793005
# Fixed stream constant (pcg32_srandom initseq). Arbitrary but part of
# the cross-language contract; same value as toy-cot.
PCG_INITSEQ = 54


def seed_from_path(path: str) -> int:
    """seed64 for a seed-path string: first 8 bytes of SHA-256, big-endian."""
    return int.from_bytes(hashlib.sha256(path.encode()).digest()[:8], "big")


class SceneRandom:
    """PCG32 with the integer draw helpers scene generation needs."""

    def __init__(self, seed: int):
        # pcg32_srandom_r(initstate=seed, initseq=PCG_INITSEQ)
        self.state = 0
        self.inc = ((PCG_INITSEQ << 1) | 1) & MASK64
        self.next_u32()
        self.state = (self.state + (seed & MASK64)) & MASK64
        self.next_u32()

    def next_u32(self) -> int:
        """pcg32_random_r: 64-bit LCG step, output via xorshift + rotate."""
        old = self.state
        self.state = (old * _PCG_MULT + self.inc) & MASK64
        xorshifted = (((old >> 18) ^ old) >> 27) & MASK32
        rot = old >> 59
        return ((xorshifted >> rot) | (xorshifted << ((-rot) & 31))) & MASK32

    def randbelow(self, n: int) -> int:
        """Uniform int in [0, n) via multiply-shift."""
        return (self.next_u32() * n) >> 32

    def randint(self, a: int, b: int) -> int:
        """Uniform int in [a, b] (both bounds inclusive)."""
        return a + self.randbelow(b - a + 1)

    def choice(self, seq):
        return seq[self.randbelow(len(seq))]

    def uniform01(self) -> float:
        """Float in [0, 1) — NON-CONTRACT helper (see module docstring)."""
        return self.next_u32() / 4294967296.0


def rng_for(seed_path: str) -> SceneRandom:
    """Namespaced deterministic generator for a seed-path string."""
    return SceneRandom(seed_from_path(seed_path))


GRID = 0.25  # u; power of two so derived floats are exact in IEEE doubles


def grid_uniform(rng: SceneRandom, lo: float, hi: float) -> float:
    """Uniform on the 0.25-u grid over [lo, hi); lo must sit on the grid."""
    ticks = int(round((hi - lo) / GRID))
    if ticks <= 0:
        raise ValueError(f"empty grid range [{lo}, {hi})")
    return lo + GRID * rng.randbelow(ticks)
