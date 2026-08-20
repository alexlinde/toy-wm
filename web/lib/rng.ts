/**
 * PCG32 + integer draw helpers: TS half of the cross-language RNG contract
 * with toy_wm/world/rng.py (see that file's docstring for the full spec).
 * Same algorithm and initseq as toy-cot's rng.ts; the one difference is
 * that toy-wm seeds are 64-bit (first 8 bytes of SHA-256 of a seed-path
 * string), which exceeds Number.MAX_SAFE_INTEGER — so the constructor
 * takes a bigint. Golden fixtures: web/fixtures/rng.json.
 */

const MASK64 = BigInt("0xffffffffffffffff");
const MASK32 = BigInt("0xffffffff");
const PCG_MULT = BigInt("6364136223846793005");

const B0 = BigInt(0);
const B1 = BigInt(1);
const SHIFT_18 = BigInt(18);
const SHIFT_27 = BigInt(27);
const SHIFT_32 = BigInt(32);
const SHIFT_59 = BigInt(59);

/** Fixed stream constant (pcg32_srandom initseq); pinned by the contract. */
export const PCG_INITSEQ = 54;

export class SceneRandom {
  private state: bigint;
  private readonly inc: bigint;

  constructor(seed: bigint) {
    // pcg32_srandom_r(initstate=seed, initseq=PCG_INITSEQ)
    this.state = B0;
    this.inc = ((BigInt(PCG_INITSEQ) << B1) | B1) & MASK64;
    this.nextU32();
    this.state = (this.state + (seed & MASK64)) & MASK64;
    this.nextU32();
  }

  /** pcg32_random_r: 64-bit LCG step, output via xorshift + rotate. */
  nextU32(): number {
    const old = this.state;
    this.state = (old * PCG_MULT + this.inc) & MASK64;
    const xorshifted = Number((((old >> SHIFT_18) ^ old) >> SHIFT_27) & MASK32);
    const rot = Number(old >> SHIFT_59);
    return ((xorshifted >>> rot) | (xorshifted << ((-rot) & 31))) >>> 0;
  }

  /** Uniform int in [0, n) via multiply-shift. */
  randbelow(n: number): number {
    return Number((BigInt(this.nextU32()) * BigInt(n)) >> SHIFT_32);
  }

  /** Uniform int in [a, b], both bounds inclusive. */
  randint(a: number, b: number): number {
    return a + this.randbelow(b - a + 1);
  }

  choice<T>(seq: readonly T[]): T {
    return seq[this.randbelow(seq.length)];
  }

  /** Float in [0,1) — NON-CONTRACT helper (division by 2^32, still exact). */
  uniform01(): number {
    return this.nextU32() / 4294967296.0;
  }
}

/** seed64 for a seed-path string: first 8 bytes of SHA-256, big-endian. */
export async function seedFromPath(path: string): Promise<bigint> {
  const data = new TextEncoder().encode(path);
  const digest = await crypto.subtle.digest("SHA-256", data);
  const bytes = new Uint8Array(digest).slice(0, 8);
  let out = B0;
  for (const b of bytes) out = (out << BigInt(8)) | BigInt(b);
  return out;
}

export async function rngFor(seedPath: string): Promise<SceneRandom> {
  return new SceneRandom(await seedFromPath(seedPath));
}

/** 0.25-u grid; power of two so derived floats are exact in IEEE doubles. */
export const GRID = 0.25;

/** Uniform on the 0.25-u grid over [lo, hi); lo must sit on the grid. */
export function gridUniform(rng: SceneRandom, lo: number, hi: number): number {
  const ticks = Math.round((hi - lo) / GRID);
  if (ticks <= 0) throw new Error(`empty grid range [${lo}, ${hi})`);
  return lo + GRID * rng.randbelow(ticks);
}
