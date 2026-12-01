/**
 * wilson.ts -- the Wilson score interval read through the Buleyean lens.
 *
 * For `k` successes in `n` trials the Wilson score centre is
 *
 *   (k + z^2/2) / (n + z^2).
 *
 * Write the clinamen `c = z^2/2`. Then the numerator is the clamped God Formula
 *
 *   godWeightC(n, n - k, c) = n - min(n - k, n) + c = k + c
 *
 * and the denominator is the two cells' weights summed, `n + 2c`. So the score
 * centre is Laplace's `(k + 1)/(n + 2)` at `c = 1`, i.e. at `z^2 = 2` -- the
 * same number `urn.ts` derives from the urn. `c` is a prior *mass*
 * (`(k+c)/(n+2c)` is the mean of `Beta(k+c, n-k+c)`), not a smoothing fudge.
 *
 * Two things are worth keeping straight at the boundary:
 *
 *  1. `c = z^2/2` is an integer only when `z^2` is even. The integer backbone
 *     below is therefore available exactly at `z^2 = 0` (Haldane), `z^2 = 2`
 *     (Laplace) and `z^2 = 4` (Agresti-Coull's add-two), and NOT at the
 *     conventional `z^2 = 3.8416`. `assertWilsonLaplaceIdentity` says so out
 *     loud instead of rounding.
 *  2. The half-width's discriminant is irrational in general. The width is
 *     therefore carried by its square, `scoreSpread`, which is exact in integers.
 *
 * The integer backbone is checked exactly; every floating helper is a display
 * value and makes no truth claim. The exact claims live in
 * `assertWilsonLaplaceIdentity`.
 *
 * Mirrors `Gnosis.WilsonScoreInterval` (open-source/gnosis-math), and stands to
 * `assertUrnLaplaceIdentity` as the interval stands to the urn.
 */

/** The clinamen `c = z^2/2`. Exact (integral) only when `zSquared` is even. */
export function clinamenFromZSquared(zSquared: number): number {
  return zSquared / 2;
}

/** The God Formula generalized to clinamen `c`: `R - min(v, R) + c`. */
export function godWeightC(R: number, v: number, c: number): number {
  return R - Math.min(v, R) + c;
}

/** One binomial cell's weight: observed count plus clinamen. */
export function cellWeight(count: number, clinamen: number): number {
  return count + clinamen;
}

/** The Wilson denominator `n + z^2`, written in clinamen coordinates. */
export function scoreDenominator(n: number, clinamen: number): number {
  return n + 2 * clinamen;
}

/**
 * The half-width squared, cleared of the denominator:
 * `scoreSpread = c * (2k(n-k) + cn)`.
 *
 * In reals the half-width is `sqrt(scoreSpread) / (sqrt(n) * (n + 2c))`; this
 * module never evaluates that, which is the point -- no float truth claim.
 */
export function scoreSpread(k: number, n: number, clinamen: number): number {
  return clinamen * (2 * k * (n - k) + clinamen * n);
}

/** Display float only: the score centre `(k + c)/(n + 2c)`. No truth claim. */
export function scoreCenter(k: number, n: number, clinamen: number): number {
  return (k + clinamen) / (n + 2 * clinamen);
}

/** The exact integer reading of the Wilson/God Formula identity. */
export interface WilsonLaplaceIdentity {
  readonly ok: boolean;
  readonly detail: string;
}

/** Reject inputs the integer backbone cannot speak about, with the reason. */
function guardReading(
  k: number,
  n: number,
  clinamen: number,
): WilsonLaplaceIdentity | null {
  if (!Number.isInteger(k) || !Number.isInteger(n) || !Number.isInteger(clinamen)) {
    return {
      ok: false,
      detail: `non-integer input (k=${k}, n=${n}, c=${clinamen}); the exact backbone is integer-only`,
    };
  }
  if (k < 0 || n < 0 || clinamen < 0) {
    return {
      ok: false,
      detail: `negative input (k=${k}, n=${n}, c=${clinamen}); counts and clinamen are non-negative`,
    };
  }
  if (k > n) {
    return {
      ok: false,
      detail: `k=${k} > n=${n}; not a count reading`,
    };
  }
  return null;
}

/**
 * Check the integer backbone of the Wilson/God Formula correspondence.
 *
 * Passing certifies all of:
 *
 *   godWeightC(n, n-k, c) === k + c            (numerator is the God weight)
 *   cellWeight(k,c) + cellWeight(n-k,c) === n + 2c   (one conservation law)
 *   (k + c) - k === c                          (prior mass, independent of n)
 *   spread + k*k*(n + 2c) === n*(k+c)^2        (exact half-width slack)
 *   (spread > 0) === (c > 0)                   (width carried by the prior alone)
 *
 * and, at the Laplace clinamen `c === 1`, that the pair is `(k+1, n+2)`.
 */
export function assertWilsonLaplaceIdentity(
  k: number,
  n: number,
  clinamen: number,
): WilsonLaplaceIdentity {
  const rejected = guardReading(k, n, clinamen);
  if (rejected !== null) return rejected;

  const numerator = godWeightC(n, n - k, clinamen);
  const expectedNumerator = k + clinamen;
  if (numerator !== expectedNumerator) {
    return {
      ok: false,
      detail: `godWeightC(${n}, ${n - k}, ${clinamen}) = ${numerator} !== k + c = ${expectedNumerator}`,
    };
  }

  const cells = cellWeight(k, clinamen) + cellWeight(n - k, clinamen);
  const denominator = scoreDenominator(n, clinamen);
  if (cells !== denominator) {
    return {
      ok: false,
      detail: `cell weights sum to ${cells} !== n + 2c = ${denominator}`,
    };
  }

  const shortfall = k + clinamen - k;
  if (shortfall !== clinamen) {
    return {
      ok: false,
      detail: `prior mass added = ${shortfall} !== c = ${clinamen}`,
    };
  }

  const spread = scoreSpread(k, n, clinamen);
  const slack = k * k * (n + 2 * clinamen);
  const centreSquare = n * (k + clinamen) * (k + clinamen);
  if (spread + slack !== centreSquare) {
    return {
      ok: false,
      detail: `spread + k^2(n+2c) = ${spread + slack} !== n(k+c)^2 = ${centreSquare}`,
    };
  }

  if (n > 0 && (spread > 0) !== (clinamen > 0)) {
    return {
      ok: false,
      detail: `spread = ${spread} disagrees with c = ${clinamen} on collapse (n = ${n})`,
    };
  }

  if (clinamen === 1) {
    if (numerator !== k + 1 || denominator !== n + 2) {
      return {
        ok: false,
        detail: `c = 1 should give the Laplace pair (${k + 1}, ${n + 2}), got (${numerator}, ${denominator})`,
      };
    }
    return {
      ok: true,
      detail: `c = 1: Wilson centre is Laplace's (k+1)/(n+2) = ${k + 1}/${n + 2}; spread = ${spread}, slack = ${slack}`,
    };
  }

  return {
    ok: true,
    detail: `w = k + c = ${numerator} = godWeightC(${n}, ${n - k}, ${clinamen}); cells sum to n + 2c = ${denominator}; spread = ${spread}, slack = k^2(n+2c) = ${slack}`,
  };
}

/**
 * Check the exact endpoints at the two extremes, where the discriminant is
 * `c*n` and the interval is rational:
 *
 *   k = 0: [0, 2c/(n + 2c)]        (lower pinned at 0, NOT collapsed)
 *   k = n: [n/(n + 2c), 1]         (upper pinned at 1)
 *
 * The numerators are returned on the common denominator `n(n + 2c)`, so the
 * whole check stays in integers.
 */
export interface WilsonExtremeEndpoints {
  readonly ok: boolean;
  readonly detail: string;
  readonly lowerNumerator: number;
  readonly upperNumerator: number;
  readonly denominator: number;
}

export function assertWilsonExtremeEndpoints(
  n: number,
  clinamen: number,
): WilsonExtremeEndpoints {  const denominator = n * scoreDenominator(n, clinamen);
  const discriminant = clinamen * n;

  const noSuccessLower = n * (0 + clinamen) - discriminant;
  const noSuccessUpper = n * (0 + clinamen) + discriminant;
  const allSuccessLower = n * (n + clinamen) - discriminant;
  const allSuccessUpper = n * (n + clinamen) + discriminant;

  const base = { lowerNumerator: noSuccessLower, upperNumerator: noSuccessUpper, denominator };

  if (noSuccessLower !== 0) {
    return { ok: false, detail: `k=0 lower numerator = ${noSuccessLower} !== 0`, ...base };
  }
  if (noSuccessUpper !== 2 * clinamen * n) {
    return {
      ok: false,
      detail: `k=0 upper numerator = ${noSuccessUpper} !== 2cn = ${2 * clinamen * n}`,
      ...base,
    };
  }
  if (allSuccessLower !== n * n) {
    return { ok: false, detail: `k=n lower numerator = ${allSuccessLower} !== n^2 = ${n * n}`, ...base };
  }
  if (allSuccessUpper !== denominator) {
    return { ok: false, detail: `k=n upper numerator = ${allSuccessUpper} !== n(n+2c) = ${denominator}`, ...base };
  }

  return {
    ok: true,
    detail: `k=0 -> [0, ${2 * clinamen * n}/${denominator}] = [0, ${2 * clinamen}/(${n + 2 * clinamen})]; k=n -> [${n * n}/${denominator}, 1] = [${n}/(${n + 2 * clinamen}), 1]`,
    ...base,
  };
}

/**
 * The score-equation cross-check, with an honest third state.
 *
 * Clearing `n(p̂−p)² = z²p(1−p)` at `p = N/D` gives the quadratic
 *
 *   X² + k²·n(n + 2c) = 2·n(k + c)·X
 *
 * whose two roots are the endpoint numerators `n(k+c) ± d` with `d² = n·spread`.
 *
 * `d` is irrational in general, so the integer root check only applies when
 * `n·spread` happens to be a perfect square. That is reported as `skipped`, never
 * as a pass and never as a failure — conflating "not applicable" with "correct" is
 * exactly the smoothing this module exists to refuse.
 */
export interface WilsonScoreRoots {
  readonly status: 'ok' | 'skipped' | 'failed';
  readonly detail: string;
  readonly discriminant: number | null;
}

export function assertWilsonScoreRoots(
  k: number,
  n: number,
  clinamen: number,
): WilsonScoreRoots {
  const rejected = guardReading(k, n, clinamen);
  if (rejected !== null) {
    return { status: 'failed', detail: rejected.detail, discriminant: null };
  }

  const target = n * scoreSpread(k, n, clinamen);
  const discriminant = Math.round(Math.sqrt(target));
  if (discriminant * discriminant !== target) {
    return {
      status: 'skipped',
      detail: `n·spread = ${target} is not a perfect square, so d is irrational and the integer root check does not apply`,
      discriminant: null,
    };
  }

  const centreNumerator = n * (k + clinamen);
  const constant = k * k * n * scoreDenominator(n, clinamen);
  const upper = centreNumerator + discriminant;
  const lower = centreNumerator - discriminant;

  if (lower < 0) {
    return {
      status: 'failed',
      detail: `lower root ${lower} is negative: d = ${discriminant} exceeds n(k+c) = ${centreNumerator}`,
      discriminant,
    };
  }

  for (const [label, root] of [['upper', upper], ['lower', lower]] as const) {
    const lhs = root * root + constant;
    const rhs = (centreNumerator + centreNumerator) * root;
    if (lhs !== rhs) {
      return {
        status: 'failed',
        detail: `${label} root ${root}: root^2 + k^2 n(n+2c) = ${lhs} !== 2n(k+c)·root = ${rhs}`,
        discriminant,
      };
    }
  }

  return {
    status: 'ok',
    detail: `d = ${discriminant}; roots ${lower} and ${upper} both satisfy X^2 + k^2 n(n+2c) = 2n(k+c)X`,
    discriminant,
  };
}
