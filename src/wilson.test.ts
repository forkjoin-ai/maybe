import { describe, expect, it } from 'bun:test';
import {
  clinamenFromZSquared,
  godWeightC,
  cellWeight,
  scoreDenominator,
  scoreSpread,
  scoreCenter,
  assertWilsonLaplaceIdentity,
  assertWilsonExtremeEndpoints,
  assertWilsonScoreRoots,
} from './wilson';

/** Deterministic xorshift32 so a failing case is reproducible. */
function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state ^= state << 13; state >>>= 0;
    state ^= state >>> 17;
    state ^= state << 5; state >>>= 0;
    return state / 0x100000000;
  };
}

describe('wilson -- the score numerator is the God weight', () => {
  it('reads the numerator as godWeightC(n, n-k, c) = k + c', () => {
    // k = 3 of n = 10, Laplace clinamen c = 1.
    expect(godWeightC(10, 10 - 3, 1)).toBe(4);
    expect(cellWeight(3, 1)).toBe(4);
    expect(scoreDenominator(10, 1)).toBe(12);
    // The two cells' weights sum to the denominator.
    expect(cellWeight(3, 1) + cellWeight(10 - 3, 1)).toBe(12);
  });

  it('holds exactly for random readings (2000 cases)', () => {
    const rand = rng(0x5eed1234);
    for (let t = 0; t < 2000; t++) {
      const n = Math.floor(rand() * 60);
      const k = Math.floor(rand() * (n + 1));
      const c = Math.floor(rand() * 6);

      const report = assertWilsonLaplaceIdentity(k, n, c);
      expect(report.ok).toBe(true);

      // The exact integer backbone, restated independently.
      expect(godWeightC(n, n - k, c)).toBe(k + c);
      expect(cellWeight(k, c) + cellWeight(n - k, c)).toBe(n + 2 * c);
      // Exact half-width slack: spread + k^2(n+2c) = n(k+c)^2.
      expect(scoreSpread(k, n, c) + k * k * (n + 2 * c)).toBe(
        n * (k + c) * (k + c),
      );
      // The width is carried by the prior alone (for n > 0).
      if (n > 0) expect(scoreSpread(k, n, c) > 0).toBe(c > 0);
    }
  });

  it('gives the Laplace pair (k+1)/(n+2) exactly at c = 1', () => {
    for (const [k, n] of [[0, 0], [0, 1], [1, 1], [0, 4], [7, 12], [5, 5]] as const) {
      const report = assertWilsonLaplaceIdentity(k, n, 1);
      expect(report.ok).toBe(true);
      expect(report.detail).toContain(`${k + 1}/${n + 2}`);
      // Display float agrees with the exact pair.
      expect(scoreCenter(k, n, 1)).toBeCloseTo((k + 1) / (n + 2), 12);
    }
  });
});

describe('wilson -- the clinamen is mass, not smoothing', () => {
  it('adds the same mass c regardless of n', () => {
    for (const n of [0, 1, 10, 1000]) {
      for (const c of [0, 1, 2, 7]) {
        expect(godWeightC(n, n - 0, c) - 0).toBe(c);
      }
    }
  });

  it('never owns more than half the denominator, with equality only at n = 0', () => {
    for (const n of [0, 1, 2, 50]) {
      for (const c of [0, 1, 3]) {
        expect(2 * c).toBeLessThanOrEqual(scoreDenominator(n, c));
        expect(2 * c === scoreDenominator(n, c)).toBe(n === 0);
      }
    }
  });

  it('keeps a positive width at the extremes that Wald collapses', () => {
    for (const n of [1, 2, 9]) {
      for (const c of [1, 2, 5]) {
        expect(scoreSpread(0, n, c)).toBeGreaterThan(0);
        expect(scoreSpread(n, n, c)).toBeGreaterThan(0);
        // Symmetric in the outcome.
        expect(scoreSpread(0, n, c)).toBe(scoreSpread(n, n, c));
      }
    }
  });
});

describe('wilson -- extreme endpoints are rational', () => {
  it('gives [0, 2c/(n+2c)] at k = 0 and [n/(n+2c), 1] at k = n', () => {
    for (const n of [1, 4, 13]) {
      for (const c of [1, 2]) {
        const report = assertWilsonExtremeEndpoints(n, c);
        expect(report.ok).toBe(true);
        expect(report.lowerNumerator).toBe(0);
        expect(report.upperNumerator).toBe(2 * c * n);
        expect(report.denominator).toBe(n * (n + 2 * c));
        // The n = 1, c = 1 case is [0, 2/3] and [1/3, 1].
        if (n === 1 && c === 1) {
          expect(report.denominator).toBe(3);
          expect(report.detail).toContain('[0, 2/3]');
        }
      }
    }
  });

  it('has the discriminant c*n at both extremes', () => {
    for (const n of [1, 6]) {
      for (const c of [1, 3]) {
        const d = c * n;
        expect(d * d).toBe(n * scoreSpread(0, n, c));
        expect(d * d).toBe(n * scoreSpread(n, n, c));
      }
    }
  });
});

describe('wilson -- refusals are explicit, never smoothed', () => {
  it('rejects k > n as not a count reading', () => {
    const report = assertWilsonLaplaceIdentity(5, 3, 1);
    expect(report.ok).toBe(false);
    expect(report.detail).toContain('not a count reading');
  });

  it('rejects a negative clinamen instead of clamping it', () => {
    const report = assertWilsonLaplaceIdentity(1, 4, -1);
    expect(report.ok).toBe(false);
    expect(report.detail).toContain('non-negative');
  });

  it('rejects the conventional z = 1.96 because z^2 = 3.8416 is odd', () => {
    const c = clinamenFromZSquared(1.96 * 1.96);
    expect(c).toBeCloseTo(1.9208, 10);
    const report = assertWilsonLaplaceIdentity(3, 10, c);
    expect(report.ok).toBe(false);
    expect(report.detail).toContain('integer-only');
  });

  it('accepts the on-ladder z^2 values 0, 2 and 4', () => {
    for (const zSquared of [0, 2, 4]) {
      const c = clinamenFromZSquared(zSquared);
      expect(Number.isInteger(c)).toBe(true);
      expect(assertWilsonLaplaceIdentity(3, 10, c).ok).toBe(true);
    }
  });
});

describe('wilson -- the endpoints are the score-equation roots', () => {
  it('finds integer discriminants where they exist and verifies both roots', () => {
    // n = 1 has n*spread = c*c, a perfect square, so d = c exactly.
    for (const c of [1, 2, 3]) {
      for (const k of [0, 1]) {
        const report = assertWilsonScoreRoots(k, 1, c);
        expect(report.status).toBe('ok');
        expect(report.discriminant).toBe(c);
      }
    }
  });

  it('reports skipped rather than ok when the discriminant is irrational', () => {
    // n = 4, k = 2, c = 1: n*spread = 4*12 = 48, not a perfect square.
    const report = assertWilsonScoreRoots(2, 4, 1);
    expect(report.status).toBe('skipped');
    expect(report.discriminant).toBeNull();
    expect(report.detail).toContain('not a perfect square');
  });

  it('never reports ok for a reading the integer guard rejects', () => {
    expect(assertWilsonScoreRoots(5, 3, 1).status).toBe('failed');
    expect(assertWilsonScoreRoots(1, 4, -1).status).toBe('failed');
  });

  it('agrees with the Laplace centre at c = 1: roots straddle n(k+1)', () => {
    for (const n of [1, 2]) {
      const report = assertWilsonScoreRoots(0, n, 1);
      if (report.status === 'ok') {
        // Root pair is symmetric about n(k+c) = n, and d = c*n = n.
        expect(report.detail).toContain(`roots 0 and ${2 * n}`);
      }
    }
  });
});
