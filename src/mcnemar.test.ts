import { describe, expect, it } from 'bun:test';
import {
  ONE_ZERO,
  FIVE_THREE,
  THREE_FIVE,
  TWO_ZERO,
  ELEVEN_NINE,
  FOUR_ZERO,
  NINETEEN_TWENTY_FOUR,
  assertCrossSampleInversion,
  assertCrossSampleTie,
  assertExactPInRange,
  assertMcNemarBuleyeanIdentity,
  assertWithinSampleAgreement,
  binom,
  binomPrefix,
  buleyeanMcnemarWeight,
  compareExactP,
  direction,
  discordant,
  exactCappedNumerator,
  exactDenominator,
  exactNumerator,
  exactPValue,
  exactTail,
  imbalance,
  orientedWeight,
  readTable,
  scanMcNemarAgreement,
  type PairedTable,
} from './mcnemar';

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

function table(b: number, c: number): PairedTable {
  return { bothPos: 0, bothNeg: 0, firstOnly: b, secondOnly: c };
}

describe('mcnemar -- the Buleyean weight on the discordant imbalance', () => {
  it('matches the kernel table at R = 10', () => {
    expect(buleyeanMcnemarWeight(10, table(5, 3))).toBe(9);
    expect(buleyeanMcnemarWeight(10, ONE_ZERO)).toBe(10);
    expect(buleyeanMcnemarWeight(10, table(4, 4))).toBe(11);
    expect(buleyeanMcnemarWeight(10, table(0, 0))).toBe(11);
  });

  it('is symmetric in the arms and blind to the concordant pairs', () => {
    expect(imbalance(table(3, 5))).toBe(imbalance(table(5, 3)));
    expect(buleyeanMcnemarWeight(10, table(3, 5))).toBe(
      buleyeanMcnemarWeight(10, table(5, 3)),
    );
    const highConcordance = { bothPos: 1000, bothNeg: 500, firstOnly: 5, secondOnly: 3 };
    expect(buleyeanMcnemarWeight(10, highConcordance)).toBe(9);
  });

  it('attains the ceiling exactly at symmetry, and only there', () => {
    for (let b = 0; b <= 12; b++) {
      for (let c = 0; c <= 12; c++) {
        const audit = assertMcNemarBuleyeanIdentity(10, table(b, c));
        expect(audit.ok).toBe(true);
        const atCeiling = buleyeanMcnemarWeight(10, table(b, c)) === 11;
        expect(atCeiling).toBe(b === c);
      }
    }
  });

  it('conserves budget plus one when the imbalance fits', () => {
    for (let b = 0; b <= 9; b++) {
      for (let c = 0; c <= 9; c++) {
        const rejections = imbalance(table(b, c));
        const weight = buleyeanMcnemarWeight(9, table(b, c));
        if (rejections <= 9) {
          expect(weight + rejections).toBe(10);
        } else {
          expect(weight).toBe(1);
        }
      }
    }
  });

  it('holds exactly on 2000 random tables', () => {
    const rand = rng(0x6d636e65);
    for (let t = 0; t < 2000; t++) {
      const b = Math.floor(rand() * 80);
      const c = Math.floor(rand() * 80);
      const budget = Math.floor(rand() * 40);
      const report = assertMcNemarBuleyeanIdentity(budget, table(b, c));
      expect(report.ok).toBe(true);
      expect(buleyeanMcnemarWeight(budget, table(b, c))).toBeGreaterThanOrEqual(1);
      expect(buleyeanMcnemarWeight(budget, table(b, c))).toBeLessThanOrEqual(budget + 1);
      expect(assertExactPInRange(table(b, c)).ok).toBe(true);
    }
  });

  it('is degenerate at budget 0: every table sits on the ceiling', () => {
    expect(buleyeanMcnemarWeight(0, table(7, 0))).toBe(1);
    expect(buleyeanMcnemarWeight(0, table(3, 3))).toBe(1);
    // The ceiling biconditional is false at R = 0 and is not asserted there.
    expect(assertMcNemarBuleyeanIdentity(0, table(7, 0)).ok).toBe(true);
  });
});

describe('mcnemar -- floor saturation and the direction blindspot', () => {
  it('collapses 100-to-0 and 10-to-0 onto the same weight at R = 10', () => {
    const huge = table(100, 0);
    const merelyOverBudget = table(10, 0);
    expect(buleyeanMcnemarWeight(10, huge)).toBe(1);
    expect(buleyeanMcnemarWeight(10, merelyOverBudget)).toBe(1);
    expect(imbalance(huge)).not.toBe(imbalance(merelyOverBudget));
  });

  it('has equal weight and opposite direction under an arm swap', () => {
    expect(buleyeanMcnemarWeight(10, THREE_FIVE)).toBe(
      buleyeanMcnemarWeight(10, FIVE_THREE),
    );
    expect(direction(THREE_FIVE)).toBe('secondFavoured');
    expect(direction(FIVE_THREE)).toBe('firstFavoured');
    expect(orientedWeight(10, FIVE_THREE)).toBe(9);
    expect(orientedWeight(10, THREE_FIVE)).toBe(-9);
  });

  it('reports the direction separately from the magnitude', () => {
    const reading = readTable(10, FIVE_THREE);
    expect(reading.rejections).toBe(2);
    expect(reading.direction).toBe('firstFavoured');
    expect(reading.weight).toBe(9);
  });
});

describe('mcnemar -- the exact two-sided count, integer-exact', () => {
  it('never returns NaN at large n (fixed-point display)', () => {
    const large = table(400, 400);
    expect(exactPValue(large)).toBe(1);
    expect(Number.isNaN(exactPValue(table(500, 499)))).toBe(false);
    expect(exactPValue(table(500, 499))).toBeGreaterThanOrEqual(0);
    expect(exactPValue(table(500, 499))).toBeLessThanOrEqual(1);
  });

  it('matches the kernel values for 5-to-3', () => {
    expect(exactTail(FIVE_THREE)).toBe(93n);
    expect(exactNumerator(FIVE_THREE)).toBe(186n);
    expect(exactDenominator(FIVE_THREE)).toBe(256n);
    expect(discordant(FIVE_THREE)).toBe(8);
  });

  it('caps the doubled tail at the whole probability mass', () => {
    const tied = table(4, 4);
    expect(exactNumerator(tied)).toBe(326n);
    expect(exactDenominator(tied)).toBe(256n);
    expect(exactCappedNumerator(tied)).toBe(256n);
    expect(exactPValue(tied)).toBe(1);
    expect(assertExactPInRange(tied).ok).toBe(true);
  });

  it('gives p = 1 for a single discordant pair', () => {
    expect(exactTail(ONE_ZERO)).toBe(1n);
    expect(exactNumerator(ONE_ZERO)).toBe(2n);
    expect(exactDenominator(ONE_ZERO)).toBe(2n);
    expect(exactPValue(ONE_ZERO)).toBe(1);
  });

  it('agrees with Pascal values for small rows', () => {
    const rows: readonly (readonly number[])[] = [
      [1],
      [1, 1],
      [1, 2, 1],
      [1, 3, 3, 1],
      [1, 4, 6, 4, 1],
      [1, 5, 10, 10, 5, 1],
      [1, 6, 15, 20, 15, 6, 1],
    ];
    for (let n = 0; n < rows.length; n++) {
      const row = rows[n];
      if (row === undefined) continue;
      let running = 0n;
      for (let k = 0; k < row.length; k++) {
        const expected = BigInt(row[k] ?? 0);
        expect(binom(n, k)).toBe(expected);
        running += expected;
        expect(binomPrefix(n, k)).toBe(running);
      }
      expect(binomPrefix(n, n)).toBe(2n ** BigInt(n));
    }
  });

  it('is symmetric in the arms (two-sidedness of the tail)', () => {
    expect(exactNumerator(THREE_FIVE)).toBe(exactNumerator(FIVE_THREE));
    expect(compareExactP(THREE_FIVE, FIVE_THREE)).toBe(0);
  });
});

describe('mcnemar -- agreement within a sample, divergence across samples', () => {
  it('never inverts at a fixed discordant total (bounded scan)', () => {
    const scan = scanMcNemarAgreement(10, 20);
    expect(scan.sameDiscordant.strictPairs).toBeGreaterThan(0);
    expect(assertWithinSampleAgreement(scan).ok).toBe(true);
    expect(scan.sameDiscordant.inversions).toBe(0);
    expect(scan.crossDiscordant.inversions).toBeGreaterThan(0);
    expect(scan.crossDiscordant.inversions).toBeLessThan(scan.crossDiscordant.strictPairs / 10);
  });

  it('saturating the budget trades inversions for resolution', () => {
    const scan = scanMcNemarAgreement(2, 12);
    expect(scan.crossDiscordant.inversions).toBe(0);
    expect(scan.weightTies).toBeGreaterThan(scan.crossDiscordant.strictPairs);
  });

  it('gives equal weight to equal imbalance at different sample sizes', () => {
    expect(buleyeanMcnemarWeight(10, TWO_ZERO)).toBe(buleyeanMcnemarWeight(10, ELEVEN_NINE));
    expect(compareExactP(TWO_ZERO, ELEVEN_NINE)).toBe(-1);
    expect(exactPValue(TWO_ZERO)).toBe(0.5);
    expect(exactPValue(ELEVEN_NINE)).toBeGreaterThan(0.8);
    expect(assertCrossSampleTie().ok).toBe(true);
  });

  it('inverts across samples: the decisive small table loses to the balanced large one', () => {
    expect(buleyeanMcnemarWeight(10, FOUR_ZERO)).toBeGreaterThan(
      buleyeanMcnemarWeight(10, NINETEEN_TWENTY_FOUR),
    );
    expect(compareExactP(FOUR_ZERO, NINETEEN_TWENTY_FOUR)).toBe(-1);
    expect(assertCrossSampleInversion().ok).toBe(true);
  });

  it('agrees at the null: both readings are extremal at symmetry', () => {
    const symmetric = table(4, 4);
    expect(buleyeanMcnemarWeight(10, symmetric)).toBe(11);
    expect(exactPValue(symmetric)).toBe(1);
  });

  it('agrees on the 1-to-0 versus 5-to-3 pair', () => {
    expect(buleyeanMcnemarWeight(10, ONE_ZERO)).toBeGreaterThan(
      buleyeanMcnemarWeight(10, FIVE_THREE),
    );
    expect(compareExactP(ONE_ZERO, FIVE_THREE)).toBe(1);
  });
});
