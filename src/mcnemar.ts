/**
 * mcnemar.ts -- McNemar's paired table read in Buleyean coordinates.
 *
 * McNemar's test conditions on the discordant pairs `b` and `c` of a paired
 * 2x2 table and tests symmetry `b = c`. The classical exact two-sided p-value
 * is a normalised tail sum:
 *
 *   P = 2 * sum_{k=0}^{min(b,c)} C(b+c, k) / 2^(b+c)
 *
 * -- a division and an exponential count. This module keeps McNemar's carrier
 * (the paired table) and replaces the tail ratio with the Buleyean
 * subtraction:
 *
 *   rejections(t) = |b - c|
 *   weight(R, t)  = R - min(|b - c|, R) + 1
 *
 * The kernel claim is the integer weight. The exact p-value is also computed,
 * as an exact `bigint` numerator/denominator pair, so the two readings can be
 * compared by cross-multiplication without ever dividing in the truth claim.
 *
 * They agree **within** a conditioned sample: at a fixed discordant total both
 * are monotone in `min(b, c)`, so a larger weight and a larger p mean the same
 * thing (more compatible with symmetry). They diverge **across** samples, where
 * the weight is constant on `|b - c|` and the p-value is not:
 * `assertCrossSampleTie()` and `assertCrossSampleInversion()` name the two
 * failure shapes, and `scanMcNemarAgreement` measures them over a grid.
 *
 * Mirrors `Gnosis.McNemar` in `open-source/gnosis-math/Gnosis/McNemarBuleyean.lean`.
 */

/** A paired 2x2 table. `firstOnly` is McNemar's `b`, `secondOnly` is `c`. */
export interface PairedTable {
  readonly bothPos: number;
  readonly bothNeg: number;
  readonly firstOnly: number;
  readonly secondOnly: number;
}

/** The discordant pairs `b + c`: the only sample McNemar conditions on. */
export function discordant(table: PairedTable): number {
  return table.firstOnly + table.secondOnly;
}

/** The imbalance `|b - c|`: the Buleyean rejection count. */
export function imbalance(table: PairedTable): number {
  return Math.abs(table.firstOnly - table.secondOnly);
}

/** Which arm the discordance favours. The magnitude is `imbalance`. */
export type Arm = 'balanced' | 'firstFavoured' | 'secondFavoured';

/** The direction of the shift, read off the ordered comparison. */
export function direction(table: PairedTable): Arm {
  if (table.firstOnly < table.secondOnly) return 'secondFavoured';
  if (table.secondOnly < table.firstOnly) return 'firstFavoured';
  return 'balanced';
}

/** The Buleyean McNemar weight: rejections are the discordant imbalance. */
export function buleyeanMcnemarWeight(budget: number, table: PairedTable): number {
  const rejections = imbalance(table);
  return budget - Math.min(rejections, budget) + 1;
}

/** The directed-weight patch: magnitude from the weight, sign from the shift. */
export function orientedWeight(budget: number, table: PairedTable): number {
  const magnitude = buleyeanMcnemarWeight(budget, table);
  return direction(table) === 'secondFavoured' ? -magnitude : magnitude;
}

/**
 * `C(n, k)`, exact in `bigint`, by the multiplicative recurrence
 * `C(n, k+1) = C(n, k) * (n-k) / (k+1)`. The implied division is exact at
 * every step, and the symmetry `C(n, k) = C(n, n-k)` halves the work.
 */
export function binom(n: number, k: number): bigint {
  if (k < 0 || k > n) return 0n;
  const kk = Math.min(k, n - k);
  let result = 1n;
  for (let j = 0; j < kk; j++) {
    result = (result * BigInt(n - j)) / BigInt(j + 1);
  }
  return result;
}

/**
 * `sum_{j=0}^{k} C(n, j)`, the one-sided exact tail count. The running term is
 * the same multiplicative recurrence, so the prefix costs O(k) big-integer
 * operations rather than O(k^2).
 */
export function binomPrefix(n: number, k: number): bigint {
  const kk = Math.min(k, n);
  let term = 1n;
  let total = 1n;
  for (let j = 1; j <= kk; j++) {
    term = (term * BigInt(n - j + 1)) / BigInt(j);
    total += term;
  }
  return total;
}

/** The one-sided tail at the observed split `min(b, c)`. */
export function exactTail(table: PairedTable): bigint {
  return binomPrefix(discordant(table), Math.min(table.firstOnly, table.secondOnly));
}

/** The raw two-sided p-value numerator `2 * tail` (uncapped). */
export function exactNumerator(table: PairedTable): bigint {
  return 2n * exactTail(table);
}

/** The two-sided p-value denominator `2^(b+c)`. */
export function exactDenominator(table: PairedTable): bigint {
  return 2n ** BigInt(discordant(table));
}

/**
 * The probability numerator: `min(2 * tail, 2^(b+c))`. The cap is not
 * cosmetic -- at a tie the raw doubled tail exceeds the whole probability mass
 * (e.g. 326 > 256 at a 4-to-4 split), so the uncapped number is not a
 * probability.
 */
export function exactCappedNumerator(table: PairedTable): bigint {
  const raw = exactNumerator(table);
  const denominator = exactDenominator(table);
  return raw < denominator ? raw : denominator;
}

/**
 * The exact two-sided p-value as a fixed-point display float (six decimal
 * places, exact integer division before the final scale). Never used in a truth
 * claim: `compareExactP` compares the integer pair. The fixed point avoids the
 * `Number(2^n) === Infinity` overflow that would turn every large-n p into NaN.
 */
export function exactPValue(table: PairedTable): number {
  const numerator = exactCappedNumerator(table);
  const denominator = exactDenominator(table);
  return Number((numerator * 1_000_000n) / denominator) / 1e6;
}

/** Compare two exact p-values by cross-multiplication (no division). */
export function compareExactP(a: PairedTable, b: PairedTable): -1 | 0 | 1 {
  const left = exactCappedNumerator(a) * exactDenominator(b);
  const right = exactCappedNumerator(b) * exactDenominator(a);
  if (left < right) return -1;
  if (left > right) return 1;
  return 0;
}

/** The capped numerator is a probability numerator: `0 <= num <= den`. */
export function assertExactPInRange(table: PairedTable): McNemarAudit {
  const numerator = exactCappedNumerator(table);
  const denominator = exactDenominator(table);
  if (denominator < 1n) {
    return { ok: false, detail: `denominator ${denominator} < 1` };
  }
  if (numerator < 0n || numerator > denominator) {
    return { ok: false, detail: `p numerator ${numerator} outside [0, ${denominator}]` };
  }
  return { ok: true, detail: `p = ${numerator}/${denominator} in [0, 1]` };
}

/** Both readings of one table, for display and for the audit. */
export interface McNemarReading {
  readonly weight: number;
  readonly rejections: number;
  readonly direction: Arm;
  readonly exactTail: bigint;
  readonly exactNumerator: bigint;
  readonly exactDenominator: bigint;
  readonly exactPValue: number;
}

/** Read a table under both instruments without conflating them. */
export function readTable(budget: number, table: PairedTable): McNemarReading {
  return {
    weight: buleyeanMcnemarWeight(budget, table),
    rejections: imbalance(table),
    direction: direction(table),
    exactTail: exactTail(table),
    exactNumerator: exactNumerator(table),
    exactDenominator: exactDenominator(table),
    exactPValue: exactPValue(table),
  };
}

/** Result of an exact integer audit: no floating-point truth claim. */
export interface McNemarAudit {
  readonly ok: boolean;
  readonly detail: string;
}

/**
 * Check the integer backbone of the Buleyean McNemar reading:
 *
 *   w === R - min(|b - c|, R) + 1,   1 <= w <= R + 1,
 *   w === R + 1  iff  b === c,      w + |b - c| === R + 1 when |b - c| <= R.
 *
 * The ceiling biconditional is the load-bearing identification: the Buleyean
 * rejection count vanishes exactly at McNemar's null.
 */
export function assertMcNemarBuleyeanIdentity(
  budget: number,
  table: PairedTable,
): McNemarAudit {
  const rejections = imbalance(table);
  const weight = buleyeanMcnemarWeight(budget, table);
  const expected = budget - Math.min(rejections, budget) + 1;
  if (weight !== expected) {
    return { ok: false, detail: `w = ${weight} !== R - min(|b-c|, R) + 1 = ${expected}` };
  }
  if (weight < 1 || weight > budget + 1) {
    return { ok: false, detail: `w = ${weight} outside [1, ${budget + 1}]` };
  }
  const symmetric = table.firstOnly === table.secondOnly;
  if ((rejections === 0) !== symmetric) {
    return {
      ok: false,
      detail: `imbalance ${rejections} but symmetry is ${symmetric ? 'true' : 'false'}`,
    };
  }
  // The ceiling biconditional needs a positive budget: at R = 0 every weight
  // is 1 = R + 1, so an imbalanced table also sits on the ceiling.
  if (budget > 0 && (weight === budget + 1) !== symmetric) {
    return {
      ok: false,
      detail: `w = ${weight} attains the ceiling ${budget + 1} but symmetry is ${symmetric ? 'true' : 'false'}`,
    };
  }
  if (rejections <= budget && weight + rejections !== budget + 1) {
    return {
      ok: false,
      detail: `w + |b-c| = ${weight + rejections} !== R + 1 = ${budget + 1}`,
    };
  }
  return {
    ok: true,
    detail: `w = ${weight} = ${budget} - min(${rejections}, ${budget}) + 1; symmetry ${symmetric ? 'holds' : 'fails'}`,
  };
}

/** Arm A improved once, arm B never (the `1-to-0` table). */
export const ONE_ZERO: PairedTable = Object.freeze({
  bothPos: 0,
  bothNeg: 0,
  firstOnly: 1,
  secondOnly: 0,
});

/** A `5-to-3` discordant split. */
export const FIVE_THREE: PairedTable = Object.freeze({
  bothPos: 0,
  bothNeg: 0,
  firstOnly: 5,
  secondOnly: 3,
});

/** The same split with the arms exchanged. */
export const THREE_FIVE: PairedTable = Object.freeze({
  bothPos: 0,
  bothNeg: 0,
  firstOnly: 3,
  secondOnly: 5,
});

/** A `2-to-0` split: `n = 2`, imbalance 2, exact p `1/2`. */
export const TWO_ZERO: PairedTable = Object.freeze({
  bothPos: 0,
  bothNeg: 0,
  firstOnly: 2,
  secondOnly: 0,
});

/** An `11-to-9` split: `n = 20`, imbalance 2, exact p about `0.824`. */
export const ELEVEN_NINE: PairedTable = Object.freeze({
  bothPos: 0,
  bothNeg: 0,
  firstOnly: 11,
  secondOnly: 9,
});

/** A `4-to-0` split: `n = 4`, imbalance 4, exact p `1/8`. */
export const FOUR_ZERO: PairedTable = Object.freeze({
  bothPos: 0,
  bothNeg: 0,
  firstOnly: 4,
  secondOnly: 0,
});

/** A `19-to-24` split: `n = 43`, imbalance 5, exact p about `0.542`. */
export const NINETEEN_TWENTY_FOUR: PairedTable = Object.freeze({
  bothPos: 0,
  bothNeg: 0,
  firstOnly: 19,
  secondOnly: 24,
});

/** One bucket of the pairwise agreement scan. */
export interface DiscordantScan {
  readonly strictPairs: number;
  readonly inversions: number;
  readonly maxPValueGap: number;
}

/** Pairwise agreement between the weight order and the exact-p order. */
export interface AgreementScan {
  readonly budget: number;
  readonly maxCount: number;
  readonly weightTies: number;
  readonly pTies: number;
  readonly sameDiscordant: DiscordantScan;
  readonly crossDiscordant: DiscordantScan;
}

/**
 * Scan every pair of tables with counts in `[0, maxCount]` and classify the
 * pairs where both readings are strict. An **inversion** is a pair where one
 * table has the larger weight but the smaller exact p: the weight calls it
 * more compatible with symmetry while the p-value calls it less.
 *
 * The scan is a measurement, not a proof; the kernel proof of the within-sample
 * half is `agreement_at_fixed_discordant` in `Gnosis.McNemar`.
 */
export function scanMcNemarAgreement(budget: number, maxCount: number): AgreementScan {
  const stride = maxCount + 1;
  const same = { strictPairs: 0, inversions: 0, maxPValueGap: 0 };
  const cross = { strictPairs: 0, inversions: 0, maxPValueGap: 0 };
  let weightTies = 0;
  let pTies = 0;

  for (let b1 = 0; b1 <= maxCount; b1++) {
    for (let c1 = 0; c1 <= maxCount; c1++) {
      const a: PairedTable = { bothPos: 0, bothNeg: 0, firstOnly: b1, secondOnly: c1 };
      for (let b2 = 0; b2 <= maxCount; b2++) {
        for (let c2 = 0; c2 <= maxCount; c2++) {
          if (b1 * stride + c1 >= b2 * stride + c2) continue;
          const b: PairedTable = { bothPos: 0, bothNeg: 0, firstOnly: b2, secondOnly: c2 };
          const wa = buleyeanMcnemarWeight(budget, a);
          const wb = buleyeanMcnemarWeight(budget, b);
          if (wa === wb) {
            weightTies++;
            continue;
          }
          const pc = compareExactP(a, b);
          if (pc === 0) {
            pTies++;
            continue;
          }
          const bucket = discordant(a) === discordant(b) ? same : cross;
          bucket.strictPairs++;
          const inverted = (wa > wb) !== (pc > 0);
          if (inverted) {
            bucket.inversions++;
            const gap = Math.abs(exactPValue(a) - exactPValue(b));
            if (gap > bucket.maxPValueGap) bucket.maxPValueGap = gap;
          }
        }
      }
    }
  }

  return { budget, maxCount, weightTies, pTies, sameDiscordant: same, crossDiscordant: cross };
}

/**
 * The within-sample half of the claim, checked on a scan: at a fixed discordant
 * total the two readings never invert.
 */
export function assertWithinSampleAgreement(scan: AgreementScan): McNemarAudit {
  if (scan.sameDiscordant.strictPairs === 0) {
    return { ok: false, detail: 'no strict same-discordant pairs in the scan' };
  }
  if (scan.sameDiscordant.inversions !== 0) {
    return {
      ok: false,
      detail: `${scan.sameDiscordant.inversions} inversions among ${scan.sameDiscordant.strictPairs} same-discordant pairs`,
    };
  }
  return {
    ok: true,
    detail: `0 inversions among ${scan.sameDiscordant.strictPairs} same-discordant strict pairs`,
  };
}

/**
 * **Cross-sample tie.** `2-to-0` and `11-to-9` have the same imbalance and
 * therefore the same weight, but the exact p-value is `0.5` versus about
 * `0.824`: the same absolute excess is much weaker evidence in the larger
 * sample, and the weight cannot see it.
 */
export function assertCrossSampleTie(): McNemarAudit {
  const equalWeight =
    buleyeanMcnemarWeight(10, TWO_ZERO) === buleyeanMcnemarWeight(10, ELEVEN_NINE);
  const pOrder = compareExactP(TWO_ZERO, ELEVEN_NINE) < 0;
  if (!equalWeight) {
    return {
      ok: false,
      detail: `weights differ: ${buleyeanMcnemarWeight(10, TWO_ZERO)} vs ${buleyeanMcnemarWeight(10, ELEVEN_NINE)}`,
    };
  }
  if (!pOrder) {
    return {
      ok: false,
      detail: `p(2-to-0) is not below p(11-to-9): ${exactPValue(TWO_ZERO)} vs ${exactPValue(ELEVEN_NINE)}`,
    };
  }
  return {
    ok: true,
    detail: `equal weight ${buleyeanMcnemarWeight(10, TWO_ZERO)}; p ${exactPValue(TWO_ZERO).toFixed(3)} < ${exactPValue(ELEVEN_NINE).toFixed(3)}`,
  };
}

/**
 * **Cross-sample inversion.** The `4-to-0` table (small `n`, decisive) has the
 * higher weight, but the `19-to-24` table (large `n`, nearly balanced) has the
 * higher exact p; the two readings rank them in opposite directions. The weight
 * calls the decisive table the more symmetry-compatible one.
 */
export function assertCrossSampleInversion(): McNemarAudit {
  const weightHigher =
    buleyeanMcnemarWeight(10, FOUR_ZERO) > buleyeanMcnemarWeight(10, NINETEEN_TWENTY_FOUR);
  const pLower = compareExactP(FOUR_ZERO, NINETEEN_TWENTY_FOUR) < 0;
  if (!weightHigher) {
    return {
      ok: false,
      detail: `weights do not invert: ${buleyeanMcnemarWeight(10, FOUR_ZERO)} vs ${buleyeanMcnemarWeight(10, NINETEEN_TWENTY_FOUR)}`,
    };
  }
  if (!pLower) {
    return {
      ok: false,
      detail: `p(4-to-0) is not below p(19-to-24): ${exactPValue(FOUR_ZERO)} vs ${exactPValue(NINETEEN_TWENTY_FOUR)}`,
    };
  }
  return {
    ok: true,
    detail: `weight ${buleyeanMcnemarWeight(10, FOUR_ZERO)} > ${buleyeanMcnemarWeight(10, NINETEEN_TWENTY_FOUR)}; p ${exactPValue(FOUR_ZERO).toFixed(3)} < ${exactPValue(NINETEEN_TWENTY_FOUR).toFixed(3)}`,
  };
}
