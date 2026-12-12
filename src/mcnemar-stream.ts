/**
 * mcnemar-stream.ts -- McNemar as a streaming, mergeable, integer-exact A/B counter.
 *
 * A paired A/B (or shadow-mode) observation delivers two booleans: did the
 * control succeed, and did the treatment succeed. McNemar's statistic ignores
 * the concordant pairs, so the entire sufficient state collapses to two
 * counters:
 *
 *   (b, c) = (treatment-only successes, control-only successes)
 *
 * Everything else is a function of those two integers:
 *
 *   rejections = |b - c|
 *   weight(R)  = R - min(|b - c|, R) + 1
 *   exact p    = min(1, 2 * sum_{k <= min(b,c)} C(b+c,k) / 2^(b+c))
 *
 * Three consequences, and this module is built on them:
 *
 * 1. **O(1) update, exact integers.** Weight is computed from `(b, c)` in
 *    constant time; one discordant observation moves it by at most one
 *    (`Gnosis.McNemarStream.stepFirst_weight_bound`), and a concordant one
 *    cannot move it at all.
 * 2. **Distributed aggregation is addition.** `(b, c)` is a commutative monoid
 *    under component-wise addition: shards merge by summing two pairs. No raw
 *    event log, no per-user data, no floating point, no drift.
 * 3. **The wire payload is 16 bytes.** Two u64 counters, big-endian, are all a
 *    receiver needs to reconstruct the weight and the exact tail. The 10-byte
 *    FRAME10 header plus this payload is 26 bytes -- a CONTROL frame.
 *
 * What this is NOT: a privacy guarantee. Two integers are far less data than an
 * event log, but small-cell counts still leak aggregate outcomes, and a merge is
 * only as trustworthy as its shards. It is also not a replacement for the exact
 * test: the exact p is the checkpoint audit, and under a stationary stream with
 * growing n the exact p progressively loses evidence at a fixed imbalance
 * (`Gnosis.McNemar.mcnemar_cross_sample_tie`).
 *
 * The spectral section reuses the urn-PageRank DFT idea: a *windowed* counter
 * tracks a rotating regime (seasonal AC energy), while the cumulative counter
 * saturates at the floor and collapses to DC. That is the "distinguishing
 * equilibrium" for shadow-mode evaluation: judge the current window, and keep
 * the cumulative exact tail for the audit.
 */

import {
  type Arm,
  type McNemarAudit,
  type PairedTable,
  buleyeanMcnemarWeight,
  direction,
  exactCappedNumerator,
  exactDenominator,
  exactPValue,
  exactTail,
  imbalance,
} from './mcnemar.js';

/** The whole streaming state: two discordant counters plus bookkeeping. */
export interface McNemarStreamState {
  readonly firstOnly: number;
  readonly secondOnly: number;
  /** Concordant pairs are counted but never read by the statistic. */
  readonly concordant: number;
  /** The rejection budget `R`; a policy constant, not part of the wire. */
  readonly budget: number;
}

/** The empty stream for a fixed budget. `(0, 0)` is the monoid identity. */
export function emptyMcNemarStream(budget: number): McNemarStreamState {
  return { firstOnly: 0, secondOnly: 0, concordant: 0, budget };
}

/** One discordant pair landed on the first arm (the treatment, by convention). */
export function observeFirst(state: McNemarStreamState): McNemarStreamState {
  return { ...state, firstOnly: state.firstOnly + 1 };
}

/** One discordant pair landed on the second arm (the control). */
export function observeSecond(state: McNemarStreamState): McNemarStreamState {
  return { ...state, secondOnly: state.secondOnly + 1 };
}

/** One concordant pair: counted, but the statistic is unchanged. */
export function observeConcordant(state: McNemarStreamState): McNemarStreamState {
  return { ...state, concordant: state.concordant + 1 };
}

/** One paired A/B outcome. Concordant outcomes are a no-op for the statistic. */
export interface PairedOutcome {
  readonly control: boolean;
  readonly treatment: boolean;
}

/** Fold one paired observation into the stream. */
export function observePairedOutcome(
  state: McNemarStreamState,
  outcome: PairedOutcome,
): McNemarStreamState {
  if (outcome.treatment && !outcome.control) return observeFirst(state);
  if (outcome.control && !outcome.treatment) return observeSecond(state);
  return observeConcordant(state);
}

/** The batch table represented by the stream. */
export function streamTable(state: McNemarStreamState): PairedTable {
  return {
    bothPos: state.concordant,
    bothNeg: 0,
    firstOnly: state.firstOnly,
    secondOnly: state.secondOnly,
  };
}

/** The Buleyean weight of the current state. O(1). */
export function streamWeight(state: McNemarStreamState): number {
  return buleyeanMcnemarWeight(state.budget, streamTable(state));
}

/** The discordant imbalance `|b - c|`. O(1). */
export function streamRejections(state: McNemarStreamState): number {
  return imbalance(streamTable(state));
}

/** Which arm the current discordance favours. O(1). */
export function streamDirection(state: McNemarStreamState): Arm {
  return direction(streamTable(state));
}

/** The exact checkpoint audit. O(n) big-integer, not O(1). */
export interface ExactSnapshot {
  readonly rejections: number;
  readonly tail: bigint;
  readonly numerator: bigint;
  readonly denominator: bigint;
  readonly p: number;
}

/** Recompute the exact two-sided tail from `(b, c)` on demand. */
export function streamExact(state: McNemarStreamState): ExactSnapshot {
  const table = streamTable(state);
  return {
    rejections: imbalance(table),
    tail: exactTail(table),
    numerator: exactCappedNumerator(table),
    denominator: exactDenominator(table),
    p: exactPValue(table),
  };
}

/** The result of a shard merge. Budget mismatch is a refusal, not a guess. */
export type StreamMerge =
  | { readonly ok: true; readonly state: McNemarStreamState }
  | { readonly ok: false; readonly detail: string };

/** Merge two shards by adding their counters. The monoid operation. */
export function mergeStreams(
  a: McNemarStreamState,
  b: McNemarStreamState,
): StreamMerge {
  if (a.budget !== b.budget) {
    return {
      ok: false,
      detail: `budget mismatch: ${a.budget} !== ${b.budget}; a decision budget is not mergeable`,
    };
  }
  return {
    ok: true,
    state: {
      firstOnly: a.firstOnly + b.firstOnly,
      secondOnly: a.secondOnly + b.secondOnly,
      concordant: a.concordant + b.concordant,
      budget: a.budget,
    },
  };
}

/** Merge any number of shards; refuses the whole fold on a budget mismatch. */
export function aggregateStreams(
  shards: readonly McNemarStreamState[],
): StreamMerge {
  if (shards.length === 0) {
    return { ok: false, detail: 'no shards to aggregate; the budget is unknown' };
  }
  let total: McNemarStreamState | undefined;
  for (const shard of shards) {
    if (total === undefined) {
      total = shard;
      continue;
    }
    const merged = mergeStreams(total, shard);
    if (!merged.ok) return merged;
    total = merged.state;
  }
  if (total === undefined) {
    return { ok: false, detail: 'no shards to aggregate; the budget is unknown' };
  }
  return { ok: true, state: total };
}

/** One discordant, concordant, or arm-specific step. */
export type StreamArm = 'first' | 'second' | 'concordant';

/** Audit one stream step: the weight may move by at most one. */
export interface StreamStepAudit extends McNemarAudit {
  readonly weightBefore: number;
  readonly weightAfter: number;
  readonly delta: number;
}

/** Check the step law for one observation. */
export function assertStreamStep(
  state: McNemarStreamState,
  arm: StreamArm,
): StreamStepAudit {
  const before = streamWeight(state);
  const next =
    arm === 'first'
      ? observeFirst(state)
      : arm === 'second'
        ? observeSecond(state)
        : observeConcordant(state);
  const after = streamWeight(next);
  const delta = after - before;
  if (delta < -1 || delta > 1) {
    return {
      ok: false,
      weightBefore: before,
      weightAfter: after,
      delta,
      detail: `weight moved by ${delta} on a ${arm} step; the bound is one`,
    };
  }
  if (arm === 'concordant' && delta !== 0) {
    return {
      ok: false,
      weightBefore: before,
      weightAfter: after,
      delta,
      detail: `concordant step moved the weight by ${delta}`,
    };
  }
  return {
    ok: true,
    weightBefore: before,
    weightAfter: after,
    delta,
    detail: `weight ${before} -> ${after} (delta ${delta}) on a ${arm} step`,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// The 16-byte wire: two u64 counters, no events
// ─────────────────────────────────────────────────────────────────────────────

/** Payload length: `b` and `c` as big-endian u64. */
export const MCNEMAR_COUNTER_BYTES = 16;

/**
 * Encode `(b, c)` as 16 bytes. The budget is policy, not data: the receiver
 * applies its own `R`. This is the whole telemetry payload; no event log
 * crosses the wire.
 */
export function encodeCounters(state: McNemarStreamState): Uint8Array {
  const bytes = new Uint8Array(MCNEMAR_COUNTER_BYTES);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(0, BigInt(state.firstOnly), false);
  view.setBigUint64(8, BigInt(state.secondOnly), false);
  return bytes;
}

/** Decode the 16-byte payload. A short/long buffer is a refusal. */
export function decodeCounters(
  bytes: Uint8Array,
  budget: number,
): StreamMerge {
  if (bytes.length !== MCNEMAR_COUNTER_BYTES) {
    return {
      ok: false,
      detail: `expected ${MCNEMAR_COUNTER_BYTES} bytes, got ${bytes.length}`,
    };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const firstOnly = Number(view.getBigUint64(0, false));
  const secondOnly = Number(view.getBigUint64(8, false));
  if (!Number.isSafeInteger(firstOnly) || !Number.isSafeInteger(secondOnly)) {
    return { ok: false, detail: 'counter exceeds the safe integer range' };
  }
  return { ok: true, state: { firstOnly, secondOnly, concordant: 0, budget } };
}

/** Check the wire round-trip for one state. */
export function assertWireRoundTrip(state: McNemarStreamState): McNemarAudit {
  const decoded = decodeCounters(encodeCounters(state), state.budget);
  // NARROWING, WITHOUT ASSUMING IT. `StreamMerge`'s failure member carries `detail` and its success member
  // does not; an `in` check states that directly, so the read is safe under every tsconfig this module is
  // compiled with (language-viz's check reports the union read as an error even after `!decoded.ok`).
  if (!decoded.ok) {
    return { ok: false, detail: 'detail' in decoded ? decoded.detail : 'decode counters failed' };
  }
  const d = decoded.state;
  if (d.firstOnly !== state.firstOnly || d.secondOnly !== state.secondOnly) {
    return {
      ok: false,
      detail: `round-trip changed the counters: (${state.firstOnly},${state.secondOnly}) -> (${d.firstOnly},${d.secondOnly})`,
    };
  }
  return {
    ok: true,
    detail: `(${state.firstOnly},${state.secondOnly}) survives 16 bytes`,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// The DFT-4 equilibrium probe (mirrors twokeys/benchmarks/seasonal-stream.ts)
// ─────────────────────────────────────────────────────────────────────────────

/** A complex sample; the DFT-4 twiddles are exact integers. */
export interface Complex {
  readonly re: number;
  readonly im: number;
}

/**
 * Length-4 DFT over the fourth roots of unity. No transcendentals: the
 * twiddles are `(-i)^m`, so the transform is exact in integers (the same
 * reason `Gnosis.DiscreteFourier` is length-4).
 */
export function dft4(samples: readonly number[]): Complex[] {
  const twiddle: ReadonlyArray<readonly [number, number]> = [
    [1, 0],
    [0, -1],
    [-1, 0],
    [0, 1],
  ];
  const out: Complex[] = [];
  for (let k = 0; k < 4; k++) {
    let re = 0;
    let im = 0;
    for (let j = 0; j < 4; j++) {
      const tw = twiddle[(j * k) % 4];
      if (tw === undefined) continue;
      const sample = samples[j] ?? 0;
      re += sample * tw[0];
      im += sample * tw[1];
    }
    out.push({ re, im });
  }
  return out;
}

/** DC energy versus the energy in the three non-zero bins. */
export function spectrumSplit(samples: readonly number[]): {
  dc: number;
  ac: number;
  acRatio: number;
} {
  const bins = dft4(samples);
  const first = bins[0] ?? { re: 0, im: 0 };
  const dc = first.re * first.re + first.im * first.im;
  let ac = 0;
  for (let k = 1; k < 4; k++) {
    const bin = bins[k];
    if (bin === undefined) continue;
    ac += bin.re * bin.re + bin.im * bin.im;
  }
  return { dc, ac, acRatio: dc === 0 ? Number.POSITIVE_INFINITY : ac / dc };
}

/** Options for the four-season shadow-mode probe. */
export interface SeasonalMcNemarOptions {
  /** Observations per season. */
  readonly seasonLength?: number;
  /** Rejection budget for the weight. */
  readonly budget?: number;
  /** Treatment-win probability in each of the four seasons. */
  readonly phases?: readonly number[];
  /** How many four-season cycles to average. */
  readonly cycles?: number;
  /** Deterministic LCG seed. */
  readonly seed?: number;
}

/** The four-phase spectral reading for the windowed and cumulative counters. */
export interface SeasonalMcNemarSpectrum {
  /** Phase means of the windowed (per-season) weight. */
  readonly windowed: number[];
  /** Phase means of the cumulative weight. */
  readonly cumulative: number[];
  readonly windowedSpectrum: Complex[];
  readonly cumulativeSpectrum: Complex[];
  readonly windowedAcRatio: number;
  readonly cumulativeAcRatio: number;
}

function makeRandom(seed: number): () => number {
  let state = BigInt(seed >>> 0);
  return () => {
    state = (state * 6364136223846793005n + 1442695040888963407n) & 0xffffffffffffffffn;
    return Number(state >> 11n) / 2 ** 53;
  };
}

/**
 * Rotate through four seasons of treatment-win probability, sampling the
 * windowed weight and the cumulative weight at the same offset in each season.
 *
 * Prediction (and the reason this is a *distinguishing* equilibrium): the
 * windowed counter resets each season, so its weight reflects the current
 * season and keeps AC energy in the DFT-4. The cumulative counter's imbalance
 * grows like a random walk, saturates at the floor, and collapses to DC. That is
 * the spectral difference between judging the current window and judging all
 * history.
 */
export function seasonalMcNemarSpectrum(
  options: SeasonalMcNemarOptions = {},
): SeasonalMcNemarSpectrum {
  const seasonLength = options.seasonLength ?? 40;
  const budget = options.budget ?? 20;
  const phases = options.phases ?? [0.55, 0.65, 0.75, 0.85];
  const cycles = options.cycles ?? 60;
  const seed = options.seed ?? 12345;
  if (phases.length !== 4) {
    throw new RangeError(`seasonalMcNemarSpectrum needs 4 phases, got ${phases.length}`);
  }
  if (seasonLength < 1 || cycles < 1) {
    throw new RangeError('seasonLength and cycles must be positive');
  }

  const rand = makeRandom(seed);
  const windowedSum = [0, 0, 0, 0];
  const cumulativeSum = [0, 0, 0, 0];
  let cumulativeFirst = 0;
  let cumulativeSecond = 0;

  for (let cycle = 0; cycle < cycles; cycle++) {
    for (let phase = 0; phase < 4; phase++) {
      const bias = phases[phase] ?? 0.5;
      let windowFirst = 0;
      let windowSecond = 0;
      for (let step = 0; step < seasonLength; step++) {
        const treatmentWins = rand() < bias;
        if (treatmentWins) {
          cumulativeFirst++;
          windowFirst++;
        } else {
          cumulativeSecond++;
          windowSecond++;
        }
      }
      const windowWeight =
        budget - Math.min(Math.abs(windowFirst - windowSecond), budget) + 1;
      const cumulativeWeight =
        budget - Math.min(Math.abs(cumulativeFirst - cumulativeSecond), budget) + 1;
      windowedSum[phase] = (windowedSum[phase] ?? 0) + windowWeight;
      cumulativeSum[phase] = (cumulativeSum[phase] ?? 0) + cumulativeWeight;
    }
  }

  const windowed = windowedSum.map((sum) => sum / cycles);
  const cumulative = cumulativeSum.map((sum) => sum / cycles);
  return {
    windowed,
    cumulative,
    windowedSpectrum: dft4(windowed),
    cumulativeSpectrum: dft4(cumulative),
    windowedAcRatio: spectrumSplit(windowed).acRatio,
    cumulativeAcRatio: spectrumSplit(cumulative).acRatio,
  };
}
