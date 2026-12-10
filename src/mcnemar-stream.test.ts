import { describe, expect, it } from 'bun:test';
import {
  aggregateStreams,
  assertStreamStep,
  assertWireRoundTrip,
  decodeCounters,
  dft4,
  emptyMcNemarStream,
  encodeCounters,
  mergeStreams,
  observeConcordant,
  observeFirst,
  observePairedOutcome,
  observeSecond,
  seasonalMcNemarSpectrum,
  spectrumSplit,
  streamDirection,
  streamExact,
  streamRejections,
  streamTable,
  streamWeight,
  MCNEMAR_COUNTER_BYTES,
  type McNemarStreamState,
  type PairedOutcome,
} from './mcnemar-stream';
import {
  buleyeanMcnemarWeight,
  exactCappedNumerator,
  exactDenominator,
  exactPValue,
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

function tableOf(state: McNemarStreamState): PairedTable {
  return streamTable(state);
}

describe('mcnemar-stream -- O(1) integer updates', () => {
  it('starts at the ceiling and moves by at most one per discordant pair', () => {
    let state = emptyMcNemarStream(10);
    expect(streamWeight(state)).toBe(11);
    const sequence = ['first', 'first', 'second', 'first', 'second', 'second'] as const;
    for (const arm of sequence) {
      const audit = assertStreamStep(state, arm);
      expect(audit.ok).toBe(true);
      expect(Math.abs(audit.delta)).toBeLessThanOrEqual(1);
      state = arm === 'first' ? observeFirst(state) : observeSecond(state);
    }
    expect(streamWeight(state)).toBe(buleyeanMcnemarWeight(10, tableOf(state)));
  });

  it('a concordant pair is a definitional no-op for the statistic', () => {
    const before = observeFirst(observeFirst(emptyMcNemarStream(10)));
    const after = observeConcordant(before);
    expect(streamWeight(after)).toBe(streamWeight(before));
    expect(streamRejections(after)).toBe(streamRejections(before));
    expect(after.concordant).toBe(1);
    const audit = assertStreamStep(before, 'concordant');
    expect(audit.ok).toBe(true);
    expect(audit.delta).toBe(0);
  });

  it('folds paired A/B outcomes into the three-case stream', () => {
    let state = emptyMcNemarStream(10);
    const outcomes: PairedOutcome[] = [
      { control: false, treatment: true },
      { control: true, treatment: false },
      { control: true, treatment: true },
      { control: false, treatment: false },
    ];
    for (const outcome of outcomes) state = observePairedOutcome(state, outcome);
    expect(state.firstOnly).toBe(1);
    expect(state.secondOnly).toBe(1);
    expect(state.concordant).toBe(2);
    expect(streamRejections(state)).toBe(0);
    expect(streamWeight(state)).toBe(11);
    expect(streamDirection(state)).toBe('balanced');
  });
});

describe('mcnemar-stream -- the state is sufficient for the batch reading', () => {
  it('matches the batch table and exact tail after 5000 random pairs', () => {
    const rand = rng(0x51ee3);
    let state = emptyMcNemarStream(20);
    let first = 0;
    let second = 0;
    let concordant = 0;
    for (let i = 0; i < 5000; i++) {
      const outcome: PairedOutcome = { control: rand() < 0.5, treatment: rand() < 0.6 };
      state = observePairedOutcome(state, outcome);
      if (outcome.treatment && !outcome.control) first++;
      else if (outcome.control && !outcome.treatment) second++;
      else concordant++;
    }
    expect(state.firstOnly).toBe(first);
    expect(state.secondOnly).toBe(second);
    expect(state.concordant).toBe(concordant);
    const table = tableOf(state);
    expect(streamWeight(state)).toBe(buleyeanMcnemarWeight(20, table));
    expect(streamRejections(state)).toBe(Math.abs(first - second));
    const exact = streamExact(state);
    expect(exact.numerator).toBe(exactCappedNumerator(table));
    expect(exact.denominator).toBe(exactDenominator(table));
    expect(exact.p).toBeGreaterThanOrEqual(0);
    expect(exact.p).toBeLessThanOrEqual(1);
    expect(exact.p).toBe(Number.isNaN(exact.p) ? -1 : exact.p);
  });

  it('keeps the exact checkpoint finite at large n', () => {
    let state = emptyMcNemarStream(10);
    for (let i = 0; i < 900; i++) state = observeFirst(state);
    for (let i = 0; i < 900; i++) state = observeSecond(state);
    expect(streamRejections(state)).toBe(0);
    const exact = streamExact(state);
    expect(Number.isNaN(exact.p)).toBe(false);
    expect(exact.p).toBe(1);
  });

  it('agrees with the batch p for the 5-to-3 table', () => {
    let state = emptyMcNemarStream(10);
    for (let i = 0; i < 5; i++) state = observeFirst(state);
    for (let i = 0; i < 3; i++) state = observeSecond(state);
    const table = tableOf(state);
    expect(exactCappedNumerator(table)).toBe(186n);
    expect(exactDenominator(table)).toBe(256n);
    // The display is fixed-point at six places; the integers are the truth.
    expect(Math.abs(exactPValue(table) - 186 / 256)).toBeLessThan(1e-6);
    expect(Math.abs(streamExact(state).p - 186 / 256)).toBeLessThan(1e-6);
  });
});

describe('mcnemar-stream -- distributed aggregation is addition', () => {
  it('merges shards to the single-stream result', () => {
    const rand = rng(0xabc123);
    const outcomes: PairedOutcome[] = Array.from({ length: 2000 }, () => ({
      control: rand() < 0.5,
      treatment: rand() < 0.55,
    }));

    let whole = emptyMcNemarStream(10);
    for (const outcome of outcomes) whole = observePairedOutcome(whole, outcome);

    const shards: McNemarStreamState[] = [];
    for (let s = 0; s < 4; s++) {
      let shard = emptyMcNemarStream(10);
      for (let i = s; i < outcomes.length; i += 4) {
        const outcome = outcomes[i];
        if (outcome !== undefined) shard = observePairedOutcome(shard, outcome);
      }
      shards.push(shard);
    }
    const merged = aggregateStreams(shards);
    expect(merged.ok).toBe(true);
    if (!merged.ok) return;
    expect(merged.state).toEqual(whole);
    expect(streamWeight(merged.state)).toBe(streamWeight(whole));
  });

  it('obeys the commutative-monoid laws and refuses a budget mismatch', () => {
    const a = observeFirst(emptyMcNemarStream(10));
    const b = observeSecond(emptyMcNemarStream(10));
    const c = observeConcordant(emptyMcNemarStream(10));
    const ab = mergeStreams(a, b);
    const ba = mergeStreams(b, a);
    const bc = mergeStreams(b, c);
    expect(ab.ok && ba.ok && bc.ok).toBe(true);
    if (!ab.ok || !ba.ok || !bc.ok) return;
    expect(ab.state).toEqual(ba.state);
    const abc = mergeStreams(ab.state, c);
    const a_bc = mergeStreams(a, bc.state);
    expect(abc.ok && a_bc.ok).toBe(true);
    if (abc.ok && a_bc.ok) expect(abc.state).toEqual(a_bc.state);
    expect(mergeStreams(emptyMcNemarStream(10), a).ok).toBe(true);
    const refused = mergeStreams(emptyMcNemarStream(10), emptyMcNemarStream(20));
    expect(refused.ok).toBe(false);
    expect(aggregateStreams([a, emptyMcNemarStream(20)]).ok).toBe(false);
  });

  it('a windowed run equals merging its disjoint windows', () => {
    const rand = rng(0x77aa);
    const windows: McNemarStreamState[] = [];
    for (let w = 0; w < 5; w++) {
      let window = emptyMcNemarStream(10);
      for (let i = 0; i < 100; i++) {
        const outcome: PairedOutcome = { control: rand() < 0.5, treatment: rand() < 0.65 };
        window = observePairedOutcome(window, outcome);
      }
      windows.push(window);
    }
    let sequential = emptyMcNemarStream(10);
    for (const window of windows) {
      const merged = mergeStreams(sequential, window);
      expect(merged.ok).toBe(true);
      if (merged.ok) sequential = merged.state;
    }
    expect(aggregateStreams(windows).ok).toBe(true);
    const all = aggregateStreams(windows);
    if (all.ok) expect(all.state).toEqual(sequential);
  });
});

describe('mcnemar-stream -- the 16-byte wire', () => {
  it('round-trips counters exactly', () => {
    const rand = rng(0x900d);
    for (let i = 0; i < 500; i++) {
      let state = emptyMcNemarStream(10);
      for (let j = 0; j < 50; j++) {
        const outcome: PairedOutcome = { control: rand() < 0.5, treatment: rand() < 0.5 };
        state = observePairedOutcome(state, outcome);
      }
      const bytes = encodeCounters(state);
      expect(bytes.length).toBe(MCNEMAR_COUNTER_BYTES);
      expect(assertWireRoundTrip(state).ok).toBe(true);
      const decoded = decodeCounters(bytes, 10);
      expect(decoded.ok).toBe(true);
      if (decoded.ok) {
        expect(decoded.state.firstOnly).toBe(state.firstOnly);
        expect(decoded.state.secondOnly).toBe(state.secondOnly);
      }
    }
  });

  it('refuses a wrong-length payload instead of guessing', () => {
    const short = new Uint8Array(8);
    const refused = decodeCounters(short, 10);
    expect(refused.ok).toBe(false);
    if (!refused.ok) expect(refused.detail).toContain('expected 16 bytes');
  });
});

describe('mcnemar-stream -- the DFT equilibrium probe', () => {
  it('dft4 is exact on the twiddle table', () => {
    expect(dft4([1, 0, 0, 0])).toEqual([
      { re: 1, im: 0 },
      { re: 1, im: 0 },
      { re: 1, im: 0 },
      { re: 1, im: 0 },
    ]);
    expect(dft4([2, 2, 2, 2])).toEqual([
      { re: 8, im: 0 },
      { re: 0, im: 0 },
      { re: 0, im: 0 },
      { re: 0, im: 0 },
    ]);
    expect(dft4([1, -1, 1, -1])[2]).toEqual({ re: 4, im: 0 });
  });

  it('the windowed counter keeps the season; the cumulative one collapses', () => {
    const spectrum = seasonalMcNemarSpectrum();
    expect(spectrum.windowedAcRatio).toBeGreaterThan(spectrum.cumulativeAcRatio * 3);
    expect(spectrum.windowedAcRatio).toBeGreaterThan(0.2);
    expect(spectrum.cumulativeAcRatio).toBeLessThan(0.05);
    for (const weight of spectrum.cumulative) expect(weight).toBeLessThan(2.5);
    expect(spectrum.windowed[0]).toBeGreaterThan(spectrum.windowed[3] ?? 0);
    expect(spectrumSplit([2, 2, 2, 2]).acRatio).toBe(0);
  });
});
