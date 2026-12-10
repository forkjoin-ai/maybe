import { describe, expect, it } from 'bun:test';
import {
  COUNTER_SHARE_BYTES,
  COUNTER_SHARE_MODULUS,
  assertShareMergeHomomorphism,
  assertShareRoundTrip,
  combineShares,
  decodeShare,
  encodeShare,
  meetShares,
  mergeShares,
  splitCounters,
  type CounterShare,
} from './derive';
import {
  emptyMcNemarStream,
  mergeStreams,
  observeFirst,
  observeSecond,
  streamExact,
  streamWeight,
  type McNemarStreamState,
} from './mcnemar-stream';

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

function stateWith(first: number, second: number, budget = 10): McNemarStreamState {
  let state = emptyMcNemarStream(budget);
  for (let i = 0; i < first; i++) state = observeFirst(state);
  for (let i = 0; i < second; i++) state = observeSecond(state);
  return state;
}

describe('derive -- split and meet', () => {
  it('splits and reconstructs the statistic exactly', () => {
    const rand = rng(0x40c0);
    for (let i = 0; i < 500; i++) {
      const state = stateWith(Math.floor(rand() * 1000), Math.floor(rand() * 1000));
      expect(assertShareRoundTrip(state, rand).ok).toBe(true);
    }
  });

  it('keeps each share in [0, 2^64)', () => {
    const rand = rng(0x9911);
    const pair = splitCounters(stateWith(7, 3), rand);
    for (const share of [pair.left, pair.right]) {
      expect(share.first).toBeGreaterThanOrEqual(0n);
      expect(share.first).toBeLessThan(COUNTER_SHARE_MODULUS);
      expect(share.second).toBeGreaterThanOrEqual(0n);
      expect(share.second).toBeLessThan(COUNTER_SHARE_MODULUS);
    }
  });

  it('does not put the count in either share', () => {
    const rand = rng(0x1234);
    const pair = splitCounters(stateWith(42, 0), rand);
    const leftIsCount = pair.left.first === 42n && pair.left.second === 0n;
    const rightIsCount = pair.right.first === 42n && pair.right.second === 0n;
    expect(leftIsCount && rightIsCount).toBe(false);
    // The pair meets exactly even though neither half is the count.
    const meeting = combineShares(pair.left, pair.right, 10);
    expect(meeting.ok).toBe(true);
    if (meeting.ok) {
      expect(meeting.state.firstOnly).toBe(42);
      expect(meeting.state.secondOnly).toBe(0);
    }
  });

  it('refuses a non-count input rather than splitting garbage', () => {
    const bad = { firstOnly: -1, secondOnly: 0, concordant: 0, budget: 10 };
    expect(() => splitCounters(bad, rng(1))).toThrow();
    const fractional = { firstOnly: 1.5, secondOnly: 0, concordant: 0, budget: 10 };
    expect(() => splitCounters(fractional, rng(1))).toThrow();
  });
});

describe('derive -- merge is a homomorphism', () => {
  it('meets at the same state as the plain merge', () => {
    const rand = rng(0xaaaa);
    for (let i = 0; i < 300; i++) {
      const a = stateWith(Math.floor(rand() * 500), Math.floor(rand() * 500));
      const b = stateWith(Math.floor(rand() * 500), Math.floor(rand() * 500));
      expect(assertShareMergeHomomorphism(a, b, rand).ok).toBe(true);
    }
  });

  it('share addition composes with the stream merge', () => {
    const rand = rng(0xbbbb);
    const a = stateWith(11, 4);
    const b = stateWith(3, 9);
    const pa = splitCounters(a, rand);
    const pb = splitCounters(b, rand);
    const left = mergeShares(pa.left, pb.left);
    const right = mergeShares(pa.right, pb.right);
    const meeting = combineShares(left, right, 10);
    const merged = mergeStreams(a, b);
    expect(meeting.ok && merged.ok).toBe(true);
    if (meeting.ok && merged.ok) {
      expect(meeting.state.firstOnly).toBe(merged.state.firstOnly);
      expect(meeting.state.secondOnly).toBe(merged.state.secondOnly);
    }
  });
});

describe('derive -- the 16-byte share wire', () => {
  it('round-trips one share', () => {
    const rand = rng(0x5151);
    for (let i = 0; i < 300; i++) {
      const pair = splitCounters(stateWith(Math.floor(rand() * 1000), Math.floor(rand() * 1000)), rand);
      for (const share of [pair.left, pair.right]) {
        const bytes = encodeShare(share);
        expect(bytes.length).toBe(COUNTER_SHARE_BYTES);
        const decoded = decodeShare(bytes);
        expect(decoded.ok).toBe(true);
        if (decoded.ok) {
          expect(decoded.share.first).toBe(share.first);
          expect(decoded.share.second).toBe(share.second);
        }
      }
    }
  });

  it('refuses a wrong-length share', () => {
    const refused = decodeShare(new Uint8Array(8));
    expect(refused.ok).toBe(false);
    if (!refused.ok) expect(refused.detail).toContain('expected 16 bytes');
  });
});

describe('derive -- the meeting report', () => {
  it('reconstructs the same weight and exact snapshot as the batch stream', () => {
    const rand = rng(0x7777);
    for (let i = 0; i < 100; i++) {
      const state = stateWith(Math.floor(rand() * 300), Math.floor(rand() * 300), 20);
      const pair = splitCounters(state, rand);
      const meeting = meetShares(pair.left, pair.right, 20);
      expect(meeting.ok).toBe(true);
      if (!meeting.ok) continue;
      expect(meeting.report.weight).toBe(streamWeight(state));
      const exact = streamExact(state);
      expect(meeting.report.exact.numerator).toBe(exact.numerator);
      expect(meeting.report.exact.denominator).toBe(exact.denominator);
      expect(meeting.report.exact.p).toBe(exact.p);
    }
  });

  it('does not retain the shares in the report', () => {
    const pair = splitCounters(stateWith(5, 3), rng(0x8888));
    const meeting = meetShares(pair.left, pair.right, 10);
    expect(meeting.ok).toBe(true);
    if (!meeting.ok) return;
    const keys = Object.keys(meeting.report);
    expect(keys).toEqual(['state', 'weight', 'exact']);
  });
});
