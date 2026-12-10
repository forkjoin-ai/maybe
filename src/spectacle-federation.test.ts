import { describe, expect, it } from 'bun:test';
import {
  commitShare,
  federateCounters,
  federateHearths,
  federationReceipt,
  verifyFederation,
  type CommittedReading,
  type HearthCounter,
  type HearthReading,
} from './spectacle-federation';
import { createHash } from 'node:crypto';
import {
  emptyMcNemarStream,
  observeFirst,
  observeSecond,
  type McNemarStreamState,
} from './mcnemar-stream';
import { splitCounters, splitCountersInto } from './derive';

function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state ^= state << 13; state >>>= 0;
    state ^= state >>> 17;
    state ^= state << 5; state >>>= 0;
    return state / 0x100000000;
  };
}

const hashHex = (bytes: Uint8Array): string => createHash('sha256').update(bytes).digest('hex');

function counter(first: number, second: number, budget = 20): McNemarStreamState {
  let state = emptyMcNemarStream(budget);
  for (let i = 0; i < first; i++) state = observeFirst(state);
  for (let i = 0; i < second; i++) state = observeSecond(state);
  return state;
}

function readings(epoch: number, values: readonly [string, number, number][], rand: () => number): HearthReading[] {
  const aggregate = counter(
    values.reduce((sum, [, first]) => sum + first, 0),
    values.reduce((sum, [, , second]) => sum + second, 0),
  );
  const shares = splitCountersInto(aggregate, values.length, rand);
  return values.map(([hearth], index) => {
    const share = shares[index];
    if (share === undefined) throw new Error('share missing');
    return { hearth, epoch, share };
  });
}

describe('spectacle-federation -- Hestiae talking', () => {
  it('sums the hearths to the local-counter federation', () => {
    const rand = rng(0xf00d);
    const epoch = 7;
    const peers: [string, number, number][] = [
      ['10.0.0.250:8099', 2, 1],
      ['10.0.0.251:8099', 3, 4],
      ['10.0.0.252:8099', 0, 5],
    ];
    const shared = readings(epoch, peers, rand);
    const counters: HearthCounter[] = peers.map(([hearth, first, second]) => ({
      hearth, epoch, state: counter(first, second),
    }));
    const byShares = federateHearths(epoch, shared, 20);
    const byCounters = federateCounters(epoch, counters, 20);
    expect(byShares.ok && byCounters.ok).toBe(true);
    if (!byShares.ok || !byCounters.ok) return;
    expect(byShares.meeting.state.firstOnly).toBe(5);
    expect(byShares.meeting.state.secondOnly).toBe(10);
    expect(byShares.meeting.state).toEqual(byCounters.meeting.state);
    expect(byShares.meeting.hearths).toBe(3);
    expect(byShares.meeting.bytes).toBe(48);
    expect(federationReceipt(byShares.meeting).schema).toBe('spectacle.federation.v1');
    expect(federationReceipt(byShares.meeting).bytes).toBe(48);
  });

  it('is order-invariant', () => {
    const rand = rng(0xbeef);
    const epoch = 3;
    const peers: [string, number, number][] = [
      ['a', 10, 2],
      ['b', 1, 7],
      ['c', 4, 4],
      ['d', 0, 0],
    ];
    const shared = readings(epoch, peers, rand);
    const forward = federateHearths(epoch, shared, 20);
    const reverse = federateHearths(epoch, [...shared].reverse(), 20);
    expect(forward.ok && reverse.ok).toBe(true);
    if (forward.ok && reverse.ok) {
      expect(forward.meeting.state).toEqual(reverse.meeting.state);
    }
  });

  it('refuses a duplicated hearth/epoch instead of double-counting', () => {
    const rand = rng(0x1111);
    const epoch = 9;
    const shared = readings(epoch, [['a', 1, 2], ['b', 3, 4]], rand);
    const dup = [...shared, shared[0]];
    const result = federateHearths(epoch, dup, 20);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.reason).toBe('duplicate-reading');
  });

  it('refuses a mixed-epoch meeting', () => {
    const rand = rng(0x2222);
    const shared = readings(9, [['a', 1, 2]], rand);
    shared.push({ hearth: 'b', epoch: 10, share: splitCounters(counter(1, 1), rand).right });
    const result = federateHearths(9, shared, 20);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.reason).toBe('bad-reading');
  });

  it('reports a short federation as a miss, not a smaller truth', () => {
    const rand = rng(0x3333);
    const shared = readings(4, [['a', 1, 2], ['b', 3, 4], ['c', 0, 0]], rand);
    const result = federateHearths(4, shared, 20, 4);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.reason).toBe('short-federation');
  });

  it('recomputes a receipt from commitments with vent zero', () => {
    const rand = rng(0x4444);
    const epoch = 12;
    const peers: [string, number, number][] = [
      ['h1', 4, 1],
      ['h2', 2, 6],
      ['h3', 1, 1],
    ];
    const shared = readings(epoch, peers, rand);
    const committed: CommittedReading[] = shared.map((reading) => ({
      ...reading,
      commitment: commitShare(reading.share, hashHex),
    }));
    const federated = federateHearths(epoch, committed, 20, 3);
    expect(federated.ok).toBe(true);
    if (!federated.ok) return;
    const receipt = federationReceipt(federated.meeting);
    const verdict = verifyFederation(epoch, committed, receipt, 20, hashHex, 3);
    expect(verdict.ok).toBe(true);
    expect(verdict.vent).toBe(0);
  });

  it('fails the vent when a share is changed after commitment', () => {
    const rand = rng(0x5555);
    const epoch = 2;
    const shared = readings(epoch, [['a', 1, 2], ['b', 3, 4]], rand);
    const committed: CommittedReading[] = shared.map((reading) => ({
      ...reading,
      commitment: commitShare(reading.share, hashHex),
    }));
    const federated = federateHearths(epoch, committed, 20, 2);
    if (!federated.ok) throw new Error('setup');
    const receipt = federationReceipt(federated.meeting);
    const tampered = committed.map((reading, index) =>
      index === 0
        ? { ...reading, share: { first: reading.share.first + 1n, second: reading.share.second } }
        : reading,
    );
    const verdict = verifyFederation(epoch, tampered, receipt, 20, hashHex, 2);
    expect(verdict.ok).toBe(false);
  });

  it('fails the vent when the receipt is wrong', () => {
    const rand = rng(0x6666);
    const epoch = 2;
    const shared = readings(epoch, [['a', 1, 2], ['b', 3, 4]], rand);
    const committed: CommittedReading[] = shared.map((reading) => ({
      ...reading,
      commitment: commitShare(reading.share, hashHex),
    }));
    const federated = federateHearths(epoch, committed, 20, 2);
    if (!federated.ok) throw new Error('setup');
    const receipt = { ...federationReceipt(federated.meeting), firstOnly: 99 };
    const verdict = verifyFederation(epoch, committed, receipt, 20, hashHex, 2);
    expect(verdict.ok).toBe(false);
    expect(verdict.vent).toBeGreaterThan(0);
  });

  it('refuses an empty hearth id', () => {
    const result = federateHearths(1, [{ hearth: '', epoch: 1, share: { first: 0n, second: 0n } }], 20);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.reason).toBe('bad-reading');
  });
});
