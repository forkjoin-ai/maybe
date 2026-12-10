/**
 * derive.ts -- the share channel of the statistic: split (b, c) into two
 * additive shares so that neither machine holds the count.
 *
 * The nonetwork horcrux hides a signing key in a *meeting*: the vessel carries
 * no share, any `k` custodians reconstruct the scalar, and it is dropped before
 * the meeting returns. This module applies the same inversion to the McNemar
 * sufficient state:
 *
 *   (b, c)  =  share_left + share_right   (component-wise, mod 2^64)
 *
 * Each share is uniform over `[0, 2^64)` and is independent of the count, so
 * one share alone is a one-time pad: a machine that holds it learns nothing
 * about `(b, c)`. Two machines that meet reconstruct the statistic, compute the
 * weight (and the exact p, on demand), and drop the binding. There is no vessel
 * that contains the count.
 *
 * The share is also a monoid homomorphism: merging two shards' left shares and
 * right shares and then combining equals merging the two states. So distributed
 * A/B aggregation survives the split -- the sums commute.
 *
 * What this is NOT, and the HORCRUX page is the reason to say it plainly:
 *
 * 1. **Not a threshold scheme.** This is n-of-n additive sharing; `n-1` shares
 *    are uniform and reveal nothing, but there is no `k < n` meeting. A k-of-n
 *    threshold needs Shamir/Feldman over a field (what HORCRUX actually does for
 *    the signing key). Do not call this a quorum.
 * 2. **Not authenticated.** Additive shares are malleable: a holder can add a
 *    chosen delta to a share and shift the reconstructed count. The wire has no
 *    signature. XOR0's witness is a separate mechanism.
 * 3. **Not a Hestia artifact by itself.** Hestia's accept rule is
 *    `sha256(bytes) == name`; a uniform share has no stable content address, so
 *    it cannot be stored as an artifact under that rule. It is the private side
 *    channel HORCRUX describes, not the vessel.
 * 4. **Not a randomness guarantee.** The `random` callback must be a CSPRNG in
 *    production; a reused or biased pad breaks the hiding claim. The API takes
 *    the callback so the scheme is testable, not so it can be called with
 *    `Math.random` in a real deployment.
 * 5. **Bounded by the modulus and the JS safe-integer range.** Counts must be
 *    safe non-negative integers; a reconstruction above `2^53` is refused rather
 *    than silently rounded. The modulus is `2^64`, so the wrap bound is far
 *    outside any plausible A/B count.
 */

import { type McNemarAudit } from './mcnemar.js';
import {
  type ExactSnapshot,
  type McNemarStreamState,
  mergeStreams,
  streamExact,
  streamWeight,
} from './mcnemar-stream.js';

/** The share modulus: `2^64`, so a share is two u64s. */
export const COUNTER_SHARE_MODULUS = 1n << 64n;

/** One share is 16 bytes: two big-endian u64 values. */
export const COUNTER_SHARE_BYTES = 16;

/** One half of the split statistic. Both fields are uniform mod `2^64`. */
export interface CounterShare {
  readonly first: bigint;
  readonly second: bigint;
}

/** The two shares of one statistic. */
export interface SharePair {
  readonly left: CounterShare;
  readonly right: CounterShare;
}

/** A uniform 64-bit draw from a caller-supplied source in `[0, 1)`. */
function randomU64(random: () => number): bigint {
  const hi = Math.min(0xffffffff, Math.floor(random() * 0x100000000));
  const lo = Math.min(0xffffffff, Math.floor(random() * 0x100000000));
  return (BigInt(hi) << 32n) | BigInt(lo);
}

/** A count is a non-negative safe integer; anything else is refused. */
function assertCount(value: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`${label} must be a non-negative safe integer, got ${value}`);
  }
}

/**
 * Split `(b, c)` into two shares. `left` is fresh uniform randomness; `right`
 * is the one-time-pad complement, so `left + right = (b, c) mod 2^64`.
 *
 * `firstOnly` and `secondOnly` are the statistic; the concordant count is not
 * part of the sufficient state and is not carried. The reconstructed state has
 * `concordant: 0`.
 */
export function splitCounters(
  state: McNemarStreamState,
  random: () => number,
): SharePair {
  assertCount(state.firstOnly, 'firstOnly');
  assertCount(state.secondOnly, 'secondOnly');
  const leftFirst = randomU64(random);
  const leftSecond = randomU64(random);
  return {
    left: { first: leftFirst, second: leftSecond },
    right: {
      first: (BigInt(state.firstOnly) - leftFirst + COUNTER_SHARE_MODULUS) % COUNTER_SHARE_MODULUS,
      second: (BigInt(state.secondOnly) - leftSecond + COUNTER_SHARE_MODULUS) % COUNTER_SHARE_MODULUS,
    },
  };
}

/**
 * Split `(b, c)` into `parts` additive shares. The first `parts - 1` are fresh
 * uniform randomness; the last is the complement, so the sum is the statistic.
 * This is the n-of-n form the federation uses: each hearth holds one share of
 * the *aggregate*, and no `parts - 1` of them determine it.
 */
export function splitCountersInto(
  state: McNemarStreamState,
  parts: number,
  random: () => number,
): CounterShare[] {
  assertCount(state.firstOnly, 'firstOnly');
  assertCount(state.secondOnly, 'secondOnly');
  if (!Number.isSafeInteger(parts) || parts < 1) {
    throw new RangeError(`parts must be a positive safe integer, got ${parts}`);
  }
  const shares: CounterShare[] = [];
  let sumFirst = 0n;
  let sumSecond = 0n;
  for (let i = 0; i < parts - 1; i++) {
    const first = randomU64(random);
    const second = randomU64(random);
    shares.push({ first, second });
    sumFirst = (sumFirst + first) % COUNTER_SHARE_MODULUS;
    sumSecond = (sumSecond + second) % COUNTER_SHARE_MODULUS;
  }
  shares.push({
    first: (BigInt(state.firstOnly) - sumFirst + COUNTER_SHARE_MODULUS) % COUNTER_SHARE_MODULUS,
    second: (BigInt(state.secondOnly) - sumSecond + COUNTER_SHARE_MODULUS) % COUNTER_SHARE_MODULUS,
  });
  return shares;
}

/** Sum any number of shares and meet the statistic. */
export function combineShareList(
  shares: readonly CounterShare[],
  budget: number,
): ShareMeeting {
  if (shares.length === 0) {
    return { ok: false, detail: 'no shares to meet' };
  }
  let total = shares[0];
  if (total === undefined) {
    return { ok: false, detail: 'no shares to meet' };
  }
  for (let i = 1; i < shares.length; i++) {
    const share = shares[i];
    if (share === undefined) continue;
    total = mergeShares(total, share);
  }
  return combineShares(total, { first: 0n, second: 0n }, budget);
}

/** The result of a meeting: a reconstructed state, or a refusal. */
export type ShareMeeting =
  | { readonly ok: true; readonly state: McNemarStreamState }
  | { readonly ok: false; readonly detail: string };

/**
 * Reconstruct the statistic from two shares. A reconstruction above the safe
 * integer range is refused, never rounded.
 */
export function combineShares(
  left: CounterShare,
  right: CounterShare,
  budget: number,
): ShareMeeting {
  const first = (left.first + right.first) % COUNTER_SHARE_MODULUS;
  const second = (left.second + right.second) % COUNTER_SHARE_MODULUS;
  const firstNumber = Number(first);
  const secondNumber = Number(second);
  if (!Number.isSafeInteger(firstNumber) || !Number.isSafeInteger(secondNumber)) {
    return {
      ok: false,
      detail: `reconstructed counters (${first}, ${second}) exceed the safe integer range`,
    };
  }
  return {
    ok: true,
    state: { firstOnly: firstNumber, secondOnly: secondNumber, concordant: 0, budget },
  };
}

/** Add two shares component-wise mod `2^64`. The merge operation on shares. */
export function mergeShares(a: CounterShare, b: CounterShare): CounterShare {
  return {
    first: (a.first + b.first) % COUNTER_SHARE_MODULUS,
    second: (a.second + b.second) % COUNTER_SHARE_MODULUS,
  };
}

/** Encode one share as 16 bytes (two big-endian u64). */
export function encodeShare(share: CounterShare): Uint8Array {
  const bytes = new Uint8Array(COUNTER_SHARE_BYTES);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(0, share.first, false);
  view.setBigUint64(8, share.second, false);
  return bytes;
}

/** Decode one 16-byte share. A wrong length is a refusal. */
export function decodeShare(bytes: Uint8Array): { ok: true; share: CounterShare } | { ok: false; detail: string } {
  if (bytes.length !== COUNTER_SHARE_BYTES) {
    return {
      ok: false,
      detail: `expected ${COUNTER_SHARE_BYTES} bytes, got ${bytes.length}`,
    };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    ok: true,
    share: { first: view.getBigUint64(0, false), second: view.getBigUint64(8, false) },
  };
}

/** Check the split/combine round-trip. */
export function assertShareRoundTrip(
  state: McNemarStreamState,
  random: () => number,
): McNemarAudit {
  const pair = splitCounters(state, random);
  const meeting = combineShares(pair.left, pair.right, state.budget);
  if (!meeting.ok) return { ok: false, detail: meeting.detail };
  const s = meeting.state;
  if (s.firstOnly !== state.firstOnly || s.secondOnly !== state.secondOnly) {
    return {
      ok: false,
      detail: `round-trip changed the statistic: (${state.firstOnly},${state.secondOnly}) -> (${s.firstOnly},${s.secondOnly})`,
    };
  }
  return {
    ok: true,
    detail: `(${state.firstOnly},${state.secondOnly}) splits and meets exactly`,
  };
}

/** Check that share merging is a homomorphism onto state merging. */
export function assertShareMergeHomomorphism(
  a: McNemarStreamState,
  b: McNemarStreamState,
  random: () => number,
): McNemarAudit {
  const pa = splitCounters(a, random);
  const pb = splitCounters(b, random);
  const mergedSharesLeft = mergeShares(pa.left, pb.left);
  const mergedSharesRight = mergeShares(pa.right, pb.right);
  const meeting = combineShares(mergedSharesLeft, mergedSharesRight, a.budget);
  if (!meeting.ok) return { ok: false, detail: meeting.detail };
  const merged = mergeStreams(a, b);
  if (!merged.ok) return { ok: false, detail: merged.detail };
  const expected = merged.state;
  if (meeting.state.firstOnly !== expected.firstOnly || meeting.state.secondOnly !== expected.secondOnly) {
    return {
      ok: false,
      detail: `merge homomorphism failed: share meet (${meeting.state.firstOnly},${meeting.state.secondOnly}) !== state merge (${expected.firstOnly},${expected.secondOnly})`,
    };
  }
  return {
    ok: true,
    detail: `share merge meets at the state merge (${expected.firstOnly},${expected.secondOnly})`,
  };
}

/** The full meeting report: reconstructed state plus the two readings. */
export interface MeetingReport {
  readonly state: McNemarStreamState;
  readonly weight: number;
  readonly exact: ExactSnapshot;
}

/**
 * Meet: reconstruct, read the weight, and take the exact snapshot. The caller
 * drops the shares; this function retains neither.
 */
export function meetShares(
  left: CounterShare,
  right: CounterShare,
  budget: number,
): { ok: true; report: MeetingReport } | { ok: false; detail: string } {
  const meeting = combineShares(left, right, budget);
  if (!meeting.ok) return meeting;
  return {
    ok: true,
    report: {
      state: meeting.state,
      weight: streamWeight(meeting.state),
      exact: streamExact(meeting.state),
    },
  };
}
