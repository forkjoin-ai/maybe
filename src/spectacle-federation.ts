/**
 * spectacle-federation.ts -- Hestiae talking: many hearths, one counter.
 *
 * Hestia is federated (host, router, station, durable fleet host). The
 * federation's aggregate statistic is split into `n` additive shares by the
 * data owner; each hearth holds one 16-byte share, and the meeting sums all `n`.
 * No `n - 1` of them determine the aggregate. This is the same one-time-pad
 * carrier as the single-machine horcrux, lifted to a meeting of hearths.
 *
 * The aggregate is the *sum* of the hearths' local counters when the owner
 * splits that sum; the module compares the share meeting with
 * `federateCounters` to make that homomorphism explicit.
 *
 * The monoid is exact but it is **not idempotent**. Adding the same hearth's
 * share twice silently doubles that hearth's contribution; a retry, a replay,
 * or a duplicated publication is enough to corrupt the total. The safe rule is
 * to key every reading by `(hearth, epoch)` and refuse a duplicate rather than
 * pick one. `federateHearths` does exactly that. The second rule is the short
 * federation: if the caller knows how many hearths should be present, a smaller
 * set is a **miss** (`short-federation`), not a smaller truth -- the same
 * distinction HORCRUX makes between a short quorum and a denial.
 *
 * What this is NOT:
 *
 * 1. **Not a threshold federation.** `n` of `n` hearths reconstruct; `n-1` are
 *    uniform and reveal nothing, but there is no `k < n` meeting. That needs
 *    Shamir, as HORCRUX's signing key does.
 * 2. **Not authenticated.** A hearth id is a string; the wire has no signature.
 *    A malicious hearth can add a chosen delta. The dedup rule stops accidental
 *    double-counting, not a liar.
 * 3. **Not phase-aligned.** Summing hearths that see different seasons can
 *    cancel the very band the windowed spectrum is meant to show. A federated
 *    spectral reading needs the hearths' slots aligned (or a per-hearth
 *    spectrum, not a single sum). That is a measured open question, not a claim.
 */

import { type ExactSnapshot, type McNemarStreamState, mergeStreams, streamExact, streamWeight } from './mcnemar-stream.js';
import { type CounterShare, combineShares, encodeShare, mergeShares } from './derive.js';

/** One hearth's share for one meeting epoch. */
export interface HearthReading {
  /** Stable hearth identity, e.g. `10.0.0.250:8099`. */
  readonly hearth: string;
  /** The meeting tick. A pair `(hearth, epoch)` may appear at most once. */
  readonly epoch: number;
  /** The 16-byte additive share of this hearth's local `(b, c)`. */
  readonly share: CounterShare;
}

/** The result of a federation meeting. */
export interface FederatedMeeting {
  readonly hearths: number;
  readonly bytes: number;
  readonly state: McNemarStreamState;
  readonly weight: number;
  readonly exact: ExactSnapshot;
}

/** A federation meeting, or a refusal that names the reason. */
export type FederationResult =
  | { readonly ok: true; readonly meeting: FederatedMeeting }
  | { readonly ok: false; readonly reason: 'duplicate-reading' | 'short-federation' | 'bad-reading' | 'share-refused'; readonly detail: string };

function keyOf(reading: HearthReading): string {
  return `${reading.hearth}@${reading.epoch}`;
}

/**
 * Federate hearth shares into one statistic. Duplicates and short federations
 * are refused by name; the sum is exact integer arithmetic mod `2^64`.
 */
export function federateHearths(
  epoch: number,
  readings: readonly HearthReading[],
  budget: number,
  expectedHearths?: number,
): FederationResult {
  const seen = new Set<string>();
  const uniqueHearths = new Set<string>();
  let total: CounterShare | undefined;
  let bytes = 0;

  for (const reading of readings) {
    if (typeof reading.hearth !== 'string' || reading.hearth.length === 0) {
      return { ok: false, reason: 'bad-reading', detail: 'hearth id must be a non-empty string' };
    }
    if (!Number.isSafeInteger(reading.epoch) || reading.epoch < 0) {
      return { ok: false, reason: 'bad-reading', detail: `epoch must be a non-negative safe integer, got ${reading.epoch}` };
    }
    if (reading.epoch !== epoch) {
      return { ok: false, reason: 'bad-reading', detail: `hearth ${reading.hearth} reported epoch ${reading.epoch}, the meeting is epoch ${epoch}` };
    }
    const key = keyOf(reading);
    if (seen.has(key)) {
      return { ok: false, reason: 'duplicate-reading', detail: `hearth ${reading.hearth} already reported epoch ${reading.epoch}` };
    }
    seen.add(key);
    uniqueHearths.add(reading.hearth);
    total = total === undefined ? reading.share : mergeShares(total, reading.share);
    bytes += 16;
  }

  if (expectedHearths !== undefined && uniqueHearths.size < expectedHearths) {
    return {
      ok: false,
      reason: 'short-federation',
      detail: `${uniqueHearths.size} of ${expectedHearths} hearths reported; the federation is short, not smaller`,
    };
  }

  if (total === undefined) {
    return { ok: false, reason: 'bad-reading', detail: 'no hearth readings' };
  }

  const meeting = combineShares(total, { first: 0n, second: 0n }, budget); // total is already the sum
  if (!meeting.ok) {
    return { ok: false, reason: 'share-refused', detail: meeting.detail };
  }
  return {
    ok: true,
    meeting: {
      hearths: uniqueHearths.size,
      bytes,
      state: meeting.state,
      weight: streamWeight(meeting.state),
      exact: streamExact(meeting.state),
    },
  };
}

/** A plain (non-shared) hearth counter, for the homomorphism check. */
export interface HearthCounter {
  readonly hearth: string;
  readonly epoch: number;
  readonly state: McNemarStreamState;
}

/** Summarise a set of hearth counters with the same dedup rules. */
export function federateCounters(
  epoch: number,
  counters: readonly HearthCounter[],
  budget: number,
  expectedHearths?: number,
): FederationResult {
  const seen = new Set<string>();
  const uniqueHearths = new Set<string>();
  let total: McNemarStreamState | undefined;

  for (const counter of counters) {
    if (counter.epoch !== epoch) {
      return { ok: false, reason: 'bad-reading', detail: `hearth ${counter.hearth} reported epoch ${counter.epoch}, the meeting is epoch ${epoch}` };
    }
    const key = `${counter.hearth}@${counter.epoch}`;
    if (seen.has(key)) {
      return { ok: false, reason: 'duplicate-reading', detail: `hearth ${counter.hearth} already reported epoch ${counter.epoch}` };
    }
    seen.add(key);
    uniqueHearths.add(counter.hearth);
    if (total === undefined) {
      total = counter.state;
    } else {
      const merged = mergeStreams(total, counter.state);
      if (!merged.ok) return { ok: false, reason: 'bad-reading', detail: merged.detail };
      total = merged.state;
    }
  }

  if (expectedHearths !== undefined && uniqueHearths.size < expectedHearths) {
    return {
      ok: false,
      reason: 'short-federation',
      detail: `${uniqueHearths.size} of ${expectedHearths} hearths reported; the federation is short, not smaller`,
    };
  }
  if (total === undefined) {
    return { ok: false, reason: 'bad-reading', detail: 'no hearth counters' };
  }
  const exact = streamExact(total);
  return {
    ok: true,
    meeting: {
      hearths: uniqueHearths.size,
      bytes: uniqueHearths.size * 16,
      state: total,
      weight: streamWeight(total),
      exact,
    },
  };
}

/** A stable, publishable meeting receipt. */
export interface FederationReceipt {
  readonly schema: 'spectacle.federation.v1';
  readonly hearths: number;
  readonly bytes: number;
  readonly firstOnly: number;
  readonly secondOnly: number;
  readonly weight: number;
  readonly p: number;
}

/** Turn a meeting into a receipt; the shares are not in it. */
export function federationReceipt(meeting: FederatedMeeting): FederationReceipt {
  return {
    schema: 'spectacle.federation.v1',
    hearths: meeting.hearths,
    bytes: meeting.bytes,
    firstOnly: meeting.state.firstOnly,
    secondOnly: meeting.state.secondOnly,
    weight: meeting.weight,
    p: meeting.exact.p,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// No trust: the receipt is the verdict, and the vent is the gap
// ─────────────────────────────────────────────────────────────────────────────

/** A hash from bytes to a lowercase hex digest (Node `crypto` or a browser-safe one). */
export type HashHex = (bytes: Uint8Array) => string;

/** A reading committed before the meeting: the share is bound by its digest. */
export interface CommittedReading extends HearthReading {
  readonly commitment: string;
}

/** Commit one share. Publish the commitment before the epoch; reveal the share at it. */
export function commitShare(share: CounterShare, hash: HashHex): string {
  return hash(encodeShare(share));
}

/** The verdict of a peer that recomputes a federation receipt. */
export interface FederationVerdict {
  readonly ok: boolean;
  /** `|claimed - recomputed|` on the two counters; zero at the fixed point. */
  readonly vent: number;
  readonly detail: string;
}

/**
 * Recompute a federation receipt from the committed readings. No authority is
 * consulted: a peer checks each commitment, sums the shares, meets the
 * statistic, and compares. `vent = 0` is the Debord fixed point --
 * `present = recompute(past, future)` -- and a positive vent names the hearth
 * set or the receipt as the liar. This checks that the *aggregate* is the
 * recomputation; it does not and cannot check that a hearth's local count was
 * honest. That is the input layer's problem, named in the doc.
 */
export function verifyFederation(
  epoch: number,
  readings: readonly CommittedReading[],
  receipt: FederationReceipt,
  budget: number,
  hash: HashHex,
  expectedHearths?: number,
): FederationVerdict {
  for (const reading of readings) {
    const expected = commitShare(reading.share, hash);
    if (expected !== reading.commitment) {
      return {
        ok: false,
        vent: Number.POSITIVE_INFINITY,
        detail: `hearth ${reading.hearth} epoch ${reading.epoch}: commitment ${reading.commitment} does not bind the revealed share (${expected})`,
      };
    }
  }
  const federated = federateHearths(epoch, readings, budget, expectedHearths);
  if (!federated.ok) {
    return { ok: false, vent: Number.POSITIVE_INFINITY, detail: federated.detail };
  }
  const recomputed = federated.meeting;
  const vent =
    Math.abs(receipt.firstOnly - recomputed.state.firstOnly) +
    Math.abs(receipt.secondOnly - recomputed.state.secondOnly) +
    Math.abs(receipt.weight - recomputed.weight);
  if (vent !== 0 || receipt.hearths !== recomputed.hearths) {
    return {
      ok: false,
      vent,
      detail: `receipt claims (${receipt.firstOnly},${receipt.secondOnly},w=${receipt.weight},hearths=${receipt.hearths}); recomputation is (${recomputed.state.firstOnly},${recomputed.state.secondOnly},w=${recomputed.weight},hearths=${recomputed.hearths})`,
    };
  }
  return {
    ok: true,
    vent: 0,
    detail: `vent 0: receipt is the recomputation of ${recomputed.hearths} commitments`,
  };
}
