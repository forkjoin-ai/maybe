/**
 * buleyean-pagerank.ts — PageRank as an arrival ledger, in exact integers.
 *
 * Classical PageRank is a linear fixed point in the reals:
 *
 *   pi = (1 - d)/N * 1 + d * P^T pi,        P_ij = w_ij / sum_k w_ik
 *
 * Three things in that line are unavailable to the Buleyean arithmetic: a real
 * valued iterate, a division by out-degree, and a normalization to the
 * probability simplex. What is left when they are removed is the part PageRank
 * already was *before* it was spectral: **a counting procedure over a walk.**
 *
 * This module carries that count. For a walk (a start node plus a list of steps)
 * and a node `j`:
 *
 *   arrivals(j)       steps that landed on j over an edge
 *   opportunities(j)  steps that *could have* landed on j (the previous node
 *                     had an edge to j) — the denominator classical PageRank
 *                     divides by, kept as a count
 *   rejects(j)        opportunities(j) - arrivals(j)
 *   score(j)          godWeightC(opportunities, rejects, c) = arrivals + c
 *   denominator(j)    opportunities(j) + 2c   (the Wilson pair's `n + 2c`)
 *
 * Two nodes are compared without dividing, by cross-multiplying:
 *
 *   beats(i, j)  <=>  score(j) * denominator(i) < score(i) * denominator(j)
 *
 * The cross products are computed in BigInt, so the order is exact for any walk
 * length: no epsilon, no solver ordering, and genuine integer ties.
 *
 * What this is NOT: an estimator theorem. Nothing here claims the walk's counts
 * converge to the stationary distribution of the graph — that asymptotic claim is
 * the Layer-C boundary named in `Gnosis.BuleyeanPageRank`. Every function below
 * is an exact statement about a *given* trace.
 *
 * Mirrors `Gnosis.BuleyeanPageRank` (open-source/gnosis-math) theorem for theorem:
 *   score_is_arrivals_plus_clinamen   -> `ledgerEntry` / `assertLeadingTerms`
 *   score_conservation                -> `assertNodeConservation`
 *   ledger_sum                        -> `assertLedgerSum`
 *   arrive_le_opportunity             -> asserted for every entry
 *   beats_irrefl / beats_asymm / beats_trans -> `assertCrossOrder`
 *   unseen_pair_is_prior_mean         -> `assertUnseenNodeIsPriorMean`
 *   pageRank_blindspot / hardenedDual -> `assertNoClinamenIsDead`
 */

import { tfnv64 } from '@a0n/bitwise/trit-prism';
import { cellWeight, godWeightC, scoreDenominator, scoreSpread } from './wilson.js';

/** One node's ledger reading, all exact integers. */
export interface NodeLedger {
  readonly node: string;
  /** Steps that landed on this node over an edge. */
  readonly arrivals: number;
  /** Steps that could have landed on it. Always `>= arrivals`. */
  readonly opportunities: number;
  /** `opportunities - arrivals`. */
  readonly rejects: number;
  /** The Buleyean score, `arrivals + clinamen`. */
  readonly score: number;
  /** The share denominator, `opportunities + 2 * clinamen`. */
  readonly denominator: number;
}

/** A walk: where it started and the nodes it visited after that. */
export interface Walk {
  readonly start: string;
  readonly steps: readonly string[];
}

/** An edge relation: `true` when `from` has an edge to `to`. */
export type EdgeRelation = (from: string, to: string) => boolean;

/**
 * Build the edge relation for a walk from an adjacency map, so callers do not
 * have to hand-write the predicate. Duplicate neighbours collapse: an
 * opportunity is an edge, not a multiplicity.
 */
export function edgeRelationFrom(
  adjacency: ReadonlyMap<string, readonly string[]>,
): EdgeRelation {
  const sets = new Map<string, Set<string>>();
  for (const [from, neighbours] of adjacency) {
    sets.set(from, new Set(neighbours));
  }
  return (from, to) => sets.get(from)?.has(to) ?? false;
}

/** Count arrivals, opportunities and rejections for one node. */
export function ledgerEntry(
  edge: EdgeRelation,
  walk: Walk,
  node: string,
  clinamen: number,
): NodeLedger {
  if (!Number.isSafeInteger(clinamen) || clinamen < 0) {
    throw new RangeError(`clinamen must be a non-negative safe integer, received ${clinamen}`);
  }
  let arrivals = 0;
  let opportunities = 0;
  let previous = walk.start;
  for (const current of walk.steps) {
    if (edge(previous, node)) {
      opportunities += 1;
      if (current === node) {
        arrivals += 1;
      }
    }
    previous = current;
  }
  const rejects = opportunities - arrivals;
  return {
    node,
    arrivals,
    opportunities,
    rejects,
    score: godWeightC(opportunities, rejects, clinamen),
    denominator: scoreDenominator(opportunities, clinamen),
  };
}

/** The whole ledger for a set of nodes. */
export function ledgerFromWalk(
  edge: EdgeRelation,
  walk: Walk,
  nodes: readonly string[],
  clinamen: number,
): Map<string, NodeLedger> {
  const ledger = new Map<string, NodeLedger>();
  for (const node of nodes) {
    ledger.set(node, ledgerEntry(edge, walk, node, clinamen));
  }
  return ledger;
}

/** The number of taken edges along the walk — the arrival side of conservation. */
export function arrivalsAlongWalk(edge: EdgeRelation, walk: Walk): number {
  let total = 0;
  let previous = walk.start;
  for (const current of walk.steps) {
    if (edge(previous, current)) {
      total += 1;
    }
    previous = current;
  }
  return total;
}

/** Total score over a ledger. */
export function totalScore(ledger: ReadonlyMap<string, NodeLedger>): number {
  let total = 0;
  for (const entry of ledger.values()) {
    total += entry.score;
  }
  return total;
}

/**
 * The division-free comparison: `i` ranks strictly above `j` when
 * `score(j) * denominator(i) < score(i) * denominator(j)`.
 *
 * BigInt products, so a long walk cannot overflow the comparison.
 */
export function beats(i: NodeLedger, j: NodeLedger): boolean {
  return (
    BigInt(j.score) * BigInt(i.denominator) <
    BigInt(i.score) * BigInt(j.denominator)
  );
}

/**
 * The division-free comparison on a pair of numerator/denominator readings:
 * `n2/d2 < n1/d1`, cross-multiplied in BigInt. Mirrors `Outranks`.
 */
export function pairOutranks(n1: number, d1: number, n2: number, d2: number): boolean {
  return BigInt(n2) * BigInt(d1) < BigInt(n1) * BigInt(d2);
}

/**
 * `d1`'s pair outranks `d2`'s by at least `delta` cross-multiplied units.
 * Mirrors `OutranksBy`; `delta = 1` is the smallest band and excludes only exact ties.
 */
export function pairOutranksBy(
  delta: number,
  n1: number,
  d1: number,
  n2: number,
  d2: number,
): boolean {
  return BigInt(n2) * BigInt(d1) + BigInt(delta) <= BigInt(n1) * BigInt(d2);
}

/** The three-way verdict of the band: decided one way, the other, or nothing. */
export type BandVerdict = 'first' | 'second' | 'undecided';

/**
 * The banded verdict. `undecided` is **not** `tie`: it is a refusal to claim, and it
 * is the whole point — a point rank invents orderings among pairs it cannot separate.
 * Mirrors `verdict`.
 */
export function bandVerdict(
  delta: number,
  n1: number,
  d1: number,
  n2: number,
  d2: number,
): BandVerdict {
  if (pairOutranksBy(delta, n1, d1, n2, d2)) return 'first';
  if (pairOutranksBy(delta, n2, d2, n1, d1)) return 'second';
  return 'undecided';
}

/**
 * The Wilson half-width for a node's own `(arrivals, opportunities)` binomial, as the
 * scaled discriminant `d` with `d² = n·scoreSpread(k, n, c)`.
 *
 * The true `d` is irrational in general, so this returns a **conservative** integer
 * width: `width·width >= n·spread` always holds (asserted in `assertIntervalSound`), and
 * a wider interval only ever declines more comparisons. It is the one float in this
 * module, and it is rounded outward so it can never make the interval narrower than the
 * exact one.
 */
export function wilsonWidth(arrivals: number, opportunities: number, clinamen: number): number {
  const squared = opportunities * scoreSpread(arrivals, opportunities, clinamen);
  if (squared <= 0) return 0;
  return Math.ceil(Math.sqrt(squared)) + 1;
}

/**
 * `first`'s Wilson interval lies entirely above `second`'s: the first node's lower
 * endpoint clears the second's upper endpoint.
 *
 * Works on the scaled Wilson pairs `(opp·score ± width, opp·denominator)` exactly as
 * `WilsonScoreInterval` carries them, so the comparison is integer (BigInt) and the
 * subtract saturates the way `Nat.sub` does. A node with no opportunity has a degenerate
 * interval and nothing is decided about it. Mirrors `IntervalDecided` / `WilsonDecided`.
 */
export function intervalDecided(
  first: NodeLedger,
  second: NodeLedger,
  firstWidth: number,
  secondWidth: number,
): boolean {
  const N1 = BigInt(first.opportunities) * BigInt(first.score);
  const D1 = BigInt(first.opportunities) * BigInt(first.denominator);
  const N2 = BigInt(second.opportunities) * BigInt(second.score);
  const D2 = BigInt(second.opportunities) * BigInt(second.denominator);
  if (D1 <= 0n || D2 <= 0n) return false;
  const lowerFirst = N1 - BigInt(firstWidth);
  const lowerClamped = lowerFirst < 0n ? 0n : lowerFirst;
  const upperSecond = N2 + BigInt(secondWidth);
  return upperSecond * D1 < lowerClamped * D2;
}

/**
 * The **adaptive band's** verdict: decided by the two Wilson intervals, or nothing.
 *
 * The margin is not supplied — it *is* the two widths, scaled
 * (`wilsonDecided_banded`). `undecided` remains a refusal to claim.
 */
export function intervalVerdict(
  first: NodeLedger,
  second: NodeLedger,
  clinamen: number,
): BandVerdict {
  const firstWidth = wilsonWidth(first.arrivals, first.opportunities, clinamen);
  const secondWidth = wilsonWidth(second.arrivals, second.opportunities, clinamen);
  if (intervalDecided(first, second, firstWidth, secondWidth)) return 'first';
  if (intervalDecided(second, first, secondWidth, firstWidth)) return 'second';
  return 'undecided';
}

/** The urn's total mass, `steps + n·c` — `ledger_sum`'s own conservation constant. */
export function urnTotal(steps: number, nodes: number, clinamen: number): number {
  return steps + nodes * clinamen;
}

/**
 * The Dirichlet marginal's **rest cell**: the visits a node did not get, plus one prior
 * count for each *other* node. Mirrors `urnCellRest`.
 */
export function urnCellRest(
  steps: number,
  visits: number,
  nodes: number,
  clinamen: number,
): number {
  return steps - visits + (nodes - 1) * clinamen;
}

/**
 * The urn face's two cells. They conserve to `urnTotal` — the same total as the centre's
 * denominator, which is what makes the interval and the point estimate one object read two
 * ways. Mirrors `urn_cells_sum`.
 */
export function urnCells(
  steps: number,
  visits: number,
  nodes: number,
  clinamen: number,
): { success: number; rest: number; total: number } {
  return {
    success: cellWeight(visits, clinamen),
    rest: urnCellRest(steps, visits, nodes, clinamen),
    total: urnTotal(steps, nodes, clinamen),
  };
}

/**
 * The urn face's width, `d` with `d² = total · urnSpread`. Rounded **outward**, so
 * `width² >= total·spread` and the interval is never narrower than the exact one. Mirrors
 * `urnSpread`.
 */
export function urnWidth(
  steps: number,
  visits: number,
  nodes: number,
  clinamen: number,
): number {
  const total = urnTotal(steps, nodes, clinamen);
  const spread = scoreSpread(visits + clinamen, total, clinamen);
  const squared = total * spread;
  if (squared <= 0) return 0;
  return Math.ceil(Math.sqrt(squared)) + 1;
}

/**
 * The urn band: `first`'s interval clears `second`'s at the common urn denominator.
 *
 * Both nodes share the denominator `urnTotal`, so the rule is the Wilson one with the
 * common factor cancelled. Mirrors `urnDecided`.
 */
export function urnIntervalDecided(
  first: number,
  second: number,
  steps: number,
  nodes: number,
  clinamen: number,
): boolean {
  const total = urnTotal(steps, nodes, clinamen);
  if (total <= 0) return false;
  const firstWidth = urnWidth(steps, first, nodes, clinamen);
  const secondWidth = urnWidth(steps, second, nodes, clinamen);
  const lowerFirst = total * (first + clinamen) - firstWidth;
  const lowerClamped = lowerFirst < 0 ? 0 : lowerFirst;
  return total * (second + clinamen) + secondWidth < lowerClamped;
}

/** The urn band's three-way verdict. `undecided` is a refusal to claim, not a tie. */
export function urnVerdict(
  first: number,
  second: number,
  steps: number,
  nodes: number,
  clinamen: number,
): BandVerdict {
  if (urnIntervalDecided(first, second, steps, nodes, clinamen)) return 'first';
  if (urnIntervalDecided(second, first, steps, nodes, clinamen)) return 'second';
  return 'undecided';
}

/**
 * The urn ledger's **trit-prism receipt**: a paired-lane 64-bit digest of the visit
 * vector, so a ledger can be named by a fingerprint that travels where binary FNV-1a
 * cannot. The station walker refuses FNV-1a (a `mod 2^64` over a `2^93` product traps) but
 * carries TFNV, the paired-lane trit-prism digest, 256/256 — see
 * `polyglot/docs/GOLEM_VM_MEASURED.md`.
 *
 * Two symbols per node (`v mod 729`, `⌊v/729⌋ mod 729`), so visit counts below `729²`
 * encode exactly and larger ones fold — a dispersal hash's usual compression, stated
 * rather than hidden. **This is a fingerprint, not a commitment**: like FNV it disperses,
 * and the corpus carries the collision blindspot theorem for it.
 */
export interface UrnReceipt {
  /** `0x`-padded 16 hex digits. */
  readonly digest: string;
  /** Lane A (high word) — the `PRIME` lane, equal to `tfnv32` of the same symbols. */
  readonly high: number;
  /** Lane B (low word) — the paired `PRIME_B` lane. */
  readonly low: number;
  /** Symbols folded, `2 · visits.length`. */
  readonly symbols: number;
}

/** Digest a visit vector into its paired-lane receipt. Mirrors `tfnv64` on the SSOT. */
export function urnReceipt(visits: readonly number[]): UrnReceipt {
  const symbols: number[] = [];
  for (const visitsForNode of visits) {
    symbols.push(visitsForNode % 729, Math.floor(visitsForNode / 729) % 729);
  }
  const digest = tfnv64(symbols);
  return {
    digest: '0x' + digest.toString(16).padStart(16, '0'),
    high: Number(digest >> 32n),
    low: Number(digest & 0xffffffffn),
    symbols: symbols.length,
  };
}

/**
 * The two lanes reconstruct the digest, and a recomputation equals the receipt: the
 * paired-lane encoding is exact, so the receipt is not a lossy display value.
 */
export function assertReceiptLanes(visits: readonly number[], receipt: UrnReceipt): LedgerCheck {
  const reconstructed = (BigInt(receipt.high) << 32n) | BigInt(receipt.low);
  const expected = tfnv64(
    visits.flatMap((value) => [value % 729, Math.floor(value / 729) % 729]),
  );
  if (reconstructed !== expected) {
    return { ok: false, detail: `lanes reconstruct ${reconstructed}, digest is ${expected}` };
  }
  if (receipt.digest !== '0x' + expected.toString(16).padStart(16, '0')) {
    return { ok: false, detail: `digest string ${receipt.digest} does not match the lanes` };
  }
  return OK;
}

/**
 * The receipt is **sensitive**: changing one visit by one changes the digest. A receipt
 * that does not move is a name, not a witness.
 */
export function assertReceiptSensitive(visits: readonly number[]): LedgerCheck {
  if (visits.length === 0) {
    return { ok: false, detail: 'an empty ledger has nothing to be sensitive about' };
  }
  const base = urnReceipt(visits);
  const bumped = [...visits];
  bumped[0] = (bumped[0] ?? 0) + 1;
  const changed = urnReceipt(bumped);
  if (base.digest === changed.digest) {
    return { ok: false, detail: `one-visit change left the digest at ${base.digest}` };
  }
  return OK;
}

/** A latched decision state for one ordered pair. Mirrors `FlowMode`. */
export type PairMode = 'closed' | 'open';

/**
 * Hysteresis for a pair decision: open when the gap reaches `high`, close only when it falls
 * below `low`. Mirrors `Gnosis.BuleyeanUrnStream.nextMode` — the shape
 * `VehicleRoutingReynoldsGate` proves for admission, moved onto the band. A gap inside
 * `[low, high)` cannot change the mode in either direction (`no_flicker_in_deadband`), which
 * is what stops a decided pair from flapping as the stream grows.
 */
export function nextPairMode(low: number, high: number, gap: number, mode: PairMode): PairMode {
  if (mode === 'closed') return high <= gap ? 'open' : 'closed';
  return gap < low ? 'closed' : 'open';
}

/**
 * One step of the **forgetting stream**: the `MycelialAmnesia` law — a hit thickens a node
 * by `flux`, a miss prunes it by `decay`, saturating at zero. Mirrors `evolve` /
 * `Gnosis.BuleyeanUrnStream.stream_is_zero_decay`: with `decay = 0` this is the cumulative
 * count, so the cumulative urn is the no-forgetting member of the same family.
 *
 * Returns a new array; the input is not mutated.
 */
export function forgettingStep(
  scores: readonly number[],
  landed: number,
  flux: number,
  decay: number,
): number[] {
  const next: number[] = [];
  for (let index = 0; index < scores.length; index += 1) {
    const current = scores[index] ?? 0;
    next.push(index === landed ? current + flux : Math.max(0, current - decay));
  }
  return next;
}

/**
 * The retained arm of the amnesia boundary, cross-multiplied: reinforcement outruns pruning
 * exactly when `m·decay ≤ k·flux`. Mirrors `Retained` / `retained_iff_hit_rate`, and
 * `retained_excludes_forgotten` proves the two arms cannot both hold for a tube that started
 * thicker than zero.
 */
export function retained(hits: number, misses: number, flux: number, decay: number): boolean {
  return misses * decay <= hits * flux;
}

/** The display-only share `score / denominator`. No truth claim. */
export function shareCenter(entry: NodeLedger): number {
  return entry.denominator === 0
    ? Number.NaN
    : entry.score / entry.denominator;
}

/** Exact integer readings, checked rather than asserted in prose. */
export interface LedgerCheck {
  readonly ok: boolean;
  readonly detail: string;
}

const OK: LedgerCheck = { ok: true, detail: 'ok' };

/**
 * `score = arrivals + clinamen` and `denominator = opportunities + 2 * clinamen`,
 * and `arrivals <= opportunities`, for every entry.
 *
 * Mirrors `score_is_arrivals_plus_clinamen`, `arrive_le_opportunity`, and the
 * Wilson pair identities.
 */
export function assertLeadingTerms(
  ledger: ReadonlyMap<string, NodeLedger>,
  clinamen: number,
): LedgerCheck {
  for (const entry of ledger.values()) {
    if (entry.arrivals > entry.opportunities) {
      return {
        ok: false,
        detail: `${entry.node}: arrivals ${entry.arrivals} > opportunities ${entry.opportunities}`,
      };
    }
    const expected = cellWeight(entry.arrivals, clinamen);
    if (entry.score !== expected) {
      return {
        ok: false,
        detail: `${entry.node}: score ${entry.score} !== arrivals + c = ${expected}`,
      };
    }
    const expectedDenominator = scoreDenominator(entry.opportunities, clinamen);
    if (entry.denominator !== expectedDenominator) {
      return {
        ok: false,
        detail: `${entry.node}: denominator ${entry.denominator} !== opp + 2c = ${expectedDenominator}`,
      };
    }
  }
  return OK;
}

/**
 * Per-node conservation: `score + rejects = opportunities + clinamen`.
 *
 * Mirrors `score_conservation`.
 */
export function assertNodeConservation(
  ledger: ReadonlyMap<string, NodeLedger>,
  clinamen: number,
): LedgerCheck {
  for (const entry of ledger.values()) {
    if (entry.score + entry.rejects !== entry.opportunities + clinamen) {
      return {
        ok: false,
        detail: `${entry.node}: score + rejects ${entry.score + entry.rejects} !== opp + c ${entry.opportunities + clinamen}`,
      };
    }
  }
  return OK;
}

/**
 * Conservation replaces normalization: `sum of scores = arrivals + nodes * c`.
 *
 * Mirrors `ledger_sum`. Note what it is *not*: a claim that the total is 1. The
 * total is a count, and the urn's own `N + K*c` is what it equals.
 */
export function assertLedgerSum(
  edge: EdgeRelation,
  walk: Walk,
  ledger: ReadonlyMap<string, NodeLedger>,
  clinamen: number,
): LedgerCheck {
  const expected = arrivalsAlongWalk(edge, walk) + ledger.size * clinamen;
  const actual = totalScore(ledger);
  if (actual !== expected) {
    return {
      ok: false,
      detail: `sum of scores ${actual} !== arrivals + n*c = ${expected}`,
    };
  }
  return OK;
}

/**
 * The comparison is a strict partial order: irreflexive, asymmetric, transitive.
 *
 * Mirrors `beats_irrefl`, `beats_asymm`, `beats_trans`.
 */
export function assertCrossOrder(ledger: ReadonlyMap<string, NodeLedger>): LedgerCheck {
  const entries = [...ledger.values()];
  for (const entry of entries) {
    if (beats(entry, entry)) {
      return { ok: false, detail: `${entry.node}: beats itself` };
    }
  }
  for (const left of entries) {
    for (const right of entries) {
      if (beats(left, right) && beats(right, left)) {
        return {
          ok: false,
          detail: `${left.node} and ${right.node} beat each other`,
        };
      }
    }
  }
  for (const a of entries) {
    for (const b of entries) {
      if (!beats(a, b)) continue;
      for (const c of entries) {
        if (beats(b, c) && !beats(a, c)) {
          return {
            ok: false,
            detail: `transitivity broken: ${a.node} > ${b.node} > ${c.node} but not ${a.node} > ${c.node}`,
          };
        }
      }
    }
  }
  return OK;
}

/**
 * A node with no opportunity has the pair `(c, 2c)` — the prior mean, not a
 * division by zero.
 *
 * Mirrors `unseen_pair_is_prior_mean`.
 */
export function assertUnseenNodeIsPriorMean(
  ledger: ReadonlyMap<string, NodeLedger>,
  clinamen: number,
): LedgerCheck {
  for (const entry of ledger.values()) {
    if (entry.opportunities !== 0) continue;
    if (clinamen <= 0) {
      return {
        ok: false,
        detail: `${entry.node}: no opportunity and no clinamen => 0/0, the prior mean needs c > 0`,
      };
    }
    if (entry.arrivals !== 0) {
      return { ok: false, detail: `${entry.node}: no opportunity but ${entry.arrivals} arrivals` };
    }
    if (entry.score !== clinamen || entry.denominator !== 2 * clinamen) {
      return {
        ok: false,
        detail: `${entry.node}: unseen pair is (${entry.score}, ${entry.denominator}), expected (${clinamen}, ${2 * clinamen})`,
      };
    }
  }
  return OK;
}

/**
 * Without a clinamen an unreached node's score is zero — dead, which is the
 * classical dangling collapse.
 *
 * Mirrors `pageRank_blindspot` (the red-team witness) and `hardened_no_blindspot`
 * (the patch: `c >= 1` keeps every reading alive).
 */
export function assertNoClinamenIsDead(
  ledger: ReadonlyMap<string, NodeLedger>,
): LedgerCheck {
  for (const entry of ledger.values()) {
    if (entry.arrivals === 0 && entry.score === 0) {
      return {
        ok: false,
        detail: `${entry.node}: zero arrivals and zero clinamen => dead node (blindspot)`,
      };
    }
  }
  return OK;
}

/**
 * The band is **sound**: a `first` verdict really outranks, with a positive margin and
 * positive denominators. Mirrors `verdict_one_sound` / `outranksBy_imp_outranks`.
 */
export function assertBandSound(pairs: ReadonlyArray<[number, number, number, number]>, delta: number): LedgerCheck {
  if (!Number.isSafeInteger(delta) || delta < 1) {
    return { ok: false, detail: `band margin must be a positive integer, received ${delta}` };
  }
  for (const [n1, d1, n2, d2] of pairs) {
    if (d1 <= 0 || d2 <= 0) {
      return { ok: false, detail: `denominators must be positive: (${n1}, ${d1}) vs (${n2}, ${d2})` };
    }
    if (bandVerdict(delta, n1, d1, n2, d2) === 'first' && !pairOutranks(n1, d1, n2, d2)) {
      return { ok: false, detail: `verdict 'first' but no outranking for (${n1}/${d1}, ${n2}/${d2})` };
    }
    if (bandVerdict(delta, n1, d1, n2, d2) === 'first'
      && bandVerdict(delta, n2, d2, n1, d1) === 'first') {
      return { ok: false, detail: `both directions decided for (${n1}/${d1}, ${n2}/${d2})` };
    }
  }
  return OK;
}

/**
 * The band is **incomplete**, and the witness is the kernel's own: `4/3` outranks `2/2`
 * by a gap of `2`, while a band at `3` stays silent. Silence is never a tie claim.
 * Mirrors `band_silent_incomplete`.
 */
export function assertBandSilentIncomplete(): LedgerCheck {
  if (!pairOutranks(4, 3, 2, 2)) {
    return { ok: false, detail: '4/3 should outrank 2/2 (6 < 8)' };
  }
  if (pairOutranksBy(3, 4, 3, 2, 2)) {
    return { ok: false, detail: '6 + 3 <= 8 is false, the band must stay silent' };
  }
  if (bandVerdict(3, 4, 3, 2, 2) !== 'undecided') {
    return { ok: false, detail: 'the band should be undecided at delta = 3' };
  }
  return OK;
}

/** Identical pairs are undecided at every positive band. Mirrors `band_undecided_on_identical`. */
export function assertBandUndecidedOnIdentical(delta: number): LedgerCheck {
  if (delta < 1) {
    return { ok: false, detail: 'the band needs a positive margin' };
  }
  const verdict = bandVerdict(delta, 3, 4, 3, 4);
  return verdict === 'undecided'
    ? OK
    : { ok: false, detail: `identical pairs should be undecided, got ${verdict}` };
}

/**
 * The adaptive band is **sound**: a decided pair really outranks on the point order, and
 * every width is conservative (`w·w >= n·spread`).
 *
 * Mirrors `intervalDecided_imp_outranks` / `wilsonDecided_imp_beats`.
 */
export function assertIntervalSound(
  pairs: ReadonlyArray<{ first: NodeLedger; second: NodeLedger; clinamen: number }>,
): LedgerCheck {
  for (const { first, second, clinamen } of pairs) {
    for (const entry of [first, second]) {
      const width = wilsonWidth(entry.arrivals, entry.opportunities, clinamen);
      const squared = entry.opportunities * scoreSpread(entry.arrivals, entry.opportunities, clinamen);
      if (BigInt(width) * BigInt(width) < BigInt(squared)) {
        return {
          ok: false,
          detail: `${entry.node}: width ${width} is narrower than the exact width (squared ${squared})`,
        };
      }
    }
    const firstWidth = wilsonWidth(first.arrivals, first.opportunities, clinamen);
    const secondWidth = wilsonWidth(second.arrivals, second.opportunities, clinamen);
    if (intervalDecided(first, second, firstWidth, secondWidth)) {
      const left = BigInt(first.score) * BigInt(second.denominator);
      const right = BigInt(second.score) * BigInt(first.denominator);
      if (left <= right) {
        return {
          ok: false,
          detail: `${first.node} decided above ${second.node} without outranking on the point order`,
        };
      }
    }
  }
  return OK;
}

/**
 * **Without a clinamen there is no band**: `c = 0` makes every width zero
 * (`zero_clinamen_zero_width`, via `scoreSpread_zero_clinamen`).
 */
export function assertIntervalNeedsClinamen(pairs: ReadonlyArray<{ arrivals: number; opportunities: number }>): LedgerCheck {
  for (const entry of pairs) {
    const width = wilsonWidth(entry.arrivals, entry.opportunities, 0);
    if (width !== 0) {
      return {
        ok: false,
        detail: `zero clinamen produced a positive width ${width} at (${entry.arrivals}, ${entry.opportunities})`,
      };
    }
  }
  return OK;
}

/** Every modal law above, in one receipt. */
export function assertBuleyeanPageRank(
  edge: EdgeRelation,
  walk: Walk,
  nodes: readonly string[],
  clinamen: number,
): LedgerCheck {
  const ledger = ledgerFromWalk(edge, walk, nodes, clinamen);
  const checks: Array<[string, LedgerCheck]> = [
    ['leading-terms', assertLeadingTerms(ledger, clinamen)],
    ['node-conservation', assertNodeConservation(ledger, clinamen)],
    ['ledger-sum', assertLedgerSum(edge, walk, ledger, clinamen)],
    ['cross-order', assertCrossOrder(ledger)],
    ['unseen-prior-mean', assertUnseenNodeIsPriorMean(ledger, clinamen)],
    ['no-blindspot', assertNoClinamenIsDead(ledger)],
  ];
  for (const [name, check] of checks) {
    if (!check.ok) {
      return { ok: false, detail: `${name}: ${check.detail}` };
    }
  }
  return OK;
}
