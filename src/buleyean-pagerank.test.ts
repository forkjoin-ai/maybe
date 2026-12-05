import { describe, expect, it } from 'bun:test';
import {
  arrivalsAlongWalk,
  assertBandSilentIncomplete,
  assertBandSound,
  assertIntervalNeedsClinamen,
  assertIntervalSound,
  intervalVerdict,
  wilsonWidth,
  assertBandUndecidedOnIdentical,
  bandVerdict,
  pairOutranks,
  assertBuleyeanPageRank,
  assertCrossOrder,
  assertLedgerSum,
  assertLeadingTerms,
  assertNoClinamenIsDead,
  assertNodeConservation,
  assertUnseenNodeIsPriorMean,
  beats,
  edgeRelationFrom,
  ledgerEntry,
  ledgerFromWalk,
  shareCenter,
  assertReceiptLanes,
  forgettingStep,
  nextPairMode,
  retained,
  assertReceiptSensitive,
  totalScore,
  urnCells,
  urnReceipt,
  urnTotal,
  urnVerdict,
  urnWidth,
  type NodeLedger,
  type Walk,
} from './buleyean-pagerank';
import { scoreSpread } from './wilson';

/** The three-cycle a -> b -> c -> a, walked twice from `a`. */
const cycleAdjacency = new Map<string, string[]>([
  ['a', ['b']],
  ['b', ['c']],
  ['c', ['a']],
]);
const cycleWalk: Walk = { start: 'a', steps: ['b', 'c', 'a', 'b', 'c'] };
const cycleNodes = ['a', 'b', 'c'];

describe('buleyean page rank ledger', () => {
  it('scores a node as arrivals + clinamen', () => {
    const edge = edgeRelationFrom(cycleAdjacency);
    const ledger = ledgerFromWalk(edge, cycleWalk, cycleNodes, 1);
    // transitions: a->b, b->c, c->a, a->b, b->c
    expect(ledger.get('a')?.arrivals).toBe(1);
    expect(ledger.get('b')?.arrivals).toBe(2);
    expect(ledger.get('c')?.arrivals).toBe(2);
    expect(ledger.get('a')?.opportunities).toBe(1);
    expect(ledger.get('b')?.opportunities).toBe(2);
    expect(ledger.get('c')?.opportunities).toBe(2);
    expect(ledger.get('a')?.score).toBe(2);
    expect(ledger.get('b')?.score).toBe(3);
    expect(ledger.get('c')?.score).toBe(3);
    expect(ledger.get('a')?.denominator).toBe(3);
    expect(ledger.get('b')?.denominator).toBe(4);
  });

  it('conserves: total score = arrivals + nodes * clinamen', () => {
    const edge = edgeRelationFrom(cycleAdjacency);
    const walk: Walk = { start: 'a', steps: ['b'] };
    // a->b is an edge, b has no out-edge, so the walk stops contributing
    expect(arrivalsAlongWalk(edge, walk)).toBe(1);
    for (const clinamen of [0, 1, 2, 7]) {
      const ledger = ledgerFromWalk(edge, walk, cycleNodes, clinamen);
      expect(totalScore(ledger)).toBe(1 + 3 * clinamen);
      expect(assertLedgerSum(edge, walk, ledger, clinamen).ok).toBe(true);
    }
  });

  it('holds every node law on a long fixture', () => {
    const edge = edgeRelationFrom(cycleAdjacency);
    const steps: string[] = [];
    const ring = ['a', 'b', 'c'];
    let at = 0;
    for (let i = 0; i < 200; i += 1) {
      at = (at + 1) % 3;
      steps.push(ring[at]!);
    }
    const walk: Walk = { start: 'a', steps };
    for (const clinamen of [0, 1, 3]) {
      expect(assertBuleyeanPageRank(edge, walk, cycleNodes, clinamen).ok).toBe(true);
    }
  });

  it('compares without dividing and keeps exact ties', () => {
    const edge = edgeRelationFrom(cycleAdjacency);
    const ledger = ledgerFromWalk(edge, cycleWalk, cycleNodes, 1);
    const a = ledger.get('a')!;
    const b = ledger.get('b')!;
    const c = ledger.get('c')!;
    // b (3/4) strictly beats a (2/3): 2*4 = 8 < 3*3 = 9
    expect(beats(b, a)).toBe(true);
    expect(beats(a, b)).toBe(false);
    // b and c are an exact tie: same score, same denominator
    expect(beats(b, c)).toBe(false);
    expect(beats(c, b)).toBe(false);
    expect(shareCenter(b)).toBe(shareCenter(c));
    expect(assertCrossOrder(ledger).ok).toBe(true);
  });

  it('gives an unseen node the prior mean instead of 0/0', () => {
    const edge = edgeRelationFrom(cycleAdjacency);
    const walk: Walk = { start: 'a', steps: ['b'] };
    const nodes = ['a', 'b', 'c', 'unreached'];
    const ledger = ledgerFromWalk(edge, walk, nodes, 1);
    const unseen = ledger.get('unreached')!;
    expect(unseen.arrivals).toBe(0);
    expect(unseen.opportunities).toBe(0);
    expect(unseen.score).toBe(1);
    expect(unseen.denominator).toBe(2);
    expect(shareCenter(unseen)).toBe(0.5);
    expect(assertUnseenNodeIsPriorMean(ledger, 1).ok).toBe(true);
    expect(assertUnseenNodeIsPriorMean(ledger, 0).ok).toBe(false);
  });

  it('reports the no-clinamen dead node as a blindspot', () => {
    const edge = edgeRelationFrom(cycleAdjacency);
    const walk: Walk = { start: 'a', steps: ['b'] };
    const nodes = ['a', 'b', 'unreached'];
    const dead = ledgerFromWalk(edge, walk, nodes, 0);
    expect(dead.get('unreached')?.score).toBe(0);
    expect(assertNoClinamenIsDead(dead).ok).toBe(false);
    const alive = ledgerFromWalk(edge, walk, nodes, 1);
    expect(assertNoClinamenIsDead(alive).ok).toBe(true);
  });

  it('checks per-node conservation', () => {
    const edge = edgeRelationFrom(cycleAdjacency);
    for (const clinamen of [0, 1, 5]) {
      const ledger = ledgerFromWalk(edge, cycleWalk, cycleNodes, clinamen);
      expect(assertNodeConservation(ledger, clinamen).ok).toBe(true);
      expect(assertLeadingTerms(ledger, clinamen).ok).toBe(true);
    }
  });

  it('rejects a non-integer or negative clinamen', () => {
    const edge = edgeRelationFrom(cycleAdjacency);
    expect(() => ledgerEntry(edge, cycleWalk, 'a', -1)).toThrow();
    expect(() => ledgerEntry(edge, cycleWalk, 'a', 1.5)).toThrow();
  });

  it('agrees with the Lean cycle witnesses', () => {
    // Gnosis.BuleyeanPageRank.cycle_pairs / cycle_beats
    const edge = edgeRelationFrom(cycleAdjacency);
    const ledger = ledgerFromWalk(edge, cycleWalk, cycleNodes, 1);
    const pairs = cycleNodes.map((node) => {
      const entry = ledger.get(node)!;
      return [entry.score, entry.denominator];
    });
    // the walk is a->b->c->a->b->c from 'a': nodes ordered a, b, c
    expect(pairs).toEqual([
      [2, 3],
      [3, 4],
      [3, 4],
    ]);
  });
});

describe('banded rank', () => {
  it('is sound: a decided pair really outranks', () => {
    const pairs: Array<[number, number, number, number]> = [
      [4, 3, 2, 2],
      [3, 4, 2, 3],
      [10, 11, 1, 2],
      [2, 3, 3, 4],
      [7, 7, 7, 7],
    ];
    expect(assertBandSound(pairs, 1).ok).toBe(true);
    expect(assertBandSound(pairs, 3).ok).toBe(true);
    expect(assertBandSound(pairs, 0).ok).toBe(false);
  });

  it('is incomplete: outranks is not decided is not tied', () => {
    expect(assertBandSilentIncomplete().ok).toBe(true);
    // 4/3 outranks 2/2, and nothing is claimed at delta = 3
    expect(pairOutranks).toBeDefined();
    expect(bandVerdict(3, 4, 3, 2, 2)).toBe('undecided');
  });

  it('leaves identical pairs undecided at every positive band', () => {
    for (const delta of [1, 2, 17]) {
      expect(assertBandUndecidedOnIdentical(delta).ok).toBe(true);
      expect(bandVerdict(delta, 3, 4, 3, 4)).toBe('undecided');
    }
  });

  it('never decides both directions', () => {
    for (let a = 0; a < 6; a++) {
      for (let b = 0; b < 6; b++) {
        for (let d1 = 1; d1 < 5; d1++) {
          for (let d2 = 1; d2 < 5; d2++) {
            const forward = bandVerdict(2, a, d1, b, d2);
            const backward = bandVerdict(2, b, d2, a, d1);
            expect(forward === 'first' && backward === 'first').toBe(false);
          }
        }
      }
    }
  });

  it('banding a ledger order removes spurious strict orderings', () => {
    // A pair of nodes whose scores differ by exactly one arrival: a point rank calls it
    // an ordering, and the band calls it nothing.
    const edge = edgeRelationFrom(new Map([['a', ['b']], ['b', ['a']]]));
    const walk: Walk = { start: 'a', steps: ['b', 'a', 'b', 'a', 'a'] };
    const one = ledgerEntry(edge, walk, 'a', 1);
    const two = ledgerEntry(edge, walk, 'b', 1);
    // point comparison
    expect(pairOutranks(one.score, one.denominator, two.score, two.denominator)).toBe(true);
    // the cross-multiplied gap is 3 (3*5 - 3*4), so a band at 4 stays silent
    expect(bandVerdict(4, one.score, one.denominator, two.score, two.denominator)).toBe('undecided');
  });
});

describe('adaptive band (Wilson width as the margin)', () => {
  const edge = edgeRelationFrom(new Map([['a', ['b']], ['b', ['a']], ['c', ['a']]]));

  it('widths are conservative: w^2 >= n * spread', () => {
    for (let arrivals = 0; arrivals <= 6; arrivals++) {
      for (let opportunities = arrivals; opportunities <= 8; opportunities++) {
        for (const clinamen of [0, 1, 2, 5]) {
          const width = wilsonWidth(arrivals, opportunities, clinamen);
          const spread = scoreSpread(arrivals, opportunities, clinamen);
          expect(BigInt(width) * BigInt(width) >= BigInt(opportunities * spread)).toBe(true);
        }
      }
    }
  });

  it('needs a clinamen: zero clinamen means zero width', () => {
    expect(assertIntervalNeedsClinamen([
      { arrivals: 0, opportunities: 0 },
      { arrivals: 1, opportunities: 3 },
      { arrivals: 5, opportunities: 5 },
    ]).ok).toBe(true);
  });

  it('is sound: decided implies the point order', () => {
    const walk: Walk = { start: 'a', steps: ['b', 'a', 'b', 'c', 'a', 'b', 'a', 'c'] };
    const entries = ['a', 'b', 'c'].map((node) => ledgerEntry(edge, walk, node, 1));
    const pairs = [];
    for (const first of entries) {
      for (const second of entries) {
        if (first.node !== second.node) {
          pairs.push({ first, second, clinamen: 1 });
        }
      }
    }
    expect(assertIntervalSound(pairs).ok).toBe(true);
  });

  it('declines where the evidence is thin and decides where it is thick', () => {
    const ledgerOf = (node: string, arrivals: number, opportunities: number): NodeLedger => ({
      node,
      arrivals,
      opportunities,
      rejects: opportunities - arrivals,
      score: arrivals + 1,
      denominator: opportunities + 2,
    });
    // 30/40 against 10/40 on the same denominator: the intervals separate
    const thick = ledgerOf('thick', 30, 40);
    const thin = ledgerOf('thin', 10, 40);
    expect(intervalVerdict(thick, thin, 1)).toBe('first');
    expect(intervalVerdict(thin, thick, 1)).toBe('second');
    // identical evidence cannot be decided either way
    expect(intervalVerdict(thick, ledgerOf('thick', 30, 40), 1)).toBe('undecided');
    // one or two observations are not enough to decide
    expect(intervalVerdict(ledgerOf('x', 2, 2), ledgerOf('y', 0, 2), 1)).toBe('undecided');
  });
});

describe('urn face', () => {
  it('cells conserve to the urn total', () => {
    for (const [steps, visits, nodes, c] of [
      [5, 1, 3, 1],
      [5, 2, 3, 1],
      [100, 37, 6, 2],
      [1000, 0, 10, 1],
    ] as Array<[number, number, number, number]>) {
      const cells = urnCells(steps, visits, nodes, c);
      expect(cells.success + cells.rest).toBe(cells.total);
      expect(cells.total).toBe(urnTotal(steps, nodes, c));
    }
  });

  it('has no width without a clinamen', () => {
    for (const visits of [0, 1, 5, 100]) {
      expect(urnWidth(100, visits, 7, 0)).toBe(0);
      expect(urnWidth(100, visits, 7, 1)).toBeGreaterThan(0);
    }
  });

  it('is sound: a decided pair has the larger urn centre', () => {
    for (let a = 0; a <= 40; a += 7) {
      for (let b = 0; b <= 40; b += 11) {
        for (const c of [1, 2]) {
          if (urnVerdict(a, b, 200, 8, c) === 'first') {
            expect(a + c).toBeGreaterThan(b + c);
          }
        }
      }
    }
  });

  it('declines where the evidence is thin and decides where it is thick', () => {
    // 5 steps over 3 nodes: nothing is decided
    expect(urnVerdict(2, 1, 5, 3, 1)).toBe('undecided');
    // 20 000 steps: a 10x gap is decided
    expect(urnVerdict(5000, 500, 20000, 8, 2)).toBe('first');
  });
});

describe('urn receipt (trit-prism paired lanes)', () => {
  it('pins the known-answer digest', () => {
    const receipt = urnReceipt([1, 2, 2]);
    // SSOT: trit-prism.ts tfnv64 over symbols [1,0,2,0,2,0]
    expect(receipt.digest).toBe('0x6d0efd4c3cfcd54d');
    expect(receipt.high).toBe(1829698892);
    expect(receipt.low).toBe(1023202637);
    expect(receipt.symbols).toBe(6);
  });

  it('is exact: the two lanes reconstruct the digest', () => {
    for (const visits of [[1, 2, 2], [0, 0, 0], [400, 7, 12, 3], [729, 1458, 1]]) {
      const receipt = urnReceipt(visits);
      expect(assertReceiptLanes(visits, receipt).ok).toBe(true);
      expect((BigInt(receipt.high) << 32n) | BigInt(receipt.low)).toBe(
        BigInt(receipt.digest),
      );
    }
  });

  it('is sensitive: one visit changes everything', () => {
    expect(urnReceipt([1, 2, 2]).digest).not.toBe(urnReceipt([1, 2, 3]).digest);
    expect(urnReceipt([1, 2, 3]).digest).toBe('0xb331dea2c0b439ab');
    expect(assertReceiptSensitive([1, 2, 2]).ok).toBe(true);
  });

  it('is deterministic: equal ledgers, equal receipt', () => {
    expect(urnReceipt([5, 0, 9, 9, 1])).toEqual(urnReceipt([5, 0, 9, 9, 1]));
  });
});

describe('the forgetting stream', () => {
  it('a hit thickens by flux, a miss prunes by decay, floor zero', () => {
    expect(forgettingStep([0, 0], 0, 3, 1)).toEqual([3, 0]);
    expect(forgettingStep([1, 0], 1, 3, 1)).toEqual([0, 3]);
    // the floor: pruning never goes negative
    expect(forgettingStep([0, 0], 1, 1, 5)).toEqual([0, 1]);
  });

  it('decay 0 is the cumulative count', () => {
    let scores = [0, 0, 0];
    const schedule = [0, 1, 1, 2, 0, 1];
    for (const landed of schedule) scores = forgettingStep(scores, landed, 1, 0);
    expect(scores).toEqual([2, 3, 1]);
  });

  it('the retained arm is the cross-multiplied hit rate', () => {
    // one hit in four: retained at flux 3 / decay 1, not at flux 1 / decay 1
    expect(retained(1, 3, 3, 1)).toBe(true);
    expect(retained(1, 3, 1, 1)).toBe(false);
    expect(retained(2, 3, 1, 1)).toBe(false);
    expect(retained(3, 1, 1, 1)).toBe(true);
  });

  it('the latch opens at high and closes below low', () => {
    expect(nextPairMode(1, 3, 3, 'closed')).toBe('open');
    expect(nextPairMode(1, 3, 2, 'closed')).toBe('closed');
    expect(nextPairMode(1, 3, 1, 'open')).toBe('open');
    expect(nextPairMode(1, 3, 0, 'open')).toBe('closed');
  });

  it('the latch cannot change inside the deadband', () => {
    for (const gap of [1, 2]) {
      expect(nextPairMode(1, 3, gap, 'closed')).toBe('closed');
      expect(nextPairMode(1, 3, gap, 'open')).toBe('open');
    }
  });
});
