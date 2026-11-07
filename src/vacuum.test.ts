import { describe, expect, it } from 'bun:test';
import { spit, vacuum, type Constraint } from './vacuum.js';

const naturals = Array.from({ length: 100 }, (_, index) => index);
const certifiedEven: Constraint<number> = {
  name: 'even',
  certified: true,
  admits: (value) => value % 2 === 0,
};
const certifiedBy3: Constraint<number> = {
  name: 'by3',
  certified: true,
  admits: (value) => value % 3 === 0,
};
const certifiedIs42: Constraint<number> = {
  name: 'is42',
  certified: true,
  admits: (value) => value === 42,
};

describe('vacuum: the sink deletes, never generates', () => {
  it('contracts the candidate set and decides only at one survivor', () => {
    const first = vacuum(naturals, [certifiedEven]);
    expect(first.kind).toBe('candidates');
    if (first.kind === 'candidates') expect(first.candidates).toHaveLength(50);

    const second = vacuum(naturals, [certifiedEven, certifiedBy3]);
    expect(second.kind).toBe('candidates');
    if (second.kind === 'candidates')
      expect(second.candidates).toHaveLength(17);

    const third = vacuum(naturals, [
      certifiedEven,
      certifiedBy3,
      certifiedIs42,
    ]);
    expect(third.kind).toBe('decided');
    if (third.kind === 'decided') expect(third.candidate).toBe(42);
  });

  it('refuses an uncertified deletion instead of killing candidates', () => {
    const lossy: Constraint<number> = {
      name: 'maybe',
      certified: false,
      admits: () => false,
    };
    const result = vacuum(naturals, [certifiedEven, lossy]);
    expect(result.kind).toBe('uncertified');
    if (result.kind === 'uncertified') expect(result.constraint).toBe('maybe');
    expect(spit(result)).toEqual([]);
  });

  it('refuses when the constraints empty the set', () => {
    const impossible: Constraint<number> = {
      name: 'is142',
      certified: true,
      admits: (value) => value === 142,
    };
    const result = vacuum(naturals, [impossible]);
    expect(result.kind).toBe('refused');
    expect(spit(result)).toEqual([]);
  });

  it('with no constraints, spits the whole input back out', () => {
    const result = vacuum(naturals, []);
    expect(result.kind).toBe('candidates');
    expect(spit(result)).toHaveLength(100);
  });
});
