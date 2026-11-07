/**
 * vacuum.ts -- Charybdis: the sink that deletes, the hydra's twin.
 *
 * The hydra grows from a value into candidate questions: it proposes, races and
 * folds. The vacuum does the opposite. It never creates a candidate; every draw
 * is a deletion, and its state is only the surviving set. Its three outcomes are
 * the tide: one survivor is `decided`, several are the `candidates` it spits
 * back, none is `refused`.
 *
 * The dual failure mode is over-pruning: a deletion without a certificate could
 * kill the right answer. So an uncertified constraint is REFUSED, never applied —
 * the mirror of the hydra's rule that only a certified route may serve.
 */
export interface Constraint<C> {
  readonly name: string;
  /** Certified means: a candidate this rejects is provably not the answer. */
  readonly certified: boolean;
  readonly admits: (candidate: C) => boolean;
}

export type VacuumResult<C> =
  | {
      readonly kind: 'decided';
      readonly candidate: C;
      readonly drewIn: number;
      readonly constraints: readonly string[];
    }
  | {
      readonly kind: 'candidates';
      readonly candidates: readonly C[];
      readonly drewIn: number;
      readonly constraints: readonly string[];
    }
  | {
      readonly kind: 'refused';
      readonly why: string;
      readonly drewIn: number;
      readonly constraints: readonly string[];
    }
  | {
      readonly kind: 'uncertified';
      readonly why: string;
      readonly constraint: string;
    };

/**
 * Draw the candidate set down through certified constraints, in order. Stops at
 * the first uncertified constraint (refusal) or when the set empties (refusal).
 * The returned set is exactly the survivors — never a guess.
 */
export function vacuum<C>(
  candidates: readonly C[],
  constraints: readonly Constraint<C>[]
): VacuumResult<C> {
  let survivors: readonly C[] = candidates;
  const applied: string[] = [];
  for (const constraint of constraints) {
    if (!constraint.certified) {
      return {
        kind: 'uncertified',
        why: 'an uncertified deletion could kill the right answer',
        constraint: constraint.name,
      };
    }
    survivors = survivors.filter((candidate) => constraint.admits(candidate));
    applied.push(constraint.name);
    if (survivors.length === 0) {
      return {
        kind: 'refused',
        why: 'the certified constraints left no candidate',
        drewIn: candidates.length,
        constraints: applied,
      };
    }
  }
  if (survivors.length === 1) {
    return {
      kind: 'decided',
      candidate: survivors[0] as C,
      drewIn: candidates.length,
      constraints: applied,
    };
  }
  return {
    kind: 'candidates',
    candidates: survivors,
    drewIn: candidates.length,
    constraints: applied,
  };
}

/** The tide out: the survivors a caller may use, or none on a refusal. */
export function spit<C>(result: VacuumResult<C>): readonly C[] {
  switch (result.kind) {
    case 'decided':
      return [result.candidate];
    case 'candidates':
      return result.candidates;
    default:
      return [];
  }
}
