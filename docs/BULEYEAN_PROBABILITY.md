# What Buleyean probability is, and what it is not

Parent: [Maybe](../README.md) · Paper: [Buleyean Probability on the Fisher Manifold](../paper/buleyean-manifold.md) · Code: [src](../src/README.md)

> One line: Buleyean probability is the **void-dual (rejection-counting) reading of Laplace's rule of succession**. Counting what is NOT, and counting what is plus one phantom observation per outcome, are the same arithmetic.

## The identity

Take an urn with `K` colours, `N` draws, and `n_i` draws of colour `i`.

    rejections   v_i = N - n_i            (count what is NOT colour i)
    Buleyean     w_i = N - min(v_i, N) + 1
    so           w_i = n_i + 1            (the Laplace numerator)
    normalizer   sum_i w_i = N + K
    posterior    P(i) = w_i / sum_j w_j = (n_i + 1) / (N + K)

`(n_i + 1) / (N + K)` is Laplace's rule of succession: start with one phantom
ball of every colour, then draw. The `+1` is that phantom ball. The map
`n_i ↦ v_i = N - n_i` is an involution, so rejection counts and occurrence
counts carry exactly the same information: neither reading adds or loses data.
That is the whole point — the corpus's *frequentist theory on complement sets*
(counting what is NOT) and the *Bayesian add-one urn* (counting what is, plus a
phantom) are the same object in two coordinate systems.

Proved in Lean: `Gnosis.TensorBayesUrn.urn_weight_is_successor`,
`urn_weight_total`, `urn_laplace_normalized`. Checked exactly at runtime:
`maybe/src/urn.ts` `assertUrnLaplaceIdentity` (see `urn.test.ts`).

## What Buleyean probability IS

1. **A re-coordinatization of a finite count vector.** `v_i = N - n_i`. Same
   data, different axis.
2. **A finite, exact distribution.** Integer weights `w_i >= 1`; exact
   denominator `N + K`; no floating point, no temperature, no exponent.
3. **Laplace's add-one rule.** The posterior predictive of a `Dirichlet(1,...,1)`
   prior for a categorical/multinomial, i.e. the standard add-one smoothing.
4. **A strict-positivity (never-collapse) guarantee.** Every outcome keeps
   weight `>= 1`, including outcomes never observed, so finite evidence cannot
   zero a live hypothesis.
5. **A discipline for rejection data.** It answers *which outcome has been least
   rejected?* — the natural question when what you collected is failures,
   falsifications, or void counts rather than successes.
6. **A finite, executable, adversary-checked object.** Mechanized Init-only in
   `Gnosis.*`; executable in `@a0n/maybe`; shipped with red-team duals (the
   floor's blindspot, weight saturation, directed consensus).
7. **The two-perspective face of a larger joint.** Two axes give the consensus
   law over all ordered pairs (`Gnosis.TensorBayes`); the 55-axis Pleroma
   generalizes it.

## What Buleyean probability is NOT

1. **Not a new probability theory, and not "Laplacian".** The arithmetic is
   Laplace's (1812). "Laplacian" is already taken by the Laplace operator,
   transform, matrix, and distribution. "Buleyean" names the coordinate system
   and the discipline, not a new calculus.
2. **Not an alternative to Bayesian inference.** It is one canonical Bayesian
   posterior — uniform `Dirichlet` prior — written in rejection coordinates.
   It does not compete with Bayes; it is a presentation of one case of it.
3. **Not objective or calibration-free.** Add-one is a prior choice. It biases
   toward uniformity. Haldane (`0`), Jeffreys (`1/2`), and Krichevsky-Trofimov
   give different posteriors; the corpus uses `+1` and does not claim `+1` is
   uniquely correct.
4. **Not a general fix for zero counts.** An unobserved outcome gets weight `1`,
   but that is a prior ball, not evidence. With many unobserved outcomes the
   phantom mass dominates and the posterior is mostly prior.
5. **Not measure-theoretic or continuous.** Finite and discrete only. No
   densities, integrals, or infinite sample spaces; the corpus keeps Reals and
   measure theory out of this kernel deliberately.
6. **Not the softmax.** It is a linear, temperature-free complement weight. The
   Fisher-Rao geometry in the paper is a separate, additional layer, not part of
   the probability kernel.
7. **Not valid when rejections are not the complement of occurrences.** The
   identity assumes `v_i = N - n_i`. If rejection counts come from anything
   else, the equivalence fails, and `assertUrnLaplaceIdentity` reports exactly
   that failure rather than smoothing over it.
8. **Not a claim that one number is enough.** The 55-axis collapse returns a
   point plus a *proven* floor-ceiling range. That range is a bound (every
   weight lies in `[1, R+1]`), not a confidence interval, and the point depends
   on the chosen target set.

## Why the name "Buleyean" is kept

- The name marks the **coordinate system and the discipline**: weight from what
  was NOT observed, the void boundary, the floor as a capability. That framing is
  what makes the residual-void and never-collapse machinery natural across
  dimensions.
- Credit where due, honestly: Bayes (1763) → Laplace (1812) → Jeffreys (1946) →
  Dirichlet-multinomial. "Buleyean" names the discipline; "Laplace" names the
  arithmetic; the identity above proves they coincide, so the framework claims no
  new probability theory.

## Consequences (what the identity buys)

- **Count what is easy to count.** Failures and rejections suffice; the Bayesian
  posterior comes for free.
- **Smoothing and never-collapse are one instruction.** The `+1` that prevents a
  zero weight is the same `+1` that prevents overfitting a zero count.
- **A human explanation.** The urn is the story, `P(i) = (n_i + 1)/(N + K)` is
  the number, and the 55-axis hyper-joint is the multi-perspective
  generalization.
- **Cross-language safety.** The identity is checked exactly in Lean and in
  TypeScript, so drift between the mechanized and executable surfaces is caught.


## Appendix: McNemar, paired and without division

McNemar's test is the paired-table sibling of the sign test. A paired 2x2 table

    |            | B +  | B -  |
    | A +        | a    | b    |
    | A -        | c    | d    |

conditions on the **discordant** pairs `b` and `c` (the pairs where the two arms
disagree) and tests the null `b = c`. The classical exact two-sided p-value is

    P = min(1, 2 * sum_{k=0}^{min(b,c)} C(b+c, k) / 2^(b+c))

-- a division, a cap, and an exponential count. The Buleyean variation keeps
McNemar's carrier and replaces the tail ratio with the subtraction:

    rejections(t) = |b - c|
    weight(R, t)  = R - min(|b - c|, R) + 1

Each pair of excess discordant observations is one rejection of symmetry; `R` is
the rejection budget; the `+1` keeps the hypothesis alive. For `R = 10`:

| `b : c` | 4:4 | 1:0 | 5:3 | 10:0 | 100:0 |
|---|---|---|---|---|---|
| imbalance | 0 | 1 | 2 | 10 | 100 |
| weight | 11 | 10 | 9 | 1 | 1 |

**Verified.** `mcnemar_ceiling`, `mcnemar_conservation`, `mcnemar_floor`,
`mcnemar_sandwich`, `mcnemar_pos`, `mcnemar_antitone` in
`gnosis-math/Gnosis/McNemarBuleyean.lean`. The load-bearing identification is
`imbalance_eq_zero_iff`: the Buleyean rejection count vanishes **iff** the table
is symmetric, so the variation still answers McNemar's question. The ceiling is
attained iff symmetric only for `R > 0` (`mcnemar_eq_succ_iff_symmetry`); at
`R = 0` every table sits at `1` and the biconditional is false -- the guard is
load-bearing, not decoration.

### Where it agrees: inside one conditioned sample

McNemar conditions on the discordant total `n = b + c`. Holding `n` fixed, both
readings are monotone in `m = min(b, c)`:

- the weight rises with `m` (less imbalance), and
- the exact p rises with `m` (weaker evidence against symmetry).

So *within a study* the variation is the same order as the exact test, with the
normalizing constant stripped out. Kernel: `agreement_at_fixed_discordant`.
Executable: `assertWithinSampleAgreement(scanMcNemarAgreement(10, 20))`.

Measured on `b, c <= 20` at `R = 10`: **2,280 strict same-`n` pairs, 0
inversions**. The same-`n` inversion count is 0 at every budget tested
(`R = 2, 5, 10, 24`).

### Where it breaks: across samples

The weight depends only on `|b - c|`; the exact p depends on `|b - c|` **and**
`n`. Two failure shapes:

1. **Tie.** Same imbalance, same weight, different p. The `2:0` table (`n = 2`,
   `p = 1/2`) and the `11:9` table (`n = 20`, `p ~ 0.824`) both weigh `9` at
   `R = 10`. **Verified.** `mcnemar_cross_sample_tie`.
2. **Inversion.** Higher weight, lower p. The `4:0` table (`n = 4`, `p = 1/8`,
   weight `7`) versus the `19:24` table (`n = 43`, `p ~ 0.542`, weight `6`): the
   weight calls the decisive table the more symmetry-compatible one; the exact p
   calls it less. **Verified.** `mcnemar_cross_sample_inversion`.

The exact p at a fixed imbalance grows toward `1` as the sample grows, while the
weight is flat:

| imbalance | p at `n = d` | p at `n ~ 20` | p at `n ~ 36` | weight (`R = 10`) |
|---|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 | 10 |
| 2 | 0.500 | 0.824 | 0.868 | 9 |
| 3 | 0.250 | 0.648 | 0.736 | 8 |
| 4 | 0.125 | 0.503 | 0.618 | 7 |

(Exact values for each parity class; the weight column is constant.)

Measured on `b, c <= 24` at `R = 10`: **154,084 strict cross-`n` pairs, 6,428
inversions (4.17%)**; median p-gap `0.058`, 90th percentile `0.198`, max
`0.417`, and 604 inversions with a p-gap above `0.2`. At `R = 2` saturation
drives cross-`n` inversions to zero but also ties most pairs (the weight can
only be `1`, `2`, or `3`) -- losing resolution is not the same as agreeing.

### Verdict

| | |
|---|---|
| **Good at** | Ranking tables *within* one conditioned sample, where it is order-equivalent to the exact test. Cheap integer arithmetic, explicit budget, no division, never zero. |
| **Good at** | Cost-aware selection when the loss is the absolute number of excess discordant pairs; there the exact p is the wrong ranking. |
| **Bad at** | Cross-study comparison. No sample-size term: it ties tables whose p-values differ by up to `0.5`, and inverts 4.2% of strict cross-`n` pairs in the small grid (worst gap `0.417`). |
| **Bad as a test** | Zero power: weight is always `>= 1`, there is no `alpha`, and the floor saturates (`100:0` and `10:0` both weigh `1` at `R = 10`). |
| **Bad at** | Direction: the absolute difference erases which arm moved (patched only by carrying the sign separately). |

### The adversarial quad

- **Gate / sound.** `mcnemar_gate` prices the imbalance; `mcnemar_sound` says a
  more imbalanced table is never weighted higher when the budget covers both.
- **Blindspot (floor).** Beyond the budget the weight saturates: at `R = 10` a
  `100:0` table and a `10:0` table both weigh `1`, although their evidence
  differs by an order of magnitude (`mcnemar_blindspot`).
- **Blindspot (direction).** The weight factors through `|b - c|`, so `3:5` and
  `5:3` weigh the same even though they say opposite things about which arm
  improved (`mcnemar_weight_swaps_arms`).
- **Patch (partial).** `orientedWeight` carries the sign, so `5:3` and `3:5`
  separate (`mcnemar_patch_closes_blindspot`); the floor's magnitude loss is
  repaired only by reporting the counts themselves
  (`mcnemar_counts_close_floor_blindspot`). The patch is partial, and the module
  says so.

### What this is not

1. **Not McNemar's p-value.** It is a rank over the same carrier: the same order
   within a conditioned sample, a different (and sample-size-blind) order across
   samples. Do not report a weight as a p-value or a significance.
2. **Not a test of a population parameter.** No sampling distribution, no
   confidence interval, no continuity correction. The exact p-value is the
   finite conditional one.
3. **Not lossless.** Direction is discarded by the weight (patched separately);
   magnitude beyond the budget is discarded by the floor (no patch inside the
   formula).
4. **Not applicable when the discordant pairs are not exchangeable under the
   null.** The exact tail assumes `X ~ Binomial(b+c, 1/2)`; the Buleyean weight
   inherits that conditioning and nothing more.
5. **Not "Laplacian".** Same arithmetic as everywhere else in this document:
   subtract, clamp, add one.

### Where the code lives

| Artifact | Path |
|---|---|
| Kernel-checked variation | `gnosis-math/Gnosis/McNemarBuleyean.lean` |
| Executable counterpart | `maybe/src/mcnemar.ts` |
| Tests | `maybe/src/mcnemar.test.ts` |
| Agreement scan | `scanMcNemarAgreement` in `maybe/src/mcnemar.ts` |
| Streaming primitive (A/B, shadow, wire) | `maybe/src/mcnemar-stream.ts` |
| Kernel stream laws | `gnosis-math/Gnosis/McNemarStream.lean` |
| Wire | 16-byte `(b, c)` payload; FRAME10 CONTROL frame is 26 B |
| Run | `a0 run @a0n/maybe:test:mcnemar`; `a0 run @a0n/maybe:test:mcnemar-stream` |

## Appendix B: streaming A/B, shadow mode, and the 16-byte wire

The McNemar variation collapses to a **sufficient state of two integers**:

    (b, c) = (treatment-only successes, control-only successes)

Concordant pairs are counted but never read by the statistic. Everything else is
a function of `(b, c)`: the weight is `R - min(|b - c|, R) + 1` in O(1), and the
exact two-sided p is recomputed on demand in O(n) big-integer operations.

### Why this is a streaming primitive

1. **O(1) exact updates.** One discordant pair moves `b` or `c` by one and the
   weight by at most one; a concordant pair cannot move it at all. Kernel:
   `stepFirst_weight_bound`, `stepSecond_weight_bound`,
   `stepConcordant_weight` in `Gnosis/McNemarStream.lean`.
2. **Aggregation is addition.** `(b, c)` is a commutative monoid under
   component-wise addition: shards merge by summing two pairs. Kernel:
   `merge_assoc`, `merge_comm`, `merge_empty_left`, `merge_empty_right`,
   `discordant_merge`. No raw events, no per-user rows, no floating point, no
   drift. A budget mismatch is a refusal, not a guess.
3. **The wire is two counters.** Encode `(b, c)` as two big-endian u64 (16 B).
   Under FRAME10 the 10-byte header plus this payload is a **26-byte CONTROL
   frame**; the receiver applies its own budget `R` and recomputes the exact
   tail locally. The wire carries the sufficient statistic, not the events --
   the same move as the [nonetwork](../../../docs/BUSINESS%20BINDER/NONETWORK.md)
   (address, not payload) and the [FRAME10](../../../docs/BUSINESS%20BINDER/FRAME10.md)
   header (the parser owns the envelope; the payload is the counter).

### A/B and shadow mode

A paired observation is two booleans: did the control succeed, did the treatment
succeed? `observePairedOutcome` folds it into one of the three cases. Shadow mode
is the same fold: the treatment is evaluated but not acted on, the counters are
windowed per cohort, and the window is judged while the cumulative counters stay
available for the audit. The exact p is the checkpoint audit; the windowed
weight is the live signal.

### The DFT equilibrium: window vs history

The urn-PageRank spectral test distinguishes a cumulative estimator (collapses
the season to DC) from a forgetting one (keeps the AC band). The same DFT-4
separates the **windowed** McNemar counter from the **cumulative** one. Measured
on four seasons with treatment-win probabilities `[0.55, 0.65, 0.75, 0.85]`,
`seasonLength = 40`, `R = 20`, 60 cycles:

| statistic | phase means | AC/DC |
|---|---|---|
| windowed (reset each season) | `14.27, 10.07, 2.70, 1.23` | **0.570** |
| cumulative | `1.13, 1.00, 1.00, 1.00` | **0.0031** |

The windowed counter tracks the current season (a ~182x larger AC/DC ratio); the
cumulative counter's imbalance grows like a random walk, saturates at the floor,
and collapses to DC. That is the distinguishing equilibrium for shadow-mode
evaluation: **judge the current window; audit the cumulative exact tail.**

The two counters can also cross a wire without either machine holding the count:
[Spectacle](../../../docs/SPECTACLE.md) splits `(b, c)` into two 16-byte additive shares, so
one share is a one-time pad and the statistic exists only at the meeting. That
page also carries the live `10.0.0.250:8099` hearth receipt and the federated
Hestiae protocol.

### What this is not

1. **Not differential privacy.** Two counters are far less data than an event
   log, but small-cell counts still leak aggregate outcomes, and repeated
   queries on overlapping windows can be differenced. If DP is required, add
   noise and account for it; this primitive does not.
2. **Not a trust boundary.** A merged shard is only as good as its reporters;
   the wire codec has no signature. XOR0's witness is a separate mechanism.
3. **Not an O(1) exact p.** The exact tail needs O(n) work (or an O(n) tail row
   to update). The O(1) streaming reading is the weight; the exact value is the
   audit. Claiming otherwise would be the kind of hole this corpus is meant to
   name.
4. **Not a substitute for the batch test.** The exact p still dilutes with `n`
   at a fixed imbalance (`mcnemar_cross_sample_tie`), so a window is also a
   defense against comparing across incomparable sample sizes.

## Where to look

| Question | Artifact |
|---|---|
| What is the formula? | `Gnosis/GodFormula.lean` (`godWeight`) |
| The corpus's complement kernel | `Gnosis/BuleyeanProbability.lean` (`BuleyeanSpace.weight`) |
| The urn identity (proved) | `Gnosis/TensorBayesUrn.lean` (`urn_weight_is_successor`) |
| The identity (executable) | `open-source/maybe/src/urn.ts` (`assertUrnLaplaceIdentity`) |
| The Wilson score interval, same reading | `open-source/maybe/src/wilson.ts` (`assertWilsonLaplaceIdentity`, `assertWilsonScoreRoots`), proved in `Gnosis/WilsonScoreInterval.lean` |
| McNemar's paired table, Buleyean variation | `Gnosis/McNemarBuleyean.lean`; `maybe/src/mcnemar.ts` |
| The two-axis / hyper-joint generalization | `Gnosis/TensorBayes.lean` |
| The 55-axis Pleroma and Skyrms bridge | `Gnosis/TensorBayesSkyrms.lean` |
| The human collapse (point + range) | `../src/tensor-bayes-55.ts` (`collapse`) |
| An interactive explanation | `open-source/gnosis-math/tensor-bayes-55.html` |
