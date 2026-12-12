# Trial 1 · pre-fit audit addendum

The [registration](TRIAL1.md) at `6afe1e1` stands. These corrections
and extra vetoes were fixed **before any registered seed was fit**.
The only initial GPU integration fixture was public, seed 2901,
256 generator steps and 128 per judge, with two visits per student.
It exercised empty and nonempty slates and exact reload and used
no trial input or challenge. It preceded the slot fix below.

## Replay and assessment

Two independent GPT-6.3-Astra reviews confirmed the nominal
GEMMs, the 79 comparisons and the search group counts. They
found an implementation mismatch and two interpretation risks.

* Varying acceptance shifted paired replay entries in the optimizer.
  Fix the last 256 slots before the shared shuffle. Replay only from
  the **original 1,024** worked rows of each earlier visit. For each
  visit reserve three copies of the new bank and a shared random
  permutation of the fourth. Replace its first 768 entries at precisely
  the winning group indices. Replace the last 256 with past anchors on
  visits 2–5 except for recent. Relabel using independent uniform
  integers below 840 modulo arity, so every replay index, position,
  orientation and optimizer step matches across timing conditions.
  Require identical first-visit early and recent checkpoints. Count
  each admission once even if several queries have the same key.
* Low $W_N$ can coexist with an almost completely wrong teaching set.
  In the [first-admission law](SEARCH.md), $p=.01,a=.02,f=.0015$
  gives $W_{64}<.10$ while the fraction of wrong admissions is
  $.001485/(.001485+.0002)>.88$. Report actual training counts by
  visit, temperature and arity, including errors per 4,096 rows.
  After freeze, also **veto promotion** unless at every early visit
  strictly more than half its admitted targets, pooled over seeds,
  are correct. Zero admissions fail. This guard concerns the
  recursive training sets. The search-service gap remains separate.
* The sign tests target observed finite-procedure seed wins.
  One service with a rare success can have the same mean as a less
  variable one yet lose most sampled comparisons. Use exact count
  ratios through all pass, coverage, greedy, sign and .005 decisions.
  Floating contrasts in A require a margin above $10^{-12}$ to count
  a win. Class mass zero contributes zero to plug-in probabilities.
  An undefined necessary correlation or missing comparison fails
  closed. Keep undefined stratum diagnostics null with denominators.

## Independent check on estimation noise

Additionally require a positive simultaneous lower bound for the
**20 final pass contrasts against primary controls**, conditional
on the trained models, seed banks and fixed problems. It only
addresses independent exam sampling noise. The seed tests remain
mandatory. The two .05 error budgets cover different statements.

Let $s=16\cdot96$ seed-task cells. For raw pass@k put
$l=\lfloor128/k\rfloor$. For either frozen search replace $l$ by
$\lfloor1408/(Nk)\rfloor$. At visit 5 the latter equals two for
all four $k$. Each estimate averages indicators for disjoint
blocks of $k$ attempts by first randomly permuting its draws or
its already-selected winners. Conditional expectation over the
block partition is exactly the all-subset hit estimator by
symmetry. Each fixed permutation of the frozen pool uses
independent candidate groups. Averaging over 32 reorderings
of one pool does not multiply the effective sample size.

For the mean of one arm, each independent block indicator in
$[0,1]$ has centered log moment generating function at most
$u^2/8$. Its second derivative is variance under exponential
tilt, at most $1/4$ since the squared deviation from $1/2$ is
at most $1/4$. Integrate twice from zero. Independence across
blocks and cells gives $u^2/(8sl)$ for the mean. Jensen's
inequality preserves this bound after averaging over partitions
and reorderings. Distinct arm estimates can be arbitrarily paired.
A one-sided exponential bound at $u=4slx$ is $e^{-2slx^2}$.
Union bound over 40 one-sided errors (including repeat references
to the candidate). Subtract from each observed advantage

$$
\sqrt{\log(800)/(2s l_{early})}
+\sqrt{\log(800)/(2s l_{control})}.
$$

This is conservative at high retry counts. It prevents interpreting
a noisy sign advantage as an exact expected pass advantage for
these fitted policies. The sampling model assumes independent
random streams across seed-task cells and iid draws within each
cell, conditional on weights and prompts. Finite pseudorandom
generators approximate these coins.
