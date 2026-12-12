# A blind forecast on the missing action

[Registration](CYCLE18.md) · [Information](DESIGN.md) · [Feedback](BOUNDARY.md)

## Relabeling all outputs

Fix the true permutation $T$ for a public operator. Let
$\pi$ be **any** permutation of output names. Compare
two processes with truths $T$ and $\pi T$. Couple the
initial tie orders by $G'=\pi G$ and keep all other coins
identical. For each of the eleven forecast arms, the following
hold for every visit, even at exact posterior ties.

1. Row weights and tickets transform by the same column
   permutation. The initially uniform prior is invariant.
   The 1-to-1 assignments in a permanent are carried
   bijectively to the relabeled ones with the same masses.
   Independent filters transform by columns too. Integer
   floor operations commute with relabeling. Assigning
   residual tickets to the first exact maximum in the cyclic
   order beginning at $G_i$ commutes because the order is
   transformed as well.
2. The mode, missing-row candidate and least-favored outsider
   therefore relabel with $\pi$. The Adaptive comparison uses
   only two ticket counts. Rotating the guessed order or
   indexing it by fresh random ranks gives the same coupling
   for Static and Rotor. Query widths, row boundaries and
   the within-list permutations agree. Broad and Wide remove
   the favorite **from the guessed order** before shuffling
   and taking nonfavorites. Thus every proposal transforms
   with $\pi$.
3. $J$ and every cell transform with $\pi$, hence $\ell,k$
   stay fixed. For the simulated judgment use an integer
   draw uniform from zero through $2520/\sigma-1$.
   Order the labels by membership in $J$ first, then their
   position in $G$. Assign each label
   $u=2520(\ell+2)/k$ tickets, the correct label $2u$
   extra and the favorite $2520/\sigma-10u$ extra.
   This is exact since $2520$ is divisible by every
   possible $k$. The first $\ell$ intervals have total
   $2520(\ell+2)$, independent of the true output.
   The suggestion relabels, so the equality bits are
   identical. In particular, even the realization of the
   singleton bit at a fixed coin is independent of truth.
   The learner gets only equality bits. The random digit
   goes to the audit archive, never into a weight update.
4. The informational event and the optional all-fail
   exclusion are unchanged. For each eligible cell
   multiply by the integer
   $$(|C|+2\,1_{j\in C})\,(\ell+2\,1_{j\notin J})$$
   for each hypothesized output $j$. Dividing by the
   common $\ell(\ell+2)$ would recover the conditional
   likelihood. Both the products and removal of common
   divisors commute with relabeling, closing the induction.

Now take $\pi=T^{-1}$. The coupled truth is identity,
$\pi G$ remains uniform, and all eight measured numbers
are invariant. The equality is between laws **conditional
on each fixed assignment**, including any alignment of the
original label numbers with additive operations. There is
no integration over a hypothetical population of task tables.
The forecast imports no real task, and gives row zero no
judgments. Its identity missing label is used for arithmetic
on the fictitious operator only. In the neural trial an
independent examiner scores the real missing label inside
the logged warm batch. No claim of symmetry applies to
the contextual body, native sampler or actual continuation
of a program. Relabeling an output changes the next input
to the program.

## Replay and sampling error

Use 32 blocks of 128 paths per arm. Give each block a
separate seed for the initial order and separate streams
for its list choices and grades at each visit. The
[forward kernel](routing.py) stores every proposal,
query length, favorite, grade digit, bit, observed cell,
informational event, retention decision, complete-list
indicator and ticket trajectory. The [replay](recount.py)
rebuilds the design from the prior and streams. It
tests each possible suggestion against **all bits**,
uses least common multiples for the conditional factors
and uses reverse accumulation for the permanent derivative.
Thus it checks raw records and not only final predictions.

A path contributes eight bounded numbers. Its three rates
over calls and slots are computed after aggregating all six
visits **within** that path. No path with more queries gets
extra weight in the between-path average. For independent
$X_i\in[0,1]$, the second derivative of
$\log E\exp(t(X_i-E X_i))$ is a tilted variance at most
$1/4$ by squared distance to $1/2$. Integrate twice from
zero, multiply the bounds and apply the exponential Markov
inequality with $t=4\epsilon$ on either side. This gives
$2\exp(-2n\epsilon^2)$ for the absolute error of a mean.
Allocate .0025 and .0075 across the 88 comparisons on
the two samples. The triangle inequality gives the
[registered tolerance](CYCLE18.md) at joint coverage
at least .99. This assumes ideal independent draws within
each statistic. Reusing a stream across arms or a forecast
across contrasts does not require independence between
those events. Selection by earlier forecasts would invalidate
the interpretation. No inference on the pilot samples is used.

During implementation, a smoke test imposed identical
singleton bits even when changing the truth at fixed
randomness. An earlier sampler drew its uniform digit from
an interval whose size depended on $k$. It had the correct
marginal probability but failed this stronger coupling.
The common denominator above removes that dependence.
The preliminary 32-path-per-arm exercise used block 16384,
outside the formal archive. The held-out gates did not change.
