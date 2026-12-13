# Which tests can expose a useful edit?

Cycle 6B · public diagnostic. The [6A reviewer swap](ACADEMY_RESULT.md)
showed that 13 useful late edits tied on practice under strong grading.
There are two distinct questions. Can any test on that support expose
a change? If so, which tests deserve a scarce label?

## A test for complete blindness

Keep the support fixed. Compare programs a and b with the same
independent, uniform subset order in each round. Starting at the
same library M, let A and B be their sets of maximizing actions.
Let H be the probability that *all* subsequent purchases coincide.
After the last purchase H = 1. In an earlier round j,

\[
H_j(M) = \frac{\sum_{x\in A\cap B}H_{j+1}(x)}{|A\cup B|}.
\]

The first member of the union must be a common maximizer for the
two actions to coincide. Every member is equally likely to come
first. Conditional on a common choice, future tie orders are
independent and the next state is that choice. This proves the
recurrence including disjoint sets and forced writes.

H = 1 iff **every** sequence of shared orders gives the same path,
since all orders have positive probability. In this case any
client whose success depends only on the registered sets gives
identical outcomes under the pairing. No adaptive choice of such
clients can separate them. Conversely, if H < 1, there exists a
path and a conditional query that distinguishes them. At the first
difference, ask for two calls to an element of the symmetric
difference. This is a statement about possible conditional calls.
A particular sample of real clients need not contain that call.

[Exact replay](identical.py) of [6201](coincidence-6201.json)
finds complete blindness in all four practice worlds for 18 of 24
late Strong comparisons. These include all 13 positive transfer
edits. Sparse has 12 of 24 and four of ten respectively. This part
is retrospective. It motivates changing support before buying labels.

## A minimax way to spend labels

Fix a new public population of L rows. Each row is a world, a
paired start and a rung. An experimenter can select a row and
pay for a paired grade d (new minus old), drawing a fresh client
uniformly with replacement within it. No choice of client within
a row. Quantities below condition on the plans. The estimand
is the uniform row mean of the expected grade, denoted by μ.

The masks alone give an interval [l,u]. Set u to one iff the new
purchase contains a name missing from the old, zero otherwise.
Set l to minus one iff a name was lost, zero otherwise. Monotonicity
of a disjunction of proof prerequisites gives l ≤ d ≤ u. Write
c = (l+u)/2 and r = (u−l)/2, with bars denoting uniform row means.

When all radii vanish, report zero without any labels. Otherwise
sample i proportional to r_i. Return

\[
\widehat\mu=\bar c+\frac{\bar r}{m}
\sum_{t=1}^m\frac{d_t-c_{i_t}}{r_{i_t}} .
\]

Taking one expectation cancels r_i and recovers μ. The normalized
responses lie in {−1,0,1}. Independent trials give variance at most
\(\bar r^2/m\). Rows of zero width contribute their known centers.

This is sharp **over unknown independent row laws supported on
the stated grade intervals**, among procedures unbiased for all
such laws, even with adaptive row choices. Consider the subfamily
returning the upper endpoint with a common unknown probability p
and the lower otherwise. Supply any procedure with m independent
Bernoulli(p) coins. It can emulate itself by consuming one per
query, ignoring coins assigned to deterministic rows. Given the
number K of heads, the coin order is uniform independently of p.
Therefore its conditional mean a(K) is independent of p. The
unconditional mean must be \(\bar c+\bar r(2p-1)\). The only such
a is \(\bar c+\bar r(2K/m-1)\). Indeed subtract this solution,
divide the resulting zero polynomial by \((1-p)^m\) and compare
coefficients in \(p/(1-p)\). At p = 1/2 the variance of this
conditional mean is \(\bar r^2/m\), a lower bound on total
variance by nonnegativity of conditional squared deviations.
These laws need not respect known graph frequencies, fixed finite
client lists or cross-start correlations. The theorem does not
promise pointwise dominance or minimum decision regret.

Compare uniform row selection (all radii one, centers zero)
and active (radii one on different masks, zero elsewhere,
centers zero). Both use the same formula. If the different-mask
fraction is f, active multiplies the per-draw second moment of
uniform by f, since the zero rows contributed nothing. Its
variance is thus at most f times uniform's. For any of the
three rules, let \(p_-,p_0,p_+\) be the probabilities of the
normalized responses. Multiplying
\((p_-+p_0z+p_+z^2)^m\) gives the probabilities for sums −m to m.
Sum exactly where the returned estimate is strictly positive to
get the promotion probability P. Ties retain the parent.
Regret relative to the better of the pair at target gap δ is
\(\max(0,\delta)-\delta P\). A low-variance estimate of the
wrong population can still choose poorly.

## Prospective check before collecting any 6202 outcomes

Freeze the 24 late Strong contrasts at the exact [6A](ACADEMY.md)
parents, including all losers. No new offers or fit. Generate
24 independent new public practice worlds and 24 more with the
same public shift as 6A. Within each population use all 16
paired orders and all six rungs (2,304 rows), with eight clients
per row. Only support masks determine sampling. After fixing the
plans, enumerate the finite populations once and integrate the
label lottery exactly. No Monte Carlo repetitions. This is an
expectation over possible query transcripts, not a claim that
a cheap live trial already achieved that gain.

Predictions on **new practice** at m = 192 paid pairs per
contrast, using equal-weight means over the 24 comparisons.

1. At least seven of the 13 formerly invisible transfer winners
   will have a nonzero practice gap.
2. Active's mean variance will be below one quarter of uniform's.
3. Range will have smaller mean in-population regret than uniform
   and active.
4. Range will cut mean regret on **new transfer**, when choosing
   on practice, by at least 10% relative to uniform. Equal zero
   fails the strict improvement condition.

Also report m = 48 and direct grading on the new transfer pool.
All outcomes are exploratory. These estimates concern paired
selection, not authoring an improvement loop. A failure cannot
be repaired by changing the contrasts or moving the gate.
