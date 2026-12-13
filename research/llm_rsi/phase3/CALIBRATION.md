# 25B · Test the teacher without a second answer key

A public analytic prediction for [25A](NETWORK.md). The object to
verify is the search that makes a **training label**. A correct
feasibility checker can still admit a useless label. Keep solver
weights, historical data and search budget fixed conditional on
the past. No new calibration instances may enter that history.

## 1 · Dense probes

Let k sites have m options each, c = k(k−1)/2, and
0 < p < 1. Under Q each possible cross-site edge is independently
present with probability p. Let C(G) be all feasible assignments,
Z = |C(G)| and μ = m^k p^c. This is E_Q Z by summing over assignments.
Under P first pick an assignment X uniformly, force its c edges
present and sample every other edge independently as before. The
solver sees the entire graph, plus randomness independent of X
given G. It can also see a public mask if X is still uniform
conditional on it. Include that randomness in expectations.

For every graph g and assignment x,

$$
P(G=g,X=x) = Q(G=g)\,\mathbf 1_{\{x\in C(g)\}}/\mu .
$$

Indeed each forced edge removes one factor p from the graph
probability, and the assignment costs 1/m^k. Consequently P(g)
is Z(g)Q(g)/μ, and given g with Z positive every feasible x
has the same posterior probability. If the solver returns any
set D of distinct feasible candidates, including the empty set,

$$
P(X\in D) = E_Q |D|/\mu \le \min(1,B/\mu),\qquad |D|\le B .
$$

Sum the joint identity over x in D and average over the solver's
coins. This allows adaptive proposal generation and early stopping
using G. It excludes feedback about X beyond G. For a single
candidate use V for a valid return. Its joint probability of
returning the intended assignment is Q(V)/μ. Its conditional
precision given a return is Q(V)/(μ P(V)) whenever P(V)>0.
Compare two edits on the same null draws by subtracting their
distinct counts. An observed improvement in ordinary feasibility
on P alone need not rank the edits correctly.

At .65, k=12 and m=16, μ is about 126.39. No graph-only
single-return search can recover the **whole** word on even
one percent of attempts in the population. This statement does
not bound individual bit recovery. The bound also does not cover
a client whose descriptors supply extra information about X.

## 2 · Sparse probes

The null estimator for one answer has variance
Q(V)(1−Q(V))/(n μ²) on n independent Q draws. When μ is small,
we can count alternatives on returned P boards instead. On V,
take the ball of radius r around the returned y, in site Hamming
distance, intersected with C(g). It contains y. Let Z_r be its
size. For any score f(g,y,x) between zero and one use the mean
over that ball, setting the estimator to zero on a failed probe.
Full enumeration would give the conditional expectation. The
absolute error on a board is at most (Z−Z_r)/Z on V by expressing
the full mean as the mixture of the inside and outside means.

Change measure back to Q. The factor Z cancels. Each outside
element forms one unordered pair with y at distance greater than
r. Their number cannot exceed the total count F of unordered far
pairs, even if y was selected after seeing the entire graph. Thus
the absolute population bias is at most E_Q F/μ, or

$$
b_r=\frac12\sum_{j=r+1}^{k}
 {k\choose j}(m-1)^j p^{c-{k-j\choose 2}} .
$$

To count F, choose a first assignment, j changed sites and their
replacements, divide ordered pairs by two, then require both edge
sets. Their intersection has exactly (k−j choose 2) edges. No
independence between the two validity indicators is needed. For
exact recovery f is the equality indicator. The estimate V/Z_r
then overstates or equals the true conditional probability.
For a signed score in [−1,1] use twice the bound. This result
controls the mean on all attempts. Dividing by the return rate
can greatly weaken it. If p is too large both bounds can be
vacuous for the local approximation.

## 3 · Adaptive use and a failure case

In the outward-only calibration protocol, a new vertex has an
independent uniform word until any incident probe succeeds.
A timed-out probe gives no information about that word because
the preferred indices were independently masked. With the mask
unexposed and the service returning **only** a decoded difference
or erasure, the new reply is uniform on success even conditional
on the old vertex words and the current error. The reply is the
XOR of that fresh word, a fixed parent word and the error.
Hence conditioning on this reply cannot bias the error law.
Inducting through selections based only on these observations
gives independent errors along the reported forest conditional
on that transcript. The conditional probability that **every**
edge on a chosen path was correct is the product of the
single-edge precisions. This is a lower bound on exact recovery
of its final word since errors can cancel. Each bit's conditional
signed agreement multiplies exactly for that bit by independence.
Averaging over bits before multiplying can change the result.

The argument requires the full incident test history to obey
those restrictions. A redundant probe closes a cycle. For two
independent binary errors of probability e on the same relation,
agreement makes the first error probability
e²/((1−e)²+e²), not e in general. Conditioning on search work,
multiple candidate counts or unmasked residuals would also
require recalibration. A separate null run must execute the
same search including any adaptive rejection rule.

## 4 · Public prediction plan

Use six cases at k=12, m=16. Forecast the probability **per
attempt** of exact recovery on a fresh P batch for each case.
In the first two cases p = .475, .515, use an independent sample
of masked P boards, ignoring the preferred labels for estimation.
Count the radius-two ball. For each changed pair i,j enumerate
values at i compatible with unchanged sites, then count options
at j compatible with them and all unchanged sites. Exclude the
original choices at both. Add all single changes and the center.

At p = .605, .615, .635, .655 run the identical solver on
independent Q boards. Use 4,096 boards per case per batch.
Execute the first-solution search to at most 256 branches, then
also score its stricter 64-branch prefix. The solver's ordering
is fixed within a call, so a late success counts as a timeout
in that prefix. Freeze the twelve forecasts before generating
any of the twelve response panels. Paired caps share boards.
Use keys 8121 for estimation and 8122 for outcomes.

Allow family error .01 for the twelve comparisons. Each mean
of n independent bounded forecasts with range length w lies
within w sqrt(log(48/.01)/(2n)) of expectation except with
probability .01/24. To see this, the log moment generating
function of the centered sum and its derivative vanish at zero.
Its second derivative under exponential tilting is the sum of
tilted variances, each at most w²/4 by comparison with the
interval midpoint. Integrate twice and apply the exponential
Markov bound at 4t/w² for a sample mean deviation t, then
double for both tails. Union bound the twelve forecast and
twelve observation deviations. Use w=1 or 1/μ as appropriate,
add b₂ only on the lower side of the local forecasts, and
intersect with [0,1]. A forecast outside this range after
expansion is itself a failure. These are conservative sampling
bands for independent ideal draws, treating seeded pseudorandom
draws as a simulation. Separately predict that at both caps
.655 returns more often but recovers the whole word less often
than .615. Failure of this ordering is a failed empirical
prediction even if the bands hold. No private data or model
training and no frontier claim.
