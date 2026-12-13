# 26A · A steep learning curve from a fixed improvement rule

**Public prediction.** Can a teacher that never changes its update
algorithm produce sustained gains by reusing the policies it trains?
Predict the entire curve from one-board measurements, including a
counterfactual where the original policy still generates the examples.
This is a reference for testing algorithm change, never a promotion test.

[Geometry and search](frame.py) · [law](frame_law.py) ·
[calibration](frame-law-8171.json) · [trial](frame_trial.py) ·
[tests](../../../tests/test_rsi_phase3_frame.py)

## The measurement

Use the [25A pairwise compatibility problem](NETWORK.md) with new
descriptors. In each world a single unknown change of coordinates
acts on **row** vectors. Write $d=2D$, $Q=\rho I+sJ$,
$0<\rho<1$, $s=\sqrt{1-\rho^2}$. The map $J$ is orthogonal and
skew, hence $J^2=-I$. Take $d=64$, $\rho=1/4$. Rotate the standard
paired axes by one QR basis from a square Gaussian matrix with
positive diagonal in the triangular factor. All identities below
hold for **each** such $J$. Random orientation is unnecessary.

Each measurement gets an independent uniform unit vector $x$ in
the source frame. Commit a unit direction $w$ before seeing the
board. At each of 18 sites draw 24 independent standard Gaussian
64-vectors. Prefer the one with greatest dot product with $y=xQ$.
Require every edge between preferred options, draw other edges
independently at density $.9\cdot 24^{-2/17}$. Rank by descriptor
dot product with $w$. Use 256 attempted assignments with the frozen
[minimum-domain search](network.cpp). Check every returned witness.
A feasible witness can differ from the preferred one.

**Strong service.** Only an exact preferred solve releases the
corresponding target direction $y$ for training. Receipt of this
real vector is privileged. Keep only solved $(x,y)$ pairs for the
fit. Blank results give no direction. This restriction defines
the theorem. A public blind version will have to infer the
direction from successful assignments. It cannot use this service.

## One-board monotonicity

Let $H(c)$ be the probability that the first returned assignment
is the preferred one, at cosine $c=w\cdot y$. It depends only on $c$.
For each option use independent standard normals $A,B$ as projections
along $y$ and an orthogonal axis. The score is
$cA+\sqrt{1-c^2}B$. Couple all cosines with these same samples and
the same graph. The preferred option maximizes $A$ at its site.
After dividing by $\sqrt{1-c^2}$, its score gap against each rival
strictly increases with $c$ in the interior, almost surely.

Follow the unique path that chooses only preferred options.
Its next site depends on remaining domains, never on ranking.
At each of its nodes, the set of wrong choices tried before the
preferred choice only shrinks. If search reached the preferred leaf
before, **every** earlier wrong subtree was exhausted and had no
witness. Reordering such a subtree costs exactly the same number of
attempted assignments. Indeed at every node the available domains
fix the next site, and exhausting all children sums their costs
regardless of permutation. Induct on remaining sites. Thus the
preferred leaf stays first within budget. This uses exhaustive
backtracking, no history-dependent clause learning or new budgets
within the search. The argument does not apply to the first
*arbitrary* feasible return.

The endpoints have reversed and correct ranks. $H$ strictly increases
on $[-1,1]$ for the stated board. With positive probability every
edge is present. On that event the complete search picks sitewise
maxima immediately. For any two distinct cosines a rival can cross
between them at one site while the preferred option wins all other
comparisons at the higher cosine. This is an open set in Gaussian
space. At the endpoints use the strictly reversed or correct order.
For each fixed cosine the chance of a score tie is zero.

## Exact update and upper bound

Every accepted pair identifies $xJ=(y-\rho x)/s$, hence also the
image $-x$ of $xJ$. Let $E$ be the span of all such pairs of axes
and $P$ its orthogonal projector. Both $E$ and its complement are
$J$-invariant. If $\dim E=2r<d$, a fresh source lies outside it
almost surely. Its residual and the residual turned by $J$ are
orthogonal and nonzero. A successful measurement adds exactly two
dimensions until full rank. This holds simultaneously for every
subset of a finite fresh batch by the finite union of null events,
even if selection depends on the graph and on $x$.

Predict in the direction of $m=\rho x+s xPJ$. The unknown remainder
$s x(I-P)J$ is orthogonal to $E$ and $x$. Thus the normalized prediction
has exact cosine

$$
c_r(x)=\|m\|=\sqrt{\rho^2+(1-\rho^2)\|xP\|^2}.
$$

Changing $J$ to $PJ-(I-P)J$ preserves the accepted pairs and negates
the remainder. The worse of these two cosines for any deterministic
guess is at most their average $w\cdot m\le\|m\|$. This is pointwise
maximin over completions consistent with the pairs, with no claim
about other side information.

A stronger, simultaneous bound holds for **orthogonally equivariant**
unit predictions whose only vector inputs are these pairs and $x$.
Allow invariant scalars and random scalars with equivariance for
each realized scalar tape. Apply any orthogonal reflection fixing
$E$ and $x$ pointwise. It leaves every input unchanged, so the
output lies in $\operatorname{span}(E,x)$. It therefore has cosine
at most $c_r(x)$ in every compatible world. A random unexplored
axis, retained failures, solved board descriptors, other vector
state or a graph-dependent order can leave this class.

## Forecast over generations

For a fresh source, $Z=\|xP\|^2$ has the law of the first $r$ of
$D$ independent exponential variables summed and divided by the
total. In an adapted orthonormal basis normalize a standard normal
vector. Each consecutive pair of squared entries divided by two is
exponential by polar integration. Scaling these exponentials by
their sum gives constant simplex density (Jacobian equal to the
sum to power $D-1$). Their internal cumulative sums are therefore
the order statistics of $D-1$ independent uniforms by constant
density on the ordered region. For $0<r<D$,

$$
\Pr(Z\ge z)=\sum_{i=0}^{r-1}{D-1\choose i}z^i(1-z)^{D-1-i}
\quad(0\le z\le1).
$$

At the two ends $Z=0,1$ respectively. This couples $Z$ monotonically
in $r$. Hence $p_r=E H(c_r)$ strictly increases from $H(\rho)$ to 1.

Freeze each teacher for a wave of $b=48$ new tasks. Use no other
source in a task's prediction. Conditional on the past, the optimal
rule gets independent Bernoulli outcomes of probability $p_r$.
So the new state is $\min(D,r+\mathrm{Bin}(b,p_r))$ starting at zero.
This process dominates every policy in the above equivariant class
with the same service and waves. Given a lesser or equal current
rank, each conditional hit probability, integrated over its fresh
source, is at most $p_r$. Couple admission counts using the same
independent uniforms per trial and reconstruct histories conditional
on admissions. This argument uses no within-wave feedback or future
sources. It orders the number of learned planes and upper bounds
expected exact recovery at each wave. The **Static** data producer
always ranks by $x$. Fit its accumulated pairs with the identical
update, so its transition uses $p_0$ throughout but its deployed
accuracy at rank $2r$ is $p_r$. For any finite wave the live expected
accuracy strictly increases since some mass remains at zero and
$p_0>0$. After the first wave, further training strictly separates
Live and Static in expectation. Both tend to 1 since even the
original policy can collect $D$ hits eventually. No change of the
update rule is needed for this effect.

## Locked numerical challenge

Calibrate with 8,192 independent projected boards, key 8171. For
each use bisection on $[0,1]$ to get the smallest successful grid
cosine with spacing $2^{-12}$. Insert the two ends of its cell into
the survival formula with
$z=(c^2-\rho^2)/(1-\rho^2)$ clipped to $[0,1]$. Handle rank zero by
direct comparison. Average over boards and propagate both transition
tables. The brackets cover grid resolution for the sampled curves
in ideal arithmetic. They exclude sampling and floating point error.
Use the lower table as point prediction.

| After wave | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Live exact % | 4.57 | 7.49 | 12.78 | 24.08 | 52.44 | 84.41 | 96.97 |
| Static exact % | 4.57 | 7.49 | 10.58 | 13.91 | 17.52 | 21.42 | 25.62 |

Public key 8172, one pass over 128 fresh worlds, both policies on
identical 64-dimensional boards. Score the fitted procedures on
the next 48 tasks *before* using that wave for training. Only
their respective data producers supply the next pairs. Reuse the
Live measurement for its diagnostic. Run one final readout wave.
Charge both producers the same branch caps. Keep diagnostic solves
separate. No wall time equivalence or sealed tests.

Fail on any violation of the following. Mean absolute error over all
14 rates at most .04, largest error at most .10, six strictly positive
Live increments, final Live minus Static at least .50, final full
rank fraction in Live at least .80. These are development tolerances,
without statistical coverage claims. Prior scratch runs used noisy
directions and covariance fitting. No full 8172 trajectory entered
the forecast. No language model or algorithm-change claim here.
