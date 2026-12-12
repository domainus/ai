# How fast must an unreliable grader improve?

[Plan](CYCLE13.md) · [finite predictions](FORECAST.md) · [earlier fixed law](../signed/MONOPOLY.md)

A false positive rate can converge to one half from above and still
allow an incorrect answer to eliminate every competitor. A second
grader with the same limiting false positive rate can rule this out
from every finite initial score. The separating quantity is the
probability of low excursions of a single forced score process.

## A single favored error

There are finitely many semantic types. At a visit, draw a predictable
batch of 1 through $B$ independent proposals with probabilities
proportional to $\exp(\eta X_i)$, where $\eta>0$ is constant and the
initial scores are finite. Add +1 to the sampled type on a pass,
−1 on a rejection. The sum of these changes affects only the next
visit. Here $n$ counts individual draws on this input, not visits.

Condition on any exogenous verifier schedule. The correct type $T$
passes with probability $a=7/8$. A particular wrong type $F$ passes
with probability $f_n\in[1/8,25/32]$. All remaining types have
pass probabilities in $[1/32,1/8]$. These sequences are fixed by
**absolute draw number**. A random environment is allowed by first
sampling the entire schedule independently of the algorithm's
randomness. Conditional on this environment, proposals and grades
use fresh independent coins. A grade law is conditional on the
current type and causal history. Conditioning on all subsequent
proposal identities would change this law.

Let $Y_j$ be independent signs, positive with probabilities $f_j$.
Write $U_0=0$, $U_n=\sum_{j=1}^n Y_j$. This is the hypothetical
score increment on a run of only $F$. Define

$$ M_k=\min_{2^k\le n<2^{k+1}} U_n,\qquad
   p_k=\Pr(M_k\le0). $$

Each $p_k$ is a finite probability. Propagate the mass at integer
positions from zero using up probabilities $f_j$. During the block
drop the mass at nonpositive positions after each update. The
probability removed is $p_k$. Restart from zero for each block.

**Theorem 1.** Almost surely, after a finite time all proposals
are of a single type. $T$ always has positive probability of winning.
The only other possible winner is $F$. For a fixed schedule these
three conditions are equivalent:

1. $F$ has positive probability of winning.
2. $\sum_{n\ge0}\exp(-\eta U_n)$ is finite almost surely.
3. $\sum_k p_k$ is finite.

The second condition is independent of the positive value of $\eta$.
For a random exogenous schedule, a false victory is possible exactly
when the conditional criterion holds on a set of schedules with
positive probability. These are statements about **possibility**.
The weights, temperature and batching can dramatically change the
probability and the operational time scale.

## 1. Eliminating background types

For this proof reveal a batch in proposal order, keeping its
starting distribution throughout. This gives the same law as
drawing all types and only then revealing the grades. A live
score includes the revealed changes in the current batch, while
its stale value denotes the score used for the draw. Each
differs from its stale value by at most $B-1$ before the next
draw. For a pairwise gap the same bound holds because a single
query moves it by at most one.

A basic counting fact will be useful. Let $I_n$ mark a draw of
a given type, $r_n$ its conditional probability and $N_n$ its
count before the draw. Then for any $c>0$,

$$ E\sum_n r_n e^{-c N_n}=E\sum_n I_n e^{-c N_n}\le(1-e^{-c})^{-1}. $$

This follows first for finite sums by conditioning, then for the
limit by monotone convergence. If $\sum r_n<\infty$ on an event
then only finitely many such draws occur there, almost surely.
Indeed stop accepting terms when including the next $r_n$ would
exceed a deterministic bound $m$. The expected retained count
is at most $m$. Take the countable union over positive integer
$m$. Conversely if $\sum r_n$ diverges, the probability of no
draws after any fixed start on this event is zero. The indicator
of no draws so far times the exponential of the accumulated
probabilities is a supermartingale since $(1-r)e^r\le1$. Stop
when the sum crosses $m$ and send $m$ to infinity.

Generate the signs on occurrences of $T$ from its own stack of
fresh coins. Each background type's signs can likewise be
dominated by a stack of independent signs passing at rate $1/8$.
On the full stacks, after finitely many entries the true score
grows at least as half its count and each background score falls
at least as half its count, up to finite random constants. The
bounded-sign exponential estimate in [Section 4](#4-computing-the-boundary)
makes all linear deviations of fixed positive slope summable.
The statements remain valid even when the stack is used only
finitely often. In particular for each background type $i$,
$r_{i,n}\le C r_{T,n}\exp(-\eta N_{T,n}/2)$ with a finite
random $C$ absorbing staleness. The counting fact shows every
such type is drawn finitely often almost surely.

At any deterministic visit boundary we can couple subsequent
draws to a two-type process until a background proposal occurs.
First decide whether to use the pair. If so, draw within it in
proportion to its two weights. In the auxiliary continuation,
force the pair on every draw and keep the same history-based
batch rule. It agrees on the event of no further background
draws. A countable union over boundaries thus suffices. This
avoids changing the law by conditioning on eventual exclusion.
A fixed visit number has a random absolute draw index. Condition
also on that index and the history at the boundary. Every continuation
uses the exogenous tail starting at the next draw, independently
of the fresh proposal and grading coins. At each visit there are
only finitely many such indices. Bounds holding almost surely for
every fixed start apply by integration over the past.

## 2. Why two types cannot both keep returning

In the auxiliary process write $D=X_T-X_F$ for the live gap,
$d$ its stale value and $p(d)=(1+\exp(-\eta d))^{-1}$.
A true pass or false rejection moves $D$ up. Its up probability is

$$ q_j(d)=a p(d)+(1-f_j)(1-p(d))=a-c_j(1-p(d)),
     \quad c_j=a+f_j-1\ge0. $$

Generate the gap increment first by comparing a fresh uniform
to $q_j(d)$, then resolve the type and grade using their
conditional probabilities given that increment. This is just
a factorization of four joint probabilities. In particular
$q_j$ is nondecreasing, even when $c_j=0$.

At any boundary with $D\ge-L$, a run of only true proposals
forever has conditional probability bounded below by a positive
constant depending only on $L,B,\eta$. To see this, force true
proposals and expose their independent signs. With probability
at least half the cumulative increment at every length $n$ is
at least $n/2-C$ for a fixed $C$. Under this law the probability
cost of the forced choices is bounded below by the product
over $n\ge0$ of

$$ [1+\exp(\eta(L+B+C-n/2))]^{-1}. $$

Its logarithm converges by a geometric sum. Apply the bound to
all finite prefixes and take decreasing limits. In the
multitype model add the fixed initial odds of every other
type in place of the single opponent's odds. This gives positive
probability of true victory from any finite state. If the gap
returns above $-L$ at infinitely many boundaries without an
eventual run, the conditional probabilities of eventual true
victory would stay bounded away from zero along this subsequence.
This contradicts convergence to the event indicator by the
[bounded martingale argument](../aliases/TIERS.md). In detail,
the bounded conditional probabilities $Z_t$ converge by upcrossings.
For the event $A$ of eventual true victory,
$E[(Z_\infty-\mathbf1_A)\mathbf1_E]=0$ by bounded convergence
for every finite-history event $E$. The events admitting this
identity are closed under monotone limits, so it extends from
the union of the finite-history fields to the generated field.
Take the positive and negative sets of the difference there.
Thus $Z_\infty=\mathbf1_A$ almost surely. Off
true victory, $D\to-\infty$ almost surely, including between
boundaries.

It remains to exclude an exceptional recovery pattern
$D\to-\infty,\sum_j p(d_j)=\infty$. A mere limit of the
probabilities cannot exclude it.

### Separation under common future uniforms

Partition the gap uniforms into disjoint blocks of $B$ draws.
With probability $2\cdot8^{-B}$ a block consists entirely of
uniforms below $1/8$ or entirely of uniforms above $7/8$.
These blocks force respectively all up or all down increments
because $7/32\le q_j\le7/8$. Given which blocks are forced,
their orientations are independent fair bits. Generate each
forced block from independent within-subinterval uniforms and
its orientation. Hold the within-subinterval uniforms and
the auxiliary randomness fixed when changing an orientation.
Use independent arrays of uniforms for the conditional type/grade
resolution and for any randomized choice of batch size. Both are
independent of the gap uniforms. After the finite coupled prefix,
the next unused gap uniform is independent of the joint past of
the two histories even when their batch boundaries disagree.

For two distinct comparable orientation vectors on finitely many
blocks, couple all remaining randomness. They first differ by
an entire forced block. At its end the live gap difference
$G=D'-D$ is $2B$. The stale difference is thereafter at least
$G-2(B-1)$. Monotonicity of $q_j$ on common draws and the order
of all further forced blocks ensure that $G$ never decreases.
The two batch schedules need not agree.

After this finite block prefix all new gap uniforms are fresh.
At any draw with upper stale gap $d'\le0$, the chance of a
mismatch adding two to $G$ is

$$ c_j(p(d')-p(d))
   \ge \tfrac12 c_j p(d)
       [\exp(\eta(G-2(B-1)))-1]. $$

Indeed $(p(d')-p(d))/p(d)=(1-p(d'))(e^{\eta(d'-d)}-1)$.
Compensate the mismatch indicators by their conditional
probabilities. Since a mismatch leaves its current difference
level forever,

$$ E\sum_{d'_j\le0}c_j p(d_j)
   \le 2\sum_{r\ge1}(\exp(2\eta r)-1)^{-1}<\infty. $$

When $c_j$ can be zero this alone does not suffice. Take a
deterministic later start with $D'\le-(B-1)$ and stop just
after its first exit above $-(B-1)$. Skip the argument if the
starting condition fails. Up to exit, $d'\le0$ and
$H=e^{\eta D}\le2e^{\eta(B-1)}p(d)$. The conditional drift of
$H$ is bounded below by $\eta H(2a-1-2c_j)$ by $e^x\ge1+x$.
The stopped $H$ is bounded by $e^\eta$, including the exit step.
Telescoping to finite horizons and taking limits gives

$$ \eta(2a-1)E\sum_{\text{before stop}} H
   \le e^\eta+2\eta E\sum_{\text{before stop}} c_j H <\infty. $$

Thus if the upper trajectory goes to minus infinity, the lower
one has $\sum p(d_j)<\infty$ almost surely, using
$p(d)\le e^{\eta(B-1)}H$ and a countable union over possible
starts. Two comparable choices cannot both be exceptional,
except on a null set.

### There is no exceptional orientation

Among the first $n$ blocks let $R$ be the number forced.
For each fixed $n$, there are finitely many possible pairs
of orientation vectors. The preceding coupling excludes all
comparable exceptional pairs almost surely over the remaining
randomness. Conditional on all randomness except the $R$ fair
bits, the exceptional orientations therefore form an antichain.
To count it, starting with no bits set, turn them on in a
uniform random order. Each size-$r$ subset is visited with
probability $1/\binom{R}{r}$, and the chain meets the antichain
at most once. Its cardinality is at most
$\binom R{\lfloor R/2\rfloor}$. Dividing by $2^R$ gives a bound
tending to zero (the elementary central binomial estimate is
given below). Almost surely $R\to\infty$ by independent blocks,
so the unconditional exceptional probability is zero. Outside
eventual true victory, the counting fact now proves there are
only finitely many true proposals. This proves the monopoly
assertion.

## 3. The cost of a forced wrong tail

Force all proposals to be $F$ after a deterministic boundary.
Use the same conditional grade laws and any predictable schedule
of batch sizes. The probability in the original process of a
forced finite prefix equals the expectation under this auxiliary
law of the product of the pre-batch choice probabilities, one
factor per draw. This follows by multiplying the conditional
densities. It remains true at infinite horizon by bounded
convergence. All rival scores are constant on such a path.
The odds against the forced choice are therefore between two
strictly positive constant multiples of $e^{-\eta U_n}$ at
each draw, allowing a fixed score offset and at most $B-1$
units of staleness. A finite omitted prefix also only changes
the constants. Since $\log(1+x)$ is between $x/2$ and $x$ for
$x\in[0,1]$ and at least $\log2$ for $x\ge1$, the product is
positive exactly when the exponential series converges.
Countable union over starting boundaries excludes every wrong
victory if the series diverges almost surely. If the series
converges with positive probability, forcing from the very
start already has positive probability.

## 4. Computing the boundary

Here are estimates used in the proof. A centered random sign
with values two units apart has log moment generating function
at most $\lambda^2/2$. Its second derivative is the variance
under exponential reweighting, at most one, and the value and
first derivative vanish at zero. For sums of independent signs
the exponential of the centered sum times $\lambda$ minus
$n\lambda^2/2$ in the exponent is thus a supermartingale.
Stopping at a first crossing through time $n$ and optimizing
$\lambda$ gives probability at most $e^{-u^2/(2n)}$ of a
centered maximum at least $u>0$. Stopping to a finite horizon
uses just the conditional expectation inequality multiplied by
the indicator that the previous time was before stopping.

For $r$ independent fair bits the maximal atom is bounded by
$C/\sqrt{r+1}$. In fact for $r=2k$ its size is
$\prod_{j=1}^k(1-1/(2j))$. Taking logs gives
$-\tfrac12\log(k+1)+O(1)$ by comparison of the harmonic sum
with the integral and a summable quadratic remainder. One more
bit changes this by a factor between one half and one.
Every sign here can be drawn by mixing a fair sign with
probability $1/4$ and a residual sign otherwise. Among $n$
draws the number of fair signs is at least $n/8$ outside an
exponentially small event by the same bounded range estimate.
Condition on these labels and residuals to get maximal atom
$O(n^{-1/2})$ for $U_n$. Now $M_k$ is $U_{2^k}$ plus an
independent minimum of subsequent increments, including zero.
Its maximal atom also has this bound. In particular

$$ \sum_k\Pr(|M_k|\le 2^{k/4})<\infty. $$

The chance of any event in a tail is at most the tail sum.
Hence almost surely for all sufficiently large blocks the
minimum has absolute value above $2^{k/4}$. If $\sum p_k$ is
finite all sufficiently large minima are positive, enough for
summability at every fixed $\eta>0$. If nonpositive minima
occur infinitely often the series diverges for all $\eta$.

### Block dependence

To prove infinitely many such minima when $\sum p_k$ diverges,
one must allow the strong dependence of consecutive partial sums.
For $m<n$ let $\mathcal F_m$ contain the first $m$ signs.
For a centered function $g$ of their extended sum we claim

$$ \operatorname{Var}(E[g(U_n)\mid\mathcal F_m])
 \le C\frac{m}{n-m+1}\operatorname{Var}(g(U_n)). $$

Change to pass counts $S_n=(U_n+n)/2$ and call the transformed
function $g$ as well. For a function $h$ of independent bits,
its variance is bounded by the sum over bits of expected
conditional variances given all the other bits. Indeed reveal
successive bits. The variance is the sum of the squared
martingale increments in expectation by orthogonality. Each
increment is the conditional expectation of $h$ minus its
average over the current bit, conditioned on the revealed bits.
Apply Jensen's inequality to the square.

Use $h=E[g(S_n)\mid\mathcal F_m]$. Holding the other first
$m$ bits fixed with sum $s$, each conditional variance is at
most a quarter of the square of
$E[g(s+Y+1)-g(s+Y)]$, where $Y$ counts later passes. In the
mixture above, conditional on labels and residuals write
$Y=r+\operatorname{Bin}(K,1/2)$. Add one independent fair
bit, and denote the sum of the $K+1$ fair bits by $Z$. The
difference of expectations is

$$ E[(4Z/(K+1)-2)g(s+r+Z)]. $$

This identity follows by conditioning on the added bit and
averaging over the exchangeable fair bits. The first factor
has conditional second moment $4/(K+1)$. Also
$E[1/(K+1)]\le4/(n-m+1)$ by integrating the binomial generating
function $(3/4+x/4)^{n-m}$ from zero to one. Replacing the
added fair bit by the actual omitted bit increases probabilities
by at most a factor of four in either direction, since its two
probabilities are at least $1/8$. Cauchy–Schwarz, then averaging
over $s$, gives the claimed bound with $C=16$ after summing over the $m$
bits.

The later block indicator, conditioned on history through
$n=2^\ell$, is a function of $U_n$. Its variance is at most
$p_\ell$. Apply the projection bound with $m=2^{k+1}$ for
$\ell\ge k+2$ and use Cauchy–Schwarz on the earlier indicator.
For adjacent blocks use Cauchy–Schwarz alone. Altogether

$$ |\operatorname{Cov}(\mathbf1_{M_k\le0},\mathbf1_{M_\ell\le0})|
 \le C 2^{-|\ell-k|/2}\sqrt{p_kp_\ell}. $$

The variance of any finite tail count is bounded by a constant
times its expectation by $2\sqrt{xy}\le x+y$ and geometric
summation. If the expectations diverge, the probability of no
hit in that tail tends to zero by the squared-deviation bound.
Taking the countable intersection over starting indices proves
infinitely many hits. This completes Theorem 1. The same
argument works for any events depending on the walk within a
dyadic block, determined by its start value and fresh increments.

## 5. An explicit threshold for a diminishing bias

For the rest of this section suppose $f_n\ge1/2$.
Let $\mu_n=2f_n-1$, $A_n=\sum_{j\le n}\mu_j$ and
$b_n=\max(1,A_n/\sqrt n)$.

**Theorem 2.** Wrong victory is possible exactly when

$$ \sum_{n\ge1}\frac{b_n}{n}\exp(-b_n^2/2)<\infty. $$

No smoothness of $f_n$ is needed. A finite prefix with either
sign is harmless. By Section 3 changing finitely many signs
alters the forced scores by a bounded amount. In the series a
bounded change to $A_n$ changes $b_n$ by $O(n^{-1/2})$ and
$b_n^2$ by $O(1)$, as $A_n=O(n)$. Replace such a prefix by
fair signs before applying this theorem. For infinitely many
negative means the earlier dyadic criterion still applies.

### Coupling on blocks

Use dyadic $N=2^k$ and $N\le n<2N$. Call a time active within
the block when $b_n\le L_k=5\sqrt{\log(k+2)}$. Inactive terms
of the displayed series have summable total contribution since
$x e^{-x^2/2}$ decreases for $x\ge1$. A hit $U_n\le n^{1/4}$
at any inactive time implies
$\max_{j\le2N}(A_j-U_j)\ge L_k\sqrt N-(2N)^{1/4}$.
The exponential estimate bounds this probability by
$\exp[-(L_k-O(N^{-1/4}))^2/4]$, summable in $k$.

Represent each sign as an independent fair sign $Z_i$, flipping
a negative one to positive independently with probability $\mu_i$.
Write $W_n=-\sum_{i\le n}Z_i$ and $D_n=U_n-A_n+W_n$.
This error has independent centered increments with variance
at most $2\mu_i$, since the correction before centering is twice
an indicator of probability $\mu_i/2$. Through the last active
time $T$ in a nonempty block,

$$ \Pr(\max_{j\le T}|D_j|>N^{3/8})
   \le 2A_T/N^{3/4}\le 2 L_k\sqrt{2N}/N^{3/4}. $$

For the first inequality, at the first crossing the expected
squared terminal sum conditional on what has been revealed is
at least its square at the crossing by independence and zero
mean of the remaining terms. Sum over the crossing times.
These block errors are summable. On all sufficiently late
active blocks, almost surely, at every active time,

$$
 U_n\le n^{1/4}\ \Longrightarrow\ W_n\ge(b_n-2/b_n)\sqrt n,
 \qquad
 W_n\ge(b_n+1/b_n)\sqrt n\ \Longrightarrow\ U_n<0.
$$

The slack dominates $N^{3/8}+ (2N)^{1/4}$ because $b_n\le L_k$.
If $A_n/\sqrt n<1$ the lower threshold in the first implication
is $-\sqrt n$.

### A uniform fair-walk estimate

For $1\le v\le 3L_k$ and $N\le m\le2N$,

$$ \Pr(W_m\ge v\sqrt m)\asymp q(v),\qquad q(v)=e^{-v^2/2}/v. $$

Here the constants in both directions can be chosen independently
of $k,m,v$ for all sufficiently large $k$. To see this, start
at the nonnegative central lattice point, whose mass is of order
$m^{-1/2}$ by Section 4. The ratio of the masses at $s+2$ and
$s$ is $(m-s)/(m+s+2)$. Its logarithm is
$-2(s+1)/m+O((s+2)^2/m^2)$ for $0\le s\le4L_k\sqrt m$.
Summing gives $-s^2/(2m)+O(1/m+(s+2)^3/m^2)$ for the log
ratio from the center to $s$. The error vanishes uniformly.
The first lattice point at or above $v\sqrt m$ and the next
$\lfloor\sqrt m/v\rfloor$ points all have masses comparable
to $m^{-1/2}e^{-v^2/2}$. This gives the lower bound. The
remaining ratios are at most $1-cv/\sqrt m$ for some $c>0$,
which gives the upper bound by geometric summation.

### Convergence direction

Repeatedly select a remaining active point $i$ of smallest
$b_i=b$, then remove all remaining points within $h=N/b^2$
of $i$, including $i$ itself. The chance of a hit of the
lower fair threshold in this cell is at most $C q(b)$.
For $b\le 3$ increase $C$ and use the trivial bound one.
Otherwise, writing $a,t$ for the cell's first and last index,
a hit requires the walk to reach at least $(b-2/b)\sqrt a$
by $t$. Conditional on the first such crossing the remaining
symmetric sum has probability at least one half to be
nonnegative. Double the corresponding final tail bound. Since
$t-a\le2N/b^2$, the standardized endpoint is at least
$b-O(1/b)$, which changes $q$ by at most a constant factor.

The intervals $[i-h/2,i]$ at selected points have disjoint
interiors. Later radii are no larger and the distance between
centers exceeds the earlier radius. Throughout such an interval,
monotonicity of $A$ gives $b_m\le b\sqrt{i/m}\le b+O(1/b)$.
The interval contributes at least $c q(b)$ to the deterministic
series, using its length, $m\asymp N$ and $b_m\ge1$. The
enlarged blocks $[N/2,2N]$ have bounded overlap. If the series
converges, so does the sum of the block hit probabilities.
The coupling therefore gives $U_n>n^{1/4}$ eventually, enough
for Theorem 1.

### Divergence direction

Count stronger fair-walk hits with weights,

$$ H_k=\sum_{i\text{ active}}\frac{b_i^2}{N}
       \mathbf1\{W_i\ge(b_i+1/b_i)\sqrt i\}. $$

The expectation is comparable to the active series mass in
this block since $q(b+1/b)\asymp q(b)$ for $b\ge1$. Charge
each pair of indices to the one with smaller $b_i=b$
(break ties by index). For $s=\min(i,j),t=\max(i,j)$ put
$\Delta=b(\sqrt t-\sqrt s)$. Both hits imply that
$W_s\ge b\sqrt s$ and $W_t\ge b\sqrt t$. Either
$W_s\ge b\sqrt s+\Delta/2$, or the independent increment
$W_t-W_s$ must be at least $\Delta/2$ along with the first
hit at level $b\sqrt s$. For $t>s$, the uniform tail estimate
for the first case and the bounded-sign exponential estimate for
the second give joint probability at most

$$ C q(b)\exp(-c b^2(t-s)/N). $$

Indeed $\Delta=b(t-s)/(\sqrt t+\sqrt s)$, so the increase
in the first square exponent and $\Delta^2/(8(t-s))$ are
both at least a positive constant times $b^2(t-s)/N$.
The same bound at $s=t$ is immediate. The probability is also
at most $C q(b_j)$. Take the geometric mean of the two bounds
to obtain

$$ C q(b)e^{-c' b^2|i-j|/N}e^{-(b_j^2-b^2)/4}. $$

Since $b_j^2e^{-(b_j^2-b^2)/4}\le C b^2$, summing over $j$
with weights $b_j^2/N$ costs only $C q(b)$, by a geometric
sum. Multiplying by the remaining weight and summing over $i$
gives $E H_k^2\le C E H_k$. Cauchy–Schwarz applied to $H_k$
times its nonzero indicator yields
$\Pr(H_k>0)\ge c E H_k$. If the series diverges, these
probabilities have divergent sum. The block dependence argument
in Section 4 applied to the fair walk gives infinitely many hits
almost surely. The summable coupling errors then give infinitely
many negative $U_n$, proving the necessity.

### Two critical scales

For any $c>0$ and
$A_n=c\sqrt{2n\log\log n}+O(1)$ the criterion reduces, up to
constant multiples and initial terms, to summability of

$$ \frac{\sqrt{\log\log n}}{n(\log n)^{c^2}}. $$

This holds exactly for $c>1$. At $c=0$ bounded $A_n$ gives
divergence directly. With
$A_n=\sqrt{2n(\log\log n+d\log\log\log n)}+O(1)$ the terms
instead have order

$$ \frac{1}{n\log n\,(\log\log n)^{d-1/2}}. $$

The second threshold is **strictly** $d>3/2$. Compare with
integrals of the eventually decreasing terms and substitute
$\log n$ and then $\log\log n$, respectively. Both example
families exist. Take successive differences of the displayed
increasing envelope for sufficiently large indices, when its
derivative is below $9/16$. The initial segment makes only
a bounded change. This shows why specifying the limiting
false pass rate, or even its leading critical coefficient,
is insufficient.

### A sparse failure when signs change

Let $N=2^k$. On the $N$ draws from $N+1$ through $2N$ take
$m=k\lceil\sqrt N\rceil$ means $+1/2$, then $N-2m$ zeros,
then $m$ means $-1/2$. Start this recipe only once $2m\le N$,
using fair signs before that. At every boundary $A_N=0$.
Moreover the entire independent sum $U_N$ has a symmetric
distribution because the nonzero means can be paired with
their negatives. Thus $p_k\ge1/2$ and wrong monopoly is
impossible by Theorem 1. Yet the integral test of Theorem 2
would give the opposite answer. The two ramps cost at most
$2m/N=O(k2^{-k/2})$ in the test series. On the plateau
$b_n\ge k/\sqrt8$ and $x e^{-x^2/2}$ decreases past one,
so the remaining cost is $O(k e^{-k^2/16})$. Both are
summable. Even a nonnegative **cumulative** drift cannot
replace the per-draw hypothesis.

## 6. Same budget, different time scales

Let a fixed preferred residue be wrong. A presentation shift is
active with probability $l/7$, $0\le l\le7$. If activated its
offset is uniform on the eight residues. Thus the wrong
favorite is displayed as preferred with probability $1-l/8$.
Its pass rate is $f=(25-3l)/32$. For another wrong type the
preferred display probability is $l/56$ and the pass rate is
$(7+3l)/224\le1/8$. These identities use the conditional grade
rates $25/32$ and $1/32$ for a preferred and ordinary wrong
display, respectively. The true rate is independent of the
display. If the preferred residue happens to be correct, every
wrong score has negative conditional drift.

Take a periodic sequence of visits of common size $b$ on this
input. For a six-visit period with $\sum l=18$, the mean
increment on the forced wrong path over one period is
$b\sum(9-3l)/16=0$. In particular 774000, 000477 and 333333
all have this property. With fresh independent shifts the
probability of eventual true monopoly is one. A finite prefix
does not change this conclusion. By contrast 000000 permits
a wrong monopoly by the positive linear drift of $U_n$.
A schedule that becomes 000000 after six visits permits that
outcome even if the observed six visits were all protected.

### A guarantee with no fixed favorite

**Theorem 3.** Keep the same generator and true sign mean at
least $3/4$. Allow any number of wrong types to be favored,
with their identities decided by history. At absolute draw $j$
suppose every wrong sign has mean at most
$d_j\in[-3/4,9/16]$. Here and below bounds on means condition
on the batch-start history and the proposal list. The bounds
$d_j$ are fixed externally. Within-batch signs can be dependent.

If the partial sums of $d_j$ are bounded above, then eventually
only true proposals are drawn, almost surely. The result also
applies to predictable batch-level bounds whose realized
cumulative sum at batch ends is almost surely bounded above,
without a common deterministic bound on that sum. In this
version a predictable upper bound on expected aggregate
increment can always be capped at $B$, since the increment
is at most $B$. A valid upper bound is also at least $-B$.
This preserves the bounded-above sum and gives a deterministic
overshoot allowance of $2B$.

If the conditional bounds hold **also after each earlier grade
reveal**, and $d_j$ is exogenous, the following sharper minimax
criterion holds. Use $f_j=(1+d_j)/2$ in Theorem 1. True victory
is almost sure for **every** allowable grader if and only if
$\sum p_k$ diverges. Convergence admits a single fixed
favored-error counterexample. The result describes worst-case
protection, not the outcomes of all changing graders on the
other side of the boundary.

**Proof.** Let $K$ count true proposals in a batch and $Z$
their aggregate sign. Conditional on the list, $E Z\ge3K/4$
and $|Z|\le K$. The log moment bound in Section 4 rescaled to
this range gives
$E e^{\lambda(-Z+K/2)}\le\exp(-\lambda K/4+\lambda^2 K^2/2)
\le1$ for $\lambda=1/(4B)$. Thus the exponential of the
cumulative adjusted score is a nonnegative supermartingale
at batch boundaries. Its supremum is finite almost surely
by stopping at any fixed upper level and then sending the
level to infinity. Consequently $X_T\ge N_T/2-C$ at boundaries
for a finite random $C$.

For any type $i$ and fixed real $L$, on $X_i\le L$ its
proposal probability is bounded by
$e^{\eta(L+C)}p_T e^{-\eta N_T/2}$. The counting argument
of Section 1 applies with $N_T$ at batch start, allowing an
extra constant $e^{\eta B/2}$ to move between count conventions.
Thus only finitely many draws of $i$ occur when its starting
score is at most $L$, almost surely. Use integer $L$ tending
to infinity. If a type is drawn infinitely often, its starting
score must tend to plus infinity. After the last draw from
below any given floor, a later return below the floor would
leave the score fixed below that floor until the next draw.
A type drawn finitely often has an eventually constant score.
In particular all wrong scores are bounded below on each
path outside a null set.

Whenever $p_T\ge\epsilon$, condition on the past and force
only true proposals from this boundary onward. Retain the
same conditional kernels on this forced list. All finite
proposal lists have positive conditional probability under the
softmax, so the conditional bounds apply on each finite forced
prefix. The same exponential supermartingale starting here
gives probability at least one half of cumulative sign sums
at least $n/2-C_0$ at every future boundary, for a fixed
$C_0$ independent of the starting history. On this event each
inverse odds cost is bounded as in Section 2 by a summable
geometric sequence, using initial rival-to-true odds at most
$1/\epsilon$. Apply the product argument on finite prefixes
then pass to decreasing limits. Failure of eventual true
victory therefore implies $p_T\to0$ almost surely.

The key score is

$$ V=\sum_{i\ne T}X_i-X_T. $$

On failure of true victory,
$\max_{i\ne T} X_i-X_T\to+\infty$ since there are finitely
many rivals. The other scores are bounded below, so
$V\to+\infty$. But each queried sign changes $V$ by its
value for a wrong type and by its negative for truth.
Its conditional expected increment is at most $d_j$ in both
cases. The lower restriction $d_j\ge-3/4$ is used here for a
true proposal. Subtracting the cumulative bounds from $V$ thus
gives a supermartingale at batch boundaries with bounded
increments. It cannot go to plus infinity with positive
probability. Indeed, stop at its first crossing below $-m$.
Adding $m$ and an overshoot allowance produces a nonnegative
supermartingale with a finite limit. Any path tending to
plus infinity avoids some such stop. Take a countable union.
This proves the first assertion.

Under the stronger hypothesis reveal the signs in order by
independent uniforms. A positive increment of $V$ has
conditional probability at most $f_j$ even after the other
reveals. Use the same uniforms to generate the independent
walk of Theorem 1. Then $V_n\le V_0+U_n$ pathwise, at all
individual draws. When the dyadic series diverges, infinitely
many low values prevent divergence of $V$ at batch boundaries
since batches are bounded. When it converges, take a fixed
wrong type with all upper rates attained, independent signs
and all other wrong rates $1/32$. The forced product argument
gives its positive chance of exclusive victory. This proves
sharpness.

In the six-visit schedules with common row batch size and
$\sum l\ge18$, set $d_j=(9-3l)/16$. The sums return to or
below the starting level each period. The result applies to
moving preferences and also a single activation and shift
shared within each visit if both are freshly sampled per
visit. Sharing invalidates the stronger conditional bounds
in general. The period result does **not** imply the finite
margin guarantee of [the preceding trial](../signed/FINITE.md).
It gives no uniform waiting time over initial leads.

### The sharp individual-grade boundary is not a marginal guarantee

Use pairs of proposals at a time. Let
$d_{2k-1}=d_{2k}=1/(2\sqrt k)$. For $F$ use a latent pair of
signs $(+,+)$ with probability $d_{2k}$, and $(+,-)$ or $(-,+)$
with equal shares of the rest. Generate a fresh pair at every
visit independently of proposal identities, using the appropriate
sign only on positions occupied by $F$. Other types keep their
individual independent signs. The per-query marginal of each
$F$ sign has exactly the required mean even conditional on the list.
With fresh independent signs of these same means, $A_n=O(\sqrt n)$
and Theorem 2 gives true victory almost surely.

On the forced $F$ path with the paired grades, the sum after
$k$ visits is twice a sum of independent Bernoulli variables of
total mean $m_k=\sum_{i\le k}1/(2\sqrt i)\ge\sqrt k/2$.
The expectation of the exponential of the negative count is
at most $\exp[-(1-e^{-1})m_k]$ by multiplying factors and
using $1+x\le e^x$. The chance of fewer than $m_k/2$ successes
is at most $\exp[-(1/2-e^{-1})m_k]$. These probabilities are
summable, so the forced score eventually exceeds a positive
constant times $\sqrt k$. Its product of choice probabilities
is positive. Here the same diminishing bias permits wrong
monopoly under within-pair dependence. Its cumulative bound
is unbounded, so the first part of Theorem 3 does not apply.

## 7. Why the index of the verifier schedule matters

Here is an adaptive batching counterexample if the exogenous
schedule is indexed by visit rather than by draw. Use two
types, $\eta=10^{-3}$, two visits per cycle with false rates
$1/8$ then $25/32$. The first visit has size one. Set
$N=2^{160}$ and let $D_n$ be the true-minus-false gap at the
start of cycle $n$, with $D_0=-200\log N$. Set

$$ Y_n=D_n+200\log(n+N). $$

Choose the second visit's size at the **start of the cycle**,
two if $Y_n\ge0$ and one otherwise. Stop at $\tau$, the first
cycle start with $D_n\ge-5000$. Before stopping, the gap at
the second visit is at most $-4999$, so $p_T<.01$. The first
expected increment is $3/4$. Each proposal at the second visit
has expected increment $-9/16+(21/16)p_T$. The deterministic
log correction is at most $200/N$. Hence before stopping
$E[\Delta Y_n\mid\text{past}]\le-.3$ if $Y_n\ge0$ and is at
least $3/16$ if $Y_n<0$, with $|\Delta Y_n|\le4$.

Take $\lambda=.01$. At $|Y_n|\ge4$ the sign cannot reverse
strictly in one cycle. Taylor's inequality
$e^u\le1+u+u^2e^{|u|}/2$ gives a factor at most
$1-\lambda(3/16)+8\lambda^2 e^{4\lambda}<1-.0008$
in the conditional expectation of $e^{\lambda|Y|}$.
In the remaining region the next exponential is at most
$e^{.08}<2$. Iterating from $Y_0=0$ and dropping already
stopped paths gives
$E[e^{\lambda|Y_n|}\mathbf1_{\tau\ge n}]\le2501$.
Consequently

$$ \Pr(\tau<\infty)\le2501 e^{50}\sum_{n\ge1}(n+N)^{-2}
   \le 2501 e^{50}/N <1. $$

The same estimate with threshold $200\log(n+N)$ on $|Y_n|$
gives a summable error. On survival, almost surely eventually
$D_n\ge-400\log(n+N)$ and $D_n<-5000$. At the first visit
of each cycle the true probability is at least
$\tfrac12(n+N)^{-.4}$ and the false probability exceeds half.
Both types recur infinitely often by the counting fact. The
failure is on a positive-probability event. It does not
contradict Theorem 1, since two coupled histories now use
different grader probabilities at the same draw.
