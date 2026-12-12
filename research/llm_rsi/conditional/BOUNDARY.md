# When grade-dependent credit can prevent a wrong monopoly

[Registration](CYCLE15.md) · [optimal allocation](DESIGN.md) · [finite test](FORECAST.md) · [preceding proof](../parity/BOUNDARY.md)

A learner sees a list of proposals and their grades. It can
choose which evidence to emphasize after seeing both. It must
preserve the conditional expected credit of every proposal.
Even with those constraints the distribution of the next
update can change substantially. We ask which assignments of
credit guarantee eventual correct sampling against every
grader satisfying given marginal error limits.

There is a reduction to homogeneous lists. For the sharp
asymptotic test, an arbitrary strategy on lists containing more
than one proposed type makes no difference. This includes the
case of multiple competing wrong answers, where homogeneous
lists may initially be vanishingly rare. The price for this
generality is a potentially very large finite time scale.

## 1. Definitions and statement

Let the types be $T,1,\ldots,q$, where $q\ge1$ and only $T$
is correct. With finite initial real scores and $\eta>0$, at
the start of visit $n\ge1$ generate $b\ge1$ conditionally iid
proposals using

$$ p_i=\frac{\exp(\eta S_i(n-1))}{\sum_j\exp(\eta S_j(n-1))}. $$

The grader sees the whole ordered list $L$. Given the past
and $L$, each sign $z_j\in\{-1,1\}$ has mean at least $3/4$
on truth and at most $d_n\in[0,9/16]$ otherwise. The cap
sequence is deterministic. The joint grade law may depend on
the history, including all past signs, proposals and weights.
A pass gives a positive sign. After committing all grades, draw
weights $W_j\in\{0,\ldots,h\}$ with $h\ge1$ an integer and

$$ E[W_j\mid\text{full past},L,z]=1. $$

Update $S_i$ by $\Delta S_i=\sum_{j:L_j=i} W_j z_j$.
The learner may use any history-dependent weight kernel, with
one restriction. On $b$ copies of a single wrong type $i$
the function

$$ g_i(z)=E[(W\cdot z)^2\mid\text{past},L=i^b,z] $$

must be fixed, including on counterfactual sign vectors. Specify
kernels on every list and grade pattern before giving the grader
its choice. Even on these homogeneous lists the higher moments
may change with the scores. Assume the information model at every
history, including any grader state used for conditioning.
There is no foresight of the current private coins. Histories
are finite lists of past outcomes, with any additional state
in a standard Borel space so the conditional laws below exist.

Call a probability law $\nu$ on sign vectors **balanced**
when every slot has mean zero. Individual vectors in its support
need not have equal numbers of passes and rejections. Define

$$ R_i=\min_{\nu\ \text{balanced}}\sum_z\nu(z)g_i(z),\qquad
   R=\min_{1\le i\le q}R_i,\qquad
   m_n=bd_n,\qquad A_n=\sum_{s=1}^n m_s. $$

The feasible set is a nonempty compact polytope. For example
it contains the fair mixture of every vector and its negative.

**Theorem 1.** There is a grader causing a single wrong answer
to receive every future proposal with positive probability
exactly when the applicable condition below holds. When that
condition fails, every admissible grader almost surely generates
only correct proposals after some finite time.

| Case | Condition for a possible wrong monopoly |
|---|---|
| $R>0$ | $\sum_n v_n e^{-v_n^2/2}/n<\infty$, where $v_n=\max(1,A_n/\sqrt{Rn})$ |
| $R=0$ | $A_n\to\infty$ and $\sum_{j\ge0} 2^{-j}L_j<\infty$, where $L_j=\sup_{2^j\le A_n<2^{j+1}}(\log(n)/\eta-A_n)_+$, zero for an empty bin |

With grade-independent weights $g_i$ is even under a global
sign flip. Mixing a minimizing vector and its negative then
reduces $R_i$ to a minimum over single vectors, as in the
[previous boundary](../parity/BOUNDARY.md). Both leading and
second-order thresholds and their equality cases carry over
with the new $R$. The theorem makes no general prediction of
which grader wins when protection fails.

### Two reasons for the linear program

For $b=h=2$, use unit weights except on $(-,+)$, where one
slot takes weight two uniformly. The four squared moments are
4 on both equal signs, 4 on $(-,+)$ and zero on $(+,-)$.
A balanced law can give the last pattern probability at most
one half. Equal mixing of the two mixed patterns attains
$R_i=2$. A zero minimum over individual signs gives the wrong
criterion.

Conversely a balanced law need not be a mixture of antipodal
pairs. Index six slots by the edges of the complete graph on
four vertices. Use unit weights exactly when the three positive
edges form a star at one vertex. Otherwise use independent
weights zero or two equally. Every star has zero sign sum and
zero second moment under its kernel. A uniform star is balanced
since each edge meets two vertices. Thus $R_i=0$. The complement
of a star is a triangle with strictly positive second moment.
No antipodal pair can attain zero.

## 2. Control mixed lists on a failure path

Write $H=bh$, $V=\sum_{i=1}^q S_i-S_T$, and use $E_-$ for
conditional expectation given the past. Define

$$ \delta_n=m_n-E_-\Delta V. $$

Given $L$, orient true signs by a minus and let $a_j$ be each
oriented mean. Then $\delta_n$ is the conditional mean over
lists of $\sum_j(d_n-a_j)$, all terms nonnegative. In particular
$\delta_n\ge(3/4)b p_T$. For the wrong types,

$$ \sum_{i=1}^q |E_-\Delta S_i|\le m_n+\delta_n,\quad
 E_-\Delta S_i\le m_n,\quad
 \sum_i u_i E_-\Delta S_i\ge-\delta_n $$

for any past-measurable $0\le u_i\le1$. In the last inequality
only the negative parts need be bounded. These estimates use
the conditional unit means, even for a weight rule using grades.

The true-score and finite-rival arguments of [Section 2](../parity/BOUNDARY.md)
still apply. Conditional on $K$ true slots the true change has
mean at least $3K/4$ and lies in $[-hK,hK]$ even after giving
the learner access to grades. Thus $S_T$ is at least half
the cumulative true count minus a finite random constant,
all rival scores are bounded below almost surely, and whenever
$p_T$ is bounded away from zero the probability of future
exclusive true proposals is uniformly positive. On failure of
eventual true victory this gives almost surely

$$ p_T\to0,\quad V_n\to+\infty,\qquad
   p_T\ge C e^{-\eta V_{n-1}}\quad\text{eventually}. $$

Here and below $p_i$ in visit $n$ uses the previous scores.
The positive random $C$ can depend on the lower bounds for all
rivals. Since $\Delta V$ is bounded, its centered martingale
sum is $O(n^{2/3})$ almost surely by stopping its square over
dyadic horizons. On failure we therefore have

$$ \sum_{s\le n}\delta_s
  =A_n+V_0-V_n+\sum_{s\le n}(\Delta V_s-E_-\Delta V_s)
  \le A_n+O(1+n^{2/3}). \tag{1} $$

### Cost of balancing an actual grade law

For an arbitrary sign law with slot means $a_j$, flip a
majority sign in slot $j$ with probability
$|a_j|/(1+|a_j|)$ whenever it occurs. Each new slot has mean
zero. The probability of touching any slot is at most
$\sum_j |a_j|/2$ by the union bound. No independence across
the original signs is needed. On a pure wrong list $i^b$,
$\sum_j |a_j|\le m_n+\delta_{n,i}$ where
$\delta_{n,i}=\sum_j(d_n-a_j)$ conditional on this list.
Since $0\le g_i\le H^2$,

$$ E_-[(\Delta S_i)^2\mid L=i^b]
 \ge R_i-\tfrac12H^2(m_n+\delta_{n,i}). \tag{2} $$

The correction is an argument about laws. It does not change
the actual realized grades or weights.

### The softmax potential

Suppose $R>0$. Let $p_*=\max_{i\ne T} p_i$ and define the
potential using only rivals,

$$ F=\eta^{-1}\log\sum_{i=1}^q e^{\eta S_i},
\qquad u_i=p_i/(1-p_T). $$

Its gradient is $u$ and the Hessian on a direction $x$ has
quadratic form $\eta\sum_{i<j}u_i u_j(x_i-x_j)^2$, by direct
differentiation. Write $x_i=\Delta S_i$ for wrong scores.
Because $\sum_i |x_i|\le H$, along the update segment
$u_i(t)\ge e^{-\eta Ht}u_i$ by bounding each difference
$x_j-x_i$ above by $H$. Integrating the second derivative,

$$ \Delta F\ge\sum_i u_i x_i+
 c\sum_{i<j}u_i u_j(x_i-x_j)^2,\qquad
 c=\eta\int_0^1(1-t)e^{-2\eta Ht}\,dt
 =\frac{2\eta H-1+e^{-2\eta H}}{4\eta H^2}>0. $$

The quadratic term is nonnegative on every list. On a pure
$i$ list the sum is $u_i(1-u_i)x_i^2$. Retain the disjoint
pure wrong lists and apply (2). The conditional expectation
of the quadratic sum is at least

$$ R(1-p_T)^b\sum_i u_i^{b+1}(1-u_i) -
   \tfrac12H^2(m_n+\delta_n). $$

Indeed $\sum_i p_i^b\delta_{n,i}\le\delta_n$. With
$u_*=\max_i u_i$, convexity gives
$\sum_i u_i^{b+1}(1-u_i)\ge(1-u_*)/q^b$. Also
$(1-p_T)^b(1-u_*)\ge1-p_*-bp_T$, by
$(1-p_T)^b\ge1-bp_T$ and $p_*=(1-p_T)u_*$.
Putting $\alpha=cR/q^b$, $\beta=cH^2/2$ and
$\gamma=1+\beta+4\alpha/3$ yields

$$ E_-\Delta F\ge \alpha(1-p_*)-\beta m_n-\gamma\delta_n. \tag{3} $$

This holds even when there is only one rival. It has finite
but potentially poor constants for a large batch.

### Finite guarantee

For fixed $n$ and $0<\epsilon<1$ put
$t=H\sqrt{2n\log((q+2)/\epsilon)}$. Except with probability
at most $\epsilon$, on $\{V_n\ge V_0\}$,

$$ \alpha\sum_{s\le n}(1-p_{*,s})
 \le (1+\beta+\gamma)A_n+(2+\gamma)t. \tag{4} $$

This is a joint probability bound, with no division by the
probability of the conditioning event. For any of $F,V,S_i$
each increment lies in $[-H,H]$. For $F$ use that its gradient
is a probability vector. Centered log moments are at most
$\lambda^2H^2/2$ by the tilted variance argument. Multiplying
and optimizing over positive $\lambda$ gives upper tail at
most $\exp(-t^2/(2nH^2))$. Take the upper tails of the $q$
score martingales and the $V$ martingale and the lower tail
of the $F$ martingale. On their common good event,
$F_n-F_0\le A_n+t$ by the upper bound for each wrong score,
and $\sum\delta_s\le A_n+t$ when $V_n\ge V_0$. Sum (3) to
get (4). No independent visits assumption is used.

Take $\epsilon=n^{-2}$ for $n\ge2$. The sum of failure
probabilities is finite, so on failure of true victory
$\sum_{s\le n}(1-p_{*,s})=O(A_n+n^{2/3})$ almost surely.
The predictable probability of not seeing a pure wrong list
is at most $1-p_*^b\le b(1-p_*)$. Thus the cumulative cost
of arbitrary behavior on mixed lists has this same order.
This argument does not require a fixed leader or a pointwise
limit for $p_*$.

## 3. Transfer to one scalar walk

On each list, turn every negative oriented sign into a
positive sign with probability $(d_n-a_j)/(1-a_j)$, using
independent auxiliary coins. The denominator is strictly
positive since $a_j\le d_n\le9/16$. Call the resulting vector
$Y$. Use the **original** signs to choose the law of $W$,
independently of the auxiliary coins given history, list and
original signs. Define

$$ X_n=W\cdot Y,\quad U_n=\sum_{s\le n}X_s,\quad
 G_n=U_n-(V_n-V_0). $$

Each lifted sign has conditional mean $d_n$ given the list
and history. Unit conditional mean credit gives $E_-X_n=m_n$.
Because the lift only changes negatives to positives,
$0\le\Delta G_n\le2H$ and $E_-\Delta G_n=\delta_n$.
Concavity gives $1-e^{-\eta x}\ge x(1-e^{-2\eta H})/(2H)$
for $0\le x\le2H$. Telescope the expectation of
$e^{-\eta G_{n-1}}-e^{-\eta G_n}$ to get
$\sum_n e^{-\eta G_{n-1}}\delta_n<\infty$ almost surely.
Using the lower bounds on $\delta_n$ and $p_T$ shows that
failure of eventual true victory implies almost surely

$$ \sum_{n\ge0}e^{-\eta U_n}<\infty. \tag{5} $$

The auxiliary walk need not be a legal grade process on a
forced homogeneous list. Its first two conditional moments,
bounded integer increments and the pathwise implication (5)
are what we will use. Here $E_-$ also conditions on past
auxiliary outcomes. They are generated from past data and
independent randomness and are never fed into the original
kernels. Thus the original conditional laws remain unchanged.

### Positive minimum

We have $|X_n^2-(\Delta V)^2|\le 2H\Delta G_n$. On pure
wrong lists $\Delta V=\Delta S_i$. Sum (2), dropping the
nonnegative contribution of all other lists. This yields

$$ E_-X_n^2\ge R[1-b(1-p_*)]
       -\tfrac12H^2(m_n+\delta_n)-2H\delta_n. \tag{6} $$

Represent the bounded integer law of $X_n$ by the exact
[stopped walk construction](../parity/BOUNDARY.md#exact-embedding).
In brief, preserve mass and mean while eliminating support
points in both directions to express it as a mixture of
two-point laws spanning $m_n$. In the chosen interval,
independently round $m_n$ to a neighboring integer $J_n$ with
the correct mean, then read a fair walk to the first endpoint.
Sample the whole remaining history conditionally on this
endpoint. The fair stream remains unused beyond each stopping
time. This realizes the original joint law with

$$ U_n=A_n+B_{T_n}+D_n,\quad D_n=\sum_{s\le n}(J_s-m_s),\quad
 E_-\Delta T_n=E_-X_n^2-m_n^2-\operatorname{Var}(J_n). $$

Here $B$ is the fair walk and $T$ counts its steps. The last
identity follows by stopping the squared position minus time.
Intervals have length at most $2H$, so the durations have
uniformly bounded conditional second moments. Rounding variance
is at most $m_n$, and $m_n^2\le b m_n$. Stopping centered
martingale squares on successive dyadic variance budgets
gives $D_n=O((1+A_n)^{2/3})$ and a clock error from its
predictable sum of $O(n^{2/3})$ almost surely. Indeed the
probability of exceeding $s^{2/3}$ at variance budget $s$
is at most $s^{-1/3}$. Combining (1), (4) and (6), **on
failure** almost surely

$$ T_n\ge Rn-O(A_n+n^{2/3}). $$

This event-specific bound suffices. Put $a_t=A_{\lceil t/R\rceil}$
and $w_t=\max(1,a_t/\sqrt t)$. If the first series of Theorem 1
diverges, [the fair-walk crossing estimate](../parity/BOUNDARY.md#transfer-of-crossings)
gives infinitely many $t$ with
$B_t\le-(w_t+1/w_t)\sqrt t$ and $w_t=O(\sqrt{\log\log t})$
almost surely. Work on the intersection of this probability-one
event and failure. Eventually for each such $t$ the clock
reaches $\lfloor t-t^{3/4}\rfloor$ by $N=\lceil t/R\rceil$,
since $A_N=a_t$ and even with the path-dependent constant
the error is $O(t^{2/3})=o(t^{3/4})$ on these active times.
At the first such visit $n$ we have
$A_n\le a_t$. From the target walk time to $T_n$ the walk
stays in the same exit interval. Its change there is at most
$2H$. From the target to $t$ the walk change is $O(t^{7/16})$
almost surely by the bounded increment estimate with tail
$2\exp(-c_0t^{1/8})$ for a constant $c_0>0$. Both errors
and $D_n$ are $o(\sqrt t/w_t)$. Thus $U_n<0$ infinitely often,
contradicting (5). Each fixed $T_n$ is finite almost surely
by the geometric exit bound, so the selected indices tend to
infinity. No conditional independence of the failure
event and the clock is assumed.

### Zero minimum

Necessity uses only (5) and the martingale $M_n=U_n-A_n$.
For clarity, suppose $\sum_{n\ge0}e^{-\eta U_n}\le C$ with
probability $p>0$, $C\ge1$. Stop when the partial sum first
exceeds $C$, at $\sigma$. With $L=\log(C)/\eta$, $U$ remains
at least $-L-H$ up to this stop. Bounded $A$ would make the
stopped martingale bounded below, yet tend to infinity on
the event of probability $p$, impossible by the lower limit
inequality in expectation. Hence $A_n\to\infty$. For every
$n<\sigma$, some $U_k$, $1\le k\le n$, is at least
$\log(n)/\eta-L$. Take a maximizing $n_j$ in each bin with
$L_j>L$, and stop $M$ at the earliest of $n_j$, $\sigma$
and a hit of level $L_j-L$. The hit is guaranteed if the
budget survives through $n_j$ by monotonicity of $A$.
Stopping the mean at zero therefore yields

$$ p(L_j-L)\le E[(L+H+A_\sigma)\mathbf1_{\{\sigma\le n_j\}}]. $$

For each finite $\sigma$, contributing bins have
$2^{j+1}>A_\sigma$ and the sum of $2^{-j}$ there is at most
$4/\max(1,A_\sigma)$. Summing the bound with these weights
and adding back the summable $2^{-j}L$ proves necessity.

## 4. Achievability in both cases

Choose a minimizing rival $i$ and a balanced law $\nu$
attaining $R_i=R$. On a forced path of lists $i^b$ generate
the signs as follows. Use all positive signs with probability
$d_n$ and otherwise draw from $\nu$. Every slot has the
required mean. For this construction let $U$ denote the
actual cumulative score change of $i$. Conditional on the past,
the mean increment is $m_n$ and the second moment is
$(1-d_n)R+d_n g_i(\mathbf1)=R+O(m_n)$.

For $R>0$, the clock in Section 3 now satisfies
$|T_n-Rn|=O(A_n+n^{2/3})$ almost surely. When the series
converges the [upper crossing argument](../parity/BOUNDARY.md#transfer-of-crossings)
then gives $U_n\ge n^{1/4}$ eventually and (5). The proof
uses only this two-sided clock bound, the rounding estimate
and nondecreasing deterministic $A_n$ with bounded increments.
Use the increment estimate on the probability-one intersection
for every positive integer window multiplier. This covers any
finite random constant in the clock error.

For $R=0$, under $\nu$ the increment vanishes almost surely.
Thus this mixture gives a quiet law with variance at most
$d_n H^2$. A second law uses all equal signs, positive with
probability $(1+d_n)/2$. Its conditional variance is at
least $b^2(1-d_n^2)$ by conditioning on the common sign and
using unit credit means. These are precisely the two bounds
of the [intermittent variation proof](../parity/BOUNDARY.md#sufficiency-by-intermittent-variation).
On entering bin $D=2^j$ use the second law until $U-A$
exits $(-D/2,L_j+2D^{3/4})$ or the bin ends, then the quiet
law for its remainder. The construction uses public past
realized scores. The cited stopped-square argument gives
expected active duration $O(D^2)$, summable lower exit
probabilities and quiet drawdowns above $D^{3/4}$ with
probability $O(D^{-1/2})$. These estimates do not require the
conditional weight law to be stationary. Active costs are
summable in expectation and outside finitely many exceptional
bins the quiet costs are at most $(1+\log u)e^{-\eta D^{3/4}}$
for last visit $u$, with $\log u\le\eta(2D+L_j)=O(D)$.
Thus (5) holds almost surely.

In either case the original process can use these signs
whenever it has seen only $i$ and again sees $i^b$.
Elsewhere give perfect grades. All proposals equal $i$ forever
with probability

$$ E_{\rm forced}\prod_{n\ge1}(1+C_i e^{-\eta U_{n-1}})^{-b},
\qquad C_i=\sum_{j\ne i} e^{\eta(S_j(0)-S_i(0))}. $$

This follows by multiplying the list probabilities on finite
prefixes and taking the bounded limit. The product is positive
under (5) since $\log(1+x)\le x$ for $x\ge0$. This proves
the claimed alternative.

## Scope

The result is minimax over admissible graders. It only uses
the conditional credit law on homogeneous wrong lists to
state the boundary. Unequal transient performance on mixed
lists is fully compatible with it. Multiple correct types without
score pooling, a cap chosen adaptively by the grader, and permanently
hidden past scores require care. In particular the theorem allows
changes on mixed lists and does **not** allow arbitrary changes
of the homogeneous second moments. The transfer to training
applies to the projected first decision with exact softmax
sampling. It gives no guarantee on learned later decisions,
six-visit gains or output diversity.
