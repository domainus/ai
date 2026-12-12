# A sharp boundary for correlated verification

[Registration](CYCLE14.md) · [exact checks](certificate.py) · [preceding timing result](../temporal/TIMING.md)

Grading copies of an answer separately can hide the dependence
that matters to a learner. If the false pass rate is one half,
the grader can pass half the copies on every visit. Then unit
weights give a deterministic update of zero. Moving the false
pass rate just above one half can make almost all updates zero
and a sparse set of them positive. Independent grading at the
same rates gives the wrong answer a much less reliable lead.

This note asks when the learner can rule out the bad outcome
*uniformly over grade dependence*. It distinguishes cancelling
all noise from reducing the amount of noise. They lead to
different tests, even for the same sequence of verifier errors.

## 1. Experiment and boundary

Fix a finite set of types with a single correct type $T$ and
at least one wrong type. At the start of visit $n\ge1$ let the
scores be $S_i(n-1)$, with arbitrary finite initial values.
Use $b\ge1$ conditionally independent proposals with probabilities

$$ p_i=\exp(\eta S_i)/\sum_j\exp(\eta S_j),\qquad \eta>0. $$

Conditional on history and the *entire* list, the sign $Z_j$
of slot $j$ has expectation at least $3/4$ if correct, at
most $d_n\in[0,9/16]$ otherwise. A sign is $+1$ for a pass and
$-1$ for a rejection. The deterministic sequence $d_n$ may have
arbitrary jumps. No constraints relate the signs of different
slots except these conditional means. The grader may use all past signs
and realized weights. Only current and future weight draws
are private at grading time. The zero-minimum construction
uses feedback from past scores. This proof makes no necessity
claim about access to past weights at the critical rate.

After all signs are fixed the learner independently draws a
fresh weight vector $W$ from a fixed law on
$\{0,\ldots,h\}^b$, $h\ge1$ an integer, with $E W_j=1$ for
each slot. No independence is assumed *within* this vector.
Add $W_jZ_j$ to the score of the type drawn in slot $j$.
Conditional on the complete signs and proposals the expected
score change is exactly the unit-weight update. This does not
give equality of expected softmax probabilities.

Let $m_n=bd_n$, $A_n=\sum_{s\le n}m_s$ and

$$ R=\min_{z\in\{-1,1\}^b} E[(W\cdot z)^2]. $$

**Theorem 1.** There exists an admissible grader for which a
single wrong type has positive probability of eventually
receiving every proposal if the applicable condition below
holds. If it fails, every admissible grader almost surely
eventually receives only correct proposals.

* **Positive minimum.** With $v_n=\max(1,A_n/\sqrt{Rn})$,
  require $\sum_{n\ge1} v_n e^{-v_n^2/2}/n<\infty$.
* **Zero minimum.** Require $A_n\to\infty$ and
  $\sum_{j\ge0}2^{-j}L_j<\infty$, where $L_j$ is the supremum
  of $(\log n/\eta-A_n)_+$ over $2^j\le A_n<2^{j+1}$.
  Use zero for an empty bin.

This is a classification of uniform protection. On the
unprotected side it asserts the existence of a failing channel.
A perfect grader is still allowed there. There is no implication
that every individual adaptive process reaches an exclusive
winner, or that a practically useful time to recovery follows
from almost sure protection.

## 2. Reduce failure to a scalar process

Here and below, pre-visit probabilities and expectations use
the full history through the preceding visit. On a **forced
list**, consider any sign kernel with each conditional *mean*
exactly $d_n$ before the private weights. It can depend on
auxiliary history. Let $Y$ denote its sign vector, $X_n=W\cdot Y$
and $U_n=\sum_{s\le n} X_s$ with $U_0=0$.

We first show that any positive chance of failure of eventual
true victory implies that some such process satisfies

$$ \Pr\left(\sum_{n\ge0}e^{-\eta U_n}<\infty\right)>0. \tag{1} $$

Conversely (1) gives positive probability of exclusive wrong
sampling **from the start**. Use this kernel whenever the entire
list consists of a particular wrong type $F$ and this has been
true on all earlier visits. On other histories grade perfectly.
Any extra randomness can be simulated by the grader as it goes,
using its past signs and the previous public weights. The chance
of the first $N$ all-$F$ lists equals the forced expectation of

$$ \prod_{n=0}^{N-1}(1+C e^{-\eta U_n})^{-b},\qquad
C=\sum_{i\ne F}\exp(\eta(S_i(0)-S_F(0))). $$

This follows by conditioning one list at a time. The product
has positive limit exactly for a finite series, since
$x/2\le\log(1+x)\le x$ for $0\le x\le1$ and larger terms cost
at least $\log 2$. Taking decreasing limits proves the claim.

### Why every rival score is bounded below

Let $K$ be the number of true proposals this visit, $Z$ their
weighted score change, and $N_T$ their cumulative count.
Conditional on the list, $E Z\ge3K/4$, $|Z|\le hK$. For
$\lambda=1/(4bh^2)$,

$$ E e^{\lambda(-Z+K/2)}
 \le \exp(-\lambda K/4+\lambda^2 h^2K^2/2)\le1. $$

Indeed the log moment generating function of the centered
increment has zero value and slope at zero and second derivative
equal to a tilted variance bounded by $h^2K^2$. Multiply the
conditional estimates along visits. Stopping the resulting
nonnegative supermartingale on first exceeding $a$ through any
finite horizon bounds the hitting probability by $1/a$.
Therefore almost surely $S_T\ge N_T/2-C_1$ at all visit
boundaries, for a finite path-dependent constant.

For any fixed $L$, while $S_i\le L$,

$$ p_i\le e^{\eta(L+C_1)}p_T e^{-\eta N_T/2}. $$

The last two factors are summable over visits almost surely.
In fact the expectation of their sum times $b$ equals the
expectation of the sum with $b p_T$ replaced by $K$.
Each additional true proposal contributes an exponentially
decreasing term, with an extra factor at most $e^{\eta b/2}$
for counting from the start of its visit. Thus $i$ is proposed
only finitely often from below $L$. For clarity, when the sum
of conditional probabilities is finite, stop *before* adding
a term taking it above an integer bound. The expected stopped
count is bounded by that integer. Take the union over bounds.

Use all integer $L$. An infinitely proposed type must tend to
infinite score, since once below a floor it cannot move before
another proposal. A finitely proposed type ends with a finite
constant score. In particular each rival has a pathwise lower
bound. This is essential when summing their scores.

### Failure forces small true mass

Whenever $p_T\ge\epsilon>0$, impose all-true lists starting now.
The conditional sign assumptions still hold along every finite
such prefix since all softmax probabilities are positive. The
same stopped exponential estimate gives probability at least
$1/2$ that the true score gains at least $kb/2-C_2$ after
every $k$ further visits, where $C_2=(\log2)/\lambda$. The
rivals are fixed along this branch. The product above, with
initial inverse odds at most $1/\epsilon$ and this linear gain,
gives a strictly positive lower bound on eventual true victory
uniformly over such histories. The conditional probabilities
of that event converge almost surely to its indicator. One
elementary proof uses bounded martingale convergence by
upcrossings followed by approximation of the event by finite
histories, as in [Section 2 of the timing proof](../temporal/TIMING.md).
Thus on failure $p_T\to0$ almost surely. With
$V=\sum_{i\ne T} S_i-S_T$, finiteness of the set of rivals
and their lower bounds imply $V\to+\infty$ and eventually

$$ p_T\ge C_3 e^{-\eta V} $$

for a positive random constant $C_3$. Indeed each summand
$e^{\eta(S_i-S_T)}$ in the inverse probability is at most
$e^{\eta V}$ times a finite pathwise constant.

### Spend the excess drift before applying the series test

Orient each raw sign so that it contributes to $V$, flipping
its sign on true proposals. For a slot of conditional mean
$a\le d_n$, flip a negative oriented sign to positive with
probability $(d_n-a)/(1-a)$ using fresh coins **before** $W$.
The resulting $Y$ has each mean $d_n$ and it dominates the
oriented signs coordinatewise. A forced process may include
the whole simulated original list and history as auxiliary
randomness. Define $G_n=U_n-(V_n-V_0)$. Then

$$ 0\le\Delta G_n\le 2bh,\qquad
E[\Delta G_n\mid\text{past}]\ge(3/4)b\,p_T. $$

The latter uses unit marginal weights and $d_n\ge0$. By
concavity, $1-e^{-\eta x}\ge x(1-e^{-2\eta bh})/(2bh)$ on
this interval. Telescope $e^{-\eta G_{n-1}}-e^{-\eta G_n}$
in expectation. It follows that
$\sum_n e^{-\eta G_{n-1}}p_T<\infty$ almost surely. On failure
the preceding lower bound turns this into (1). Mere divergence
of $V$ to infinity would not have sufficed.

## 3. Positive minimum and the random clock

Here $E[X_n\mid\text{past}]=m_n$ and
$E[X_n^2\mid\text{past}]\ge R$. The second fact conditions
on the realized signs before drawing weights. To approach the
minimum use all signs positive with probability $d_n$,
otherwise take a minimizing $z$ or $-z$ equiprobably. Then
$E[X_n^2\mid\text{past}]=R+O(m_n)$ uniformly.

### Exact embedding

Every integer law in $[-bh,bh]$ with mean $m$ is a mixture of
two-point laws bracketing $m$, allowing the singleton $m$.
For three occupied atoms one can perturb their masses in a
nonzero direction preserving mass and mean. Move separately
in both directions to the first zero. The original law is a
convex combination of the two resulting laws with smaller
support. Induction proves the assertion. A fixed order of
atoms makes this a measurable procedure.

Select that pair $l,u$ conditionally on the past. Independently
round $m_n$ to an integer $J_n$ on the two neighboring integers
with mean $m_n$. Both possible starts lie in $[l,u]$.
Start a simple symmetric walk there and stop at the first
endpoint, possibly at time zero. A run of $2bh$ equal steps
suffices to exit, so durations have uniformly bounded second
moments even conditionally. The stopped position has the
required two-point law after averaging over $J_n$, by the
martingale property. Simulate any remaining history from its
original conditional law given the endpoint. The next step
starts with fresh randomization. Equivalently take a single
independent fair sign stream and read it in order. This preserves
the full observable process even if future grades use the
history. Denote its walk by $B_t$ and total used time by $T_n$.

With $D_n=\sum_{s\le n}(J_s-m_s)$,

$$ U_n=A_n+B_{T_n}+D_n,\qquad
 E[\Delta T_n\mid\text{past}]=E[X_n^2\mid\text{past}]-m_n^2-
 \operatorname{Var}(J_n). $$

For the second identity stop the square of the walk minus
elapsed steps. Bounded stopped positions and finite expected
times justify passing from bounded stops. The rounding variance
is at most $m_n$ including at zero. Hence almost surely

$$ |D_n|=O((1+A_n)^{2/3}),\qquad
 T_n\ge Rn-O(A_n+n^{2/3}). \tag{2} $$

For the specified minimizing mixture the clock also has the
matching upper bound. To see the errors directly, a centered
sum of martingale differences of total predictable variance at
most $s$ crosses absolute level $s^{2/3}$ with probability at
most $s^{-1/3}$ by stopping its square. Apply this at dyadic
bounds on $1+A_n$ for rounding and on $n$ for the clock,
allowing a uniform constant in the latter. The probabilities
are summable. If $A_n$ stays bounded take a supremum over
finite horizons and let the level grow. Finally
$m_n^2\le b m_n$ yields (2).

### Transfer of crossings

Write $a_t=A_{\lceil t/R\rceil}$, $w_t=\max(1,a_t/\sqrt t)$
for positive integer walk times. The series in Theorem 1 has
the same convergence as $\sum w_t e^{-w_t^2/2}/t$. Indeed,
integrate the latter expression over continuous time with the
same ceiling convention, grouping either by unit intervals or
by intervals of length $R$. Across either interval the squared
standardized threshold changes by $O(1)$ because the numerator
has bounded increments and is $O(t)$. The prefactor also changes
by a bounded ratio. This works for $R<1$ and $R>1$.

For $2^k\le t<2^{k+1}$ use active times
$w_t\le5\sqrt{\log(k+2)}$. Apply the fair-walk estimates of
[Sections 4 and 5](../temporal/TIMING.md) to $-B_t$.

* If the series diverges, almost surely there are infinitely
  many active $t$ with $B_t\le-(w_t+1/w_t)\sqrt t$.
* If it converges, almost surely there are only finitely
  many active $t$ with $B_t\le-(w_t-2/w_t)\sqrt t$.

The fair-walk part of that derivation only uses that $a_t$
is nondecreasing. In brief, the fair tail at standardized
level $w$ is of order $q(w)=e^{-w^2/2}/w$ uniformly on the
active range, even after the indicated perturbations for
large $w$. The covering by windows of order $2^k/w^2$ gives
summable crossing probabilities in the convergent case. In
the other direction the count weighted by $w^2/2^k$ has
second moment at most a constant times its mean, and the
dyadic dependence estimate gives infinitely many crossings.
The omitted deterministic terms have summable mass.

Two useful almost sure estimates are
$|B_t|\le4\sqrt{t\log(k+2)}$ eventually and
$\max_{|s-t|\le C t^{3/4}}|B_s-B_t|=O(t^{7/16})$ for every
fixed $C$. For the first use the maximum through $2^{k+1}$
and the centered exponential estimate, with error at most
$2(k+2)^{-4}$. For the second the probability at each $t$
is bounded by a polynomial times $\exp(-c_C t^{1/8})$
by union over the indicated increments.

In the divergent case take such an active crossing $t$ and
$N=\lceil t/R\rceil$. By (2) and $A_N=a_t$ the clock reaches
$\lfloor t-t^{3/4}\rfloor$ by $N$ eventually. Choose $n$
to be the first such crossing of this clock value. The walk
from that time to the endpoint $T_n$ varies by at most $2bh$,
since it is inside the same exit interval. Thus $A_n\le a_t$,
$B_{T_n}=B_t+O(t^{7/16})$, and
$D_n=O((1+a_t)^{2/3})=o(\sqrt t/w_t)$. The extra $1/w_t$
in the crossing forces $U_n<0$ infinitely often. This pathwise
argument does not select fair-walk increments independently of
their stopping times. It rules out (1) for all kernels.

In the convergent case use the minimizing mixture. For
$A_n>n^{3/4}$, (2), $T_n=O(n)$ and the walk bound give
$U_n\ge A_n/2$ eventually. Otherwise set $t=\lfloor Rn\rfloor$.
Then $a_t\le A_n$, $|T_n-t|=O(t^{3/4})$ and $|D_n|=O(\sqrt n)$.
At inactive times $A_n\ge5\sqrt{t\log(k+2)}$ gives more than
enough margin against both errors and the walk bound. At active
times $A_n=a_t+O(1)=O(\sqrt{t\log(k+2)})$, so again
$|D_n|+|B_{T_n}-B_t|=o(\sqrt t/w_t)$. The lower bound on $B_t$
gives $a_t+B_t\ge\sqrt t/w_t$ even when $w_t=1$. Hence
$U_n\ge n^{1/4}$ eventually, giving (1) almost surely.

This proves the positive-minimum part. For
$A_n=c\sqrt{2Rn\log\log n}+O(1)$, $c>0$, the terms have
order $\sqrt{\log\log n}/[n(\log n)^{c^2}]$.
Replacing the envelope by
$\sqrt{2Rn(\log\log n+a\log\log\log n)}+O(1)$ gives order
$1/[n\log n(\log\log n)^{a-1/2}]$. Integrating with the
successive substitutions $\log n$ and $\log\log n$ gives
strict thresholds $c>1$ and $a>3/2$. Both equality cases
are protected. Initial bounded changes have no effect.

## 4. A different test when exact cancellation is possible

Write $M_n=U_n-A_n$, a martingale with increments bounded in
absolute value by $B=2bh$. The necessity argument here applies
to all $R$. The construction of a successful kernel uses $R=0$.

### Necessity by a single stopped budget

If (1) holds choose $C\ge1$ so that
$F=\{\sum_{n\ge0}e^{-\eta U_n}\le C\}$ has probability
$p>0$. Set $L=\log(C)/\eta$ and let $\sigma$ be the first
time the partial sum exceeds $C$. Before $\sigma$, $U_n\ge-L$,
and on $\sigma<\infty$, $U_\sigma\ge-L-bh$. If $A$ stays
bounded then the stopped martingale is bounded below, yet
it tends to infinity on $F$. Adding a constant and taking
the lower limit in expectation contradicts its fixed mean.
Thus $A$ diverges, making each occupied bin finite.

On $F$, for every $n\ge1$ one of $U_1,\ldots,U_n$ is at
least $\log(n)/\eta-L$. By monotonicity of $A$ this forces
a hit of level $\log(n)/\eta-A_n-L$ by $M$ through time $n$.
In bin $D=2^j$ take a maximizing time $n_j$ for any positive
deficit, and put $l_j=(L_j-L)_+$. For $l_j>0$ stop $M$ at
the earliest of $n_j$, $\sigma$ and the first hit of $l_j$.
On $F$ the stopped value is at least $l_j$. On all paths that
remain within the budget through $n_j$ the same maximum argument
applies. Negative contributions can therefore only come at
budget exhaustion. The stopped mean is zero, so

$$ p l_j \le E[(L+bh+A_\sigma)\mathbf1_{\sigma\le n_j}]. $$

Divide by $D$ and sum. For each finite $\sigma$ the contributing
bins satisfy $2D>A_\sigma$. The geometric sum of $1/D$ there
is at most $4/\max(1,A_\sigma)$. The right side is summable
and adding back the constant $L$ per bin is harmless. This
proves necessity without any regularity of $d_n$.

### Sufficiency by intermittent variation

A minimizing vector $z$ now satisfies $W\cdot z=0$ almost
surely. There are two available kernels, each with the required
slot means.

* The quiet kernel uses all positive signs with probability
  $d_n$, otherwise $z$ or $-z$ equally. Its conditional
  increment variance is at most $d_n(bh)^2=O(m_n)$.
* The variable kernel gives every slot the same fair-or-biased
  sign, positive with probability $(1+d_n)/2$. Its conditional
  variance is at least $b^2(1-d_n^2)$ by $E\sum W_i=b$.
  This has a positive uniform lower bound.

Ignore finitely many early bins using either kernel. Eventually
every bin is occupied because $A$ diverges by bounded increments.
Write $s+1,\ldots,u$ for the visits of a bin $[D,2D)$.
At entry use the variable kernel until $M$ leaves

$$ (-D/2,H_j),\qquad H_j=L_j+2D^{3/4}, $$

or the bin ends, whichever comes first. Call this time $\tau$,
taking $\tau=s$ if already outside. For the rest of the bin
use the quiet kernel. The thresholds are known from the
deterministic schedule, while stopping may use past weights
and signs. Since $\sum_j H_j/D<\infty$, eventually $H_j\le D$.

We detail why a failed visit to the upper barrier does not
invalidate later bins. Write $a_j=E M_s^- = E M_s^+$ by the
zero unconditional mean at the deterministic start. Bounded
overshoot and optional stopping yield

$$ E M_\tau^-=E M_\tau^+\le a_j+H_j+B. $$

The quiet part has expected absolute change at most $C_4\sqrt D$
by summing conditional variances, since $\sum_{s<n\le u}m_n
\le D+b$. Thus $a_{j+1}\le a_j+H_j+B+C_4\sqrt D$.
Summing this recursion against $2^{-j}$ gives
$\sum_j a_j/D<\infty$. Consequently the probability of a lower
exit, including a bad start, is at most $2(a_j+H_j+B)/D$,
summable. Also $E(\tau-s)=O(D^2)$. Conditional on starting
inside, the stopped square displacement from the start is
bounded by $(2D+B)^2$, and its expectation is the expected
sum of conditional variances, each bounded below while active.
Starting outside costs zero visits.

During the variable part $U_n\ge D/2-B$ even on its last
step. The expected total series cost of these visits is bounded
in late bins by a constant times $\sum_j D^2 e^{-\eta D/2}$.
By the same stopped square argument the probability of a quiet
drawdown exceeding $D^{3/4}$ is $O(D^{-1/2})$. Outside the
summably many exceptional events, the bin either ends during
the variable part or starts its quiet part at or above $H_j$.
At every quiet visit,

$$ U_n\ge A_n+L_j+D^{3/4}\ge \log(n)/\eta+D^{3/4}. $$

Its bin contributes at most
$(1+\log u)e^{-\eta D^{3/4}}$, summable since
$\log u\le\eta(2D+L_j)$. The finitely many exceptional bins
are finite. This gives the series in (1) almost surely.

### Why equality differs

For $A_n=c\log n+O(1)$, $c>0$, the deficits are bounded when
$\eta c\ge1$. When $\eta c<1$ they grow at least linearly in
$D$ in all sufficiently late bins. At equality feedback
really changes this test. Suppose the sign kernels ignore
past grades and weights, with fresh independent draws across
visits at the stipulated means. Then the weighted increments
are independent. Finiteness of the series
is then a tail event. It is independent of each finite prefix,
hence of itself by monotone approximation. A positive chance
would imply probability one.

If the total increment variance is finite, the centered sum
converges almost surely by the square maximum bound on tails
starting with remaining variance below $2^{-3j}$ and threshold
$2^{-j}$. The series then diverges by comparison with the
harmonic series. Otherwise let $v=E M_n^2\to\infty$. Expanding
the fourth power by independence and centering gives
$E M_n^4\le B^2v+3v^2$. Hölder gives
$E|M_n|\ge v^{3/2}/\sqrt{E M_n^4}$, and hence
$E M_n^-=E|M_n|/2$ is at least a constant times $\sqrt v$.
Cauchy–Schwarz forces $\Pr(M_n\le0)$ bounded below. But
summability requires $\sum_n\mathbf1_{M_n\le0}/n<\infty$.
Dividing partial sums by the harmonic sum and taking expectations
contradicts this lower bound. This excludes independence, not
all procedures specified in advance. A precommitted policy may
still use feedback.

## 5. The best private allocation

Let $e=b\bmod2$, $r=b\bmod h$, $D=b-1+e$. For an iid draw
$V$ equal to $h$ with probability $1/h$ and zero otherwise,
$E V=1$ and $\operatorname{Var}(V)=h-1$.

**Theorem 2.** The largest attainable $R$ is

$$ R_* = bh-\frac{b^2-bh+r(h-r)}{D}. $$

Draw the size $J$ by nearest-integer randomized rounding of
$b/h$. Select a uniform $J$-subset of the slots, giving its
members weight $h$ and all others zero. This **quota** attains
the bound. If one additionally insists on $\sum_i W_i=b$
almost surely the optimum is $R_*-r(h-r)$.

**Proof.** Write $S=\sum_i W_i$, $Q=\sum_i W_i^2$. Average
over a uniform balanced sign vector, meaning
$|\sum z_i|=e$. For $b>1$ its cross moment on two distinct
slots is $(e-b)/[b(b-1)]=-1/D$ by squaring the sum. Thus

$$ R \le E[(1+1/D)Q-S^2/D]. $$

This identity for the average works for $b=1$ by direct
substitution. For $S=kh+a$, $0\le a<h$, the maximum $Q$ is
$kh^2+a^2$. Moving mass from the smaller of two interior
weights to the larger increases their sum of squares until
one reaches an endpoint. With this maximum the expression
inside the expectation is $a(h-a)$ below the chord between
the values at $kh$ and $(k+1)h$. The chord slopes are
$h-2kh/D$, strictly decreasing as $k$ grows. Thus the
piecewise linear upper envelope is concave. The supporting
line at $E S=b$ bounds its expectation by the value there,
giving $R_*$. With $S=b$ fixed we lose exactly $r(h-r)$.

The quota has mean one on each slot and sits on the relevant
chord endpoints. For fixed total, uniformly permute
$\lfloor b/h\rfloor$ weights of $h$, a remainder $r$ when
positive and zeros to fill the list. For either permutation
the cross moments are constant and nonnegative. Thus the
expected square depends on the signs only through a constant
plus a nonnegative multiple of $(\sum z_i)^2$. The balanced
average is the minimum and both bounds are attained. This
also covers $h>b$ and $h=1$. The result optimizes the
asymptotic protection parameter, with no assertion of finite
horizon optimality or superiority to a smaller cap on
well-graded inputs.

### Public blocks versus private shuffling

With deterministic unit weights $R=e$. For independent copies
of $V$ on individual slots, $R=e+(h-1)b$ by adding variances.
A single shared $V$ gives $he$. If instead each member of a
public group uses its group's independent $V$, the expected
square for fixed signs is

$$ (\sum z_i)^2+(h-1)\sum_g(\sum_{i\in g}z_i)^2. $$

Let $o$ count the odd groups. Minimize by balancing every even
group, giving each odd group a net sign of magnitude one, and
balancing those signs. This yields $R=e+(h-1)o$. Under an
independent hidden random permutation into groups define
$\rho=\sum_g b_g(b_g-1)/[b(b-1)]$ for group sizes $b_g$,
taking zero for $b=1$. Two different slots share a group with
probability $\rho$. Expanding the squares gives

$$ R=e+(h-1)[(1-\rho)b+\rho e]. $$

The second moments change while every slot marginal and the
whole distribution of total credit stay fixed. Revealing the
quota before grading can destroy the result. For $b=16,h=8$
the selected pair can always receive opposite signs, except
when all signs are positive with probability $d_n$. Use fair
random orientations on cancellation and fair unused signs.
Each slot even conditional on the weights has mean $d_n$, yet
the quiet increments vanish except on the positive event.
For $A_n=c\log n+O(1)$ with $\eta c>1$, the quiet variance
is $O(A_n)$ cumulatively. The dyadic stopped-square argument
gives $U_n=A_n+O((1+A_n)^{2/3})$ almost surely. Then (1)
holds. A fresh hidden quota instead has $R=1792/15$ and
protects truth at every finite $c$.

### Why the drift must be exogenous

Set $b=1$, $h=2$, $W=2$ or zero equally. Allow a predictable
mean $d_n=\tfrac12\mathbf1_{\{U_{n-1}< n^{1/3}\}}$ on the
forced wrong path, with fresh signs of that mean. Then $R=2$
but applying the divergent-series rule pathwise to the
realized $A$ gives the wrong prediction.

Indeed $M_n=U_n-A_n$ has bounded centered increments. Almost
surely for all sufficiently large $n$ every suffix ending
at $n$ of length at least $C\log n$ has centered sum at least
minus one quarter of its length. The exponential bound for
each suffix is $e^{-c\,\text{length}}$ and summing first over
lengths and then over $n$ proves this for large enough $C$.
Take the last inactive step $k\le n$. At that step
$U_k\ge k^{1/3}-2$. If none exists, start from zero at $k=0$.
All later steps have mean one half. For a long suffix the gain
is at least $(n-k)/4$, and for a short one the loss is at most
$2C\log n$. Since $(n-k)^{1/3}-(n-k)/4$ is bounded above,
$U_n\ge n^{1/3}-O(\log n)$. Thus (1) holds.

At the last active step $s\le n$,
$A_n=A_s\le n^{1/3}+1/2+\max_{j\le n}|M_j|$.
The square maximal estimate gives
$\limsup_n\Pr(A_n>K\sqrt n)\le C'/K^2$. Convergence of the
test series would force the harmonic-weighted proportion
of $A_n\le K\sqrt n$ to tend to zero for every fixed $K$.
On that event the complementary proportions tend to one,
so by the expectation lower-limit inequality its probability
is at most $C'/K^2$. Send $K$ to infinity. No deterministic
upper schedule with the asserted small growth has been used
in this counterexample.

## 6. Predictions for actual grade panels

In the registered public experiment the favored wrong grade
has mean sign $d_n=1/[2(n+5)]$. On a forced all-favorite list
of length $b=176$ or $184$, each eight-slot group has four
passes plus an independent Bernoulli of mean $2/(n+5)$.
The unit score increment is twice the number of those extra
passes. If a whole group shares a multiplier, its deterministic
balanced contributions still cancel. Both rules have mean
$bd_n$ and variance $O(bd_n)$, by independence between groups
and bounded multipliers. Thus almost surely
$U_n=(b/2)\log n+O((1+\log n)^{2/3})$ as in Section 5.
Since $(b/2)\log(65/64)> b/130>1$, (1) holds for this actual
channel. The strict first inequality integrates $1/x$ from
64 to 65. The same forced-list product works with the actual
kernels on all other lists. In contrast, the shuffle, drop
and quota laws have $R>0$ and $A_n=o(\sqrt n)$. Theorem 1
protects truth even against arbitrary admissible dependence
with this drift cap. This is a statement about the projected
first decision under indefinite continuation with real
arithmetic. Six-step effects require separate tests.

The examiner fixes a saved error and assigns an even or odd
number of copies. At rate one half the first group of eight
always has net sign zero. The remaining group of seven or
eight has net sign $\pm1$ equally or zero, respectively.
Thus ordinary, shared and slate rules attain their minima.
For the other three laws every balanced pattern attains the
minimum by symmetry. The means are all zero.

| Copies | Unit | Slate | Shared | Shuffle | Drop | Quota |
|---:|---:|---:|---:|---:|---:|---:|
| 15 | 1 | 8 | 8 | 904/15 | 106 | 1688/15 |
| 16 | 0 | 0 | 0 | 896/15 | 112 | 1792/15 |

For $y$ positive signs and $b-y$ negative, conditional on $k$
selected uniformly, the probability of net sum $h(2j-k)$ is
$\binom yj\binom{b-y}{k-j}/\binom bk$. For quota mix over
rounded sizes. For shuffle the size is the sum of the sizes of
the activated groups, each independently active with probability
$1/h$. For drop subtract independent binomials of sizes $y$
and $b-y$ and multiply by $h$. The [law](law.py) enumerates
the exact rationals, checking normalization, means and the
table. The [certificate](certificate.json) also records checks
of 3,075 stopped-walk means and durations, 26,208 deterministic
weight vectors against a common supporting line, and 2,730
sign and ordered partition combinations. These finite checks
can falsify algebra. They cannot certify a tail event by
simulation.
