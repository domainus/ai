# How quickly can feedback identify a missing output?

[Design and notation](DESIGN.md) · [Registration](CYCLE17.md)
· [Incomplete evidence](GATE.md)

## Theorem 3 · Sharp rate, including the critical slope

There is exactly one missing row, 0. Give every permutation
strictly positive prior mass $\mu$. Other rows receive fixed
integer counts $B_i\ge1$ of groups at each visit, with
$b=\min_i B_i$. The bonus $c_n\ge0$ is deterministic and

$$s_n=(q+r+c_n)^{-1},\qquad S_n=\sum_{t=1}^n s_t,
\qquad R=r\log(1+r).$$

The learner uses true conditional cell likelihoods. Lists and
favorites are chosen by a common history-based policy under
every hypothesis, without access to the unknown assignment.
The suggestions are independent conditional on those choices
and the truth, with fresh randomness per group. The policy
may use past randomness. For the converse it can also adapt
between groups. No observations outside this experiment carry
information about the assignment. The probabilities below
are conditional on any fixed truth $T$. Let $E_n$ be the
posterior probability of any incorrect assignment and $e_n$
that of a wrong output at 0 after visit $n$.

1. If $S_\infty<\infty$, all posterior masses have positive
   limits for any such policy. Otherwise, almost surely
   $$\limsup_n\frac{-\log e_n}{S_n}\le bR.$$
   With complete lists and Shield, both $-\log E_n/S_n$ and
   $-\log e_n/S_n$ converge to **$bR$** almost surely. Here
   Shield favors a minimizer of $p_i(h)+p_0(h)$ before each
   visit, where $p$ denotes current row marginals. The same
   conclusion holds with vanishing uniform rounding errors.
2. For $c_n=c_0+v(n-1)$, $v\ge0$, take fresh readout draws
   after each visit, a fixed positive finite number per row.
   Their conditional label laws are between a fixed positive
   multiple of the posterior marginal and a constant times
   that marginal plus $O(n^{-2})$, uniformly. These draws
   do not query the verifier. Shield eventually gives **only
   correct readouts** on all rows almost surely iff $v<bR$.
   For $v\ge bR$ even the omitted row gives infinitely many
   wrong readouts almost surely under **every** admissible
   policy, including inconsistent ones.
3. With complete lists and queried marginal mode as favorite
   (Confirm), the readout cutoff is $b[r-\log(1+r)]$.
   With unshaped proposals from the queried marginal, using
   every cell and favoring the mode, it is
   $b[r-(q-1)\log(1+r/(q-1))]$. Both equalities are on
   the side with infinitely many errors. For unshaped lists
   use the same per-position bounds as for readout, finite
   $N$ and conditional independence of current lists from
   current grader coins. Within-list dependence is arbitrary.

These cutoffs are for a known channel and exact Bayesian
updates. Here the acquisition policy deliberately keeps
making incorrect proposals. Readout is a distinct process.
Nothing in this theorem applies the projected first-position
rate to the remaining tokens of a neural program.

### Likelihood increments

For an alternative permutation $U$ let $\Lambda_n(U)$ be
log likelihood of $T$ relative to $U$ through visit $n$.
The factor $e^{-\Lambda_n(U)}$ is a nonnegative martingale
of initial value one. Conditional summation under $T$
proves the identity for each new observation. Stopping at
the first crossing of level $l$ or time $m$ gives crossing
probability at most $1/l$ by time $m$. Let $m,l$ increase
in that order. Thus the posterior weight of $T$ stays bounded
below by a strictly positive random constant, since there
are only finitely many alternatives.

The conditional log increment on a changed row is zero if
the two labels share a cell. Otherwise let $x,y\ge1$ be
the base weights of their cells including any bonus. It is
$\log(1+r/x)$ with probability $s_n(x+r)$,
$-\log(1+r/y)$ with probability $s_n y$, and zero otherwise.
Its mean is $s_n(F(x)-G(y))$ and its second moment is at
most $s_n r^2(2+r)$ by $\log(1+a)\le a$. At least one of
$x,y$ is at most $q$. Thus the mean conditional on separation
is between $s_n\min(F(q)-r,r-G(q))$ and $s_nR$.

We use the following elementary martingale estimate, also
for the gated experiment. For centered increments with
conditional variance at most $C\Delta I_t$, where $\Delta I_t$
is nonnegative and predictable and $I_0=0$, divide them
by $1+I_t$. The total expected squared increments of the
new sum are at most $C\int_0^\infty (1+x)^{-2}dx$. For a
fixed starting time the probability of a future oscillation
from that value exceeding $\epsilon$ is bounded by remaining
expected squared increments divided by $\epsilon^2$. This
follows by expanding the stopped square up to first crossing
or a finite horizon and letting that horizon increase. Choose
successive starting times with summable bounds at
$\epsilon=2^{-j}$. The union bound on the tails gives
almost sure convergence. Summation by parts gives convergence
of the original centered sum when $I_\infty<\infty$, and
$o(I_n)$ otherwise. Indeed if the scaled partial sums differ
from their limit by at most $\epsilon$ after a fixed index,
the residual contribution is at most $2\epsilon(1+I_n)$.

Apply this calculation with $I$ the accumulated $s_n$ times
conditional probability of separation at each group. Each
log ratio converges to a finite value or tends to $+\infty$
according as its clock is finite or infinite. This proves
the finite-signal statement. When $S_\infty=\infty$ and
lists are complete, each alternative changes at least one
exposed row. Thus the posterior is consistent. For unshaped
lists every changed row separates with probability at least
the probability of proposing its true output in the first
position. This is bounded away from zero on almost every
path by the positive lower bound on posterior truth.
Consistency follows here too.

### Optimality against arbitrary queries

Choose a row with $B_i=b$. Compare $T$ to the single
transposition $U$ of outputs $u=T_i,w=T_0$. All other
queried rows have identical distributions. For the $b$
draws at $i$ use an independent ideal experiment with three
outcomes having probabilities

$$((1+r)s_n,\ s_n,\ 1-(2+r)s_n)$$

under $T$ and the first two exchanged under $U$. To simulate
any favorite, send the first two outcomes to $u,w$, and draw
the third from masses
$1+c_n1_{z=h}-1_{z=u}-1_{z=w}$ divided by $q-2+c_n$.
These are nonnegative and independent of which hypothesis
holds. Then apply the real list censorship. This auxiliary
construction can know the pair. It is only an upper bound.

Let $\Lambda_n^*$ denote the ideal log ratio. Under the
resulting joint law at $T$, $e^{\Lambda_n(U)-\Lambda_n^*}$
is a nonnegative martingale in the enlarged history.
At each draw, multiplying by the ideal reverse ratio
replaces its law by the ideal alternative. Summing the
observed forward ratio under that simulated alternative
then gives one. The real policy uses only its real past.
At other rows both increments vanish. The crossing argument
therefore gives $\Lambda_n(U)\le\Lambda_n^*+O(1)$ almost
surely, with a path-dependent upper constant. Posterior
truth is bounded below, so

$$e_n\ \ge\ \Pr(T\mid\text{history})\,
  \frac{\mu(U)}{\mu(T)}e^{-\Lambda_n(U)}
 \ \ge\ C(\omega)e^{-\Lambda_n^*},\qquad C(\omega)>0. \tag{1}$$

Each ideal increment takes values $\pm\log(1+r),0$.
Its mean is $s_nR$ and its second moment is $O(s_n)$.
Hence $\Lambda_n^*=bRS_n+o(S_n)$ for divergent $S_n$,
proving the converse without assuming consistency.

### Attainment

Once the posterior concentrates, the Shield favorite at $i$
is outside $\{T_i,T_0\}$, also with vanishing rounding error.
Both true coordinates tend to one and a third label exists.
For the transposition of 0 with $i$, (2) in the design now
gives exact per-group mean $s_nR$ eventually. Every other
nontrivial alternative changes at least two exposed rows.
At each changed row, its coefficient is at least
$(1+r)\log(1+r)-r>R/2$. Indeed
$\log(1+r)>2r/(2+r)$ by differentiating the difference,
which vanishes at zero and has derivative
$r^2/((1+r)(2+r)^2)>0$. Thus all other alternatives
have strictly larger lower rates, even with oscillating
favorites. Taking the finite sum of posterior odds proves
the two limits. No general claim of individual rate $B_iR$
for exposed rows is needed. At $q=3,r=2,(B_1,B_2)=(1,2)$,
$v>0$, Shield eventually favors the other exposed output.
The swap of 1 with 2 has coefficient $3(3\log3-2)<4\log3$
and changes row 2.

For the other two policies the favorite eventually equals
$T_i$. For Confirm the mean on a changed row is
$s_n[F(1+c_n)-G(1)]$. For unshaped lists, with probability
tending to one the list is entirely true by a union bound.
That cell partition gives $s_n[F(1+c_n)-G(q-1)]$.
The mean contribution of exceptional lists is $o(s_n)$
by the uniform conditional bounds. Each term in brackets
tends to the respective coefficient in part 3 when $v>0$.
The least-rate alternative swaps row 0 with a least sampled
row. When $v=0$ both limiting coefficients stay positive.

### Critical equality

For an event of at least one wrong readout at visit $n$,
its conditional probability is bounded below by a constant
times $e_n$ and above by a constant times $E_n+n^{-2}$.
For each specific row replace the two errors by that row's
marginal error. The centered-indicator estimate above, with
the sum of conditional probabilities as clock, gives
finitely many such events almost surely exactly on paths
where the sum is finite. At $v>0$,
$S_n=(\log n)/v+O(1)$ by integral comparison.
The rates prove all strict cases. At $v=0$ exponential
decay in visits suffices.

At $v=bR$ write $-\Lambda_n^*=-\log n+M_n+O(1)$
with independent centered bounded increments in $M_n$.
Their cumulative variance grows as a positive constant
times $\log n$, from the explicit ideal probabilities.
Almost surely $\sum e^{M_n}/n$ diverges. To prove this,
convergence is a tail event since changing finitely many
increments multiplies the tail by one positive finite
factor. It is independent of every finite cylinder by
independence, hence of itself by extension from cylinders.
Write $V=E M_n^2$. Independence and boundedness give
$E M_n^4\le C V+3V^2$ by expansion. Hölder implies
$E|M_n|\ge V^{3/2}/\sqrt{E M_n^4}$. The positive part
has mean $E|M_n|/2$, so Cauchy–Schwarz bounds
$\Pr(M_n\ge0)$ away from zero for large $n$. Almost sure
convergence would force $\sum_{j\le n}1_{M_j\ge0}/j$
divided by the harmonic sum to tend to zero, contradicting
its positive lower expected limit by bounded convergence.
Now (1) rules out summably small error at equality.

For Confirm, realize hypothetical independent full suggestions
with favorite $T_i$ on every visit to a least sampled row.
Couple them to the actual coins when the favorite is $T_i$.
This holds eventually almost surely. For unshaped acquisition,
on the event $\sum e_n<\infty$ we must first justify that
lists at this row are eventually all true. Every alternative
moving at least two exposed rows has rate at least twice
the common minimum at equality, hence summable posterior
mass. All other wrong assignments change row 0, so
$\sum E_n<\infty$ on that event. The proposal bounds and
centered-indicator argument give eventual all-true lists.
Use the same hypothetical coins, retaining only whether
they equal $T_i$ in this case. The reverse log ratio for
the transposition then differs from the independent
hypothetical sum by a finite path-dependent constant.
Its deterministic mean is $-\log n+O(1)$ since
$F(1+c_n)=r+O(s_n)$ and $\sum s_n^2<\infty$.
In both cases a fixed nonzero reverse log increment occurs
with probability $s_n$ or $(q-1)s_n$, and the usual true
cell gives an $O(s_n)$ increment. The variance sum again
grows as a positive constant times $\log n$. The same
tail argument forces a divergent sum, contradicting
$\sum e_n<\infty$. It is essential to construct the
hypothetical independent coins before considering the event.

## Corollary · A finite bound on last interference

For complete lists put
$\lambda=(\sqrt{1+r}-1)^2/2$ and
$C_T=\sum_{U\ne T}\sqrt{\mu(U)/\mu(T)}$.
At every changed group the conditional expectation of
the square root of its reverse likelihood ratio under $T$
is the affinity in Theorem 2, at most
$1-\lambda s_n$. At least one of the two cells has base one.
Multiplying over groups by conditional expectation shows

$$Z_n=e^{\lambda bS_n}\sum_{U\ne T}
 \sqrt{\mu(U)/\mu(T)}e^{-\Lambda_n(U)/2}$$

is a nonnegative supermartingale, $Z_0=C_T$. This remains
true with adaptive queries because the per-group bound is
uniform. If posterior truth is at most $\theta\in(0,1)$,
the sum in $Z_n$ is at least $\sqrt{(1-\theta)/\theta}$
by squaring. Stopping at the first crossing gives, for any
$x\ge0$,

$$\Pr_T\{\exists n\ge0:S_n\ge x,\ \Pr(T\mid H_n)\le\theta\}
 \le \min\{1,C_T\sqrt{\theta/(1-\theta)}e^{-\lambda b x}\}. \tag{2}$$

Here $H_n$ is the actual history. If the exact Shield rule
selects either true label at visit $n+1$, its minimized sum
is at least the posterior truth and at most $2/q$. Use
$\theta=2/q$ in (2). With the trial's tickets every row
probability is at least $127/128$ of its exact marginal,
so $\theta=256/(127q)<1$ works instead. This bounds **any**
future interference after signal time $x$ with no union
over visits. It can be vacuous in six visits.

For a single transposition let regret mean the sum of
the conditional KL shortfalls from ideal, evaluated at the
actual truth and history. At visit $n+1$ it is at most
$B_i R s_{n+1}$ times the indicator of interference. With
$D=C_T\sqrt{\theta/(1-\theta)}$, its expected cumulative
value over any horizon is at most

$$B_iR\left[\frac1{q+r}+
  \frac{\log_+D+\min(1,D)}{\lambda b}\right].$$

Indeed the left endpoint sum for the decreasing bound
$\min(1,De^{-\lambda b x})$ exceeds its integral by at
most the largest mesh width times the total drop, hence
by at most $1/(q+r)$. This bounds a loss of evidence.
It does not require finite expected time of the last
mistake in visits, particularly at a linear bonus.
