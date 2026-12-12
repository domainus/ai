# A fold in the limit law at fixed slate acceptance

[Protocol](CYCLE11.md) · [optimal ordering](ORDER.md) · [exact certificate](certificate.json)

A single binary row is updated repeatedly. The number of slates can
grow at any polynomial rate. A small change in the probability of
putting the minority grader last changes the possible long-run
outcomes. In this model the chance of any pass is independent of
the ordering at each fixed generator state.

## Statement and polynomial audit

Use the eight-candidate experiment in [ORDER.md](ORDER.md) with
fresh draws for every slate and fixed mixture probability $\rho$
of block, otherwise prefix. Start at any deterministic $0<p_1<1$.
At visit $t\ge1$, choose a positive integer batch size $B_t$ from
the past, with deterministic bounds $c_1t^{\lambda-1}\le B_t\le
c_2t^{\lambda-1}$ for $\lambda\ge1$ and $0<c_1\le c_2<\infty$.
For $K$ passing slates, $U$ of them true, the update with gain one is

$$p_{t+1}=(B_t t p_t+U)/(B_t t+K).$$

This is an exact probability projection. There are no fresh labels,
explicit exploration or shared parameter effects in this theorem.

Write $x=3(1-p)/8$, $y=(3+p)/4$, the two rejection probabilities.
For any order $F=1-(xy^7+yx^7)/2$. For a word $i_1,\ldots,i_8$,
the normalized gain is $\sum_j\delta_{i_j}\prod_{k<j}r_{i_k}$.
Average over words to obtain $g$. Thus $D=T-pF=p(1-p)g$.
Let $a,b$ be the polynomials $g$ for prefix and block respectively.
For the mixture $g=(1-\rho)a+\rho b$ and $g(p)$ has the sign of

$$ R(p)-\rho,\qquad R(p)=a(p)/(a(p)-b(p)). $$

[law.py](law.py) checks $a>0>b$ on the entire closed interval by
positive Bernstein coefficients. In this basis the functions
$\binom{n}{i}p^i(1-p)^{n-i}$ are nonnegative and sum to one.
It counts real roots with exact rational polynomial arithmetic and
checks isolating signs. The numerator $a b'-b a'$ of $R'$ has
one zero $s$ in $[0,1]$, with positive derivative there. Hence $R$
decreases to a minimum and increases thereafter. Bounding signed
monomials on a rational interval gives

$$ .72534214436558<s<.72534214436559,\qquad
.319546968352\le \rho_*=R(s)\le .319546968353. $$

The end values are $\rho_0=R(0)=2093689/3916920$ and $R(1)=1/3$.
For $\rho_*<\rho<\rho_0$ let $u$ denote the root left of $s$.
For $\rho_*<\rho<1/3$ let $v$ denote the root right of $s$.

**Theorem.** The process converges almost surely. Every entry in the
right column occurs with positive probability and all other limits
have probability zero.

| Mixture probability | Possible limits |
|---|---|
| $0\le\rho<\rho_*$ | 1 |
| $\rho=\rho_*$ | $s$, 1 |
| $\rho_*<\rho<1/3$ | $u$, 1 |
| $1/3\le\rho<\rho_0$ | $u$ |
| $\rho_0\le\rho\le1$ | 0 |

For $\rho=.32$, $u\in(.67970253,.67970254)$ and
$v\in(.77225115,.77225116)$. For $\rho=1/3$, $u\in(.48925254,.48925255)$.
Uniform shuffle, a separate fixed law, converges to its unique simple
interior zero in $(.05301839,.05301840)$. Its gain has positive sign
to the left and negative to the right. H-first converges to 1 since
its gain exceeds that of prefix. These classifications hold for
every allowed batch exponent.

**Rates conditional on convergence to the indicated point.**

- At an attracting simple interior zero $q$ of $D$, put
  $\alpha=D'(q)=q(1-q)g'(q)<0$. Then $t^{-\alpha}(p_t-q)$ has
  a finite nonzero random limit. At $\rho=.32$, $-.0024047\le
  \alpha\le-.0024046$ for $u$. An attracting state can therefore
  be approached very slowly.
- At the fold, $(s-p_t)\log t\to1/\kappa\in[41.28441945,41.28441946]$
  where $\kappa=s(1-s)g''(s)/2>0$ at $\rho_*$. At $\rho=\rho_0$,
  $p_t\log t\to1642875322368/347527664903$. The other endpoint
  tangency, at $1/3$, repels from 1.
- At a strictly attracting endpoint, $t^{g(1)}(1-p_t)$ at 1 or
  $t^{-g(0)}p_t$ at 0 has a positive finite random limit.

No fixed-time success probability follows from these limits. The
six-visit [enclosures](INTERVALS.md) use the discrete transition
itself.

## Drift and access to the attracting regions

Condition on everything before the visit. Below, constants in bounds
are deterministic and may change with the line. With $B=B_t$,
$K\sim\operatorname{Bin}(B,F)$ and, given $K$, $U\sim
\operatorname{Bin}(K,T/F)$. Therefore

$$ E[\Delta p_t\mid\text{past}]=b_t D(p_t),\qquad
 b_t=\frac{1}{F}E\left[\frac{K}{Bt+K}\mid\text{past}\right]
 \in[1/(t+1),1/t]. $$

The jump has absolute value at most $1/t$. For a primitive of $D$,
Taylor's formula bounds expected increment below by
$D(p_t)^2/(t+1)-C/t^2$. Sum in expectation, using boundedness of
the primitive, to obtain $\sum_t D(p_t)^2/t<\infty$ almost surely.
A closed interval away from the finite zero set costs positive
harmonic time for each complete crossing by the jump bound. Staying
there forever also has infinite cost. Vanishing jumps then imply
convergence to a single zero.

Each open subinterval of $(0,1)$ can be reached at arbitrarily late
deterministic $T$ with positive probability. Require every first
candidate to pass, all false through time $m-1$ and all true from
$m$ through $T-1$. These finitely many events have positive conditional
probabilities, including for H-first. The precise state is
$p_T=(p_1+T-m)/T$, independent of the batch sizes. At a zero with
inward drift choose a small isolating interval (one-sided at a
boundary). Until exit, the expected increment in squared distance
to the zero is at most $1/t^2$. Start close to the zero at a late
$T$, stop on exit and sum. The conditional probability of exit is
at most the starting squared distance plus $\sum_{t\ge T}1/t^2$,
all divided by squared radius. This can be made less than one,
so convergence to that zero has positive probability.

## Neither type disappears at a repelling endpoint

Set $X_t=p_t$ near endpoint 0 or $X_t=1-p_t$ near 1. Write $J$ for
the pass count of this minority type and $Xh(X)$ for its one-slate
probability. The first position alone gives $h(X)\ge m>0$ for
a constant $m\le1$, and the polynomial $h$ is bounded. Write $F$
in the same coordinates. Define $R_1=1$ here as a product process,
distinct from the ratio $R(p)$ above. Put

$$ R_{t+1}=R_t\frac{1+h(X_t)/t}{1+K/(B_t t)},\qquad M_t=X_t/R_t. $$

The denominator cancels in $M_{t+1}=(M_t+J/(B_t t R_t))/(1+h/t)$.
Since $J$ is conditionally binomial with success probability $X_t h$,
$M$ is a nonnegative martingale and its conditional increment
variance is at most $C M_t/(B_t t^2 R_t)$. Concavity gives
$1+m/t\ge(1+1/t)^m$, so $R_j/R_t\ge(t/j)^{1-m}$ for $j\ge t$.
Summing the conditional variances from $t$ and taking expectations
given the past at $t$ bounds their sum by

$$ \frac{C M_t}{R_t}\sum_{j\ge t} (j/t)^{1-m}j^{-1-\lambda}
 \le \frac{C' M_t}{R_t t^\lambda}. $$

This gives square-integrable convergence (the tail maximal estimate
is recalled in [Cycle 9](../cadence/BOUNDARY.md)). Cauchy–Schwarz on
$M_\infty$ times its positivity indicator yields

$$ P(M_\infty>0\mid\text{past at }t)\ge
 \frac{X_t}{X_t+C't^{-\lambda}}\ge\frac{X_1}{X_1+C'}>0, $$

using $X_t\ge X_1/t$. Conditional probabilities of a fixed event
measurable from the full sequence converge to its indicator. This
follows by approximating the event in mean square by finite-history
variables and applying martingale convergence. Thus $M_\infty>0$
almost surely.

Expanding $\log R_t$ and centering $K/B_t$ at $F$ gives

$$\log X_t=\sum_{j<t} k(X_j)/j+L_t,\qquad L_t\to L\text{ finite},$$

since the centered series has summable variances and Taylor errors
are summable. Here $k=h-F$ equals $(1-X)g(X)$ at endpoint 0 and
$-(1-X)g(1-X)$ at endpoint 1. Positive $k$ near zero prevents
$X_t\to0$, even if $k(0)=0$. This excludes 1 at $\rho=1/3$ where
$g'(1)=9/128$. When $k(0)<0$ and $X_t\to0$, first
$X_t=t^{k(0)+o(1)}$. Now $\sum |k(X_t)-k(0)|/t<\infty$, giving
the asserted positive prefactor. Finally at $\rho_0$ near 0,
$k(X)=-d X+O(X^2)$ with $d=347527664903/1642875322368$.
For $Z_t=\exp(-\sum_{j<t}k(X_j)/j)$ we have $Z_t X_t\to e^L$ and
$t(Z_{t+1}-Z_t)\to d e^L$. Summation yields $X_t\log t\to1/d$.

## Interior roots, including growing batches

A deterministic repeller in a mean update need not be unreachable
with decaying random noise. We give the needed exclusion directly.
At any interior root $q$ of the mixture or shuffle set
$z_t=p_t-q$ and $\alpha=D'(q)$. The Bernstein coefficients of
$g'$ give $|\alpha|<.1$, uniformly over mixtures. Choose

$$ \max(\lambda/4,\lambda/2-1)<a<\lambda/2. $$

Let $\xi_t=\Delta p_t-b_t D(p_t)$. Conditional on the past it
is centered with moment generating function bounded by
$\exp(C u^2/(B_t t^2))$ at each real $u$. Indeed expose the $B_t$
independent slate marks in sequence. Changing one can change the
update by at most $2/(B_t t)$ by passing through abstention.
The successive centered conditional expectations have conditional
ranges of at most this length. For a variable of range $l$, the
second derivative of its log moment generating function is the
variance under exponential tilting, at most $l^2/4$ by bounding
squared distance to the midpoint. Integrate twice and iterate
conditional expectations.

Thus the centered tail $S_t=\sum_{j\ge t}\xi_j$ exists almost surely
by square summability and has conditional two-sided tail at level
$r$ at most $2\exp(-c r^2 t^\lambda)$ by iterating the bound and
optimizing $u$. In particular $|S_t|\le t^{-a}$ eventually.
Conditionally at any late deterministic $T$ this holds simultaneously
for all $t\ge T$ with probability tending uniformly to one by summing
the exponential bounds.

### The process cannot track a zero too closely forever

We claim $z_t=O(t^{-a})$ has probability zero. On this event,
Taylor expansion gives

$$ z_{j+1}=(1+\alpha/j)z_j+\xi_j+
 O(j^{-1-2a}+j^{-2-a}). $$

Write $w_{tj}=\prod_{i=t}^j (1+\alpha/i)^{-1}\le C(j/t)^{.1}$
by log expansion. Multiply the recursion by $w_{tj}$ and telescope
from $t$. The terminal term vanishes since $a>.25$, giving

$$ z_t+\sum_{j\ge t}w_{tj}\xi_j=O(t^{-2a}+t^{-1-a})
 =o(t^{-\lambda/2}). $$

For the next bound replace $\xi_j$ outside a fixed small neighborhood
of $q$ by an independent fair sign times $1/(j\sqrt{B_j})$. The
replacement uses the pre-visit state and an auxiliary sign per
visit, leaves the state recursion untouched, and agrees with the
original noise eventually on every fast path. In this argument
the past at $t$ is the augmented filtration
$\mathcal G_t=\sigma(\mathcal F_t,\sigma_1,\ldots,\sigma_{t-1})$,
where $\mathcal F_t$ is the original pre-visit history and the
$\sigma_j$ are independent auxiliary signs. Events about all
future modified sums are therefore measurable in $\mathcal G_\infty$.
Denote the modified weighted sum by $W_t$. Inside the neighborhood, $F$ and both
$T/F$, $1-T/F$ are bounded away from zero. Conditional variance is
at least the contribution from varying $U$ given $K$,

$$ E\left[\frac{K(T/F)(1-T/F)}{(B_j j+K)^2}\ \middle|\ \text{past}\right]
 \ge c/(B_j j^2). $$

The modified terms maintain this bound everywhere. Orthogonality
and weights bounded below over $t\le j\le2t$ give
$E[W_t^2\mid\text{past at }t]\ge c t^{-\lambda}$. The conditional
moment generating bound still applies with summed variance proxy
$C\sum_{j\ge t}(j/t)^{.2}j^{-1-\lambda}\le C't^{-\lambda}$.
Integrating its two-sided tail bounds the conditional fourth moment
by $C''t^{-2\lambda}$.

Let $Y=(z_t+W_t)^2$. Conditionally $E Y\ge z_t^2+c t^{-\lambda}$
and $E Y^2\le C(z_t^4+t^{-2\lambda})$. Cauchy–Schwarz on
$Y\,1_{\{Y\ge EY/2\}}$ now gives constants $\varepsilon,\eta>0$
such that

$$ P(|z_t+W_t|\ge\varepsilon t^{-\lambda/2}\mid\text{past at }t)
 \ge\eta. $$

The event of missing all these deviations from any fixed time on
has conditional probability at most $1-\eta$ at every later time.
Conditional convergence to its indicator rules it out. A countable
union over starting times proves the claim. This step allows a
predictable batch size and does not assume a Gaussian limit for its
noise.

### Exact rates and the one-sided fold

On convergence to $q$, put $y_t=z_t+S_t$. Then
$y_{t+1}-y_t=b_t D(p_t)$. Arbitrarily late $|y_t|\ge 2t^{-a}$,
since otherwise the excluded fast event would occur. Once the state
is close enough and the noise bound holds, at any such time

$$ |y_{t+1}-y_t|\le .11 |z_t|/t\le .17 |y_t|/t. $$

For large $t$, $1-.17/t\ge(t/(t+1))^{.2}$. Hence the sign stays
fixed and the threshold persists by induction, with
$|S_t/y_t|=O(t^{.2-a})$. At a simple root,

$$\log |y_{t+1}|-\log |y_t|=
 \alpha/t+O((|y_t|+|S_t/y_t|+1/t)/t).$$

First $|y_t|=t^{\alpha+o(1)}$, excluding $\alpha>0$. For $\alpha<0$
the error series is then absolutely summable, giving the finite
nonzero prefactor also for $z_t$. In particular no probability is
lost to the unstable $v$ for rapidly growing batches.

At $\rho=\rho_*$, $D(p)=\kappa(p-s)^2+O(|p-s|^3)$ near $s$.
On convergence $y_t$ is eventually negative because it increases
weakly toward zero. Then
$t(-1/y_{t+1}+1/y_t)\to\kappa$ since $z_t/y_t\to1$. Summation
gives the claimed log rate. For positive probability of convergence
to $s$, fix a small isolating neighborhood of radius $r$ where
$0\le D(p)\le .11|p-s|$. Reach $-r/2<z_T<-r/4$ at a late
deterministic time. With positive conditional probability the tail
bound holds thereafter. Take $T^{-a}<r/16$. Then $y_T<0$ with
$|y_T|\ge2T^{-a}$. While local, it increases weakly and the same
threshold induction keeps it negative and larger in magnitude
than twice the noise bound. Thus $p_t$ remains within the
neighborhood for all later times and must converge to $s$.
This completes the classification.
