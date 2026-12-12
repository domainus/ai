# Does the learner ever stop proposing wrong answers?

Use the [shared-suggestion experiment](DESIGN.md). The next
results concern the projected first answer on one public row.
A whole program can fail even if this answer is right.

## Assumptions and timing

Keep a fixed truth $T$, $q\ge3$, $N\ge q$ and $B\ge1$ groups
per visit. Each of the $B$ lists is sampled independently
conditional on the history at the start of visit $n$. The
coupling inside a list is arbitrary, with common position
marginal $\pi_n$ and the same conditional list law within a visit. Draw suggestions independently across groups,
also independent of the current lists given that history.
All $B$ draws precede one update. The favorite $h_n$ is a
posterior mode with a fixed tie rule. Its bonus $c_n\ge0$ is
deterministic. Write

$$s_n=1/(q+r+c_n),\quad S_n=\sum_{t\le n}s_t.$$

Use strictly positive initial weights, normalizing them to
a vector $p_n$ of evidence weights **after** visit $n$. Position masses before
that visit satisfy for fixed $a>0,C<\infty$

$$a p_{n-1,j}\le\pi_{n,j}\le C(p_{n-1,j}+n^{-2}).\tag{1}$$

The favorite need not be sampled deterministically. Exact
posterior sampling is included. The small summable floor in
the neural experiment also fits (1). No score from the body
or the hidden evaluator enters this update.

**All** multiplies each weight by the likelihood of the
observed cell on every list. **Complete** uses only lists
with at least $q-1$ distinct proposals, keeping the suggestion
including the unique missing one on total rejection. It uses
a completeness-maximizing coupling or independent draws.
This subsampling decision precedes the signal. **Pass**
multiplies by the singleton likelihood on a pass and skips
every rejection. This last rule deliberately ignores
selection and is not a posterior. For it, $p_n$ simply
denotes the normalized weights.

For All these are Bayesian posteriors for a history-based
policy independent of the unknown truth. For Complete this
interpretation holds on the retained history if the list
policy also depends only on that history. The weight limits
below do not require such an interpretation. A policy that
uses skipped outcomes can encode them in future lists. For
example take $q=N=3$, $B=r=1$, $c=0$ and a uniform prior.
Start with independent uniform positions. After the incomplete
list 111, propose independently from $(1/2,1/4,1/4)$ on a
skipped pass and uniformly on rejection. Otherwise and later
use posterior-weight sampling. This obeys (1). If list two
is again 111, both updates skipped, yet its conditional
probability given list one was $35/432$ under truth 1 and
$17/288$ under either rival. The posterior using just the
two lists gives 1 mass $35/86$ instead of $1/3$.

## Theorem 3 · Information and rates

For All with any coupling, and Complete with either of the
two stated couplings, $p_{n,T}\to1$ almost surely if and
only if $S_n\to\infty$. When $S_\infty<\infty$ every
posterior coordinate instead has a strictly positive limit.

Suppose $S_n\to\infty$, and $s_n\to s\in[0,1/(q+r)]$.
Set $k=q-1$ and define by continuous extension

$$H(s)=\frac{1-ks}{s}\log\frac{1-ks}{1-(k+r)s},
\qquad H(0)=r,$$
$$d_{\rm one}(s)=H(s)-k\log(1+r/k),\qquad
d_{\rm full}(s)=H(s)-\log(1+r).$$

Both constants are strictly positive. For $s>0$ this follows
from strict positivity of the two KL divergences below. At
zero use $\log(1+x)<x$. The strict inequality
$d_{\rm full}>d_{\rm one}$ follows from
$(1+r/k)^k>1+r$.

For every rival $j\ne T$, almost surely,

$$\begin{array}{ll}
\text{All} & -\log p_{n,j}/S_n\to B d_{\rm one}(s),\\
\text{Complete} & -\log p_{n,j}/\log S_n\to1/m,
\quad m=1\text{ for maximum completeness},\quad
m=q-2\text{ for independent positions}.
\end{array}$$

The same limits hold with $1-p_{n,T}$ in place of $p_{n,j}$.
For example at $q=N=8$ with a stationary finite bonus,
Complete has wrong mass $n^{-1+o(1)}$ or $n^{-1/6+o(1)}$,
whereas All has an exponential rate even with repeated
identical proposals. These rates concern evidence weights.
A sampling floor can dominate the mass of wrong proposals.

### Proof from cell likelihoods

For each $j$ let $L_{n,j}=\log(p_{n,T}/p_{n,j})$.
A list separates $T,j$ when they are in different cells
of its partition and the list is retained. For All this
means at least one of $T,j$ occurs. For Complete it means
the list is complete. Let $u_n$ be the predictable per-list
probability of separation for this pair.

On a separating list, let $x,y$ be the base weights of
the two cells, including any bonus. They are at least one
and at least one of them is at most $q$. The conditional
increment to $L$ is $\log(1+r/x)$ with probability
$s_n(x+r)$, $-\log(1+r/y)$ with probability $s_n y$,
and zero otherwise. Its mean is

$$s_n\{(x+r)\log(1+r/x)-r
       +r-y\log(1+r/y)\}.$$

Each bracketed excess is positive by integrating $1/u$.
Both are decreasing continuous functions of their base,
so the mean lies between positive constant multiples of
$s_n$ uniformly in the bonus. The second moment is at
most $s_n r^2[(x+r)/x^2+1/y]$ by $\log(1+t)\le t$.
A list that fails to separate gives zero. Thus the mean
increment at a visit is comparable to $s_nu_n$, and the
conditional variance is at most a constant times $s_nu_n$.

Here is the required martingale step. Put $I_n=\sum_{t\le n}
s_tu_t$. Divide each centered increment by $1+I_t$.
The denominator is known before the increment. Conditional
variances of the resulting martingale differences have
sum bounded by a constant times
$\int_0^\infty(1+x)^{-2}\,dx$. Orthogonality also holds
after stopping. Thus the probability of an oscillation of
size $\epsilon$ from a fixed late index to any later index
is at most the expected remaining sum of variances divided
by $\epsilon^2$, by stopping at the first crossing and
squaring. Choose indices with summable bounds for
$\epsilon=2^{-j}$. The union bound on their tails proves
almost sure convergence. Summation by parts now gives a
convergent unscaled centered sum for bounded $I_n$ and
an $o(I_n)$ sum otherwise. Indeed after the scaled partial
sums are within $\epsilon$ of their limit, the tail remainder
in the unscaled sum is bounded by $2\epsilon(1+I_n)$ plus
a fixed initial constant.

Hence each $L_{n,j}$ has a finite limit or tends to
$+\infty$, according as $I_\infty$ is finite or infinite.
In particular $p_{n,T}$ converges to a positive value since
it is $1/(1+\sum_j e^{-L_{n,j}})$ over finitely many rivals.
For All, $u_n\ge\pi_{n,T}$, eventually bounded below.
For Complete, $u_n$ is common to all pairs. If its clock
were finite all posterior coordinates would converge to
positive values. Either allowed coupling would then have a
positive lower bound on completeness by Theorem 1. This
proves the equivalence, including the finite-signal case.

When consistent, eventually $h_n=T$ and $\pi_{n,T}\to1$.
For All a list is then entirely $T$ with probability tending
to one by a union bound. The two bases in the increment
formula are $1+c_n$ and $k$. Substitution gives the per-list
mean $s_n d_{\rm one}(s_n)$. All other lists contribute
$o(s_n)$ in expectation. For Complete a retained list
reveals the full suggestion, with bases $1+c_n$ and one.
The mean before list sampling is $s_nu_n d_{\rm full}(s_n)$.
A weighted average of convergent numbers with divergent
positive total weights has the same limit, by bounding
the tail uniformly. The martingale step gives the claimed
All limit, and for Complete gives
$-\log p_{n,j}/I_n\to b=Bd_{\rm full}(s)$.

### Converting the Complete clock to visits

The count bounds in Theorem 1 and (1) imply that for every
small fixed $\epsilon>0$, eventually

$$C_1e^{-(mb+\epsilon)I_{n-1}}\le u_n
\le C_2 e^{-(mb-\epsilon)I_{n-1}}+C_2 n^{-2}.$$

For maximum completeness use the second-smallest mass and
for independent draws use the largest $q-1$ masses, including
the truth and $q-2$ rivals. In the latter case expanding the
product bounds every term with a floor factor by $O(n^{-2})$.
Constants and onset may depend on the path.

Put $v=mb+\epsilon$. By $e^x\ge1+x$ the increment of
$e^{v I_n}$ is at least $vC_1s_n$. For the reverse bound
subtract the bounded cumulative floor error
$C_2\sum_{t\le n}s_tt^{-2}$ from $I_n$, obtaining $J_n$.
For $w=mb-\epsilon>0$,
$J_n-J_{n-1}\le C_2s_n e^{-wJ_{n-1}}$.
The positive increments are bounded, so the increment of
$e^{wJ_n}$ is at most a constant times $s_n$ by the mean
value theorem, including when it is negative. Summing and
letting $\epsilon$ decrease through a countable sequence
gives $I_n/\log S_n\to1/(mb)$. This proves the remaining
limits.

Complete does not give eventual exclusive truth proposals.
It must retain infinitely many lists almost surely on the
consistent side. Otherwise updates would cease at a strictly
interior posterior. Every complete list has a wrong proposal.
When inconsistent, positive limiting rival mass also rules
out eventual exclusivity by (1).

## Theorem 4 · A sharp boundary with linear growth of the bonus

Take $c_n=c_0+v(n-1)$, $c_0\ge0$, $v>0$.

1. **All** eventually proposes only the true answer almost
   surely exactly when
   $$v<B[r-(q-1)\log(1+r/(q-1))].$$
   At or above the threshold wrong proposals occur infinitely
   often almost surely, even though the posterior is consistent.
2. **Pass**, starting with a wrong favorite, has positive
   probability of eventually proposing that favorite exclusively
   exactly when $v<Br$. At equality and above, no fixed answer
   can take over all proposals permanently. This is an existence
   result for a wrong lock. It does not assert consistency on
   the other side.

For $v=0$ All proposes only truth eventually, while Pass
can still lock on the wrong favorite. For $q=8,r=2$ the
All threshold lies strictly between 5 and 6 for both $B=22$
and 23. Both slopes permit a wrong lock for Pass.

### Exclusive proposals and the critical case

For any designated answer $i$ the conditional probability
$z_n$ of a proposal different from $i$ is between
$1-\pi_{n,i}$ and $BN(1-\pi_{n,i})$. Almost surely there
are finitely many such events exactly when $\sum z_n<\infty$.
Apply the centered-sum argument above to their indicators
with clock $\sum z_n$, using variance at most $z_n$.
This also justifies the inconsistent case at the end of
Theorem 3.

For All, $S_n=(\log n)/v+O(1)$ by comparison with the
harmonic sum, giving the claimed sides away from equality
by (1) and Theorem 3. When $v=0$ the decay is exponential.
At equality assume eventually every proposal is true. Almost
surely the favorite is eventually true too. Realize potential
suggestions independently at each group by one uniform coin,
putting the nonfavorite mass first. The indicator $X$ of a
nonfavorite suggestion has probability $k s_n$ when the
favorite is true. Use the hypothetical indicators with this
cutoff **on every visit**, without conditioning on the future
exclusive event.

On its eventual all-true part, each negative cell gives the
same rival-to-truth log increment $b=\log(1+r/k)$, and
each positive cell gives $-a_n$ where
$a_n=\log[(1-ks_n)/(1-(k+r)s_n)]$. Thus on the event, for
each rival,

$$\log(p_{n,j}/p_{n,T})=-\log n+M_n+O(1),\qquad
M_n=\sum_{t\le n}\sum_{\ell=1}^B(b+a_t)(X_{t,\ell}-ks_t).$$

The bounded-first-prefix term may be random. The deterministic
mean uses $d_{\rm one}(s_n)=d_{\rm one}(0)+O(s_n)$ by Taylor
expansion and $\sum s_n^2<\infty$.

Here $\sum_n e^{M_n}/n=\infty$ almost surely. Its convergence
is a tail event since changing finitely many coins just rescales
the tail by a finite positive factor. Independence makes a tail
event independent of every finite cylinder and hence of itself
by extension from those cylinders. To exclude probability one
of convergence, let $V=E M_n^2$, which grows as a positive
constant times $\log n$ by independence. Expanding the fourth
power and using bounded centered summands gives
$E M_n^4\le C V+3V^2$. Hölder gives
$E|M_n|\ge V^{3/2}/\sqrt{E M_n^4}$ and
$E(M_n)_+=E|M_n|/2$. Cauchy–Schwarz now bounds
$\Pr(M_n\ge0)$ away from zero for large $n$. If the series
converged almost surely then
$\sum_{t\le n}1_{\{M_t\ge0\}}/t$ divided by the harmonic
sum would tend to zero. This bounded quantity has expectation
bounded away from zero, a contradiction. On eventual exclusivity
(1) would therefore force $\sum z_n=\infty$, which is impossible.
This use of hypothetical coins avoids conditioning independent
suggestions on the lock event.

### What goes wrong when all rejections are skipped

Suppose eventually only a fixed $j$ is proposed. On this event
$\pi_{n,j}\to1$ by the indicator argument, and (1) gives
$p_{n,j}\to1$, so eventually $h_n=j$. From then on Pass raises
the weight of $j$ relative to every other answer by at most
$(1+r/(1+c_n))^B$ per visit. At positive slope the product
through $n$ is $O(n^{Br/v})$ by summing logs. Thus at
$v\ge Br$ every other answer has nonsummable mass, contradicting
exclusivity.

For sufficiency let $j$ be the initial wrong favorite. A finite
prefix can force inclusion of $j$ on every list and $Z=j$
at every suggestion. The favorite remains $j$ and the odds
relative to every rival grow without bound. Each such prefix
has positive probability by (1), full support and independence
of the groups. Take a long enough prefix that
$BN(1-\pi_{n,j})<1/2$ thereafter along every continuation
with only $j$ proposed. This is possible by (1) and the
nondecreasing weight ratios on those paths.

Force the lists to contain only $j$ after that prefix and
keep the real suggestion coins. At positive slope the missed
log increment from a rejection on this forced process has
summable expectation, since the rejection probability is
$(q+r-1)s_n$ and the increment is $O(1/n)$. Nonnegativity
implies almost surely finite total loss. Thus all log odds
in favor of $j$ are $(Br/v)\log n+O(1)$. At slope zero they
grow at a strictly positive linear rate by the centered-sum
argument. Below the threshold the upper bounds for the
probability of any other proposal along this process are
summable. Conditional on the forced suggestion coins, the
likelihood of the forced lists through a finite horizon is
the product of their actual conditional probabilities by
the chain rule. The infinite product is positive since each
factor is at least one half and the deficits sum to a finite
value. Taking expectations and then including the positive
prefix probability proves the claim.

These boundaries are for known likelihoods. A learner
misspecifying the favorite's advantage, receiving the actual
suggestion on rejection, fitting a learned bonus on the test
ladder or observing multiple independent suggestions at the
same cost would be a different experiment.

### Discretization in the registered experiment

The prior has denominator 15 and is strictly positive.
For the ticket law let $d=\max(1,n-1)$, $D=2^{28}d^2$
and $f=2^{18}$. Flooring loses less than one ticket per
answer, which is covered by $f$. The most probable answer
receives fewer than eight extra tickets. Hence
$\pi_i\ge(1-8f/D)p_i\ge(127/128)p_i$ and
$\pi_i\le p_i+(f+7)/D\le p_i+n^{-2}$.
The chosen mode remains maximal and wins exact ties by the
same rule. Static, frozen, gradient and privileged controls
are outside these asymptotic claims. A finite schedule can
be extended in the mathematical model with unbounded integer
precision. The code uses six updates only.

The [certificate](certificate.json) bounds the critical slopes
to twelve decimal places, with $5.297578044740$ for $B=22$
and $5.538377046774$ for $B=23$ rounded downward. For these
groups the wrong-lock cutoffs of Pass are 44 and 46.
