# 27F · When pooling tests across answers changes the threshold

**Question.** Can a learner obtain better examples from precisely the
tests it already paid for? In [27E](NOMINATION.md) the same uncertain
reference tests four answers. Counting links independently throws
away evidence about which references to believe. Joint scoring can
move the recovery threshold even if the decoder has no information
about teacher accuracy. Exhaustive scoring can also be expensive.

[Kernel and bounds](consensus.py) · [small exhaustive checks](../../../tests/test_rsi_phase3_consensus.py)

## What the decoder can see

There are $k$ sites, each with $m$ possible answers. The intended
word $W$ is uniform. There are $n$ references. Each has one hidden
flag, correct with probability $h$, independently of the other flags
and $W$. Every offered answer at every reference gets a fresh
independent link bit of rate $0<p<1$. Where a reference is correct
replace all $k$ intended bits by ones. Reveal only the resulting bit
array. In particular the decoder cannot see reference features,
confidence, the answer descriptors or other columns. Later we use
the descriptors to *train* from the recovered examples. In this
experiment the correct flags are iid conditional on one direction.
Pooling across directions before forming words would be a different law.

For a word $w$ let $C(w)$ count references linked to **every**
answer in $w$. Under a null array of fresh independent bits,
$C(w)$ is binomial with parameters $n,p^k$. With $w$ true, one
correct reference changes the density by $p^{-k}$ if all $k$
links are present and by zero otherwise. Thus the likelihood ratio
for the array is

$$
 (1-h)^{n-C(w)}(1-h+h/p^k)^{C(w)} .
$$

**Maximize the count.** Break ties uniformly over whole words.
This is optimal for whole recovery simultaneously for all $h$.
At $h=0$ every word is tied in posterior mass. At $h=1$ all
mass is on count $n$. A prior over a common $h$ preserves the
ordering since every integrand is nondecreasing in the count.
Conditional on exactly $j$ good references at unknown uniform
locations the likelihood ratio becomes
$\binom{C(w)}j p^{-kj}/\binom nj$, again nondecreasing.
For interior known $h$, sum weights with log slope
$\log(1+h/((1-h)p^k))$ to obtain the site marginals, which
minimize squared error for the one-hot targets. They need not
agree with the most likely word. If reliabilities are known
to differ, each reference has its own slope. The unweighted
rule then need not be optimal.

## The sharp whole-word boundary

Keep $k,p$ fixed, $0<h<1$ fixed, let $n$ grow and let $m$ vary.
Write $a_\ell=h+(1-h)p^\ell$ and $I_0=0$. For $\ell>0$ define

$$
 I_\ell=a_\ell\log(a_\ell/p^\ell)+(1-a_\ell)\log(1-h),
 \quad V_\ell=a_\ell(1-a_\ell)
 \log^2\!\left(\frac{a_\ell}{(1-h)p^\ell}\right).
$$

These are the mean and variance of the log likelihood for the
intended $\ell$ columns of one reference under the planted law,
by the two possible values above. If
$(k\log m-n I_k)/\sqrt{nV_k}\to z$ in the extended reals,
optimal whole success tends to $1-\Phi(z)$ for the standard
normal CDF $\Phi$. In contrast, solving each site separately
has first-order threshold $\log m/n=I_1<I_k/k$ for $k>1$.
Below its threshold a union bound suffices. Above it even
the first site fails with probability tending to one.

**Why the disjoint alternatives bind.** Denote the $k$ intended
bits at a reference by $Z_i$. The log density of the vector is the
sum of conditional log densities. Its mean relative to independent
null bits has increments
$-\mathbb E\log P_{\rm null}(Z_1)-H(Z_{\ell+1}\mid Z_{1:\ell})$
by symmetry, where $H$ is entropy in nats. Revealing one more
bit reduces conditional entropy by the mean log ratio between the
new and old conditional distributions. Each such divergence is
nonnegative by $-\log x\ge1-x$ applied under the new law,
strict if the distributions differ. When the prefix is all ones,
the posterior flag probability is interior. The next two bits
have positive conditional covariance, the variance of their
conditional success probability given the flag. Thus increments
increase strictly. In particular for $1\le t<k$,

$$
 I_k-I_{k-t}
 = a_{k-t}D_{\rm Ber}(a_k/a_{k-t}\,\|\,p^t)
 > t I_k/k .
$$

The equality follows because a failed prefix makes the suffix
pure null. With a successful prefix the likelihood ratio depends
only on suffix unanimity.

**Upper.** Test a uniform word independent of a null array
against the planted experiment. The event that any decoder names
that word has null probability at most $m^{-k}$. For log likelihood
$L$ of the planted pair the success probability is at most
$P(L>k\log m-b)+e^{-b}$, by integrating the likelihood on
the complementary event. Use $b=n^{1/4}$.

**Lower.** Condition on the intended columns of the array.
For each subset of $t$ replacements, let $\ell$ count references
linked to all unchanged answers and $c=C(W)$. Each particular
rival with this pattern has conditional score
$\operatorname{Bin}(\ell,p^t)$. When $t<k$, the ratios
$\ell/n,c/n$ converge in probability to $a_{k-t},a_k$ by bounded
variance and independence across references. With high probability
$c/\ell>p^t$. The tail at $c$ is bounded by
$\exp[-\ell D_{\rm Ber}(c/\ell\|p^t)]$ by applying exponential
Markov at log odds difference (or taking the endpoint limit).
The strict gap above absorbs all $(m-1)^t$ alternatives for each
of finitely many such subsets if $k\log m\le n I_k+o(n)$ or
smaller. For $t=k$, the null tail at $c$ is at most $e^{-L}$
by the increasing likelihood ratio. On $L>k\log m+b$ their
total probability is at most $e^{-b}$. No independence between
rivals is used. This proves the matching bounds at finite $z$ by
the iid central limit theorem for the bounded two-point log
increments. Equivalently, their standardized sum has characteristic
function $(1-u^2/(2n)+O_u(n^{-3/2}))^n\to e^{-u^2/2}$ by Taylor
expansion. For infinite $z$ the corresponding one-sided bound
and Chebyshev suffice.

At $h=0$ success is $m^{-k}$. At $h=1$ each site has
$1+\operatorname{Bin}(m-1,p^n)$ possible answers. Uniform tie
success across all sites is
$[(1-(1-p^n)^m)/(mp^n)]^k$ by integrating the probability
generating function of the binomial on $[0,1]$.

## Finite bounds for the teaching test

Condition on $j$, then $C=j+\operatorname{Bin}(n-j,p^k)$.
One upper bound spends null probability $m^{-k}$ on largest
counts first, fractionally at the last count. This maximizes
planted mass since moving any available null mass to a higher
likelihood never hurts.

For the other bounds condition on $C=c$, give truth a uniform
tie priority $u$ (larger wins) and give each other word its own
independent priority. Put

$$
 b_t(l,c,u)=P(\operatorname{Bin}(l,p^t)<c)
              +u P(\operatorname{Bin}(l,p^t)=c).
$$

For a fixed replacement subset of size $t$, the number $L_t$
of references supporting all unchanged answers has law

$$
 c+\operatorname{Bin}\bigl(n-c,(p^{k-t}-p^k)/(1-p^k)\bigr).
$$

Indeed, the $n-c$ failures all come from bad references, hence
independent intended bits conditioned on at least one failure.
For $t=k$, $L_t=n$.

* Given all intended columns and $u$, beating a particular rival
  is a decreasing event in the independent remaining bits and
  priorities. Such events have joint probability at least the
  product. For one coordinate, the covariance of two similarly
  ordered functions is half the expected product of differences
  on independent copies. Induct by conditioning on one coordinate,
  since the conditional means retain the order. Apply repeatedly
  to products of indicators. Now average the product bound by
  convexity of the exponential. A lower bound conditional on $c,u$ is
  $$
    \exp\left(\sum_{t=1}^k\binom kt(m-1)^t
      \mathbb E\log b_t(L_t,c,u)\right).
  $$
  Use zero instead for $c=0$.
* It is necessary to beat all one-site changes. Conditional on
  intended columns these rivals use disjoint wrong columns.
  At site $i$, exactly $c+X_i$ references can count, where
  $X_i$ counts references that failed **only** there. These
  counts are cells of a multinomial on $n-c$ trials, each of
  probability $p^{k-1}(1-p)/(1-p^k)$ with a possible residual
  cell. The conditional success factor $b_1(c+X_i,c,u)^{m-1}$
  is nonincreasing in $X_i$. The expectation of their product
  is at most the product of expectations. Given $X_1$, the
  remaining trials have fixed renormalized probabilities and
  number $n-c-X_1$. Couple them by prefixes. The conditional
  expectation of the remaining product increases with $X_1$.
  The same difference identity now gives nonpositive covariance.
  Iterate on the remaining marginal cells, putting unused cells
  into the residual. For $k=1$ no product inequality is needed.

Integrate over $u$ with left and right sums respectively (both
integrands increase), then average over $c$. Use the lesser
upper bound per $j$. The formulas are inequalities in exact
arithmetic. The public forecast evaluates them in float64
on a 256-interval grid. No certification of the last digit.

## Public test

[Forecast](consensus_forecast.py) · [locked counts](consensus-8331.json)
· [test](consensus_trial.py) · [messages](cavity.py).

Reset the 128 public directions from [27E](nominated-8321.json).
Before producing any words or links, draw new Gaussian reference
sets as there, 128 per direction. Key 8331. Freeze the counts
of correct nominations, hidden from the decoders. Average the
finite bounds above over $j$ separately for each teacher. Raise
the lower bound to the separate decoder's success whenever larger,
valid by conditional optimality given $j$ with exchangeable locations.

Key 8332 supplies fresh uniform words and independent bits shared
across six teachers, forcing intended links only at each teacher's
correct nominations. Marginal within-teacher law is unchanged.
$k=4,m=16,n=48,p=1.015\cdot16^{-2/15}$. Use the first maximizer
for both joint and separate counts. Their *mean* whole success
equals that of uniform ties. Under the conditional count law the
joint maximizers have equal posterior probability. The separate
rule has the same success by symmetry of the uniform true label
at each site, conditional on the actual correct references.
Both scores are invariant to reference permutation, so fixing
locations before the link test still gives the count law for
their success. Conditional on all flags, independent panels give
one zero or one per rule and panel. By the [27E bound](NOMINATION.md)
for 12 two-sided comparisons require the joint rates to lie
in their predicted intervals and separate rates at their predicted
values, with additional tolerance
$\sqrt{\log(24/.01)/(2\cdot16384)}=.015412$ rounded up.
Also require joint to beat separate by over .12 whole at G3, G6
and First6, and the approximate rule below to beat separate by
over .08 at each. No multiple-testing claim about those directions.

**Cheap alternative.** Fix $h=.5$. Start with uniform messages
from sites to references. For each factor and site compute the
probability $u_{ij}$ of a link under the incoming message. For
site $i$, multiplying out the factor under independent incoming
choices leaves a log bonus for a link at $j$ of
$\log(1+h\prod_{l\ne i}u_{lj}/((1-h)p^k))$. For the next
site-to-reference message take softmax of the sum of link
bonuses excluding that reference. At step four take the best
option at each site with all references included. This local
calculation is exact for a single factor. On these cyclic graphs
it is an approximation. Compare against all 65,536 words using
bit masks. Also record recovered sites and kernel times. No
new LLM samples, no learning, no sealed access.
