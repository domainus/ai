# What can a group of proposals reveal?

## A shared suggestion

Fix $q\ge3$ possible answers, one correct answer $i$, and a
group of $N\ge q-1$ proposals. Each position has marginal
$\pi$ conditional on past history. The joint distribution can
be arbitrary, chosen without the truth or the current grader's
coins. A favorite $h$ is predictable. With $r>0$, $c\ge0$,
the grader draws one suggestion $Z$ independently of this
group conditional on the past and the truth, with

$$P_i(Z=z)=\frac{1+c\,1_{z=h}+r\,1_{z=i}}{q+c+r}.$$

The learner receives only the list and the indicators of
equality to $Z$. Denote by $S$ the set of answers proposed.
Any pass identifies $Z$. On universal rejection the only
information is $Z\in S^c$. Conditional on the list, the signal
is the cell $C$ of the partition into represented singletons
and one nonempty residual cell, if any. The likelihood multiplier
for hypothesis $j$ is therefore

$$|C|+c1_{h\in C}+r1_{j\in C}.$$

The common denominator cancels. List probabilities also cancel
when comparing hypotheses, since the learner uses the same
history-dependent rule under each. A repeated pass on the
same suggestion is one observation. Counting it twice would
change this experiment.

Call a list **complete** when its indicators identify the
suggestion whatever it is. Full support gives the exact criterion
$|S|\ge q-1$. Two missing answers would be indistinguishable.
This is a property of the list before grading. Keeping just
observations that happen to identify the suggestion can depend
on the answer.

## Theorem 1 · Most frequent complete lists

Put $a_i=N\pi_i$ and let $a_{(i)}$ be their increasing order.
The largest attainable probability of completeness is

$$\tau=\min\left(1,\min_{2\le m\le q}
\frac{\sum_{i\le m}a_{(i)}}{m-1}\right).$$

Indeed every subset $U$ of size at least two needs at least
$|U|-1$ positions on every complete list. Take expectations
and choose the cheapest subset at each size.

For sufficiency, $\sum_i\min(a_i,\tau)\ge(q-1)\tau$.
To see this, take $U=\{i:a_i<\tau\}$ and apply the subset
bound to $U$ if it has at least two elements. Otherwise the
inequality already holds. Choose $0\le w_i\le\min(a_i,\tau)$
summing to $(q-1)\tau$. With probability $\tau$, include one
of every answer except a single omission, omitting $i$ with
conditional probability $1-w_i/\tau$. Fill the remaining
$N-q+1$ positions, or all $N$ on the other branch, from

$$\frac{a_i-w_i}{N-(q-1)\tau}.$$

Skip a zero-probability branch or an empty fill. Randomly permute
all positions. The expected count is $w_i+a_i-w_i=a_i$, hence
every marginal is right. Any extra complete lists on the other
branch would contradict necessity. The construction works at
$\tau=0$ and $1$ too.

For comparison, at fixed $\pi$ the chance of completeness for
independent draws is comparable to
$\pi_{[1]}\cdots\pi_{[q-1]}$ in decreasing order. For a lower
bound use those $q-1$ labels in order at the start. For an
upper bound take a union over injections of distinct answers
into positions. The constants depend on $q,N$ only. The
optimum $\tau$ is comparable to $\pi_{[q-1]}$. Every cheapest
subset includes at least $m-1$ labels of that mass or larger,
and the two cheapest labels have total at most twice that mass.
The truncation at one costs only a fixed factor.

## Theorem 2 · Most information on average

Now use all cells. Assume $N\pi_h\ge1$. In particular this
holds for $N\ge q$ and a most probable favorite. Lay out
intervals of lengths $a_i$ on $[0,N)$ in decreasing order.
Draw $U$ uniformly in $[0,1)$ and place the $N$ points
$U,U+1,\ldots,U+N-1$. Read their labels and uniformly permute.
Call this the **spread** rule.

It simultaneously maximizes the following conditional expectations
over all couplings of the prescribed marginals.

* The probability of observing at least one pass, separately
  for every possible law of the independent suggestion.
* The sum over all ordered pairs $i,j$ of either KL divergence
  or squared Hellinger distance between the cell laws under
  truths $i,j$. Include the list as observed. For squared
  Hellinger we use the sum of squared differences of square roots.

There is no assertion of pointwise optimality for all pairs or
of optimal expected terminal accuracy.

**Inclusion.** Each interval contains either the floor or the
ceiling of its length in points. Its mean count is its length
by integrating the indicators over $U$. Thus each inclusion
probability attains the upper bound $\min(1,a_i)$, proving the
first assertion after multiplying by the suggestion probabilities.
All heavy labels ($a_i\ge1$) occur. The light labels form a
single interval, receive at most one point each, and have a
combined count on the two integers bracketing their total length.

**Information.** Write $D=q+c+r$. For a cell of base weight
$b=|C|+c1_{h\in C}$ the numerator under a hypothesis is $b+r$
inside and $b$ outside. When the two hypotheses are on opposite
sides, adding both orientations and multiplying by $D$ gives

$$J_K(b)=r\log(1+r/b),\qquad
  J_H(b)=2(\sqrt{b+r}-\sqrt b)^2.$$

Consequently the cell contributes $|C|(q-|C|)J(b)/D$ to the
ordered sum. Conditioning on the observed list just averages
these expressions over lists, including when lists have
different numbers of possible cells.

For any list we may give the analyst extra information by
splitting off $h$ if absent. Splitting cannot decrease KL.
For two groups of masses $x_i,y_i$, with totals $x,y$, the
gain is $x\sum (x_i/x)\log[(x_i/x)/(y_i/y)]\ge0$ by
$-\log u\ge1-u$. For Hellinger this follows by squaring
$\sum\sqrt{x_i y_i}\le\sqrt{xy}$. After that split, let
$m$ be the number of missing nonfavorite labels. Relative
to observing all singletons, the loss times $D$ is

$$L(m)=m(q-1)J(1)-(q-m)m J(m),\quad L(0)=0.$$

In both cases $F(x)=xJ(x)$ increases and is concave on $x>0$
with continuous limit zero at zero. For KL its derivative is
$r[\log(1+r/x)-r/(x+r)]$ with second derivative
$-r^3/[x(x+r)^2]$. For Hellinger, put $z=\sqrt{1+r/x}$.
Then $F=2r^2/(1+z)^2$ and
$F'=2r(z-1)^2/[z(z+1)]$. The latter increases with
$z\ge1$ by differentiation and $z$ decreases with $x$.
Thus $L''=2F'-(q-x)F''\ge0$ up to $q$. Since
$L(0)=L(1)=0$, the interpolation linear between **integer**
values is nondecreasing and convex. The integer qualification
matters near zero.

Every rule has $E m\ge \sum_{i\ne h}(1-a_i)_+=m_*$. Taking
a supporting line of the interpolation at $m_*$ lower bounds
the expected loss by its value there. Spread attains this
value, uses no extra split, and has $m$ on the two adjacent
integers by the light-label argument. This proves both
divergence optima. In particular when the favorite is heavy, the probability of a complete spread list is one for
$m_*\le1$, $2-m_*$ for $1<m_*<2$, and zero for $m_*\ge2$.

**Conflict.** At $q=N=8,\ \pi=(8,1,\ldots,1)/15$ the
favorite occupies four or five positions under spread.
At most five distinct labels can appear. Every nonfavorite
has inclusion probability $8/15$. The complete-list
optimum is instead $(7\cdot8/15)/6=28/45$, attained by
concentrating the rare answers together. To reach it, on
the complete event exactly six nonfavorites and the favorite
must occur, and outside it none of the nonfavorites can
occur. The remaining fill on a complete list must be the
favorite. Hence the number of missing nonfavorites jumps
between one and seven. Strict convexity above one makes the
information loss strictly larger. The optimum for completeness
can still attain every marginal inclusion bound in this example.

The distinction is strongest if a learner updates only on
complete lists. Starting from these probabilities, such a
spread learner never changes its posterior, even with infinitely
many groups. A small uniform mixture that always leaves the
favorite above $3/8$ still gives at least three copies of
the favorite, so at most six distinct labels. These statements
assume exact conditional slot marginals and independent current
suggestions. The ordering of the displayed candidates may matter
to an additional first-pass training loss.

### Numeric checks

The [rational certificate](certificate.py) enumerates subset
bounds, integrates exact systematic counts between neighboring
breakpoints, and checks the integer convexity of both loss
functions with outward bounds. For $a\ge b>0$, integrating
the geometric series for $2/(1-u^2)$ to $x=(a-b)/(a+b)$
gives the log ratio. After 112 terms the discarded series
lies in $[0,2x^{225}/(225(1-x^2))]$. Square roots use an
integer square root at scale $10^{32}$, enclosing the result
between adjacent grid values. The [results](certificate.json)
round the indicated interval endpoints down together and
require agreement.

For the example at $c=4,r=2$ the normalized ordered KL
loss is .31631 under spread and .35011 under reveal.
Squared Hellinger losses are .31340 and .34950. Independent
positions give completeness probability $120512/18984375$.
At $q=N=8$ the exact independent expression is

$$8!\prod_i\pi_i+(8!/2)\sum_i(1-\pi_i)\prod_{j\ne i}\pi_j.$$

The first term is a permutation. In the second omit $i$,
choose one of the rest twice and permute the multiset.
There is no division by a potentially zero probability.
For an arbitrary sampled list use the original partition.
If the missing set contains the favorite, the true loss
uses its **whole** base including the favorite bonus. The
split used to prove a lower bound cannot replace that cell.
