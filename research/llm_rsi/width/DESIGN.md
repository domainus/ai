# The information value of sharing a judgment

[Registered questions](CYCLE18.md) · [Recursion](BOUNDARY.md)
· [Integer checks](certificate.py)

How many proposals should share one response? The answer
can change as the generator learns. At a uniform prior over
eight possible outputs a group of seven maximizes guaranteed
information per slot. At **every** nondegenerate prior on two
outputs, a random pair is optimal. In the latter problem
even a small calibration error can change the best width.

These are conditional, one-query statements. A policy can
observe past evidence and use private coins. Given that
history, it declares a width and a favorite $h$ before
drawing the list. The list law is the same for every
hypothetical truth, and $h$ maximizes expected multiplicity.
Ties are allowed unless specified. The grader sees the
realized list and the true output $j$. Write

$$\sigma=(10+c)^{-1},\qquad
P_j(z)=s_j(1+2\,1_{j=z})+(1-10s_j)1_{h=z}.$$

Take $c\ge20$ and $\sigma\le s_j\le3\sigma$ through
Theorem 2. Section 3 varies both the scale and the allowed
range. Only bits indicating agreement with the shared draw
$z$ are returned. They identify a cell of a partition of
the eight labels into proposed singletons and the remaining
labels, if any. The ordered list and roles are observed.

## 1. Remove the unknown scale

Let $J$ be the union of cells **excluding** the favorite.
Let $\ell=|J|$, $k_j=\ell+2\,1_{j\in J}$ and $m_C=|C|$.
Every nonempty list has $1\le\ell\le7$. For an observation
in $J$ its conditional law is

$$\phi_j(C)=(m_C+2\,1_{j\in C})/k_j.$$

That event has probability $\alpha_j=k_js_j$.
Otherwise the observation is the unique cell containing $h$.
Consequently multiplying by $\phi_j$ on the event and by
one otherwise makes each likelihood ratio a martingale
under its denominator. This remains exact for an adaptive
choice of scale after seeing the list. The grader cannot
choose the scale after observing the fresh suggestion.

**Mask** sets $s_j=\sigma(\ell+2)/k_j$. The ratio is between
one and three. This equalizes all event probabilities at
$\alpha=\sigma(\ell+2)$, so the conditional update recovers
the full likelihood ratios. At width one either the list
contains $h$ and $J$ is one cell of size seven, or $J$ is
a single proposed label. In both cases Mask makes the bits
independent of the truth. In particular, observing passes on
every proposed answer over time need not identify even one
edge.

For a prior $\pi$ the information in a fixed list's response
is the minimum over predictive laws $Q$ of
$\sum_j\pi_j D(P_j^{\rm obs}\|Q)$. Subtracting the value at
the mixture leaves the divergence of that mixture from $Q$.
Divergence is nonnegative by $\log x\le x-1$. Expanding
over the event and its complement splits each term into
a binary divergence and $\alpha_jD(\phi_j\|Q_J)$ where
$Q_J$ conditions on $J$. This gives two useful lower bounds.

* If all plausible labels belong to $J$, discard the binary
  terms and use $\alpha_j\ge\alpha$. Minimize the remaining
  sum over $Q_J$. Mask attains the bound exactly.
* For the uniform prior keep only terms with $j\in J$ and
  use the same lower bound. The average of their $\phi_j$
  equals $m_C/\ell$, exactly the law outside $J$. Again
  Mask attains the bound.

Since the adversary may condition on the realized list,
these calculations apply separately inside a random design.

### Theorem 1 · Uniform prior

Write $F(x)=(x+2)\log(1+2/x)$, $G(x)=x\log(1+2/x)$.
Under a uniform prior the worst information in nats,
divided by $\sigma$, is

$$U=\frac18\sum_{C\subset J} m_C\{F(m_C)-F(\ell)\}.$$

Here and below the sum is over observation cells in $J$,
including $J$ itself when it is one cell. Indeed the
$m_C$ truths in the cell have numerator $m_C+2$, the
remaining $\ell-m_C$ have numerator $m_C$, and the
mixture on the event has probability $m_C/\ell$.

With $d$ distinct labels there are only two possible
values. If $h$ occurs, the cell sizes in $J$ are $d-1$
ones and the positive remainder $8-d$, with $\ell=7$.
Otherwise there are $d$ ones and $\ell=d$. Here are the
larger values rounded to nine places. For each $d$, lists
including $h$ achieve the maximum. Select the other labels
uniformly and permute the list to make $h$ modal.

| Distinct $d$ | $U$ | $U/d$ |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | .158970920 | .079485460 |
| 3 | .316924129 | .105641376 |
| 4 | .473233026 | .118308257 |
| 5 | .626615355 | .125323071 |
| 6 | .773944099 | .128990683 |
| 7 | .904756135 | .129250876 |
| 8 | .904756135 | .113094517 |

The certificate compares both cases by rational inequalities.
Duplicates increase cost without increasing this bound.
Hence width seven wins. To maximize the **sum of standalone**
uniform-prior gains, charge each width $N$ a deficit equal
to $NU_7/7$ minus its best value. Sevens cost zero, sixes
cost less than .001562 and every other positive width costs
more than .0196. This includes widths above eight since
a response can reveal at most the complete partition.
For 192 and 216 slots the feasible splits with respectively
four and one sixes cost less than .00625. Among splits
using only those two widths, reducing the number of sixes
any further violates the residue modulo seven. The unique
optimal **counts** are thus $(24,4)$ and $(30,1)$ in
decreasing width order. This objective can count redundant
information in different responses.

## 2. Two plausible labels

### Theorem 2 · Uniformly over binary priors

Let $p$ be the prior on $u$ and $1-p$ on $w$, with
$0<p<1$. Fix $h$ outside the two. Draw $hu,hw,uw$
with equal probability, then shuffle the two positions.
This design maximizes the minimum mutual information
**per proposal** across all widths and all modal list
laws, allowing repeated labels. If the favorite must be
unique, mix in $hh$ with arbitrarily small probability
to approach the same supremum.

Here are the comparisons. Define
$$f(x,y)=px\log x+(1-p)y\log y-m\log m,\quad
m=px+(1-p)y.$$
This is a cell's contribution when the two probabilities
are $\sigma x,\sigma y$, after dividing by $\sigma$.
Put
$$
 A=f(3,1),\quad B=f(1,3),\quad C=f(6,8),\quad D=f(8,6),
$$
$$
 R=A+B,\quad L=A+C,\quad J_2=B+D,\quad K=(R+L+J_2)/3.
$$

Under Mask, if both labels are in $J$ then revealing
their individual cells and lumping all remaining labels
gives $R$. Merging cells reduces information by the
nonnegativity of conditional divergence. If neither is
in $J$, the information is zero. If only $u$ is in $J$,
separating $u$ from all other labels in $J$ gives the
upper bound
$$
 V_\ell=f(3,(\ell+2)/\ell)+(\ell-1)f(1,(\ell+2)/\ell).
$$
Those other labels have the same ratio, so further splits
within them give nothing. If only $w$ is in $J$, interchange
$p$ and $1-p$.

We need the strict comparisons
$$V_\ell<L<K<R,\qquad J_2<K,\qquad 2R<3K.$$
The proof uses $-f''(x,y)=(x-y)^2/m$, with derivatives
in $p$, and zero values at $p=0,1$.

1. The negative second derivative of $L-V_\ell$, divided
   by four, is
   $$\frac{9}{(1+2p)(8-2p)}
     -\frac{(\ell-1)(\ell+2)}
      {(\ell+2+2(\ell-1)p)(\ell+2-2p)}.$$
   The common numerator is concave, with quadratic
   coefficient $4(\ell-1)(\ell-7)$ and endpoints
   $(\ell+2)(\ell+26)$ and $9(\ell^2-2\ell+4)$.
   Both are positive. Hence $L-V_\ell$ is strictly
   concave with zero endpoints.
2. Comparing denominators gives $A>D$ and $B>C$ by
   the same strict concavity argument. Thus $R>L,J_2$
   and $R>K$. Also $3K-2R=C+D>0$.
3. For $g=3(K-L)=2B-A-2C+D$, direct differentiation
   gives $g'(0)=5\log(256/243)>0$ and
   $$-\frac{g''}{4}=
     \frac{5(2p^2+25p-6)}{2(4-p)(p+3)(3-2p)(2p+1)}.$$
   It is convex up to the unique numerator zero and
   concave afterwards. It starts at zero with positive
   slope, stays positive through the change of curvature,
   and ends at zero. Reflection gives $K>J_2$.

Width one gives zero. Width three or larger gives at most
$R/3<K/2$ per proposal. For width two, if $h$ is one
of $u,w$, the $V_\ell$ comparison suffices. Otherwise,
write $n_j$ for multiplicity in the actual list.
The following upper bound on Mask information holds
list by list, still in units of $\sigma$.

$$K+(K-J_2)(n_u-n_h)+(K-L)(n_w-n_h). \tag{2}$$

On $hu,hw,uw$ it gives $L,J_2,R$ exactly. On $hh$ it
gives $C+D>0$ for zero information. On $h$ with any
other outsider it gives $L+J_2-K>0$ for zero. The other
lists omit $h$ and at least one of the pair. The bound
is at least $K$, exceeding their value. On averaging,
the two corrections in (2) are nonpositive by modality.
The triangle of three equiprobable lists attains $K$,
since both labels are in $J$ on each of them. Section 1
gives the matching guarantee against every allowed scale.
For outsider $h$, equality forces support on those three
unordered pairs and equal expected counts, hence equal
probabilities. The split between the two orders is free.

## 3. Directional evidence, calibration and verifier prices

### Theorem 3 · A sharp one-list game

Let $c\ge4$, and allow $\sigma\le s_j\le\rho\sigma$
for $1\le\rho\le\min(3,(10+c)/10)$. Fix ordered hypotheses
$u$ true and $w$ null. Maximize the worst conditional
expectation under $u$ of $\log E$, where $E\ge0$ has
conditional expectation at most one under $w$ for
**every** allowed channel. Condition before the list
draw. This is a directional benchmark. A learner need
not know the direction for the pair or triple solutions.

For any feasible alternative and null laws $P,Q$ on
the list and response,
$$
 E_P\log E\le D(P\|Q)+\log E_Q E \le D(P\|Q).
$$
This follows by applying log concavity to $E\,Q/P$ on
the support of $P$. The same proof permits auxiliary
randomness with the same conditional law. Because the
list law is common, the divergence is the mean of the
response divergences.

The optimal expected log gains per query, **divided by
$\sigma$**, are

| Width | Optimum | Construction |
|---:|---:|---|
| 1 | $\Gamma(c,\rho)$ below | Clipped binary ratios |
| 2 | $K=2\log(12)/3$ | The three equiprobable pairs |
| $\ge3$ | $R=2\log 3$ | Include $h,u,w$ and pad with $h$ |

Here $K,R$ denote directional values from this point on.
In particular the minimax pair gain per proposal is
$I_2=K/2=\log(12)/3$ when verifier calls are free.

**Proof for widths at least two.** For an upper bound,
use $s_j=\sigma$ for all $j$. The full suggestion has
divergence $R$ when $h$ is outside the pair, since only
$u,w$ differ and their masses are $3,1$ versus $1,3$
in scaled units. With an insider favorite it is at most
$$\max(F(1)-G(5),F(5)-G(1))<K.$$
Indeed a boost of two on a base $x$ adds $F(x)$ in the
forward direction and subtracts $G(x)$ in reverse. The
favorite's base is $1+c\ge5$. The functions $F,G$
are decreasing and increasing respectively, by integrating
$1/(x+t)$ over $0\le t\le2$ after multiplying by $x+2$
or $x$. Coarsening cannot increase divergence since the
omitted conditional divergences are nonnegative.

For outsider $h$ and width two the three lists $hu,hw,uw$
give $L=F(1)-G(6)$, $J_2=F(6)-G(1)$ and $R$.
A list that singles out only $u$ can at best reduce
the base of the cell containing $w$ to six by singling
out $h$ as well. Otherwise the cell contains $h$ and
has base at least $6+c$. The reverse comparison holds
for singling out $w$. If neither is singled out the
information is zero. Thus (2) holds with these new
values, since $L,J_2<K$, $R+L+J_2=3K$ and
$3K>2R$. Average over the list law as before.

In the attaining designs $u,w\in J$. The canonical
likelihood ratio $\phi_u/\phi_w$ on the event, with
unit value off it, is calibrated for the entire range.
Under $u$ its expected log conditional on a list is
$\alpha_u D(\phi_u\|\phi_w)$, smallest at $\sigma$.
At that endpoint the event probability is the same
for both labels, so the conditional ratios recover
the full upper bound for the specified list. This also
explains why the pair and triple gains do not depend
on the width of the scale interval.

**Proof for width one.** For a proposal other than $h$,
observe whether it passes. The two possible scale-free
coefficients are 1 and 3. For a proposal of $h$, observe
whether it fails. The coefficients are 7 and 9. Take
$a=\min(\rho,3)$, $b=\min(7\rho,9)$ and put

$$d(x,y)=x\log(x/y)+(10+c-x)\log((10+c-x)/(10+c-y)).$$
$$A=d(3,a),\quad B=d(9,b),\quad C=d(b,9),\quad D=d(a,3).$$

The closest endpoints are feasible for each list, including
a common distribution where the intervals overlap. This
gives an upper bound by the scaled binary divergences.
It is attained by the likelihood ratio of these endpoints.
Its expectation under the null is maximal at that null
endpoint, and the alternative expectation of its logarithm
is minimal at that alternative endpoint. Both are affine in
the actual Bernoulli probability, with slope directed toward
the hypothesized alternative. When endpoints coincide use
the constant one.

If $h=w$, proposals of $h,u$ give $B,A$, the rest zero.
If $h=u$, proposals of $h,w$ give $C,D$. If $h$ is
outside, the respective gains on $h,u,w$ are $0,A,D$.
Sort the proposal probabilities $p_1\ge\cdots\ge p_8$
with $h$ first. The law mixes uniform initial segments,
with weights $k(p_k-p_{k+1})$, $p_9=0$. Thus

$$\Gamma=\max\{ B,C,(A+B)/2,(C+D)/2,A/2,D/2,(A+D)/3\}.$$

Any additions of zero-value labels after all informative
ones only reduce the mean. In particular $\Gamma=0$ at
full ambiguity $\rho=3$. This failure is sharp for the
singleton alone. $A>0$ for every $\rho<3$.

### Crossings

For a known channel ($\rho=1$), the best singleton design
is the equal mixture of $w,u$ with favorite $w$. To see
this, write
$$
 A=F(1)-G(c+7),\quad B=F(7)-G(c+1),\quad
 C=F(c+1)-G(7),\quad D=F(c+7)-G(1).
$$
All decrease strictly with $c$ towards limits obtained
by replacing $F(\infty),G(\infty)$ by 2. Use
$A_\infty>\max(B_4,D_4)$ and $D_\infty>C_4$.
Moreover $A+B>C+D$ because $F+G$ decreases strictly.
For the latter, the derivative is
$\int_0^2(2t-2)/(x+t)^2\,dt<0$ by pairing $t$ and $2-t$.
Finally $A+3B>2D$ follows on $[4,8]$ from
$A_\infty+3B_8>2D_4$ and on $[8,\infty)$ from
$A_\infty+3B_\infty>2D_8$. These inequalities compare
every entry in the maximum.

Hence $\Gamma(c,1)$ crosses $K/2$ exactly once, in
$(35.32313498,35.32313500)$. At $c=20$ the ambiguity
threshold in $\rho$ instead lies in
$(1.01336173,1.01336174)$. Each positive entry in the
maximum decreases strictly until it vanishes, by the
strict monotonicity of binary divergence as the two
probabilities move together. Thus only about **1.34%**
upward uncertainty in this example changes the best
directed width. The certificate brackets both roots
by rational endpoint tests.

If one verifier call costs $d\ge0$ slots, compare
$\Gamma/(1+d),K/(2+d),R/(3+d)$. Wider lists are dominated
at positive slot cost. When $\Gamma>K/2$ the first
transition occurs at $d=(2\Gamma-K)/(K-\Gamma)$.
Otherwise start with width two, allowing a tie at zero.
The next transition is at
$$d=(3K-2R)/(R-K)\in(1.06426693,1.06426694).$$
The transitions are in that order since
$\Gamma\le\Gamma(4,1)<2K-R$. Equalities give ties.
For a strict favorite all values are suprema by mixing
in all-favorite lists with vanishing probability.

This price is a conversion factor for **one** shared
judgment. The experiment fixes dense Transformer work
and counts judgments. The calculation does not price
permanent evaluation, neural training examples, or wall
time. Nor does a directional optimum identify the best
finite-horizon schedule for a prior on all assignments.
