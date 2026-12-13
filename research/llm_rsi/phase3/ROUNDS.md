# 30D · How many times must a system change its tests?

[Setting](SUBSPACE.md) · [exact bounds](rounds.py) · [forecast](rounds_trial.py)

Six measurements in two batches allow one redesign. The tests in the
second batch can depend on *all* the first answers. The central question
is whether any such method can substitute for repeatedly changing the
tests. We get matching necessary and sufficient scaling for a hidden
direction. A fixed rule achieves it. This isolates the value of feedback
before asking whether a learned change to the rule buys anything more.

## Channel and budgets

Unknown $P$ is an orthogonal rank-$q$ projector in $d$ dimensions.
Scores are averaged over uniformly rotated $P$, generated for example
by a Gaussian orthonormal frame. For minimax upper bounds on performance,
the average bounds the worst orientation. Each visit costs $d$ units
of squared test length, spread arbitrarily over a real $d$ by $d$ matrix
$T$. Read $Y=T(I-\delta P)+\sigma W/\sqrt d$, with fresh independent
standard normal entries in $W$, $0<\delta<1$, $\sigma>0$ known.
Allow singular $T$, unlimited computation and independent randomization.
At a batch boundary choose all designs for the next batch from the past
alone. Positive integer sizes $n_1,\ldots,n_k$ are fixed in advance.
Allow independent randomization over such schedules by conditioning.
The output is any rank-$q$ **orthogonal** projector $Q=Q^T=Q^2$
from the transcript. Only subspace estimates have this interpretation.
Loss $L=\mathbb E(q-\mathrm{tr}(QP))$. Measurements include no other
channel information. In particular no known starting direction is given.

## A finite inequality for every adaptive rule

Put $m=q(d-q)$ and $S=\sum T^T T$. For all these methods,

$$(m-dL)^2\le L(1-L/q)\mathcal I,\qquad
\mathcal I=\frac{\delta^2 d}{\sigma^2}\mathbb E
 [(d-q)\mathrm{tr}(PS)+q\,\mathrm{tr}((I-P)S)]. \tag{1}$$

The independent 30C review suggested the rotation argument and the
sharper factor $1-L/q$. We spell it out because it also gives a
batch-by-batch obstruction.

For each elementary skew rotation $H=e_i e_j^T-e_j e_i^T$, $i<j$,
write $D_H=HP-PH$ for the derivative under rotation of the truth, and
$U_H$ for the derivative of the log density of all readings at their
fixed values. Keep the external coins fixed. Even a discontinuous
choice of tests has no derivative here, since its inputs are fixed.
For a finite experiment, means and their derivatives are uniformly
bounded by the budget. The product Gaussian density and its derivative
are dominated by a constant times a linear polynomial in the norm of
the readings times a Gaussian with wider variance. Thus differentiation
and integration commute. The directional score increments are centered
given the past and $P$, with variance
$\delta^2 d\|T D_H\|_F^2/\sigma^2$. Distinct visits have zero cross terms.

All sums over skew generators below are invariant under orthogonal
basis changes. The generators are orthonormal for half the Frobenius
inner product and the sums contract the same linear or bilinear maps
over that basis. In coordinates with $P$ diagonal only the $m$ cross
pairs contribute. Each $D_H$ then has two signed entries of equal sign.
Consequently

$$\sum_H\|D_H\|_F^2=2m,\quad
\sum_H[H,D_H]=-2d(P-qI/d),\quad
\sum_H D_H^2=(d-q)P+q(I-P).$$

The last identity gives $\mathbb E\sum U_H^2=\mathcal I$. The prior
average of the derivative of $\mathrm{tr}((Q-P)D_H)$ times the density,
including the derivative of that density, is zero by rotation
invariance. Summing the product rule gives

$$\mathbb E\sum_H\mathrm{tr}((Q-P)D_H)U_H=2m-2dL.$$

In the same coordinates,
$\sum_H\mathrm{tr}((Q-P)D_H)^2=4\|Q_{12}\|_F^2
=4\mathrm{tr}(Q_{11}-Q_{11}^2)$ by idempotence. Apply Cauchy to the
eigenvalues of $Q_{11}$ and Jensen to their sum. The expectation is at
most $4L(1-L/q)$. Cauchy on the score identity proves (1).

**Two consequences for 30C.** With $q<d/2$, a first uniform test and
$n-1$ further visits, $\mathcal I\le(\delta^2d/\sigma^2)m
[2+(n-1)d/q]$. This follows from $\mathrm{tr}(PT^TT)\le d$.
When $L=O(\sigma^2)$ divide (1) by the information bound and pass to a
lower limit. The same applies on any subsequence of bounded
$L/\sigma^2$. With $\delta=15/16$, multiplying by $225(1+1/256)/d$
gives exactly the [one-pilot leading bound](SUBSPACE.md) on average
over orientations and hence in the worst case. This allows arbitrary
predictable designs and projector estimators, including those with
noise-dependent limiting tests. The equivariant one-pilot construction
attains it. For $d=64,q=1,n=6$, at noise 1.5 or 3 even $L=1/257$
violates (1), as do all smaller losses by monotonicity on this interval.
Thus the forced inverse cannot beat the identity at these levels on
average. Shrinking the gain lies outside this forced-inverse statement.

The qualification about averaging matters. Here is the reviewer's
pointwise counterexample at a favored $P_*=e_1 e_1^T$, $d=4,q=1,n=3$.
Use $I$ then $2P_*$ and the likelihood score $K$ from 30C.
Let $x$ be the squared length of the $1$ by $3$ cross block of
$\sqrt d K/\sigma$ after two visits. At that truth the block is
$N(0,6I_3)$. If $x<1$, use $\sqrt{4/3}(I-P_*)$ last. Otherwise use
$2P_*$. By the same cross-block equation, conditional leading loss
up to a common factor is $(x+3h)/(6+h)^2$, with $h=4/3$ or $4$.
On $[0,1]$ the first is strictly smaller by cross multiplication,
elsewhere use the second. This beats the leading constant there.
The limiting decision retains measurement noise and the improvement
is specific to a favored orientation.

## Sharp scale of the feedback budget for one unknown direction

Set $P=vv^T$, $\alpha=d\delta^2/\sigma^2$, $\beta_i=n_i\alpha$ and

$$\Pi=\prod_i(1+\beta_i).$$

Let $r$ be expected squared alignment, $1-L$. For $u\ge0$ set
$$f(u)=\frac{2d+u+\sqrt{u^2+4(d-1)u}}{2(d^2+u)}.$$

**Upper bound.** Start with $u_0=0$. Recursively compute
$$u_i=u_{i-1}+d\beta_i[1+(d-2)f(u_{i-1})]. \tag{2}$$
Then $r\le f(u_k)\le(3\Pi-1)/d$. Indeed (1) bounds $r$ by the larger
root of $(dr-1)^2=u r(1-r)$ whenever $\mathcal I\le u$. This root
increases from $1/d$ to one since the ratio on the right branch
$(dr-1)^2/[r(1-r)]$ increases there. Before each batch the mean
energy of any one design on $v$ is at most $d f(u_{i-1})$. To see
this, sample one eigenvector of $T^TT$ with probability equal to its
eigenvalue divided by $d$. Its expected alignment equals the energy
divided by $d$ and uses only the previous transcript. Apply (1) at
that earlier stop. This proves (2) by induction. The quadratic also
gives $df(u)\le2+u/d$. Consequently $3+u_i/d\le
(1+\beta_i)(3+u_{i-1}/d)$.

**A matching rule.** Start at a uniform unit vector $x$. During each
batch use $T=\sqrt d\,e_1 x^T$ throughout. Average the first rows of
$(T-Y)/(\delta\sqrt d)$ as a column $z$. Conditional on the past,

$$z=Px+\xi/\sqrt{d\beta},\qquad x'=\mathrm{normalize}(x+\beta z),$$

where $\xi$ is standard normal. Set $\lambda=1+\beta$. For
$X=(v^T x)^2$, the next squared alignment is $U/(U+V)$, with independent
parallel and perpendicular squared lengths. Conditional means are
$\mu=\lambda^2 X+\beta/d$ and $\nu=1-X+(d-1)\beta/d$. The parallel
variance is $4(\beta/d)\lambda^2 X+2(\beta/d)^2\le4\mu\beta/d$ by
the Gaussian second and fourth moments.

For nonnegative $a$, positive $b$ use $F(x)=x/(a x+b)$.
Cauchy applied to $U/\sqrt{D}$ and $\sqrt D$ with
$D=U((a+b)U+bV)$ yields

$$\mathbb E[F(X')\mid X]\ge
\frac{\mu}{(a+b)(\mu+4\beta/d)+b\nu}.$$

Decrease $\mu$ on the right to $\lambda^2 X$. This gives another
function of the same form with

$$a'=a+b(1-\lambda^{-2}),\qquad
 b'=b/\lambda+(4a+3b)\beta/(d\lambda^2). \tag{3}$$

Apply (3) **backwards** from $(0,1)$. Now
$\mathbb E X_0=1/d$, $\mathbb E X_0^2=3/[d(d+2)]$. Indeed invariance
under a 45 degree rotation gives fourth moment three times the mixed
second moments, and the square of the sum of squared coordinates is one.
Another Cauchy bound gives
$$r\ge [d b+3a d/(d+2)]^{-1}. \tag{4}$$
This performance holds for every fixed orientation.

**Consequence.** Optimal recovery has order $\min(1,\Pi/d)$ up to
absolute constants for all schedules. For $\Pi\le d$, (3) gives
$a'+2b'\le(a+2b)(1+8\beta/(d\lambda^2))$, so throughout
$a+2b\le C=2\exp(8\log(d)/d)$ since $\beta/\lambda\le\log\lambda$.
Iterating $db'\le db/\lambda+4C(1-1/\lambda)$ yields
$db\le d/\Pi+4C$. Use (4) and $C\le2\exp(8/e)$.
For $\Pi>d$ attenuate readings to strengths with product exactly $d$,
for example by reducing every strength by the same multiplicative
factor via independent Gaussian noise added to $z$. The measurements
are still charged. This proves the order for both average performance
and minimax performance. At fixed total visits, balancing integer batch
sizes maximizes the product since replacing $a,b$ by $a-1,b+1$ for
$a\ge b+2$ increases the pair product by $\alpha^2(a-b-1)$.
This is a scaling result, not exact finite optimality of that schedule.

## A finer prediction near the transition

Fix $\beta>0$ in every batch, $\lambda=1+\beta$, $c=1+1/\lambda$.
Along sequences with $d\to\infty$ and $\lambda^k/d\to\tau\in(0,\infty)$,
the squared alignment of the matching rule satisfies

$$X_k\ \Longrightarrow
\frac{\tau c Z^2}{1+\tau c^2 Z^2},\qquad Z\sim N(0,1). \tag{5}$$

To verify, leave the update unnormalized. Take $v=e_1$, $y_0$ standard
normal and $y_{j+1}=(I+\beta P)y_j+
\sqrt{\beta/d}\|y_j\|\xi_{j+1}$. Its direction follows the rule. Define
$s_j=y_{j,1}/\lambda^j$, $b_j=\|y_j\|^2/(d\lambda^j)$. Direct expansion
gives

$$s_{j+1}=s_j+\sqrt{\beta b_j}\lambda^{-1-j/2}\xi_{j+1,1},\qquad
 b_{j+1}=b_j+(\lambda-\lambda^{-1})\lambda^j s_j^2/d+e_{j+1}.$$

Here the last term is conditionally centered. The inner-product
noise and centered sum of squares give conditional mean absolute
error at most $(2\sqrt\beta+\sqrt{2}\beta/\lambda)b_j/\sqrt d$ by
Cauchy and $\|(I+\beta P)y_j\|\le\lambda\|y_j\|$. The sum of
$\mathbb E s_j^2$ and $\mathbb E b_j$ starts at two. Its one-step
multiplicative growth is at most
$1+\beta\lambda^{-2-j}+(\lambda-\lambda^{-1})\lambda^j/d$.
The product stays bounded up to $k$ because both geometric sums do.
The sum of absolute errors therefore tends to zero in mean as
$k=O(\log d)$.

Couple the parallel normals across dimensions. For each fixed $j$,
$b_j\to1$ in mean by the expansion and the initial variance $2/d$.
Thus $s_j$ converges in mean square to the corresponding partial
Gaussian sum with $b_i=1$, using
$(\sqrt b-1)^2\le|b-1|$. The remaining martingale increments after $j$
have total second moment $O(\lambda^{-j})$, uniformly through visit $k$.
Consequently $s_k$ converges in mean square to the infinite Gaussian
sum $S$, with variance $1+\sum_{j\ge0}\beta\lambda^{-2-j}=c$.
In the expansion for $b_k$ the fixed early terms vanish and the remaining
$s_j^2$ can all be replaced by $S^2$ with vanishing mean error by the same
tail bound and Cauchy. Summing the coefficients gives $b_k\to1+c\tau S^2$.
Now $X_k=\lambda^k s_k^2/(db_k)$ proves (5). Boundedness also gives
convergence of the mean.

For $a=\tau c^2$ use the integral of $\exp[-t(1+a Z^2)]$ over $t\ge0$
to average the reciprocal. The Gaussian integral leaves
$\int_0^\infty e^{-t}/\sqrt{1+2at}\,dt$. Substituting
$u=\sqrt{t+1/(2a)}$ gives $\sqrt\pi z e^{z^2}\mathrm{erfc}(z)$ at
$z=1/\sqrt{2a}$. Subtract from one and divide by $c$ to forecast the mean.

## Numeric locks and public check

For six visits, [exact rational rounding](rounds.py) in (2)–(4)
gives these strict separations. Maximize the upper bound over all
integer splits with at most the stated number of batches.

| d | Strength per visit | At most this many batches | Universal upper | Constructive split | Lower |
|---:|---:|---:|---:|---|---:|
| 8192 | 6 | 1 | .00896 | 3+3 | .03837 |
| 8192 | 6 | 2 | .08249 | 2+2+2 | .13723 |
| 65536 | 8 | 3 | .13258 | 2+1+1+2 | .16006 |

The last row uses the best ordering under (4).
No ordering is needed to beat .13258 with six single visits at .25313.

At public key 8631 use 32,768 independent scalar paths under the exact
one-dimensional transition. One draw per panel. Use the same initial
orientation and Gaussian components for the control that discards $x$
on every revision. This tests the following finite extrapolations of
(5) for equal batches, no sampling from any exam.

| Dimension | One batch | Two | Three | Six |
|---|---:|---:|---:|---:|
| 8192 | .004574 | .040849 | .168740 | .662437 |
| 65536 | .000761 | .009626 | .064847 | .618197 |

Require each absolute miss below .012 and both six-batch averages
above the replacement control. These thresholds concern this public
extrapolation only. No LLM, learned policy or solver claim.
