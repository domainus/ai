# Optimal credit under a bound on total weight

[Registration](CYCLE15.md) · [survival theorem](BOUNDARY.md) · [checks](certificate.py)

## 1. The variance budget

Consider one homogeneous wrong list of size $b$. As in
[Theorem 1](BOUNDARY.md), the learner sees the signs before
drawing integer weights in $[0,h]$ with individual conditional
means one. For each possible sign pattern put
$S=\sum_j W_j$, $X=W\cdot z$, $g(z)=E[X^2\mid z]$. Require
$\operatorname{Var}(S\mid z)\le v$ for each pattern. We will
maximize the minimum of $E_\nu g$ over balanced sign laws
(all marginal means zero). Apply the construction to each
rival. For $h=1$, unit weights are forced and the optimum is
$e=b\bmod 2$ by pairing opposite signs of smallest net count.

For $h\ge2$ write $k$ for the smaller sign count,
$\ell=b-k$, $s=\ell-k$. Let $Q(x)$ interpolate the squares
of the integers linearly, so $Q$ is even and convex. Define

$$ \phi(x)=[Q(x)+(h-1)Q(x/(h-1))]/h,\qquad
 x_v=\phi^{-1}(v)\quad(x_v\ge0). $$

On $[j,j+1]$ for integers $j\ge0$ the slope of $\phi$ is
$2(1+j+\lfloor j/(h-1)\rfloor)/h$. This gives an exact
rational inverse at rational budgets, including the kinks.

**Theorem 2.** The pointwise maximum $M_v(s)$ of $g(z)$ and
the optimal minimum $R_*(v)$ are

$$ M_v(s)=\min\{h(k^2+\ell^2),\
                 b^2+v-4k(b-x_v-hk)_+\}, $$

$$ R_*(v)=\min\{h(b^2+e)/2,\
                 b^2+v-4\max_k k(b-x_v-hk)\}. \tag{1} $$

The maximum is over integers $0\le k\le\lfloor b/2\rfloor$,
including zero. For fixed total use $v=0$, which removes $v$
and $x_v$ and leaves only the second term in (1). With no
constraint the optimum is the first term. At $b=16,h=8$
the optima for $v=0,2,16,768$ are $224,240,272,1024$.

### Upper bounds

Let $A$ be total minority weight and $B$ total majority
weight. All expectations below condition on the sign vector.
Then $E A=k$, $E B=\ell$, $A\le hk$, $B\le h\ell$,
$S=A+B$, and $X^2=(A-B)^2$. Consequently

$$ E X^2\le E(A^2+B^2)\le h(k^2+\ell^2),\qquad
 E X^2=E S^2-4E(AB)\le b^2+v. $$

For $k>0$, after drawing the weights introduce an indicator
$I$ with probability $A/(hk)$ of being one. Its mean is
$1/h$. Define $y=b-E[S\mid I=1]$. Then
$E[S\mid I=0]=b+y/(h-1)$ and
$\operatorname{Cov}(S,A)=-ky$. The conditional second moment
of the integer $S-b$ is at least $Q$ of its conditional mean,
since $Q$ agrees with the square at integers. Averaging gives
$v\ge\phi(|y|)$, hence $y\le x_v$. Finally
$\operatorname{Var}(A)\le(h-1)k^2$, so

$$ E(S-2A)^2
 \le (b-2k)^2+v+4(h-1)k^2+4kx_v
 = b^2+v-4k(b-x_v-hk). $$

Together these bounds give the first formula. The case $k=0$
already follows from the first two bounds.

### Attaining each point

It suffices to realize integer totals $A,B$ in their bounds
with the stated means. Pack each total into its own group
using entries of size $h$ then at most one remainder.
Permute uniformly inside each group. Exchangeability gives
each slot mean one, even when the two groups have different
sizes. Empty groups always get total zero.

* For the free maximum, choose $(A,B)=(hk,0)$ or $(0,h\ell)$
  with probability $1/h$ each, otherwise $(0,0)$. The two
  groups are disjoint in the sense $AB=0$. This law has
  total variance $v_f=h(k^2+\ell^2)-b^2$.
* If $0<k<b/h$, let $d=b-hk$. For $0\le x_v\le d$ choose
  $I$ with probability $1/h$ of being one and set $A=hk I$.
  On $I=1$ round $S$ to neighboring integers with mean
  $b-x_v$, and on $I=0$ with mean $b+x_v/(h-1)$. Put
  $B=S-A$. When active this belongs to $[0,d]$ and
  $d\le h\ell$. Otherwise the largest required mean is
  $b+d/(h-1)=h\ell/(h-1)\le h\ell$. Bounds are integral,
  so rounding is feasible. This attains variance exactly
  $\phi(x_v)=v$, maximal $\operatorname{Var}(A)$ and $y=x_v$.
  At $x_v=d$ it has $AB=0$, so $\phi(d)\le v_f$.
* If $k\ge b/h$, choose $(b,0)$ with probability $k/b$ and
  $(0,b)$ otherwise. Both groups can hold $b$. For $k=0$
  use $(0,b)$ only. These are disjoint at zero variance.

Starting from the first disjoint law of smallest variance
just constructed, mix with the free law to reach every
intermediate variance up to $v_f$. All total means are $b$,
so variance mixes linearly. Disjointness gives $E X^2=b^2+v$
there. Larger budgets use the free law. This proves attainability.

The pointwise maximizers are available simultaneously on
every sign vector. Since $M_v$ is even, a fair mixture of any
minimizing pattern and its negative gives the matching balanced
upper bound. Minimizing separately the two expressions for
$M_v$ now gives (1). Even if one only controls expected total
variance under **every** balanced law, that same pair has
average variance at most $v$. The value $M_v(s)$ is concave
in $v$ by mixing kernels with identical means, so the average
squared moment on the pair is still at most $M_v(s)$.

## 2. Minimum extra variation on reliable grades

Fix $R\in[e,R_*(v)]$ as the required protection. For this
section $s=\sum_j z_j$ is **signed**, ranging over
$\mathcal S=\{-b,-b+2,\ldots,b\}$. The added variance on a
pattern is $g(z)-s^2$. The learner cannot see whether a
homogeneous list is correct. Use the same rule on any type
and require the stated protection if it is wrong.

On every pattern we can achieve any second moment between
$s^2$ and $M_v(|s|)$ by mixing unit weights with the
pointwise maximizer. In particular use the latter with
probability $(R-s^2)_+/(M_v(|s|)-s^2)$, zero at a zero
denominator. This produces $g(z)=\max(s^2,R)$. It minimizes
expected added variance simultaneously for **every** law
invariant under sign reversal. Indeed an antipodal pair is
balanced, hence the average second moment on each pair must
be at least $R$ as well as at least $s^2$.

A reliable type need not produce a sign-symmetric law. Its
valid grades may have arbitrary dependence with slot means
at least $\mu$, where $0\le\mu\le1$ and $\mu b\ge e$.
Take the worst expected added variance over all such laws.
Use the per-pattern budget from Section 1.

**Theorem 3.** Put

$$ r=R-e,\qquad
 T=\min_{s\in\mathcal S,\ s>0}\frac{M_v(s)-R}{s},\qquad
 t_*=-\min(r/b,T),\qquad H_t(s)=(R+t s-s^2)_+. $$

The minimum worst expected added variance is the upper
concave envelope of $H_{t_*}$ on the **nonnegative** grid,
evaluated at $\mu b$. Compute it by the largest linear
interpolation between two grid points spanning $\mu b$,
allowing the singleton $\mu b$ when present. An optimal law
uses $g(z)=s^2+H_{t_*}(s)$. When $T\ge r/b$ the value is
$(1-\mu)r$. For $b=16,h=2,v=0,R=40,\mu=3/4$ the optimal
cost is $10$, while the sign-symmetric floor costs $72/7$
in the worst case. At $R=32$ both costs equal $8$.

### Reduction to a supporting line

Average a feasible kernel over a uniform permutation of the
slots and undo the permutation. This preserves protection and
cannot increase worst cost, since both adversary classes
are invariant under permutations and weight means are fixed.
Thus we may optimize over $g$ depending only on $s$. Any
distribution of $s$ is realized by a law uniform on the
patterns with that count. This gives equal slot means $E s/b$.
The two constraints on graders reduce to $E s=0$ and
$E s\ge\mu b$ respectively.

Protection is equivalent to the existence of a real $t$
with $g(s)\ge R+t s$ on the grid. Sufficiency follows by
averaging. For necessity test every pair $s_-<0<s_+$ mixed
to mean zero. Each gives
$(g(s_-)-R)/s_-\le(g(s_+)-R)/s_+$. Choose $t$ between the
largest left and smallest right slopes and test zero if
present. The least possible added variance at this slope
is $H_t(s)$, feasible exactly when $|t|\le T$. The expected
cost on the reliable law mixing mass $1-\mu$ on a balanced
pair $\pm e$ and $\mu$ at $b$ is at least $(1-\mu)r$.
If $T\ge r/b$, slope $-r/b$ attains this worst bound since
$H_{-r/b}(s)\le r(1-s/b)$ everywhere. The envelope on the
nonnegative grid gives the same value by interpolating
between $e$ and $b$ (or just $b$ if $e=b$).

### When the budget restricts the slope

Otherwise $t_*=-T>-r/b$. On $s\ge e$ the pointwise smallest
feasible cost is $H_{t_*}(s)$, which is nonincreasing there.
The maximal average with mean $\mu b$ is its upper concave
envelope, since any mixture with three occupied counts can
be split into two simpler mixtures preserving mean and mass
by perturbing in opposite directions until a count disappears.
This gives a lower bound on any rule's worst cost. We show it
is attained even against laws with negative counts.

For $b>e$ take the line through any segment of the upper hull
containing $\mu b$. It has nonpositive slope and dominates
the nonnegative grid. Here $r>0$ and $H_{t_*}(e)>0$. Positive
values are strictly decreasing on that grid since $t_*\le0$.
A horizontal segment would have to join two zeros and could
therefore not dominate the value at $e$. If both contacts
are positive in value, they are consecutive grid counts by
strict concavity of $R+t_*s-s^2$. The extended secant dominates
that quadratic at all remaining grid points, and is positive
to the left. Otherwise the right contact is $b$ with value
zero, since the slope is negative and the line dominates at
$b$. At $e$ its value is at least $r(1-e/b)$, so at every
negative count it dominates $r(1-s/b)\ge H_{t_*}(s)$.
Thus the same nonincreasing line upper bounds the expected
cost for every $E s\ge\mu b$. For $b=e=1$ the only reliable
law allowed by the hypothesis has $s=b$ and the formula is
immediate. This proves the claim.

### Why the pointwise budget matters

The average-budget extension of Theorem 2 does not carry
over unchanged. If total variance is bounded only in expectation
under every balanced law, a permutation-invariant rule may
charge up to $v+u s$ per sign pattern for some $|u|\le v/b$.
This follows from the same two-point argument used for
protection, applied to the negative variance. Conversely any
such line suffices. Thus a pair of slopes $u,t$ is feasible
precisely when $|u|\le v/b$ and $R+t s\le M_{v+u s}(|s|)$
at every count. Mixing with unit weights attains the necessary
second moment while staying below the variance line.

For $b=4,h=2,v=4,R=16,\mu=3/4$, Theorem 3 gives $t_*=-1$
and cost 5. The average budget permits $u=-1,t=-2$.
In order of signed counts $-4,-2,0,2,4$ the available second
moments are $24,20,16,46/3,16$. They accommodate the targets
$24,20,16,12,16$ including the unit floors. The worst cost
drops to 4, attained by mass $1/4$ at zero and $3/4$ at four.
The line $4(4-s)$ bounds the added cost everywhere, proving
optimality with the matching reliable lower bound.

The trial below uses the sign-symmetric floor to compare
directions at equal first and second moments. It does not
optimize this additional worst-case cost.

## 3. Rare changes with identical variance

Pool each residue separately and fix total weight $c$ within
that group, with cap two. Let $p,m$ count the positive and
negative signs, $s=p-m$, $r=\min(p,m)$. Write $p+Y$ for
total weight on passes. Then the signed change is $s+2Y$,
$E Y=0$ and $Y$ is an integer in $[-r,r]$. Conversely every
such law is feasible. For $Y>0$ use weight two on a uniform
subset of $Y$ passes and zero on $Y$ rejects. Exchange these
roles for $Y<0$. Other slots have weight one. Each group
member has expected change of weight zero by symmetry and
$E Y=0$. This construction uses no extra total weight.

**Theorem 4.** For $0<D\le r^2$, fix $E Y^2=D$ and let
$u=\lfloor D/r\rfloor$. The minimum third moment is achieved
by the following *down* law.

| Value | Probability |
|---|---|
| $-r$ | $(D+u(u+1))/[(r+u)(r+u+1)]$ |
| $u$ | $[r(u+1)-D]/(r+u)$ |
| $u+1$ | $(D-ru)/(r+u+1)$ |

Ignore zero masses. The maximum is attained by *up*, the
reflection. These laws minimize and maximize $E f(Y)$ in that
order for every three times differentiable $f$ with $f'''\ge0$
on the interval. For $f'''\le0$ the order reverses. The
symmetric law on $\pm r,0$ giving total endpoint mass $D/r^2$
lies between them. If $D=0$ use zero, including when $r=0$.

To derive the masses take, for each node $a$ and the other
two $d,e$, the expectation of
$(Y-d)(Y-e)/[(a-d)(a-e)]$. Its expectation is
$(D+de)/[(a-d)(a-e)]$ under the prescribed moments. The
three polynomials interpolate $1,Y,Y^2$, proving normalization
and both moments. The masses are nonnegative by the choice of
$u$. If $D=r^2$, $|Y|=r$ necessarily and the last mass is
zero. Otherwise all interpolation nodes lie in the interval.

For integer $y$ in the interval,
$(y+r)(y-u)(y-u-1)\ge0$. Expanding gives

$$ E Y^3\ge (2u+1-r)D-r u(u+1). $$

Equality requires support on the stated nodes. For general
$f$ interpolate a quadratic through those nodes. At any
other $y$, subtract from the interpolation residual the
cubic product times a constant chosen to make it zero at $y$.
Four distinct zeros imply a third derivative zero between the
outermost by three applications of Rolle's theorem. The
constant is therefore $f'''(\xi)/6$ for some interior $\xi$.
Averaging proves the minimum. Reflect and change sign to get
the maximum. The cases with unique feasible law are immediate.

### Odds and probabilities

For one random residue against a fixed comparison score the
next odds are proportional to $e^{2\eta Y}$ and the order
is down, symmetric, up. For inverse odds it reverses. With
independent changes in two residues, the mean ratio factors
into a positive constant times the two exponential moments
of opposite signs. Changing the direction on both need not
have a uniform effect.

Even with a fixed rival, the probability of the residue has
the form $P(y)=1/(1+C e^{-2\eta y})$ with $C>0$. Direct
differentiation gives

$$ P'''=(2\eta)^3 P(1-P)(1-6P+6P^2). $$

The odds ordering thus transfers when all possible probabilities
lie below $(3-\sqrt3)/6$ or all above $(3+\sqrt3)/6$. It
reverses within the intervening interval. For example take
$c=16,p=m=8,D=8,\eta=\log(65/64)$ and only one fixed rival.
Down puts mass $1/9$ at $-8$ and the rest at one. With a
score deficit of 180 the mean probabilities are .05800129
for down and .05802168 for up. Starting tied they become
.50003457 and .49996543. The [certificate](certificate.json)
checks both directions with rational powers. Neither order
is an inference about six visits.

### Application to the trial

Take $D=(c^2/8-s^2)_+/4$. This is feasible because for
$0\le |s|\le c$, $(c-|s|)^2+s^2\ge c^2/2\ge c^2/8$.
Each conditional second moment of signed credit is
$\max(s^2,c^2/8)$. Conditional on history, proposals and
grades, independent credit draws across residues give equal
means and equal diagonal covariance matrices for down, up,
symmetric and switch. A deterministic direction choice from
the pre-visit scores preserves both. On homogeneous wrong
lists this gives $R=\max(b\bmod 2,b^2/8)$ by the opposite
minimum-count pair. At sizes 176 and 184 it is $b^2/8$.

The wrong favorite has $d_n=1/[2(n+5)]$ and all other wrong
types have still smaller means. The cumulative cap is
$(b/2)\log n+O(1)$ by integral comparison. For positive
$R$ the standardized threshold is eventually one, so
[Theorem 1](BOUNDARY.md) guarantees eventual exclusive true
sampling on the ideal indefinite projected row. The actual
rounded grade law meets the slot bounds, including on mixed
lists. With unit weights on a forced all-favorite list, each
slate contributes twice an independent Bernoulli variable
whose success probability is $2/(n+5)$. Thus total variance per visit is
$O(m_n)$. The dyadic stopped-square bound on the centered
sum gives $U_n=A_n+O((1+A_n)^{2/3})$ almost surely. Since
$(b/2)\log(65/64)>b/130>1$, the survival series is summable,
giving a positive chance of wrong lock even for this specified
grader. None of these statements assumes exact infinite
precision in the neural weights. They refer to the idealized
projected semantic tickets before deployment.
