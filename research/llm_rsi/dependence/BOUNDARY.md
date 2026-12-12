# How much verification survives unknown dependence?

The [copy model](../admission/BOUNDARY.md) has an atom at unanimous
grades. The 25-call rule specifically distrusts that atom. A verifier
that almost always repeats the same answer can defeat this rule even
while its pairwise correlation falls. We first reproduce that failure,
then solve a distributionally robust version of the problem.

## The failure

Hold the class-conditional middle-grade probabilities fixed at
u=29/32 for valid and v=1/8 for wrong. Use independent candidates
and a 5% chance of a correlated panel. Let φ(j) be the registered
25-call admission probability given j middle grades. For one class of
middle probability x, write C(x)=E[φ(Binomial(25,x))].

- Under a shared cluster of size s, the shock produces j+sB middle
  grades, where B is Bernoulli(x) and j is independently Binomial(25−s,x).
  Use a uniformly random cluster so the pairwise correlation is
  0.05·s(s−1)/(25·24), the probability that both calls belong to it.
- With independent redraw probability ε for each call in the shared
  panel, the shock's admission probability is
  x C(1−ε+εx)+(1−x) C(εx). Two calls are copies of the same draw
  with probability 0.05(1−ε)². In both cases add the remaining 95%
  independent component.
- Alternatively use an urn initially weighted xh and (1−x)h with
  h=1/r−1. After a vote, add one to its color. An ordered string with
  k middle grades has probability (xh)↑k ((1−x)h)↑(25−k) / (h)↑25,
  where ↑ denotes a rising factorial, by multiplying the conditional
  probabilities. Order is irrelevant. Given a middle first vote the
  second has chance (xh+1)/(h+1) of a middle vote, so the pairwise
  correlation is 1/(h+1)=r.

| Noise law | Pair correlation | Largest absolute selected gap |
|---|---:|---:|
| All 25 shared on a shock | 5.00% | 9.97% |
| Only 24 shared | 4.60% | 30.47% |
| Only 20 shared | 3.17% | 33.05% |
| 1% independent redraws on a shock | 4.90% | 14.68% |
| Urn model | 2.00% | 10.32% |
| Urn model | 5.00% | 15.76% |

[Exact reproduction](fragility.py). The table maximizes over p and
width, so its first row includes the 9.97% false negative at width
one. The corresponding all-error width-64 gap is 9.45%. There is a
more general obstruction in the copy model. Any nondecreasing count
rule meeting the 90% power constraint under independence must accept
an all-middle panel with probability ≥0.9. Then f≥0.9Rv, so a necessary
condition is R≤b/(0.9v)≈0.01462. The nonmonotonicity was consequential.

## A weaker information assumption

Keep the same independent slates and the same first-admitted selection
and fallback. A candidate receives m ternary grades. Each middle indicator
has marginal x given class, and **each pair's conditional correlation**
is at most R≥0. Higher-order dependence is arbitrary. The other two grades
retain their original marginal probabilities. As before one rule must work
for all permitted d, including 7/24. There is no independence assumption
between votes in a panel. A policy observes one candidate's grades and
private random coins, without access to truth, other slates, or p.

The [gap identity](../admission/BOUNDARY.md) reduces the task to
false admissions ≤b=1−0.9^(1/64) and false rejections ≤δ=1/10.
For a count J and fraction Z=J/m, sum the variances and all ordered
off-diagonal covariances to find

    E[Z]=x,    Var(Z) ≤ h x(1−x),    h=R+(1−R)/m.

**Sharp infinite-budget boundary.** Put D=u−v, A=v(1−v)/b, B=u(1−u)/δ.
Some finite panel works exactly when

    R < L = D²/[(1−b−δ)(A+B)] ≈ 0.01008882175658.

The endpoints are a statement about uniform guarantees over an uncertainty
set. They do not bound the performance of every correlated grader.

### Necessity

Define t=v+DA/(A+B), c=v−Db/(1−b−δ) and e=u+Dδ/(1−b−δ).
For these numerical constants 0<c<v<t<u<e<1. Given a wrong candidate,
choose a latent middle probability in {c,t} of mean v. Given a valid
one choose from {t,e} of mean u. Sample grades independently conditional
on that latent probability, splitting non-middle draws into top and
rejection in ratio 1:2. At d=7/24 this gives both required ternary
marginals. The covariance of two middle indicators is the variance of
their common latent mean, since their joint success probability is its
second moment. For a binary variable on l and r with mean x its
variance is (x−l)(r−x). Here those variances are exactly Lx(1−x).

At the shared latent probability t the grades have identical laws.
Let q_v=(v−c)/(t−c) and q_u=(e−u)/(e−t) be its two mixing probabilities.
For the rule's common probability w of accepting there, the two error
budgets require q_v w≤b and q_u(1−w)≤δ. Substitution gives

    b/q_v + δ/q_u = b+δ + D²/[L(A+B)] = 1.

Thus both budgets are exhausted at t. The filter would have to reject
almost surely at c and admit almost surely at e. Every finite ordered
grade vector has positive probability under both. Even randomized filters
cannot do this. The example applies to every R≥L.

### Sufficiency

For R<L choose m≥(1−R)/(L−R), so h≤L. Define

    U(z)=b(z−c)²/[Lv(1−v)+(v−c)²],
    V(z)=δ(z−e)²/[Lu(1−u)+(u−e)²].

The variance bounds imply E_wrong U≤b and E_valid V≤δ. At t the two
values sum to one, and their derivatives sum to zero since
b/(v−c)=δ/(e−u). A convex quadratic with that stationary point has
U+V≥1 everywhere. Take the admission probability min(1,U(z)) for z≥c,
and zero below c. This monotone rule lies between 1−V and U. For the
lower tail use V(c)≥1 and e>c. Both budgets follow. This construction
does not assume the count fraction has a continuous distribution.

## Sharp finite call minima

A vote count is an integer. The polynomial g_i(k)=(k−i)(k−i−1) is
nonnegative on every integer even though it dips below zero between
its roots. For x in {v,u} and the corresponding errors, define

    H_x(i) = m x(1−x)[1+(m−1)R] + g_i(mx),
    U_i(k) = 0.001644 · g_i(k)/H_v(i),
    V_j(k) = 0.10 · g_j(k)/H_u(j).

As above the expectations of these polynomials are bounded by their
numerator coefficients. Use zero for k≤i and otherwise round min(1,U_i)
down to a multiple of 2⁻³². The [certificate](moments.py) verifies
1−V_j(k)≤w(k)≤U_i(k) at **every** count after rounding.

| Pair correlation at most | Minimum calls m | i | j | Excluded m−1 | Common count |
|---|---:|---:|---:|---:|---:|
| 0 | 99 | 12 | 98 | 98 | 88 |
| 0.005 | 195 | 24 | 193 | 194 | 174 |

For impossibility at 98, use counts {12,13,88} on errors and {0,88,98}
on valid candidates. For 194 use {23,24,174} and {174,193,194}.
Let μ=mx and σ²=m x(1−x)[1+(m−1)R]. On three counts a,l,r the
weight at a must be [σ²+(μ−l)(μ−r)]/[(a−l)(a−r)]. This follows by
taking expectations of (J−l)(J−r), zero at the other two counts.
Recover all weights this way. They are nonnegative, sum to one and
match the moments. Sample the middle positions uniformly at fixed count
and split the other letters independently as in the limiting example.
The mean of each indicator is x. Exchangeability and the variance
identity imply pairwise correlation exactly R. At common count k
even the ordered ternary vector has the same conditional law. The
common masses now give b/q_v+δ/q_u strictly below one by at least
0.000742 and 0.002932 respectively. Ignoring extra calls preserves
the pairwise bound. This excludes every smaller fixed budget as well.
In particular, zero correlation is far weaker than independence.

## Stopping earlier without changing the decision

Draw one uniform 32-bit integer. After t votes with k middle grades,
the final count lies in [k,k+m−t]. The monotonicity of w means we can
accept when the coin is below w(k) and reject when it is at least
w(k+m−t), after converting the coin to [0,1). Otherwise both decisions
are still possible for some continuation. This stops at the earliest
prefix guaranteeing the same answer for every completion with that
coin. Under iid votes with probability x the expected number of calls is

    Σ_{t=0}^{m−1} Σ_{k=0}^t P(Binomial(t,x)=k)[w(k+m−t)−w(k)].

This sums the probabilities of needing the next vote. At m=195 it is
73.96 on errors and 140.35 on valid answers. These are iid predictions.
The worst-case budget remains 195. No claim of minimum expected cost
over all sequential tests is implied.
