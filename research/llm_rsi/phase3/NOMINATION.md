# 27E · When can a teacher supply cheaper verification?

The [27D](SPLIT_RESULT.md) learner improved under static teaching
as well. To isolate what its changing ability buys, use a different
test. Ask its solver to nominate reference answers. Links from these
references are the only observations used to grade **new** choices.
Predict the value and the failure boundary of that instrument before
training another student. Public only.

[Law](nomination.py) · [interval checks](nomination_bounds.py)

## A single answer and a complete demonstration

Condition on a world, source and teacher. At each of $n$ independent
reference sites one of $d$ options is right. A nominee is right with
probability $h$. At each of $K$ new sites one of $m$ options is right.
Only the right–right link to each reference is forced. All other links
are independent Bernoulli $p$, $0<p<1$. All dimensions at least two
except $K,n\ge1$. The same references grade every site. No constraint
among new sites. We measure recovery of their intended labels.

Take the largest link count with uniform independent ties. For
$W\sim\mathrm{Bin}(b,p)$, $u_s=P(W<s)$, $v_s=P(W\le s)$ let

$$
C_b(s)=\frac1m\sum_{i=0}^{m-1} v_s^i u_s^{m-1-i}.
$$

This is the probability of winning with score $s$ against $m-1$
independent copies of $W$. Add independent continuous uniform
tie priorities. Given priority $t$ the chance is
$(u_s+(v_s-u_s)t)^{m-1}$. Integrate and factor the difference of
powers. This function strictly increases with $s$.

Census counts all $d$ links at every reference. Its site accuracy is
$A=E C_{nd}(n+\mathrm{Bin}(n(d-1),p))$. The distribution does not
depend on reference identities, so whole success is $A^K$.
Nomination counts one link per reference. Given $j$ correct nominees
its site accuracy is $g_j=E C_n(j+\mathrm{Bin}(n-j,p))$.
The site and whole accuracies are

$$
E g_J,\quad E g_J^K,\qquad J\sim\mathrm{Bin}(n,h).
$$

The distinction matters. Conditional on the actual nominees the
link coins at different sites are independent, and their accuracy
depends only on $J$. A common $J$ therefore correlates their errors.

**Unique thresholds.** Each $g_{j+1}>g_j$ by forcing another coin.
At $h=0$ the nominee gives chance $1/m<A$ by the same coupling.
At $h=1$ seeing only links to nominees suffices for optimal recovery
under a uniform prior. The answer is uniform among options with all
$n$ bits set since the other links are independent noise. Census
can lose even when there is one such option. For example, it can
get no extra ones while a rival with $n-1$ matches gets one extra
one and all other choices get zero. The event has positive mass.
Thus $g_n>A$. Both thresholds exist and are unique by strict
monotonicity and continuity. For $K>1$ Jensen is strict at the
site crossing. The whole crossing is **lower**. Between them
the teacher improves whole recoveries while *degrading* site
accuracy. This compares a count to a count. Census can keep the
identity of the columns and use a stronger decoder below.

For $m=d=16$, $K=4$, $n=48$, $p=1.015\,16^{-2/15}$, the
[interval test](nomination_bounds.py) brackets the site threshold
in $(.24704775,.24704776)$ and the whole threshold in
$(.21996059,.21996060)$. These apply at fixed $h$. For heterogeneous
teachers average the conditional probabilities, never the arguments.

## Optimal test size at a given price

Now consider **one** uniformly random target. The tester knows only
the nominee at each reference and a common $h\ge1/d$. Given this
information the probability vector of the right reference answer is
$q=(h,t,\ldots,t)$ with $t=(1-h)/(d-1)$, independently across
references. A test buys a subset $S$ of reference options up front.
Each purchased column reveals its link to **all** target candidates.
The cost per nonempty reference is $c+|S|$, $c\ge0$. These are
resource prices, without a hardware interpretation.

For a candidate row drawn under the null the observed bits $A_i$
are independent Bernoulli $p$. If the candidate is right, the
likelihood ratio is

$$
L_S=1+\sum_{i\in S} q_i(A_i/p-1).
$$

Condition on which bit is forced. Unseen choices have likelihood
ratio one. All wrong rows retain the null law independently even
conditional on the right row, so multiplying across references and
taking the largest result is optimal. At fixed size take the largest
$q_i$. Given the more informative bit, keep it with probability
$q_{\rm small}/q_{\rm large}$ and otherwise draw a fresh null bit,
independently in every row. This leaves wrong rows unchanged and
makes the desired coefficient in the planted likelihood, including
the event that another bit is forced. Zero ties need no change.

**Endpoint rule.** Write $I_r=E_0[L\log L]$ for the best size $r$,
with $0\log0=0$. The maximum information per cost is

$$
R=\max\left\{\frac{I_1}{c+1},\frac{I_d}{c+d}\right\}.
$$

Indeed after the first purchase the remaining coefficients are
equal. With $f(x)=x\log x$, $Z=t(A/p-1)$,
$B(x)=E f(x+Z)-f(x)$ is convex for $x\ge t$. Inside the interval
$B''(x)=E[1/(x+Z)]-1/x\ge0$ by Jensen. Use continuity at the edge.
For $1\le r\le d-2$, $L_r\ge2t$ and $L_{r+1}=L_r+Z$ under the null.
Jensen on $B$ gives increasing increments $I_{r+2}-I_{r+1}
\ge I_{r+1}-I_r$. The chord between the endpoints bounds $I_r$
above, while costs interpolate exactly. Information adds across
independent references. Mixing widths cannot beat $R$.

**One switch even with a setup cost.** At $h=1/d$ all increments,
including the first, strictly increase by the same argument with
$L_0=1$. At $h=1$ only the first column helps. $I_1$ strictly
increases with $h$ by strict convexity and its minimum at zero.
The extra information $I_d-I_1$ strictly decreases. To see this
condition on the first null bit, so $x=L_1$. Put
$G(s)=E f(1+sU)$ where $U$ is the average of the remaining $d-1$
centered bits $A_i/p-1$. The conditional increment for $h<1$ is

$$
xG((1-h)/x)=(1-h)\,G(s)/s,\qquad s=(1-h)/x.
$$

Here $s=1$ for a missing link, and $s$ decreases from at most one
toward zero for a present link. $G(0)=0$, and convexity makes
$G(s)/s$ positive and nondecreasing for $s>0$. Continuity handles
$h=1$. Thus $(d-1) I_1=(c+1)(I_d-I_1)$ has exactly one crossing.

| Charge $c$ | Nominate above this $h$, truncated to eight places |
|---:|---:|
| 0 | .06293615 |
| 20 | .23370969 |
| 59 | .34081260 |
| 100 | .40287745 |
| 200 | .49147870 |
| 400 | .58410226 |

For $d=16$ and the same $p$. The test brackets each value between
this number and the next unit in the last place.

**Operational boundary.** Fix $d,p,h,c$ and let $B$ be total cost.
Let $Z$ be total log likelihood of the true row. For any
nonadaptive design and $a>0$, the optimal probability of listing
that row in $k$ tries, $1\le k\le m$, satisfies

$$
P(Z\ge\log(m/k)+a)-e^{-a} \le P_{\rm list}
\le P(Z>\log(m/k)-a)+e^{-a}.
$$

For the lower bound count all wrong rows above or equal to the
threshold. A null likelihood has expectation one, so Markov
bounds the chance of at least $k$ such rows by $e^{-a}$.
For the upper bound average over the true index. On low-score
events change measure to all-null and bound the likelihood by
$(m/k)e^{-a}$. At most $k$ of $m$ indices appear.

First condition on a fixed design, including any independent design
coins. Given that design $E Z\le RB$ and $\operatorname{Var} Z=O(B)$ uniformly
(finitely many tests with finite log moments under their planted
laws), the success probability tends to zero if
$\liminf\log(m/k)/B>R$. Repeat the optimal endpoint up to budget
to get $E Z=RB-O(1)$ and success tending to one if
$\limsup\log(m/k)/B<R$. Take $a$ a small positive multiple of
$B$ and apply Chebyshev, then average the uniform error bound.
The unconditional variance can be quadratic in $B$ if a coin
chooses between two entire schedules with different rates.
This is a sharp **asymptotic** boundary.
It does not pick an exact finite-budget design. Adapting tests to
the observed links, using score margins, sharing information
across targets, and unknown reliability are outside this optimum.

## Public forecast and experiment

[Forecast](nomination_forecast.py), key 8321. Reset the public
[27D](split-fit-8311.json) Blind recipes G0, G1, G3, G6 and First6
in 32 new calibration worlds as before, with four fresh source
directions each. Also use the raw source alone. Condition on all
resulting directions. The evaluator knows the target direction
$y=xQ$. Freeze the directions and predictions before 8322. No
client results feed this public diagnostic.

For each reference draw $d$ fresh independent standard Gaussian
vectors. The correct option maximizes projection on $y$, the
nomination on the teacher direction $w$. For fixed unit vectors
these scores have the same law as $Z,cZ+\sqrt{1-c^2}E$ for
$c=y\cdot w$ with independent standard normals $Z,E$. By label
symmetry conditional on the nominee all other options have equal
probability. Use 1,024 independent panels per direction in this
two-dimensional representation. For each panel, count the
correct nominations $j$ out of 48. Average $j/48$, $g_j$ and
$g_j^4$. Also report the fourth power of the site mean within
each direction as an independence shortcut.

[Test](nomination_trial.py), key 8322. For each direction generate
128 new panels from the 40-dimensional descriptors and raw links,
with four uniform intended answers per panel. All procedures
share the data. Measure mean nomination accuracy, recovered
fraction and whole success. Use the exact parameters above.
A shared tie priority per site is independent across sites.

Test the 18 means and both Census rates simultaneously. Across
directions and panels the draws are independent conditional on
the locked calibration directions. Each **panel**, including all
its shared references, contributes one value in $[0,1]$ per cell.
For an independent bounded term with range length $b$ the centered
log moment generating function has second derivative equal to
a tilted variance at most $b^2/4$ by comparison with the midpoint.
Integrating twice gives the bound $b^2 t^2/8$. Add across
independent draws with weights plus and minus reciprocal sample
size. Exponential Markov at $t=4a/\sum b^2$ gives a two-sided
tail at most $2\exp(-2a^2/\sum b^2)$ at error $a$.
Require max absolute error at most
$\sqrt{\frac12\log(40/.01)(1/131072+1/16384)}$.
This controls both forecast and test sampling in the ideal model,
conditional on the directions **before** observing the Monte Carlo
forecast. No independence between procedures assumed. Also require
raw source below Census and Blind G6 above it at both endpoints,
and G6 ahead of G1 on both. A failed ordering counts as a miss
even inside the bands.

Stronger controls, outside the twenty forecasts, use the full
likelihood with $h=1/d$ (Flat, no teacher), $1/2$ (Half), or
the forecast reliability per direction (Calibrated, privileged).
These grade each target separately. They see 16 times as many
columns as Nominee on the same set of references. The simulator
materializes them for all arms. No equal-time claim. A reviewer
also suggested 768 distinct independent references with only one
uniformly random column each, matched to the 768 columns of Census
if reference setup is free. Report its analytic rate separately.
No private access. No new training claim.
