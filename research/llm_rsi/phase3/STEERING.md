# Teaching a replacement through its questions · 41B

A parent can choose which questions to ask. A new teacher gets just
the selected inputs and the database's replies. It fits its own model.
Can the parent correct early bad luck by changing later questions?
How often must it read the answers?

There are **three different costs**. For a bounded error, the number of
batches grows as $\log_2\log n$. Approaching the online optimum adds
order $\log(1/\epsilon)$ batches in the binary example below. Matching
it exactly takes $\lfloor n/2\rfloor+1$. All use exactly $n$ questions.
One batch means no feedback. A fixed algorithm achieves the bounds.
They measure the value of *using replies*, independently of whether
a system can improve that algorithm.

## 1. What can a set of questions teach?

Let $x_i$ be the features the replacement sees and let $Y_i$ be the bit
returned by the database. Let $v$ be the coefficient vector the parent
wants it to learn. With logistic loss summed over a subset $I$ and penalty
$\lambda\|w\|^2/2$, $\lambda>0$, the negative gradient at $v$ is

$$
S=-\lambda v+\sum_{i\in I} x_i(Y_i-\sigma(x_i^\top v)).
$$

Measure error by $E\|S\|^2$. For each realization the fitted teacher
$\hat v$ satisfies
$$
\lambda\|\hat v-v\|\le\|S\|\le
(\lambda+\|X_I\|_{\rm op}^2/4)\|\hat v-v\|.
$$
Integrate the Hessian along the segment. If the selected design is
well conditioned throughout, with both Hessian bounds of order $n$,
divide squared residual risk by order $n^2$ to get parameter risk.
This condition can fail badly under selection. **No ranking, accuracy
or teaching benefit follows from residual risk alone.**

For a fixed independent pool write $p_i=E Y_i$ and
$g_i=x_i(p_i-\sigma(x_i^\top v))$. With conditionally independent replies a one-batch choice has risk
$$
\|\textstyle\sum_I g_i-\lambda v\|^2+
\sum_I p_i(1-p_i)\|x_i\|^2 .
$$
There exist fractional weights $0\le a_i\le1,\ \sum a_i=n$ for which
the **population** loss has optimum $v$ iff, for every unit direction $u$,
$$
\lambda u^\top v\ \le\ {\rm sum\ of\ the\ }n{\rm\ largest\ }u^\top g_i.
$$
Indeed the gradient image is compact convex and each supporting
linear objective picks the largest $n$. By projection, the largest
positive violation (zero if none) equals distance from $\lambda v$ to
that image. Its square lower bounds every policy's risk, including
adaptive policies without replacement. Selection of a particular row
occurs before seeing that row's bit, so inclusion probabilities supply
feasible $a_i$ and Jensen applies. One can use *any* witness direction
for a valid lower bound. For deterministic labels use $p_i=Y_i$.
There is no claim that fractional feasibility gives an integral subset.
Example: one intercept, $v=0$, one yes and one no, ask one.
For a distribution of targets differing only by scale, test each target
separately. An unreachable coefficient need not imply an unreachable order.

## 2. A feedback law uniform in the number of revisions

Use natural logs except for $\log_2$. Start at a bounded vector $S_0$.
Each question adds a bounded random vector $Z$ in fixed dimension $d$.
Choose each nonempty batch and its length using the history, then receive
all replies together. Conditional on history and design, increments in
that batch are independent, $\|Z\|\le M$ and
$E\|Z-EZ\|^2\ge v_0>0$ per question. Use exactly $n$ questions in at
most $r$ batches. The lower bound needs only these assumptions.

For attainment, suppose that while assembling a batch, even after any
previous selections, the available known conditional means contain a
ball of radius $\gamma>0$ around zero in their **convex hull**. Earlier
means in that batch do not change as it fills. A repeatable menu of
independent fresh probes suffices. These hypotheses are substantive.
For example, a common drift of fixed positive size along a unit
direction forces order $n^2$ squared error. Perfectly predictable
answers can remove the noise floor.

**Theorem 1.** Write $a=2^{1-r}$. The optimal risk satisfies

$$
R_r(n)\asymp H_r(n)=n^a(1+a\log n)^{1-a}.
$$

Constants may depend on dimension, increment and initial bounds, the
noise floor and radius, but are independent of $n,r$. Past-dependent batch lengths
cannot beat this rate. Fixed lengths with adaptive questions suffice.
Thus $r\ge\log_2\log n-O(1)$ is necessary and sufficient for bounded
risk. For a fixed number of visits this includes a power of $\log n$.
Dropping it underprices the rare large errors that carry over.

### Proof

Put $G(t)=\sqrt{t(1+\log t)}$ for $t\ge1$. Two facts about the noise
will also be useful below. For $m$ centered independent bounded scalar
increments with total variance $V\asymp m$ the log moment generating
function is $K(h)=Vh^2/2+O(m|h|^3)$ near zero, with first and second
derivative errors $O(mh^2),O(m|h|)$. This follows by differentiating
three times, since the third central moments under any tilt stay
bounded. At $z=b\sqrt{m\log m}$, fixed $b>0$, the one-sided tail is
$\exp[-z^2/(2V)+o(\log m)]$ uniformly. For the upper bound use
$h=z/V$. For the lower bound tilt by $(z+C\sqrt m)/V$. Under the
tilt the mean is $z+C\sqrt m+O(\log m)$ and the variance is $O(m)$.
For large fixed $C$ at least half the mass lies in
$[z,z+2C\sqrt m]$ by Chebyshev. Undo the tilt on that interval.
Both signs work. For vector upper tails we only need
$2d\exp(-c z^2/m)$ by a coordinate union bound and bounded increments.

**Lower.** The last batch alone costs at least $v_0$ and one batch
costs at least $n v_0$, for *any* initial offset. With $r\ge2$, condition
on the first design, leaving $t$ questions. If $t<c_0G(n)$ with
$c_0$ sufficiently small, the first batch has length $m=n-t\sim n$.
Project onto a coordinate with variance at least $m v_0/d$ and take
the sign of its shifted mean (either sign at zero). For small fixed
$b>0$, a fluctuation at least $b\sqrt{m\log m}$ in this direction has
probability at least $n^{-1/4}$ for large $n$. Choose $c_0$ small enough
that even subtracting $Mt$ leaves at least $\sqrt n$. This costs at
least $n^{3/4}$. Otherwise apply the same argument from the next batch,
with arbitrary new offset. Equivalently a uniform lower bound up to a
constant is obtained by iterating $t\mapsto\max(1,\lfloor c_0G(t)\rfloor)$
$r-1$ times. Indeed for large $t$ the first iterate is below $t^{3/4}$
and later ones cannot increase it. For bounded $t$ decrease the overall
constant once and use the final noise floor.

**Upper.** At quota $m$ keep $\lceil C G(m)\rceil$ for later, when
this is at most $m/2$ and at least one further batch is allowed. Otherwise
use all $m$. Enter a large stage with $\|S\|\le\gamma m/4$. In the
batch track $u$, initially $S$, by adding the chosen means. Minimize
$\|u+g_i\|^2$ at each selection, with no reply until the batch is full.
This is at most $\|u\|^2-2\gamma\|u\|+M^2$. On a menu with no
minimizer one can instead choose any mean whose projection on $u$
is at most $-\gamma\|u\|$, which exists by the convex hull condition. While
$\|u\|\ge M^2/\gamma$, its norm drops by at least $\gamma/2$.
Thus after at least $m/2$ choices its norm is bounded by a constant.
At a nonfinal stage the actual new residual exceeds the next entry
bound with probability $O(m^{-4})$ for sufficiently large $C$. On
the first such failure the final norm is at most $O(m)$ even under
arbitrary later choices. These contributions sum to $O(1)$ since
the quotas at least halve. The final stage costs $O(m)$ in expectation
including its own noise. Small quotas and bounded starting offsets
change constants only.

**Uniformity.** For $x=a\log n$ we have $x\le\log H_r(n)\le2x$,
so $1\le G(H_r(n))/H_{r+1}(n)\le2\sqrt2$. For $A\ge1$,
$G(Ay)\le\sqrt{A(1+\log A)}G(y)$. A large enough $A$ therefore
bounds the upper quota by $A H_r(n)$ by induction. Using the same
inequality in reverse with $y=\max(1,H_r(n)/A)$ bounds the lower
iterate below by $H_r(n)/A$ after increasing $A$ to absorb rounding.
The bounded stopping quota is harmless since $H_r(n)\ge1$.

## 3. Leading constant for a binary teacher

An intercept-only replacement targets zero. Each question supplies
$Z=2Y-1\in\{-1,1\}$ with known choice of either mean $\pm\delta$,
$0<\delta<1$, fresh independent draws. The squared sign imbalance is
four times the squared gradient. Write $V=1-\delta^2$.

**Theorem 2.** For fixed $r$, starting at zero,
$R_r(n)\sim C_r n^a(\log n)^{1-a}$. Here $C_1=V$ and for $r\ge2$

$$
b_r=\sqrt{2V(1-a)}/\delta,\qquad
C_r=C_{r-1}\,b_r^{2a}2^{2a-1}.
$$

**Proof.** The lower equivalent holds as a liminf uniformly over
starting offsets. The upper holds as a limsup uniformly for
$|S_0|\le(1-\eta)\delta n$ for each fixed $0<\eta<1$.
For one batch cancel the mean to within $\delta$. Induct on $r$.
Leaving $t<(1-\xi)b_r\sqrt{n\log n}$, fixed $0<\xi<1$, incurs
risk at least
$n^{1-(1-\xi/2)^2(1-a)+o(1)}$ by the signed tail above at
$(1-\xi/2)b_r\delta\sqrt{n\log n}$. After this fluctuation even
the **expected** correction conditional on the first replies has
magnitude at most $\delta t$. Apply conditional Jensen. For larger
$t$ apply the uniform lower bound for $r-1$ to the remainder.
Substitution gives the coefficient above times $(1-\xi)^{2a}$.

Conversely leave $t=\lceil(1+\xi)b_r\sqrt{n\log n}\rceil$, canceling
the initial offset in the first batch to within $\delta$. Except with
probability at most $n^{-(1+\xi/2)^2(1-a)+o(1)}$ the next offset is at
most $(1+\xi/2)b_r\delta\sqrt{n\log n}$ in magnitude. This permits
induction with fixed positive slack. The excluded outcomes cost
$o(n^a)$ in total: through $\sqrt n\log n$ charge $O(n\log^2 n)$
each, beyond it charge $O(n^2)$ against a superpolynomial tail.
Let $\xi\downarrow0$ on both sides. The $n$-asymptotic here is for
fixed $r$. It cannot be iterated to infer the exact finite optimum.

## 4. Near-optimal versus exact feedback

Write $R_*(n)$ for the value with individually observed questions from
zero. Fix $\delta\in(0,1)$. Let $r_\epsilon(n)$ be the fewest batches
giving risk at most $R_*(n)+\epsilon$. **Theorem 3.** For
$0<\epsilon\le1$ and $n\ge3$, writing $L=1+\log(1/\epsilon)$,
there are positive constants $c,C$ depending only on $\delta$ such that

$$
\log_2\log n + c\min(n,L)-C
\ \le r_\epsilon(n)\le\
\log_2\log n + C\min(n,L)+C.
$$

The exact answer at $\epsilon=0$ is $\lfloor n/2\rfloor+1$, including
for $n=1$. In particular, even a very accurate approximation can be
much cheaper than exact agreement.

**Sequential optimum.** With single questions choose drift toward zero,
either sign at zero. The absolute imbalance moves down with probability
$p=(1+\delta)/2$ away from zero, and from zero goes to one. From
initial distances ordered on the same parity class, use the same
inward/outward coins. This preserves order and is strictly ordered
on the all-outward path. Backward induction now proves strict optimality
of the inward drift whenever the state is nonzero. With $k$ questions
remaining *after* a wrong choice, its conditional excess under optimal
continuation is at least $4\delta(1-p)^k$, by comparing starts
$|s|+1,|s|-1$ on that all-outward path. Total excess is the expected
sum of these one-step disadvantages by telescoping the optimal values.

The risk is bounded uniformly. For example a sufficiently small
$\alpha>0$ gives multiplier $p e^{-\alpha}+(1-p)e^\alpha<1$ on
$e^{\alpha|s|}$ outside zero and a bounded term at zero.

**Exact.** A batch starting from $s$ can precommit at most $|s|+1$
questions without risk of choosing the wrong direction. At the next
choice both signs of a nonzero state are possible, each with positive
probability. Along a possible path that keeps visiting 0 and 1 in
absolute value, the first batch can thus use only one question and each
further batch at most two. Conversely use one, then pairs from odd
states, then a singleton if necessary. The second question in a pair
uses the same drift as the first. Zero is the only possible ambiguity.

**Approximating from above.** Use the upper construction in §2 with
next quota $\lceil C_0\sqrt{m(L+\log m)}\rceil$ until $m\le C_1 L$,
then ask individually. Take $C_1$ large enough that earlier quotas at
least halve. For $m>C_1 L$ the conditional probability of missing the
next entry bound $|S|\le\delta m_{\rm next}/4$ is at most
$e^{-c_0 L}m^{-4}$ by increasing $C_0$ first. On first failure charge
$O(m^2)$ as before. The number of large stages is at most
$\log_2\log n+O(1)$: divide quotas by $L$ and use
$(L+\log m)/L\le 2+\log(m/L)$ in the uniform upper iteration of §2.
Increase the cutoff constant as needed.

Unless individually observed from the start, the final quota $m$
is also at least a positive constant times $L$. Couple the last
online segment from the entering distance with one starting at the
smallest possible distance of that parity (0 or 1). The second risk is
at most $R_*(n)$ by monotonicity in the **starting distance within
one parity class**. Every state after $n-m$ online steps from zero
has this parity. No monotonicity in $n$ is needed. When the larger walk hits zero they
coalesce. Failure to hit zero by time $m$ requires the sum of $m$
independent increments with mean $-\delta$ to exceed
$-\delta m/4$, so costs $O(m^2 e^{-c_2 m})$ in expectation. This
proves an excess bound $C_2 e^{-c_3L}$, and replacing $L$ in the
construction by a large constant multiple gives $\epsilon$.
For $L>n$ use the exact rule.

**Approximating from below.** First, with at most $k\ge1$ batches
available over a fixed final window of $t=\lceil A k\rceil$ questions,
any policy with bounded terminal second moment has excess at least
$c_4 e^{-C_4 k}$. This statement also works on an event of probability
at least $3/4$ known by the start of the window on which that batch
limit holds, counting a batch already in progress. Here and below take
the bound on the second moment to be $\sup_n R_*(n)+1$.
Indeed, with probability at least $3/4$ the starting distance is at
most $(1+\delta)t/2$ for large fixed $A$. To see this, the sum of
conditional means has magnitude at most $\delta t$, the centered sum
has second moment at most $t$, and the terminal second moment is
bounded. Apply Markov to their squared magnitudes or to the square
of the sum of terminal and centered magnitudes. Reveal replies one by
one for this argument even when the agent sees them only in batches.

On the intersection, force replies toward zero, then alternate between
zero and unit distance. More than $2k$ questions remain on reaching
zero if $A$ is large enough. By the exact argument, either a wrong
choice occurs on this path, or one occurs on a branch within a batch
of excessive length. Every prescribed path prefix has probability at
least $(1-p)^t$, even after conditioning on the policy coins. The
one-step disadvantage bound proves the assertion.

Finally, put $l=\min(n,L)$. If $l$ is bounded use Theorem 1. Otherwise
set $j=\max(0,\lfloor\log_2(\log n/\log l)\rfloor-2)$.
For a policy attaining bounded risk, with probability at least $3/4$
there are at least $l$ questions left after $j$ batches. Indeed, take
the lower iterates of §2 starting at $n$. When $j>0$ the last is at
least $l^4/A'$ by uniform comparison, and previous lower iterates
at least double going backward. At quota $m$ undershooting the next
lower iterate costs conditional risk at least $m^{3/4}$. Sum the
resulting bounds on the probabilities of first undershoots. The sum
is $O(l^{-3})$. Stopping early counts as undershooting.

If $r-j\le k=\lfloor c_5 l\rfloor$ with $c_5>0$ small enough, the
last $\lceil A k\rceil\le l$ questions then lie after those $j$ batches
on this event. The event that $j$ batches finished by that time with
at least $l$ remaining is observable at the start of the final window.
The lower bound $c_4 e^{-C_4 k}>\epsilon$ for large $l$ contradicts
the risk requirement. Since $j\ge\log_2\log n-\log_2\log l-O(1)$,
absorbing the last logarithm in a smaller linear constant proves the
claim.

## 5. Finite check

[Integer dynamic program](steer_law.py) at $\delta=1/2$. With $m$
remaining and $s$ the current signed sum, minimize over batch length
$t\le m$ and count $j\le t$ of high questions. The numerator generating
function for positive replies is $(1+3z)^j(3+z)^{t-j}$ with denominator
$4^t$. Apply those weights to the previous value at
$(m-t,s+2i-t)$ for coefficient $i$. Terminal loss is $s^2$ and every
stored value has denominator $4^m$. This optimizes adaptive batch sizes
as well as adaptive questions. Rounded results from zero follow.

| Questions | 1 batch | 2 | 3 | 4 | 5 | 6 | online |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 12 | 5.403 | 3.690 | 2.878 | 2.384 | 2.107 | 1.838 |
| 32 | 24 | 8.950 | 5.419 | 3.976 | 3.181 | 2.709 | 1.873 |
| 64 | 48 | 14.478 | 7.744 | 5.170 | 4.026 | 3.281 | 1.875 |

At 64 the minimizing first batch lengths for two through six batches
are 48, 40, 38, 36 and 32 (first minimizer on ties). These are model
calculations. Real SQL outcomes on a fixed graph have strong structure,
a limited menu and unknown means. We test that transfer separately.
