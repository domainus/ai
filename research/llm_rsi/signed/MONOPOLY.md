# When noisy evidence reinforces its own errors

[Plan](CYCLE12.md) · [finite forecasts](FINITE.md) · [experiment](REVIEW.md)

## Law and phase diagram

One input admits $m\ge2$ semantic answers. Write
$X_i=x_i+S_i$ for an initial finite real offset plus a running
integer score. At a visit boundary the next policy is

$$ \pi_i=\frac{\exp(\eta X_i)}{\sum_j\exp(\eta X_j)},\qquad \eta>0. $$

The past determines a batch size in $1,\ldots,B$ for a fixed finite
$B$. Generate that many independent types from the current policy.
Each occurrence of $i$ contributes +1 on a pass, −1 on a rejection.
The scores change the next batch, never the current proposals.
For the main theorem take independent grade stacks, an infinite
sequence for each $i$ of iid signs with pass probability
$0<a_i<1$. Consume each stack in order. Never condition on the
realized sample counts as though the consumed grades were then iid.

This law also follows from an optimization problem. Let $Z_i$ be
the batch sum of the signs assigned to $i$. Maximize
$\sum_i q_i Z_i-\eta^{-1}\sum_i q_i\log(q_i/\pi_i)$ over the
simplex. Normalizing $\pi_i e^{\eta Z_i}$ gives a vector $q^*$.
Multiplying the objective by $\eta$ and substituting gives
$\log\sum_i\pi_i e^{\eta Z_i}-D_{\rm KL}(q\Vert q^*)$.
Nonnegativity follows from $-\log u\ge1-u$ with equality at one,
so $q^*$ is the unique maximizer. The update uses the **sum** of scores per type. A highly
sampled type can amplify even a small positive bias.

Let $P,C,L$ be the sets of positive, critical and negative mean
scores, respectively $a_i>1/2$, $a_i=1/2$ and $a_i<1/2$.
Write $d_i=1-2a_i$ for $i\in L$. At draw index $n$ let $N_i(n)$
count occurrences through draw $n$ and let $\pi(n)$ be the policy
at the last completed visit by then. At most $B$ draws differ
between the two conventions.

**Theorem 1.** For these finite batches and any finite starting state:

1. If $P$ is nonempty, almost surely a finite draw is followed by
   proposals of a single type forever. The possible winners with
   positive probability are exactly $P$. On victory of $i$,
   $\log(1-\pi_i(n))/n\to-\eta(2a_i-1)$ almost surely.
2. Otherwise, for every $i$, $\liminf\pi_i=0$ and $\limsup\pi_i=1$
   almost surely. If all drifts are negative,

   $$ N_i(n)/n\ \longrightarrow\ \frac{1/d_i}{\sum_j1/d_j}
   \quad\text{almost surely}. $$

   If $C$ is nonempty the critical group receives fraction one
   of draws asymptotically, almost surely. The set of subsequential
   limits of the frequency vector is almost surely the entire
   simplex on $C$, including its boundary.

**Theorem 2.** Suppose $P$ is empty and $k=|C|\ge1$. At deterministic
draw index $n$ the policy converges **in law** to a uniform mixture
of the $k$ critical vertices. If $\pi_{(1)},\pi_{(2)}$ are the largest
two coordinates, then

$$\frac{\log(\pi_{(1)}(n)/\pi_{(2)}(n))}{\eta\sqrt n}
 \ \Rightarrow\ |G|,\qquad G\sim N(0,1).$$

For $k=1$ the policy converges to that vertex in probability and
continues to make arbitrarily deep excursions almost surely. For
$k>1$ it is not Cauchy in probability. Deterministic draw index
matters in Theorem 2. A predictable batch does not make a visit
index a deterministic draw index.

## 1. An arm cannot remain buried below nonpositive rivals

Fix a nonempty set $A$ with all types outside $A$ nonpositive.
Let $X_A=\max_{i\in A} X_i$, $Y_j=X_j-X_A$ for $j\notin A$ and
$M=\max_{j\notin A}Y_j$. If $A$ is all types the next assertion
is automatic. Otherwise there is a finite deterministic $K$
such that $M\le K$ infinitely often almost surely.

Consider $V=\sum_{j\notin A}\log(1+(Y_j)_+)$. First keep $X_A$
fixed during a batch. If $Y_j\ge B$, the full segment of possible
increments lies on the concave logarithmic branch. Expected
increment in the score is nonpositive. The second derivative on
this segment is at most $-1/(1+Y_j+B)^2$. Thus the expected
change in that summand is at most

$$ -E[Z_j^2\mid\text{past}]/(2(1+Y_j+B)^2). $$

When $M>B$ a maximizing outside arm is sampled with probability
at least $1/m$ on the first draw. Conditional on the proposed
types, its signs have variance $4a_j(1-a_j)$ each. Thus one
negative term is at most $-c/(1+M+B)^2$ for fixed $c>0$.
For $Y_j<B$ the function is 1-Lipschitz and the expected absolute
increment is at most $B\exp(\eta(B-M))$. Finally moving $X_A$
costs at most $m$ times its absolute change. That is bounded
in expectation by $mB|A|\exp(-\eta M)$ since a change needs draws
in $A$. Exponential decay dominates the two polynomial powers.
Choose $K$ so that for $M>K$ the total expected change in $V$
is at most $-c/(2(1+M+B)^2)$.

Stop on the first return to $M\le K$ after any deterministic time.
The stopped process is a nonnegative supermartingale and converges
to a finite limit almost surely by the [upcrossing argument](../aliases/TIERS.md).
Here a predictable holding of zero or one has nonpositive
expected gain, so the same bound on the expected number of
upcrossings applies. Fatou's inequality rules out a positive
probability of an infinite limit.
The expected sum of pre-stop drift costs is bounded by the finite
initial expectation by telescoping. On no return, bounded $V$
forces bounded $M$, and those costs diverge, a contradiction.
Take the countable union over starting times. This proof works
for arbitrary predictable bounded batch sizes. The constants
can be large. It supplies no practical waiting-time estimate.

## 2. Positive drift and nonpositive oscillation

At a return, some type in $A$ has probability at least
$\varepsilon=e^{-\eta K}/m$. Take $A=P$ if positive types exist.
Uniformly over histories with $\pi_i\ge\varepsilon$ for positive
$i$, there is a positive chance every future proposal is $i$.
Indeed, with $\mu_i=2a_i-1>0$, the cumulative future grade
$S_i(l)$ along that prescribed path satisfies
$S_i(l)\ge\mu_i l/2-H$ for all $l\ge0$ with probability at least
one half for some fixed $H$. For example a bounded-sign
exponential tail from the [range argument](../ordering/FOLD.md)
is summable for deviations of $\mu_i l/2$ and $H$ covers the
finite early segment. Fix such a grade sequence. Given all past
draws on the prescribed path, the conditional chance of extending
it by another batch is at least

$$ \left(1+\varepsilon^{-1}
       e^{\eta H-\eta\mu_i l/2}\right)^{-B}, $$

where $l$ is the number of draws already made on the path.
Its product over all nonnegative integers $l$ is positive since
the logarithmic costs are summable. This bound is uniform over
allowed batch choices. At the visits in part 1 there is therefore
a fixed positive conditional chance of eventual monopoly. The
conditional probabilities of this fixed event converge to its
indicator (approximate by finite-history variables in mean
square and apply martingale convergence). Infinitely many such
visits force probability one. Starting from any $\pi_i>0$ the
same product with that probability gives each positive type a
chance to win.

A negative winner would fall without bound while all other
scores were fixed. A critical winner's fair stack visits arbitrarily
low levels almost surely, by reflection as shown below. In either
case its proposal probability would be at most one half infinitely
often, precluding drawing it exclusively forever. To see this without
conditioning on a random last deviation, fix a deterministic starting
visit and require success at the first $r$ subsequent low-probability
batch starts. The probability all exist and succeed is at most
$2^{-r}$. Take a countable union over starts. For a positive
winner the strong law on its stack, fixed remaining scores and the
bounded discrepancy inside a batch yield the claimed log rate.

If there are no positives, use each singleton $A=\{i\}$.
Whenever $\pi_i\ge\varepsilon$, for any fixed $l$ the conditional
chance of $l$ whole batches consisting of $i$ with positive
grades is at least $(\varepsilon a_i)^{Bl}$. Along this event
$\pi_i$ increases and ends at least
$[1+(\varepsilon^{-1}-1)e^{-\eta l}]^{-1}$. Use repeated returns
at least $l$ visits apart. The chance of failing the first $r$
attempts is bounded by the corresponding geometric power by
conditioning at successive attempts. Each fixed run length thus
occurs arbitrarily late. Let $l$ increase and repeat for every
type. This gives the limsup and, by any other type, the liminf.
In particular all stacks are used infinitely often.

## 3. How often do the types get drawn?

In this section suppose $P$ is empty. Let $H_n$ be the running
minimum of the maximum score across completed visits, including
initialization. Use an immaterial bounded correction when the draw
index cuts a batch. All estimates below hold simultaneously on
an event of probability one.

**Last selection.** At a visit after $n$ draws the probability
of choosing any arm more than $u$ below the current maximum
is at most $mB e^{-\eta u}$. With $u=3\log(n+2)/\eta$ these
probabilities are summable over visits. Thus all selected types
lie within $O(\log(n+2))$ of the maximum, except for finitely many
early choices. Applying this to the last selection of each arm
through any earlier time gives, for every grade index $r\le N_i(n)$,

$$ x_i+S_i(r)\ge H_n-O(\log(n+2)). $$

This includes the initial score by increasing the constant.
At a visit attaining $H_n$ every score is at most $H_n$. Hence
every stack's minimum up to its current index equals
$H_n+O(\log(n+2))$. In particular the integer depths
$D_i(n)=-\min_{0\le r\le N_i(n)}S_i(r)$ differ by at most
$O(\log(n+2))$.

**Negative arms.** On a negative stack set $b=(1-a_i)/a_i>1$.
The conditional mean of $b^{\Delta S}$ is one. Starting at
any fixed grade index, the probability of gaining at least $h$
above the starting score at any later time is at most $b^{-h}$
by stopping this nonnegative martingale at the first hit or a
finite deadline and then increasing the deadline. Union over
the first $n+1$ starting indices and use $h=4\log(n+2)/\log b$.
These bounds are summable. Thus for every negative arm

$$ X_i(n)=H_n+O(\log(n+2))=-d_i N_i(n)+o(n). $$

The second estimate follows on the entire stack by summable
bounded-sign tails, hence also at the adapted count. If all
types are negative, sum $N_i(n)$ to obtain the inverse-drift
formula. If a critical type exists, its stack minimum is $o(n)$
by the same concentration with zero drift. Then $H_n=o(n)$
and all negative counts are sublinear. Crucially, this argument
uses a running **minimum**. A critical type can be far above
that minimum at the last draw.

### Elementary fair-walk facts used below

For an iid fair sign sum $S$ and positive integer $h$, reflect a
path after its first hit on level $h$. The paths which hit and
finish below $h$ correspond bijectively to those finishing above
$h$. Hence for $R_n=\max_{0\le j\le n} S(j)$,

$$ P(R_n\ge h)=P(S(n)\ge h)+P(S(n)>h). $$

The same holds for negative depths. The largest point probability
at $2l$ steps is $\binom{2l}{l}/4^l=\prod_{j=1}^l(1-1/(2j))
\le(l+1)^{-1/2}$ by taking logs. An extra fair step cannot
increase it. Thus the first time $\tau(h)$ to hit $-h$ satisfies
$P(\tau(h)>n)\le C(h+1)/\sqrt n$ and is finite almost surely.
The range bound on $S(n)$ and reflection also give
$P(R_n\ge h)\le2 e^{-h^2/(2n)}$.

For clarity, the normal limit used here follows directly from
the same binomial probabilities. For even $n=2l$ the ratio of
the mass at $2j$ to the central mass is
$\prod_{r=1}^{|j|}(l-r+1)/(l+r)$. Its logarithm is
$-j^2/l+O_M(l^{-1/2})$ uniformly for $|j|\le M\sqrt l$, by
expanding each logarithm with error $O(r^2/l^2)$. Normalize on
this window. Riemann sums with spacing $2/\sqrt n$ give density
proportional to $e^{-x^2/2}$ there. The omitted probability is
bounded by $2e^{-M^2}$, so taking $M$ large gives the standard
normal distribution (the squared normalizing integral is $2\pi$
by polar coordinates). One more step changes the normalized sum
by $o(1)$ in probability. Consequently $R_n/\sqrt n\Rightarrow
|G|$, as does $(S(n)-\min_{j\le n}S(j))/\sqrt n$ by reversing
the increments. Also $\tau(h)/h^2$ converges in distribution
as $h\to\infty$ to the law with CDF $P(|G|\ge1/\sqrt x)$ for
$x>0$, with positive mass on every open subinterval of $(0,\infty)$.
Successive excursions between new integer minima are independent:
condition on each possible finite first-hit time and prefix, then
the unused signs have the original product law.

### All critical empirical proportions are approached

For every large integer $h$ let $T_h$ be the first completed draw
count with maximum $X_i\le-h$. First justify that this is finite
and grows at most polynomially. The reflection tail just derived
at dyadic depths $l=2^j$ shows $\tau_i(l)=O(l^3)$ almost surely
by summability of $O(l^{-1/2})$ and monotonicity between powers
of two. Negative stacks have $\tau_i(l)=O(l)$ by the strong law.
At every completed $n$ strictly before $T_h$, all stack depths
are at most $h+C\log(n+2)$, absorbing fixed starting offsets and
the random finite constant. Hence each $N_i(n)$ is less than the
hitting time of the next integer depth. This implies
$n\le C'(h+C\log(n+2)+2)^3$, so $n=O(h^3)$ since $\log n=o(n^{1/3})$.
The next batch has at most $B$ draws. Thus $T_h=O(h^3)$ and at
that time $-h-B\le H_{T_h}\le-h$ for large $h$.

Consequently at $T_h$ each critical count is bracketed by
$\tau_i(h-\lceil\sqrt h\rceil)$ and $\tau_i(h+\lceil\sqrt h\rceil)$
for all large $h$, since all depth discrepancies are logarithmic.
Pick $h_1=4$, $h_{r+1}=h_r^3$. For each critical stack take the
block of excursions from depth $2h_{r-1}$ to $h_r-\lceil\sqrt{h_r}\rceil$,
then to $h_r+\lceil\sqrt{h_r}\rceil$. These blocks are disjoint
across $r$ and independent across stacks. The time already spent
at the start is $O(h_{r-1}^3)=o(h_r^2)$. Divided by $h_r^2$,
the first part of the block has the full-support limit just derived,
and the second tends to zero in probability by the reflection tail.
For any rational open box in $(0,\infty)^k$, take a smaller interior
box for the first parts and sufficiently small second parts.
The joint probability is bounded below for large $r$, so by
independence these events recur infinitely. The actual critical
counts divided by $h_r^2$ then enter the original box infinitely
often. Intersect these probability-one assertions over the countable
basis. The negative counts have vanishing fraction, so normalizing
and taking closures gives precisely the asserted simplex.

## 4. Which type leads at a fixed draw count?

Assume there are $k\ge1$ critical types and no positives. We give
a comparison using the same independent stacks. It samples the
**critical stacks alone**. At each integer depth $d=0,1,\ldots$ draw
an independent uniform permutation of those types, independent of
the grades and the actual process. For each type in that order,
consume its excursion from its first hit on $-d$ to its first hit
on $-d-1$. Each such block is finite almost surely. The concatenated
signs remain iid fair, since each next sign is the unused head
of a predictably chosen stack.

After $n$ comparison draws write $\bar N_i$ for the comparison counts,
$J_n$ for the type due next and $d$ for the current depth. Its running
minimum for the **concatenated** walk is $-kd-b$ after $b$ completed
excursions at this depth, $0\le b<k$. The other stacks are at
their minima $-d$ or $-d-1$. The height of $J_n$ above $-d$ is
exactly the height of the concatenated walk above its minimum.
This holds also at the start of an excursion, where the height
is zero. From the fair-walk calculation, with probability arbitrarily
close to one for all large $n$, this height exceeds $\delta\sqrt n$
and $d\le L_0\sqrt n$ for sufficiently small $\delta>0$ and large
$L_0$. By permutation symmetry $J_n$ is exactly uniform.

### Comparison of count vectors

We show $\max_{i\in C}|N_i(n)-\bar N_i|=o_p(n)$. If all count
differences have the same weak sign this follows immediately from
their sum $-\sum_{i\in L}N_i(n)=o(n)$. Otherwise one actual count
is ahead of its comparison count and another behind. Stack depths
are nondecreasing with the number consumed. Some actual depth is
then at least $d$ and some at most $d+1$. All actual depths are
within $D=\lceil C_0\log(n+2)\rceil$ of $d$, with probability
arbitrarily close to one by choosing $C_0$ large, using part 3.

For $i\ne J_n$ the possible count discrepancy is now at most

$$ \tau_i(d+D+1)-\tau_i((d-D)_+). $$

For a fixed $d$ and $i$ the chance this exceeds $\varepsilon n$
is $O_\varepsilon((D+1)/\sqrt n)$ by reflection. The probability
that another specified stack $j$ has an excursion at depth $d$
reaching height $h=\lceil\delta\sqrt n\rceil$ is $1/(h+1)$.
Indeed stop a fair walk from zero at $-1$ or $h$. The stopping
time is finite since a block of $h+1$ equal signs forces exit.
The stopped walk is bounded and has expectation zero, giving
the formula. The two events for fixed $i,j,d$ are independent
because their stacks differ. Union over the finitely many ordered
pairs and $0\le d\le L_0\sqrt n$. The probability of any such
coincidence is $O_{\varepsilon,\delta,L_0}((D+1)/\sqrt n)=o(1)$.
This avoids conditioning on the selected type or depth. Thus all
nonleading count differences are $o_p(n)$ and so is the leading
one by summation. For a single critical type only the summation
argument is needed.

### From counts to scores and policies

For each fair stack, shifting its index among the first $n$ by
$o_p(n)$ changes its value by $o_p(\sqrt n)$ even at random indices.
To see this, partition the indices into blocks of length
$\lceil\varepsilon n\rceil$. Two indices within that length lie
in at most two adjacent blocks. A difference larger than
$\gamma\sqrt n$ implies deviation larger than $\gamma\sqrt n/2$
from the start of such a double block. By reflection and a union
bound the probability is at most
$C\varepsilon^{-1}e^{-c\gamma^2/\varepsilon}$ for large $n$.
Take $\varepsilon$ down to zero. A running minimum changes by
at most the oscillation over the extra indices and obeys the
same bound.

Consequently all actual critical stack minima equal
$-d+o_p(\sqrt n)$. This places $H_n$ there as well. Every negative
score equals $-d+o_p(\sqrt n)$ by part 3. Each nonleading critical
score is at that level too, while the score of $J_n$ exceeds it
by the comparison height plus $o_p(\sqrt n)$. Initial offsets
and the at most $B$ pending signs are negligible on this scale.
The height divided by $\sqrt n$ has the half-normal limit, with
zero mass at zero. Thus with probability tending to one $J_n$
leads by a diverging gap. The top log-probability difference is
$\eta$ times the score gap. The distance from the policy to the
vertex $e_{J_n}$ vanishes in probability. This proves both weak
limits, and convergence in probability for one critical type.

For $k>1$ fix $n$ and reveal the comparison permutations and
excursions through depth $n$. This determines $J_n$ since each
excursion takes at least one draw. Their total length is almost
surely finite. For deterministic $l$ beyond that length the
conditional label $J_l$ is uniform by independence and symmetry
of the tail. Thus $\lim_{l\to\infty}P(J_l\ne J_n)=1-1/k$.
Taking large $n$ and then much larger $l$, the vertex approximation
rules out a Cauchy sequence in probability.

## 5. What co-evolution permits

The positive-versus-nonpositive classification uses less than
iid stacks. Here is a sufficient conditional formulation. Require
fresh proposal draws before feedback in each batch. Conditional
on the past and proposals, the positive types have conditional
mean score at least a fixed $\mu>0$ at each reveal. For the
others the mean is nonpositive, with a strictly positive lower
bound on both grade probabilities. Positions may be dependent,
provided the bounds hold after earlier reveals.

The concavity proof still works. Conditional on proposals giving
a leading nonpositive arm at least one query, its final queried
sign contributes a uniformly positive conditional variance to
the sum for that arm, even with previous signs known. A positive
arm with mass at least $\varepsilon$ has a uniformly positive
chance of exclusive future proposals. To justify the product
argument in this formulation, first generate an auxiliary history
forcing that arm's proposals while retaining the conditional
grade kernels. The same bounded-increment exponential tail gives
a positive probability of the linear lower envelope, uniformly
in the past. The likelihood of a forced finite prefix under the
actual process relative to this law is the product of the
pre-visit probabilities raised to their respective batch sizes.
On the envelope the previous summable-cost bound applies. Bound
each finite prefix and take decreasing limits. To rule out an
exclusive nonpositive winner, indefinitely consuming that arm
must lead to arbitrarily low scores. At each of its queries its
sign can be coupled below an independent fair sign using the
conditional pass probability and a fresh uniform. If proposals
ever cease, there is no exclusive victory for that type. The
oscillation argument when all means are nonpositive needs only
the stated two-sided probability bound. Exact rates, occupation
and excursion limits above use the fixed iid stacks.

For the registered grader, a static preferred **wrong** display
passes with probability $(25-21\rho)/32$ under uniform
randomization on fraction $\rho$ of presentations, while any
other wrong display passes at $(1+3\rho)/32$. The true rate
is $28/32$. A wrong monopoly is possible precisely for
$\rho<3/7$ when the preference is wrong. If the preference is
correct there is no positive wrong type. With a predictable
favorite that may change arbitrarily between visits, $\rho\ge3/7$
still suffices by the conditional result. Below it the static
counterexample remains available. Full randomization gives wrong
rate 1/8 even conditional on the proposed residue and the history,
*before* the independent shift. Public feedback uses this exact
mechanism. The separate 195-vote deployment channel is unchanged.

For comparison, if each rejection simply scores zero and every
pass adds one, any type with positive pass probability has a
positive chance of taking over by the same product argument.
With all rates positive, a current largest weight is always such
a type, giving eventual monopoly almost surely. There is no
protection against locking onto a wrong answer. These are
unbounded-time statements. The finite bound uses the sign of
each rejection and the particular regularization strength.
