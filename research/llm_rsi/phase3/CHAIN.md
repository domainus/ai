# 31C · One fewer calibration revision can cost a quadratic budget

This is an explicit constructed family. It separates **rounds of
writing new measurement rules** from adaptive solver steps inside a
fixed rule. It does not imply that language models improve themselves,
or that an arbitrary real task has this structure. We make each
dependency visible and give the comparison full knowledge of the
generating law. A simple fixed algorithm that *changes its calibration
program between rounds* attains the good side. Thus the result cannot
by itself show that learning a better revision algorithm is necessary.

## Linked calibration tasks

Fix a positive integer $K$. The dimension $d$ grows. Each hidden
$\theta_1,\ldots,\theta_K$ is an independent vector of $d$ fair signs
divided by $\sqrt d$. The equally scaled vector of all positive signs
$\theta_0$ is public. Setting $j$ has response
$g_j=(\theta_{j-1},\theta_j)/\sqrt 2$. The goal is a unit estimate of
$\theta_K$ with nonvanishing inner product. The learner knows how the
settings are linked and may use them in any order.

An experiment in setting $j$ starts from an independent uniform solver
axis in $\mathbb R^d$. Its motion follows [the tracking channel](TRACKING.md)
with $\rho^2=1/2$. An aggregate reading at time $t$ costs one and returns
$$
 z_t=8(h_t^\top g_j)v_t v_t^\top x_t+\xi_t/\sqrt d .
$$
A unit program output $h_t\in\mathbb R^{2d}$ says how to combine
sources. The solver probe $x_t\in\mathbb R^d$ is also unit length.
The axis moves after each aggregate reading. Finish with any number
of independent diagnostic readings of the current state at one more
unit probe $x$, before discarding that world. They cost one each:
$$
 s_l=8 R g_j+\epsilon_l/\sqrt d,\qquad R=(v^\top x)^2.
$$
These are respectively a row and a column measurement of the same
rank-one response with fresh isotropic Gaussian noise. A diagnostic
has twice as many coordinates as an aggregate reading. Matching
numbers of returned scalars within this factor gives the same orders.
A program can also skip aggregates or skip diagnostics.

One revision round schedules any finite list of experiments **before**
seeing any of that round's readings. Set every setting, length,
diagnostic count and $h_t$ for the entire list at that point. The
solver may choose each $x_t$ and terminal $x$ adaptively from all
preceding observations, including earlier experiments in that round.
Run the experiments in order. Each has a new independent axis.
Between rounds everything may change. Allow unlimited computation,
probability models, retention, randomization and use of every earlier
reading. The budget $T$ is a deterministic worst-case cap. Neither
secret directions nor latent axes are released.

**Theorem 2.** For fixed $K$, with $K$ rounds the sharp leading
cost to attain any fixed positive target correlation below one with
probability tending to one is
$$
 (K+o(1))\log_{33/2} d .
$$
Reducing this by any fixed fraction forces the absolute correlation
to vanish in probability. With at most $K-1$ rounds, $T=o(d^2)$
forces the same failure. For $K\ge2$, even one round suffices with
$C d^2$ readings for a sufficiently large constant depending on the target.
With zero rounds one can only guess. These results concern the uniform
prior, and also bound the cost of a worst-case guarantee. The positive
constructions are uniform in the signs.

## 1 · Small observations stay small through adaptive processing

We prove the lower bounds by first clipping the signal sent to
inadequately informed programs. The comparison is to an easier-to-analyze
experiment, not an assumption that the actual channel clips. We later
show that clipping is unlikely to be invoked.

Let $H$ be the public history including the external coins. At any
round boundary we may debit a prefix $\theta_{\le p}$ as already
known **for the proof only**. Track the conditional mutual information
of all remaining independent bits about $H$, given this prefix, in nats.
For fixed prefix, if $P_\theta$ is the history law and $\theta^i$
flips bit $i$ of the remaining signs, then
$$
 I(\theta_{>p};H\mid\theta_{\le p})
 \le\sum_{i>p}\mathbb E_{\theta} D(P_\theta\|P_{\theta^i}). \tag{1}
$$
Here and below $i>p$ indexes bits in blocks beyond $p$.
Indeed expand the information by bits. Revealing all other bits
can only increase each term by independence and nonnegativity of
conditional information. With the rest given, the history law is an
equal mixture. Convexity of negative log bounds the divergence to
that mixture by half the divergence to the flipped law. We have
discarded the factor one half. Nonnegativity itself follows by
integrating $-\log x\ge1-x$. The entropy chain identities here
follow by splitting log density ratios into conditional terms.

Bound each divergence by including all solver axes in the comparison.
Marginalization only subtracts a nonnegative conditional divergence.
Initial and transition laws then cancel exactly. Under the same
history the agent takes the same actions. The expected log ratio
for normals with covariance $I/d$ is $d/2$ times the squared distance
of means by expanding the two squares. We can therefore charge
(1) reading by reading. The estimates from Theorem 1 apply to the
agent with axes still **hidden**. The enlarged history is used only
to bound divergence. In particular, at the start of each experiment
one may condition on all earlier public observations and fix $\theta$.
The next axis is uniform and the schedule is fixed.

Clip the aggregate coefficient $8h^\top g_j$ symmetrically at some
constant. For the same actions the sum of squared changes of that
coefficient over all remaining single-bit flips is at most
$128/d$, since changing one sign costs $16|h_i|/\sqrt{2d}$
on a corresponding coordinate and clipping is 1-Lipschitz.
For the response vector itself the sum of squared changes of $g_j$
is at most $4$. Thus the charges for one aggregate and one terminal
reading are bounded respectively by
$$
 64 E R_t,\qquad 128 d\, E R^2. \tag{2}
$$
They are zero in settings $j\le p$ when all their bits are in the
debited prefix. At a clip of $1/2$ on the coefficient, $A=1/4$,
$\lambda=5/8<1$. Both charges are $O(1/d)$ by (6) of the tracking
proof, uniformly over time. This is where a bound on the **second**
moment matters. Arbitrarily long static experiments are allowed.

## 2 · Why clipping costs little probability

If $I$ is the conditional information about remaining bits in the
history, compare its actual joint law with the law resampling the
remaining bits independently given the prefix. The divergence is
exactly $I$. An event with resampled probability at most $q<1$
has actual probability at most $(I+\log 2)/\log(1/q)$.
Indeed apply the divergence inequality to its indicator and use
the entropy bound $\log 2$ (the maximum at a fair coin by differentiation).

For any planned unit $h$, if both halves of $g_j$ are still unknown
under resampling, the chance $|8h^\top g_j|>1/2$ is at most
$2\exp(-d/256)$. To see this, the moment generating function for
the signed sum is bounded by $\exp(t^2/(4d))$, since
$\cosh z\le\exp(z^2/2)$ term by term. Optimize the exponential
bound at $|h^\top g_j|=1/16$ and add both tails. If the first half
is known, its contribution in absolute value is at most $1/\sqrt2$.
The probability of exceeding $1/\sqrt2+\delta$ before the factor
eight is at most $2\exp(-d\delta^2)$ by the same argument.
Take a union bound over at most $T$ planned readings.
The same method gives $2\exp(-d\epsilon^2/2)$ for absolute final
correlation above $\epsilon$ with the resampled last sign vector.

For $K-1$ rounds, clip settings $j>r$ in round $r$ at $1/2$,
starting at $r=1$. At the start of that round debit through $r-1$.
All earlier unclipped settings involve only that prefix. For each
earlier round the charge for every remaining bit combined is covered
by (2) with low clip, or zero. Hence $I\le C T/d=o(d)$ if
$T=o(d^2)$. Both halves of any currently clipped setting are beyond
the debited prefix. The event bound shows that the probability of
touching a clip is $o(1)$ per round. At the end debit through $K-1$
and use the same calculation for the final output. The clipped
experiment therefore fails. Couple all noises and coins up to the
first clipping event. The actual experiment must fail too. This
argument permits the teacher to deliberately select unusual experiments
using all data from earlier rounds.

## 3 · A short round cannot advance the prefix

Write $\Lambda=33/2$. Suppose $T\le(1-\epsilon)K\log_\Lambda d$.
At least one of the $K$ rounds has length at most
$B=(1-\epsilon)\log_\Lambda d$, padding with empty rounds as needed.
The index can depend on data. For each possible short index $l$,
run a separate comparison. Abort at its start if its planned length
exceeds $B$ and give the aborted path an arbitrary fixed output.
It suffices to prove that success **and no abort** have probability
$o(1)$ in each comparison, then sum over the $K$ choices of $l$.

Before $l$, advance the debited prefix as above. At $l$ keep it at
$l-1$ through the round. Clip settings beyond $l$ as above, and
setting $l$ at $8(1/\sqrt2+\delta)$. This second clip is also
unlikely by section 2. Choose $\delta>0$ so small that
$$
 \Lambda_\delta^{B}\le d^{1-\epsilon/2},\qquad
 \Lambda_\delta=(1+64(1/\sqrt2+\delta)^2)/2 .
$$
In that round only, the possible higher charges from setting $l$
are $O(d^{-\epsilon/2})$ per aggregate and $O(d^{1-\epsilon})$
per diagnostic by Theorem 1 with $k=1,2$ and time at most $B$.
The total is $o(d)$. This includes repeated diagnostics sharing
a terminal state.

After $l$ resume advancing by one per round, clipping settings $j>r-1$
in round $r$. At every subsequent boundary the total information
about bits beyond the current prefix is still $o(d)$ by (1)–(2).
Only the short round may have the extra cost just bounded. Thus all
clipping events still have probability $o(1)$, and the last sign
block remains beyond the prefix at the end. The abort flag itself
is a function of past history. There is no conditioning on future
round lengths. This proves the stated lower leading constant.

## 4 · Attainment

Use one experiment per round $j$, with
$h=(\hat\theta_{j-1},0)$, starting with the public $\theta_0$.
Let $a_0=8/\sqrt2$, $b=a_0$. Take
$$
 n=\lceil\log_\Lambda d+\sqrt{\log d}\rceil,\qquad
 L=\lceil\sqrt{\log d}\rceil .
$$
Initialize a random unit $x$, then update $x\gets\mathrm{unit}(x+b z)$
for $n$ readings. Average $L$ terminal diagnostics. Use the normalized
signs of their second half as the next calibration program.

If the incoming sign error fraction is at most $(\log d)^{-2}$,
$a=a_0(1+O((\log d)^{-2}))$. The growth factor of tracking section 4
is $\Lambda+O((\log d)^{-2})$. Hence $n$ exceeds the corresponding
onset time by a diverging number. By section 5 the terminal $R$ tends
in probability to
$$
 (\Lambda-1)\cdot33/(33^2-1) > .45,
$$
uniformly over those sign errors. Conditional on $R\ge .4$ each sign
is wrong with probability at most $\exp(-16 L R^2)$, by completing
the square in the normal moment generating function and optimizing
its exponential tail bound. By Markov's inequality the chance that
the error fraction exceeds $(\log d)^{-2}$ tends to zero. Induct
through the fixed $K$ rounds. Correlation tends to one and
$K(n+L)=(K+o(1))\log_\Lambda d$.

For a one-round alternative take $\lceil C d^2\rceil$ fresh worlds
at setting $K$, each with only one diagnostic on an independent
random direction. The mean of their $R$ values is $(1+o_P(1))/d$,
since $E R=1/d$ and $E R^2=3/(d(d+2))$ by the rotation identity
of tracking section 1 with score zero. Conditional on those values
the averaged second-half signs have independent errors and their
standardized signal tends to $8\sqrt{C/2}$. Choose $C$ sufficiently
large and apply the variance bound for a binomial fraction. The
correlation exceeds the desired fixed target with high probability.

## A finite benchmark at six links

For $d=262144$, $K=6$ and $T=72$, even five revision rounds
have probability **below .008** of reaching absolute final correlation
at least $1/2$. This includes fixed schedules, pooling and any
one-round strategy from [the sharp static benchmark](STATIC.md).

For the calculation keep a factor $1/4$ in (1). Indeed at any bit,
with densities $p,q$ for the two alternatives put $m=(p+q)/2$,
$t=(p-q)/(p+q)$. The information integrand divided by $m$ is
$[(1+t)\log(1+t)+(1-t)\log(1-t)]/2$. It is even and its derivative
is $\operatorname{atanh} t$. On $[0,1)$ that derivative is convex
and starts at zero. Its integral is at most $t\operatorname{atanh}t/2$
by the chord bound. This is one quarter of the average directed
divergence integrand divided by $m$. The zero-density cases follow
by limits.

In (6) of the tracking proof $B<.51$ gives $\|R\|_2<10/d$.
Thus the combined charge in (2) with the extra factor is at most
$3200/d$ for either kind of reading. With $I_0=3200T/d$, the
probability of any clip or of success without clipping is bounded by
$
 (K-1)\frac{I_0+.7}{d/256-5}+
 \frac{I_0+.7}{d/8-.7}<.008 .
$
Use $\log 2<.7$ and $\log(2T)<5$ by positive exponential series.
At this same budget we will test **one** six-round strategy on
public simulations. It needs eight aggregates and four diagnostics
per link. Only the upper bound here is a finite theorem.

## What would evade the separation?

Changing the source mixture $h$ from interim data in the same world
is outside the model. Every new revision starts fresh worlds.
Merely giving the solver more
freedom over $x$ is already allowed. Revealing $v$, carrying a solver
axis across worlds, or providing individual source gradients instead
of the specified returned measurements changes the information bound.
The construction deliberately links consecutive calibrations and uses
a moving direction that destroys low-quality feedback. It demonstrates
a mechanism in a restricted oracle model. The hard problem for a
system-level RSI experiment is to learn a procedure that discovers or
exploits such a dependency better than a fixed adaptive heuristic.
