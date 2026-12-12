# Which candidate should the verifier see first?

[Protocol](CYCLE11.md) · [probability dynamics](FOLD.md) · [paired and finite predictions](INTERVALS.md)

In [Cycle 10](../conflict/BOUNDARY.md) a policy that raised mean
accuracy in every one-step comparison could lose over six updates
and in the limit. It changed the probability of admitting an answer.
Here each slate has a prescribed distribution of grader counts. This
fixes its acceptance probability at each generator state. We can then
order the **whole sequence of updated probabilities** in distribution.

## Model and exact reduction

An input has a current probability $p$ of a correct independent
proposal. Before observing any answers or grades, a rule draws a word
of $N$ settings $H,L$. The total $M$ of H settings must have a given
law, and each position must have H probability $w=E[M]/N$. Those
marginals are unconditional over $M$. The experiment can assign
graders to iid proposals and reorder pairs before selecting, using
only the settings and auxiliary randomness. Conditional on the word,
proposals and grade draws are independent across positions. The
first passing pair decides, or the slate abstains.

For setting $i$, let $a_i,f_i$ be true and false pass rates,
$\delta_i=a_i-f_i$, $z_i=f_i+p\delta_i$ and $r_i=1-z_i$. Write $C_j$
for the H count in the first $j$ slots. Define

$$R_j=E[r_H^{C_j}r_L^{j-C_j}],\quad F=1-R_N,\quad
L=\sum_{j=0}^{N-1}R_j.$$

Here $0^0=1$. The scalar $L$ is the expected number of positions up
to the decision, including the deciding slot. All grades are actually
computed in the trial. $F$ is the probability of any pass, unchanged
by permutation. Let $T$ be the probability of a correct first pass.
At a reached position the contribution to $T-pF$ is
$p a_i-p z_i=p(1-p)\delta_i$, times its reach probability.
If $z_H>z_L$, solve the two linear equations $\delta_i=A z_i+C$ to get

$$ A=\frac{\delta_H-\delta_L}{z_H-z_L},\qquad
 C=\frac{a_L f_H-a_H f_L}{z_H-z_L},\qquad
 T-pF=p(1-p)(A F+C L). $$

The sum of reached pass probabilities is $F$ by disjointness.
Thus when $a_H f_L\ge a_L f_H$, minimizing $L$ maximizes $T$, also
maximizing precision $T/F$ for $F>0$. No sign condition on $A$ is
needed. If $z_H=z_L$, the reach factor is deterministic and slot
marginals alone fix $T$. At $p=0,1$ the correct-first-pass
probability is respectively $0,F$.

## A simultaneous optimum for any terminal count law

**Theorem 1.** Among feasible words in distribution there is a single
law minimizing $E[\phi_j(C_j)]$ for every prefix $j$ and every convex
function on its integer counts, simultaneously. This includes each
$R_j$, since the second difference of $r_H^k r_L^{j-k}$ equals
$r_H^k r_L^{j-k-2}(r_H-r_L)^2$ for $0\le k\le j-2$. The law uses
neither $p$ nor either grader's rates.

**Construction.** Set $t_0=0$. Given $t_{j-1}$ choose
$t_j\in[t_{j-1},t_{j-1}+1]$ such that $E[x_j(M)]=jw$, where

$$ I_j(m)=[\max(0,m-N+j),\min(m,j)],\qquad
   x_j(m)=\operatorname{clip}(t_j,I_j(m)). $$

Draw a single independent $U$ uniform on $[0,1)$ for this word.
Take $C_j=\lfloor x_j(M)+U\rfloor$. Emit H exactly when this count
increases. [schedule.py](schedule.py) constructs the entire finite
law with rational arithmetic when the input probabilities are rational.

**Feasibility.** At prefix $j<N$ write $h=N-j$, $a=x_j(m)$ and
$r=m-a\in[0,h]$. Projecting $t_j$ and $t_j+1$ onto $I_{j+1}(m)$
gives respectively $a+(r-h+1)_+$ and $a+\min(1,r)$.
These bracket $a+r/h$. Its expectation is $jw+(Nw-jw)/h=(j+1)w$.
Continuity gives the next threshold. The two extreme increments
are in $[0,1]$, so common rounding gives steps in $\{0,1\}$.
The final count is exactly $M$. Rounding preserves the conditional
means, so each slot has the required marginal.

**Optimality.** Extend $\phi_j$ by linear interpolation. Subtract
a supporting line at $t_j$ (use an inward segment slope at an
endpoint). The residual decreases weakly up to $t_j$ and then
increases weakly, so the clipped point minimizes the residual on
$I_j(m)$. Common rounding attains the interpolated value in
expectation. Adding back the line changes every objective by the
same amount because the prefix mean is fixed. This proves all
the inequalities with the same feasible word law.

**When is the sign necessary?** Suppose $0<p<1$ and $z_H>z_L$.
For $C>0$ the rule instead minimizes $T$. Unless the fair law is
unique, there is a strict difference in $L$. Start from uniform
permutations given each supported count. If a count $2\le m\le N-2$
has positive probability, transfer equal small masses from HLHL
and LHLH to HHLL and LLHH with a common suffix containing $m-2$
high settings. Only $R_2$ changes, increasing by the transferred
mass per word times $(r_H-r_L)^2$. If both counts $1,N-1$ occur
and $N\ge3$, use LHL followed by Ls and HLH followed by Hs, moving
mass to LLH and HHL with the respective suffixes unchanged. The
same strict difference holds. Both operations preserve all marginals.
In all remaining cases the law consists of constant words and at
most one nonconstant count with a single minority slot. Its location
must be uniform. For $C=0$ every rule ties.

### A worst rule and its limits

For a count distribution symmetric under $m\mapsto N-m$, put the
majority first, with a fair choice of the first block for a tie.
Complement symmetry gives the required slot marginals. This maximizes
every convex prefix objective. For $0<j<N$ subtract a line with slope
equal to the secant slope on $I_j(N/2)$, allowing a half-integral center
and using the same linear interpolation. Both endpoints of $I_j(m)$
are nondecreasing in $m$. Convexity makes the secant slope
nondecreasing too wherever the interval has positive length.
The maximum residual is attained at the upper endpoint for $m>N/2$,
at the lower endpoint for $m<N/2$, and at either endpoint for a tie.
A singleton needs no comparison. These endpoints are precisely the
majority-first counts. Restore the line by the fixed mean.

Without symmetry there need not be a simultaneous worst law for $T$
even at fixed grader rates. Take $N=6$, counts 1 and 3 equiprobable,
$H=(3/4,3/4)$ and $L=(1/8,5/8)$. For a word with H slots $S$ set
$W=1024\sum_{j=1}^5 r_H^{C_j}r_L^{j-C_j}$. In the following table
each string lists one word's H slots. The six words each receive
mass $1/6$, including repetitions.

| $p$ | maximizing words for $W$ in expectation | $(d_1,d_3)$ | $b_1,\ldots,b_6$ |
|---|---|---|---|
| 1/4 | 123,123,456,4,5,6 | 992,1000 | −384,−184,−84,−48,−16,0 |
| 3/4 | 123,124,345,5,6,6 | 2343,2483 | −1050,−666,−410,−378,−162,0 |

For each row, $W\le d_{|S|}+\sum_{i\in S} b_i$ on all 26 words.
The right side has fixed expectation. The listed feasible schedules
attain equality, so every optimum must use only tight words.
Every three-H word tight for both rows contains slot 3. Its
marginal would be at least $1/2>1/3$. The function
`conflicting_duals()` checks these inequalities and the obstruction
exactly. Here $C<0$, so higher $E[W]$ means lower $T$.

## From a single slate to a whole path

**Theorem 2.** Compare the clipped rule with any feasible competitor.
Assume $z_H>z_L$ at each interior state and $a_H f_L\ge a_L f_H$.
Use identical initial probability, deterministic count laws, grade
rates, widths, batch sizes $B_t$ and positive gains $c_t$ at each
visit. These may vary with time. Under fresh conditionally independent
slates, the clipped trajectory dominates the other trajectory for
every increasing functional of the probabilities, at every finite
horizon. There is one coupling for all horizons.

Order slate marks as false pass, abstention, true pass. For a fixed
word, use a uniform draw at each position with a false interval
$[0,(1-p)f_i)$ and a true interval $[1-p a_i,1)$. Increasing $p$
weakly raises each mark. The first non-abstention is increasing in
each mark, including a change to or from abstention. Thus the
clipped slate law is stochastically increasing in $p$. At any
common state it dominates every competitor by Theorem 1, since
$F$ is fixed and $T$ is largest. Couple **slate marks** by common
uniform quantiles. If $K$ pass and $U$ of those are correct, the update

$$ p'=\frac{B_t t p+c_t U}{B_t t+c_t K} $$

is increasing in $p$ and each mark. Removing a false pass reduces
the denominator only. Adding a true pass increments numerator and
denominator equally. Iterate the coupling.

The precise one-mark condition for this construction at equal
states is that the competitor's conditional true-pass probability
is no larger and its false-pass probability no smaller. These
two inequalities are necessary and sufficient for the ordered
one-mark coupling. They suffice given the competitor's projected
history and earlier marks in this batch. Fresh fair conditional word
laws are one way to satisfy them. A competitor may adapt using
history. This is a sufficient comparison for paths, with no claim
of necessity for general dependent batches.

Unconditional fairness alone can fail. Let $N=3$, $M=1$, $B=2$
and use the trial rates below at $p=1/2$. The only fair word law
has a uniform H position. Draw that position once for both slates,
with independent proposals and grades. Given position $i=1,2,3$
the true-pass probability is $T_i=p r_L^{i-1}$. The probability
of the largest next state is $E[T_i^2]>(E[T_i])^2$, beating the
independent optimum on that upper tail. The theorem also need not
order realized outcomes when the *same physical candidates* are
replayed, nor the neural weights or their transfer to new inputs.

For a change even in the **mean**, take the eight-candidate rates
below, $B=2$, $p=1/2$, $t=c=1$. Conditional on the two counts,
randomize the two prefix orders independently. With equal probability
assign counts $(1,7)$ or $(7,1)$. Both marginal laws remain unchanged.
Writing $u_i=T_i-pF_i$ for a slate given count $i$,
the expected increment at counts $(i,j)$ is
$(u_i+u_j)/3-(u_i F_j+u_j F_i)/12$ by conditioning on the other
slate's pass. The resulting mean next probability is .51924673
versus .51904995 with independent counts. The same-count coupling
raises the chance of two true passes instead. The
[tests](../../../tests/test_rsi_ordering_law.py) sum the nine joint
mark outcomes directly and check a separate reversal when
$z_H-z_L$ changes sign. That strict ordering on the entire interior
requires $a_H\ge a_L$, $f_H\ge f_L$ and at least one strict inequality
by linearity. Coupling batches based on different evolving states
would also require a new argument.

## Instantiation

For $N=8$, $H=(1,5/8)$, $L=(0,1/4)$ and counts 1 or 7 equiprobable,
$C<0$ on the interior. Prefix puts the minority slot uniformly
first or second. It attains the construction, with mean count
$j/2$ and clipped counts $1,j-1$ for $j\ge2$. Block puts the
minority last and is worst. Shuffle is uniform. Putting all H
first also optimizes $T$ if we drop the slot-marginal constraint,
since that maximizes each $C_j$ at fixed $M$ and $r_H<r_L$.
This privileged ordering of settings uses no truth labels.
The relative value of the fairness constraint is an empirical
comparison, separate from the mathematical optimum within it.
