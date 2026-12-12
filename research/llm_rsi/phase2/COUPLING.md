# The search risk compatible with individual judge errors

[Exact computation](coupling.py) · [exhaustive tests](../../../tests/test_rsi_phase2_coupling.py) ·
[registered mechanism](SEARCH.md) · [main trial](TRIAL1.md).
Supplementary prediction during fitting, before the sealed challenge.
This concerns one fixed policy at a time. It changes no experiment.

**Question.** Could the search risk cross .10 if each judge made the
same number of mistakes on the same prompt, but the judges made their
mistakes on different answers? The marginals alone give sharp limits
on this question. The calculation allows a different rearrangement
on correct and incorrect answers. It describes uncertainty, not a
deployable way to separate errors.

## Finite theorem

Fix $m$ proposals of known validity. On each validity class, fix each
of $q$ binary judges' pass count. Allow all vote matrices with those
column totals. A proposal with $k$ positive votes passes the guard
with probability $g(k)$. Use independent guard coins conditional on
the votes. Uniformly sample an ordered list of $N\le m$ distinct
indices, independently of votes and coins. Return the first admission,
falling back to the first proposal when no guard passes. Measure the
probability of any admission $A$, returned validity $Q$, and wrong
admission $W$. A wrong fallback does not count toward $W$.

Suppose $g$ is nondecreasing with values in $[0,1]$. Call the
arrangement *nested* when a single ordering of proposals within a
class puts each judge's passes first. Call it *balanced* when row
totals within the class differ by at most one. If the differences
$g(k+1)-g(k)$ are nondecreasing, the following extrema hold **for
every width simultaneously**. Each entry gives the arrangement on
correct and incorrect proposals, respectively.

| Quantity | Smallest | Largest |
|---|---|---|
| $A$ | balanced, balanced | nested, nested |
| $Q$ | balanced, nested | nested, balanced |
| $W$ | nested, balanced | balanced, nested |

They are attained even with unequal judge marginals, absent classes,
exact ties or deterministic guard probabilities. These are separate
bounds. The possible triples need not fill a rectangular box. The
convexity condition is necessary for a guarantee of the whole table
over all pools, even at a single prescribed width.

### Proof from two rows

Choose two rows of the same validity. Orient the objective to be
nondecreasing when these rows switch from rejection to admission.
For $A$ take $+A$. For $Q$ take $+Q$ on correct rows, $-Q$ on
incorrect rows. For $W$ take the opposite signs. Each sign holds
for a fixed order and fixed decisions on the other rows. Replacing
a fallback or later winner by an earlier sure success of that class
can only move the objective in the specified direction.

Average over order and the other decisions. The two single switches
from 00 to 10 and from 00 to 01 have the same expected benefit $d$
by exchangeability of the two row indices. Switching both gives at
least $d$ by monotonicity and at most $2d$. Indeed for a fixed list
it gives exactly one of the single benefits, from the earlier included
row, or zero if neither is included. Each single benefit is nonnegative.
So for admission probabilities $x,y$ the expected gain over 00 is

$$d(x+y)-e\,xy,\qquad 0\le e\le d.$$

This is where independent admission coins enter. Transfer one positive
vote from the lower row to the higher, in a column where only the
lower row passes. If their original totals are $a\ge b$, then
$x=g(a)\ge y=g(b)$. The new probabilities are $x+u,y-v$ with
$u\ge v\ge0$ by convexity. The gain changes by

$$u(d-ey)-v\{d-e(x+u)\}\ge0,$$

since the first parenthesis is at least the second, itself nonnegative.
While any two row sets are incomparable, such a column exists.
Each transfer increases the integer sum of squared row totals by
$2(a-b+1)$ within a bounded range. The terminal row sets are nested.
For the opposite extreme, whenever two totals differ by at least two,
move one pass from the higher to the lower in a column exclusive to
the higher. This reverses a transfer just proved, strictly decreasing
the sum of squares until balanced. Both operations preserve every
column total. The distribution of row totals at either endpoint is
determined by the marginals. Optimizing the two classes successively
gives the table. The moves use no width, so the same assignments work
for all widths.

For necessity let $2g(k+1)>g(k)+g(k+2)$. Take two wrong rows, $k$
judges positive on both and two further judges positive once each.
All other columns are zero. At $N=1$ nesting gives strictly smaller
$W=A$ than balancing. For any fixed $N$, replicate the rows into
two equal halves of a large even pool. Sampling with replacement
gives $1-(1-\bar g)^N$ with $\bar g$ the mean guard probability.
This calculation uses fresh coins on every draw. Couple it to distinct
sampling until a collision. The chance of a collision is bounded by
$\binom N2/m$ by counting equal pairs. Once twice this bound is below
the strict gap, the same reversal holds without replacement.

For three judges with $g=(0,0,w,1)$ the boundary is exactly $w=1/2$.
At $w=2/3$, $m=512$, $N=64$, the nested pool of 256 unanimous
rows and 256 one-vote rows has no-admission probability
$\binom{256}{64}/\binom{512}{64}>(1/3)^{64}$ since even the
smallest factor is $193/449>1/3$. Balanced rows all have two votes,
so $W$ is **higher** under balancing. The registered $w=1/3$ is on
the convex side and also cancels unknown triple moments in the
single-draw law.

**Sharing the admission coin breaks the theorem.** Take two valid
rows 110 and 101 and one invalid 110. At width three let one common
coin admit all two-vote rows with probability $1/3$. Wrong admission
then has probability $(1/3)(1/3)=1/9$. Nest the valid rows into 111
and 100 without changing any judge's marginal. Now the risk is
$(1/3)(1/2)=1/6$ because, when the coin admits, only the unanimous
and the invalid row compete. With the registered independent coins,
the inequality goes the other way. Using the same coins between
experimental arms is compatible with independence across proposals.

## Population counterpart and uniform boundary

Fix a truth class of positive probability. Let $v_1\ge\cdots\ge v_q$
be conditional positive vote probabilities and $s=\sum v_i$. The
smallest mean guard rate is the linear interpolation of $g$ at $s$.
The segment through the two neighboring integers is a lower supporting
line on the grid, so taking expectations proves the bound. For
attainment draw $U$ uniformly on $[0,1)$, set $s_i=\sum_{j\le i}v_j$
and take differences $\lfloor U+s_i\rfloor-\lfloor U+s_{i-1}\rfloor$.
They are bits of means $v_i$ and the total is a neighboring integer.

The largest rate is $g(0)+\sum_{i=1}^q v_i[g(i)-g(i-1)]$. To see
this for an outcome of $K$ passes, sum the first $K$ increments.
They cost at most the sum of increments at the actual passing indices,
because increments are nondecreasing. Take expectations. Nested bits
$\mathbf{1}_{U<v_i}$ attain equality. Both constructions may be
performed separately within each truth class.

For independent proposals with raw validity $p$ and the two class
channels held fixed, write $a,f$ for mean admission on valid and
invalid proposals, $z=pa+(1-p)f$, $r=1-z$ and
$L_j=1+r+\dots+r^{j-1}$. The first-winner law gives

$$W_N=(1-p)fL_N,\qquad Q_N-p=p(1-p)(a-f)L_{N-1}.$$

Indeed, $Q_N=paL_N+p(1-a)r^{N-1}$ includes a valid fallback,
and $1-r^{N-1}=zL_{N-1}$. Conditional on the truth sequence,
increasing $a$ can only lower $W$ and raise $Q$, and conversely
for $f$, by coupling with common uniforms. Thus for $N\ge2$
a necessary and sufficient condition on the marginal votes for
**all** couplings to have $W_N\le\delta$ and $Q_N\ge p$ at
**every** $p\in[0,1]$ is

$$f_{\max}\le 1-(1-\delta)^{1/N},\qquad a_{\min}\ge f_{\max}.$$

Here $0\le\delta\le1$. The worst risk occurs at $p=0$. Replacing an
invalid proposal by a valid one can remove a wrong winner or add a
valid winner but cannot create a wrong one. At zero the risk is
$1-(1-f)^N$. For the second condition use an interior $p$ and the
attainable endpoints. A strict second inequality gives strict gain at
every interior $p$, and is necessary for that strict version. For
the trial rule, $f_{\max}=(v_2+2v_3)/3$ on wrong answers and
$a_{\min}=\max(0,s-1,2s-3)/3$ on correct answers using their own $s$.
This is a statement about class channels, not about estimating these
margins without uncertainty from 128 draws or guaranteeing future
gradient updates.

## Exact calculation on the 128 draws

On each class let $h\ge b\ge l$ denote individual pass counts,
$n$ its size and $S=h+b+l$. Nested rows have $l$ unanimous and
$b-l$ two-vote positions. Balanced rows have $z=(S-2n)_+$
unanimous and $(S-n)_+-2z$ two-vote positions. For either arrangement
and the measured histogram, a class with $j$ two-vote rows has
$z+\operatorname{Binomial}(j,1/3)$ admissions, with $z$ now its
actual number of unanimous rows. Draw all coins before sampling the
subset. Sum over these two independent binomials, weighting $i$
extra admissions by $\binom ji2^{j-i}/3^j$.

Given $t$ correct and $f$ wrong admissions, let $k=t+f$ and $c$
be the number of correct raw draws. A uniform ordered subset includes
a pass with probability $H=1-\binom{m-k}N/\binom mN$. Symmetry among
admitted rows and among rejected rows on fallback gives
$A=H$, $W=fH/k$ and $Q=tH/k+(c-t)(1-H)/(m-k)$.
Use zero for terms with zero denominator and zero event probability.
The denominator $3^m\binom mN\operatorname{lcm}(1,\dots,m)$ clears
all fractions. Pool by summing integer numerators. These bounds
use **fresh** guard coins and are sharp for the empirical marginals
on fixed indexed proposals. Realized one-in-three coin noise can
put the registered empirical estimate outside these bounds. Preserve
its separate value and verify it against the original curve.

## Forecast before opening

On the **initial** model, average the finite probabilities over the
96 tasks within each seed. Write $x,y,z,w$ for measured-arrangement
$W_{64}$ with fresh coins on native .50, native .70, rotated .50 and
rotated .70 respectively. The average reduction associated with the
cutoff is $C=(x-y+z-w)/2$ and with presentation is
$P=(x-z+y-w)/2$. Adding gives $x-w$. Each term averages the two
possible orders in which to make the changes.

Predict **at least 12 of the 16** seeds will meet all five conditions.

1. Measured native .50 risk exceeds .10 already at width 8.
2. The smallest compatible native .50 risk at width 64 is at most .10.
3. Measured rotated .70 risk at width 64 is at most .10.
4. Its largest compatible risk at the same width is above .10.
5. $C>0$ and $4|P|\le C$ at width 64.

Fewer than 12 refutes this prediction. Report failures per condition,
and the same envelopes for early at all five updates. This finite-pool
forecast involves no new labels, learned rule, statistical rejection
or eligibility gate. Presentation can change both marginals and overlap.
The reduction split cannot establish that rotation caused decorrelation.
