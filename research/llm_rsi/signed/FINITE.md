# Finite evidence for the signed rule

[Registration](CYCLE12.md) · [asymptotic law](MONOPOLY.md)

## All 640 rows at all six visits

Take eight semantic types, equal initial scores and weights
proportional to $(65/64)^{S_i}$. In each batch, types are
independent draws at the **previous** scores. Conditional on
proposals and prior grades, the chance of the favorable sign
is at least $7/8$ on every query. The sign is favorable when a
true proposal passes or a wrong one fails. This is an assumption on
conditional rates. An aggregate confusion matrix cannot establish it.
Independent shifts and coins with the [specified channel](CYCLE12.md)
give exactly the required probability after marginalizing the
fresh presentation, conditional on candidate identities and past
history. Do not condition on the current shift as well.

For each row, stop at the first visit when **any** of the seven
correct-minus-rival score gaps misses its registered lower barrier.
Fix one rival $i$. Bound the probability that it is among the
violators on that visit, including ties. The union over rivals and
rows then requires no independence across rows.

At a batch start with no prior miss, let $x$ be the gap to $i$ and
$d$ the previous barrier (initially zero). Set $r=64/65$. A proposal
is informative for this pair if true or type $i$. Its probability
is bounded below by

$$ q(x)=\frac{1+r^x}{1+r^x+\sum_{j\ne i,*} r^{S_*-S_j}}
     \ \ge\ \frac{1+r^x}{1+r^x+6r^d}. $$

Here $*$ denotes the correct type. For an integer bin
$l\le x\le h$ replace $x$ on the right by $h$, which lowers the
bound. At the initial singleton this gives $1/4$. Keep this lower
bound, rounded **down** to a multiple of $2^{-16}$, during the
entire batch. The gap at a later query cannot be used to
recompute the proposal distribution. An informative query moves
the gap by +1 on a favorable sign and −1 otherwise.

### Backward recursion

Use a nonincreasing terminal upper bound at the end of a batch,
starting with the indicator of missing the last threshold.
When the fixed rival misses a threshold the continuation bound
is one. If another rival has already ended the process and this
one did not violate, its contribution is zero, which remains
bounded by the nonnegative continuation value. This induction
only needs to bound histories with no miss before a visit.
It allows arbitrary scores outside the pair subject to the
previous barrier.

To apply one batch, first replace favorable signs on informative
queries by iid $7/8$-favorable signs under a common-uniform
coupling. Given the entire list of proposals, sequentially reveal
grades by uniform quantiles. Each actual favorable sign dominates
the corresponding auxiliary sign. The auxiliary final gap is no
larger, and the terminal bound is nonincreasing. This step also
permits dependence of the actual grades on earlier grades. For
a fixed lower rate $b$ for the bin, apply the following map once
per proposal. For continuation $V$ and current gap $z$, set

$$ M=\max\{V(z+1),[7V(z+1)+V(z-1)]/8\},\qquad
 V_{\rm prev}(z)=\max\{M,bM+(1-b)V(z)\}. $$

The first maximum includes the auxiliary walk and also allows
more favorable signs. The second maximizes over every informative
probability in $[b,1]$. Thus the map bounds the auxiliary iid
experiment even though it grants the adversary more choices
inside a batch. After $B$ applications retain only the values
for initial gaps in this bin. Repeat over the bins. Put one
below the previous barrier, then take the suffix maximum across
reachable gaps to produce a nonincreasing upper bound. This
makes the next batch coupling valid even with rounding across
bin edges. At the start of batch $t+1$ use only states in
$[-tB,tB]$. The endpoint value at the initial zero is the one-rival
bound.

[bound.py](bound.py) uses bins of four and fixed denominator
$2^{46}$. Each weighted average rounds up. The first numerator
is bounded by $8\cdot2^{46}+7$, the second by
$2^{16}\cdot2^{46}+2^{16}-1$, both below signed 64-bit range.
The rate floor uses arbitrary-precision integer powers. A strip
of width $4+2B$ shrinks by two per substep. Only the final bin
may contain unused starting points. Each retained point uses
exactly its own radius-$B$ neighborhood, which is inside the
array. Values padded outside that neighborhood cannot affect it.

| Batch | Required gaps | Upper units per rival | Smallest certified final mass |
|---:|---|---:|---:|
| 176 | 3,19,44,78,121,181 | 76,796,342 | .70273327 |
| 184 | 4,21,48,84,132,199 | 73,454,490 | .75757368 |

The mass floor is $1/(1+7r^{d_6})$, rounded down here. With
320 rows in each stratum, the [joint certificate](bound.json)
gives the probability of any miss at most

$$ 320\cdot7(76796342+73454490)/2^{46}
=328673695/68719476736<.004783. $$

This applies to the signed first-action law before numerical
rendering of its logits. It is a prospective bound on this
controlled generator. It does not include contextual transfer,
later program positions, estimates of a real verifier's error
rates or unbounded time. All registered integer inequalities
are tested on the realized scores independently of the numerical
fit tolerance.

### Why the presentation must be fresh

Keep every single-query marginal, but reuse one uniform shift
for the entire first batch. Conditional on a pass on a specified
wrong residue, a repeat passes with probability
$(25^2+7)/(32(25+7))=79/128$. The independent rate is $1/8$.
For the gap against that residue, each initial proposal is
informative with probability $1/4$. Conditional on a fixed shift
and an informative proposal its up probability is
$(60-f)/64$, with $f$ the false pass numerator over 32. Write
$P(f)$ for the probability of a gap below three in 176 proposals.
Conditioning on the informative count $K$ gives

$ P(f)=\sum_{k=0}^{176}\Pr(K=k)
  \sum_{j:\,2j-k<3}\binom{k}{j}
  \left(\frac{60-f}{64}\right)^j
  \left(\frac{4+f}{64}\right)^{k-j}. $

With independent shifts this is $P(4)=0.000000132466$ rounded up.
With a shared shift it is $[P(25)+7P(1)]/8=0.05039934$ to
eight decimals. A single pair at one visit then exceeds the
entire six-visit risk budget. The [exact test](../../../tests/test_rsi_signed_law.py)
checks both values. This counterexample concerns within-batch
dependence. It does not require a change in marginal accuracy.

## A critical row can lead and still lose a lead

With two types, uniform start and $\eta=\log2$, let $z$ be the
score of the true type minus its rival's score. If the true
type passes at $1/2$ and the rival at $1/4$, the true draw
probability is $p=2^z/(1+2^z)$. For batch one the up probability is

$$ p/2+(1-p)\,3/4=(3-p)/4, $$

and the down probability is $(1+p)/4$. Carry a permanent flag
set by the first step from +1 to 0. Summing occupancy at positive
gaps yields the probability of leading at the checkpoint. Summing
mass at flagged states gives the probability of ever losing a
strict lead by then, including paths which regained it. Summing
the conditional rival proposal probabilities **before** each step
and dividing by the draw count yields the expected rival fraction.

[walk.py](walk.py) propagates lower integer masses, flooring
each product using the exact integer numerator and denominator
of $p$. For an event use the sum on the event as the lower
bound and subtract the sum on its complement from one as the
upper bound. Apply that procedure to both types' cumulative
counts before division as well. Initial scale is $2^{70}$.
The largest [interval](walk.json) is narrower than $2\cdot10^{-16}$.

| Draws | Leads at checkpoint | Lost lead by then | Mean rival fraction |
|---:|---:|---:|---:|
| 64 | .88623548 | .81551414 | .20139201 |
| 256 | .94927288 | .89844247 | .10309179 |
| 1,024 | .97540509 | .94712967 | .05108149 |

The preregistered trial uses independent paths within a statistic.
The [bounded range argument](../ordering/FOLD.md) gives tail
$2e^{-2nu^2}$ for each average of variables in $[0,1]$.
A union bound over nine comparisons gives the registered
radius even though observations at different horizons share paths.
The test does not certify the limiting theorem.

## Held-out pressure law

At a given prompt let $p$ be the whole-program success probability,
$h$ the probability of a wrong program with the favored first
semantic residue. Compute $h$ as mass assigned to that residue at
position one minus $p$ if the correct first residue matches, with
no subtraction otherwise. This uses that all valid programs for a
given input have the same first semantic residue, even though
they can use either surface alias. The favored residue comes from the warm
model's first logits alone, with ties broken by smallest index.
Using the examiner's already scored valid path is sufficient.
At shift probability $\rho$, one proposal has true-pass mass
$a p$ with $a=7/8$ and false-pass mass

$$ b=\big[(25-21\rho)h+(1+3\rho)(1-p-h)\big]/32. $$

For independent proposals the chance of reaching position $j+1$
is $(1-ap-b)^j$. Choose the first pass and return the first
proposal if all fail. Excess of acceptance over returned truth at
width $N$ is

$$ b\sum_{j=0}^{N-1}(1-ap-b)^j
    -p(1-a)(1-ap-b)^{N-1}. $$

The first term counts false first passes. The second counts a
valid rejected representative and $N-1$ later rejections. Average
the **signed** quantities over the registered panel before taking
the absolute value. Preserve both signs and the underlying counts.
No grade selects new observations for the conditional calibration
test. The stratum is determined by validity and the original
display before any shift. Given the proposals it has Bernoulli
pass rate $(25-21\rho)/32$ on each independent member. The
[binary KL argument](../ordering/INTERVALS.md) gives the two
tails and the stated 35-cell simultaneous test. The use of the
first true residue and hidden validity here is confined to the
evaluator. It changes no learned parameters or deployment choice.
