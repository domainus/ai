# How much does shuffling the search pool matter?

[Trial 1](TRIAL1.md) pays for $k$ winners from $k$ separate groups
of $N$ proposals. A larger evaluation pool estimates their pass@k.
The primary comparison uses 32 random shuffles of the same pool.
This supplement, specified while the models were fitting, removes
just the randomness of those shuffles. No extra draws, changed
controls, labels, tests of superiority or eligibility decisions.

## Fixed-pool theorem

Fix $M\ge kN$ distinguishable proposals with a binary success mark
and a real score each. Deep copies count as separate draws. All
scores, including any random admission coins, stay fixed. Shuffle
uniformly. Split off $L=\lfloor M/N\rfloor$ groups of size $N$.
Choose the **first maximum** in each group. This includes a Boolean
admission decision with first-proposal fallback on abstention.
Write $H$ for the number of successful winners and $p=E[H]/L$.
For integer $h$ put

$$
u(h)=1-\binom{L-h}{k}/\binom{L}{k}
$$

and interpolate linearly between consecutive integers. Define
$D=E[u(H)]$. Then

$$
\boxed{\quad 1-(1-p)^k \;\le\; D \;\le\; u(Lp).\quad}                 \tag{1}
$$

These are conditional statements given a pool. The left expression
returns the entire pool after each group and reshuffles. The
registered estimator uses disjoint groups. If the original pool
is iid, the first $k$ groups are independent **before** conditioning.
Averaging $D$ over fresh pools then gives ordinary population pass@k.
The left expression can underestimate it. In particular, these are
two different ways of treating finite sampling noise.

**Proof of the upper bound.** In a given partition $u(H)$ is the
fraction of $k$-subsets of groups containing a correct winner. By
exchangeability $D$ is the probability of success somewhere in
the first $k$ groups. The increment $u(h+1)-u(h)$ equals
$\binom{L-h-1}{k-1}/\binom Lk$, nonincreasing in $h$. Thus
$u$ is concave and averaging gives the upper bound. Equality
holds for $N=1$ and whenever $H$ is constant.

**Proof of the lower bound.** Induct on the number of distinct
scores, for every feasible $k$ at once. Let $t$ proposals receive
the top score and $w$ of these be wrong. Uniformly mark their $t$
positions in the shuffle. For the first $k$ groups let $I_i$
indicate a mark somewhere in group $i$, and $J=\sum I_i$.
Conditional on the marked positions the $J$ first marks are
a sample without replacement of the $t$ proposals. The probability
all are wrong is $\binom wJ/\binom tJ\le (w/t)^J$, with value one
for $J=0$. This proves the one-score case.

Given the marked positions, the untouched groups see a uniform
sample from the lower scores independent of the assignment of
top identities. If no untouched group is possible, the preceding
argument suffices. Otherwise let $d$ be the single-group miss
probability in the lower pool. By induction the remaining
$k-J$ groups all miss with probability at most $d^{k-J}$.
For zero groups use one. Write $f(1)=w/t$ and $f(0)=d$.
The chance of no successes is at most $E\prod_{i=1}^k f(I_i)$.

For any one indicator, conditioning on a hit leaves fewer marks
outside its group than conditioning on no hit. Couple the outside
positions using the appropriate initial segments of one uniform
permutation. The other indicators can only decrease. Thus if $f$
increases, the product of the other factors has smaller conditional
mean on a hit. If $f$ decreases, it has larger conditional mean.
Either way its covariance with the chosen factor is nonpositive.
A constant factor needs no conditioning. Split off one factor at
a time, always in the original marginal law, to bound the product
expectation by $(E f(I_1))^k=(1-p)^k$. This proves (1).

**Sharp separation.** Even a unique valid proposal can matter.
With $M=kN$ and the only valid proposal ranked strictly first,
$p=1/k$ and $D=1$. The gap above the independent calculation is
$(1-1/k)^k$. This is the largest possible gap over pool sizes
at fixed $k$. The union bound gives $D\le\min(kp,1)$ and subtracting
$1-(1-p)^k$ from this increases up to $1/k$ and decreases thereafter.
With all proposals wrong the lower bound is attained.

**What fails outside the hypotheses.** Take $M=4,k=N=2$. Only A
and B are correct. A selector on pairs AB, AC, AD, BC, BD, CD
returns A, A, D, C, B, C respectively. Then $p=1/2$ but $D=2/3$
since both AD and BC fail. This is below $3/4$. The inconsistent
pair preferences cannot arise from a fixed ranking. Regrading
the same proposal depending on the slate is outside the theorem.

## Exact computation

Count shuffles by placing tied blocks from the highest score down.
The state stores the number of placements with no correct winner
among groups touched so far, indexed by the number of **untouched**
groups among the first $k$. The positions of the other $L-k$
groups and all leftovers just absorb proposals. Start with mass
one at $k$. While there are $r$ free positions and $i+j$ untouched
groups, consider a block of size $t$ with $w$ wrong. To leave
$i$ groups untouched, choose the $j$ hit groups, forbid the other
$i$ and require a hit in each chosen group. Inclusion and exclusion
over missed chosen groups gives a count for this transition.

$$
\binom{i+j}{j}
\sum_{\ell=0}^j (-1)^\ell \binom{j}{\ell}
        \binom{r-(i+\ell)N}t
\ \cdot\binom{t-j}{w-j}.
$$

Use $0\le j\le w$. The final factor forces each of the $j$ first
positions to be wrong. No assignment of the remaining positions can
change an earlier maximum. Multiply the total count without a miss
constraint by $\binom rt\binom tw$. The ignored permutations within
equal-score, equal-label rows cancel from both counts. Update $r$
to $r-t$. When only state zero remains, its mass divided by the
unconstrained count is $1-D$. Later placements cannot affect it.

[The kernel](shuffle.py) uses exact integers, successive differences
of $\binom{r-iN}t$ and a linear update for singleton blocks.
The [tests](../../../tests/test_rsi_phase2_shuffle.py) also enumerate
actual ordered shuffles and average the registered estimator including
unused slots, mixed ties and repeated labels.

## Forecast before opening

Use the final services only. For $k=1,4,16,64$ compare $N=641,161,41,11$
respectively on each fixed pool of 1,408 draws. Report both registered
services, $D$, the independent-redraw value, the upper bound and
changes to paired seed wins against the early model if we replace
the 32-shuffle average by $D$. Use counts from the same two closed
interpreter passes. This measures estimation sensitivity. It cannot
create a new confirmatory win.

Predict that the largest absolute difference between the registered
and exact conditional averages across the eight services is at most
**.009**. Given the pools, each service averages $s=16\cdot96\cdot32$
independent numbers in $[0,1]$ under ideal random permutations within
each task. Their conditional means are the corresponding $D$.
By the [bounded-variable derivation](PREFIT.md#independent-check-on-estimation-noise),
a union over both tails and eight services gives failure probability
at most $16\exp(-2s\cdot.009^2)<.006$. No independence between
services is needed. Check the inequality with a rational lower sum
for the exponential. This bound is conditional on the realized pools.
It does not reduce the uncertainty due to sampling the original
proposals. A larger discrepancy triggers a shuffle audit. It cannot
justify resampling.
