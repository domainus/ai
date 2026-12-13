# Does the extra error transfer to another panel?

**Phase II · public crossover experiment · registration before execution**

[Trial 1](../REPORT.md) found 422 extra incorrect teaching targets
and two fewer correct targets after feeding updates back to the
proposer. A frozen proposer controls for time and search pressure.
It cannot separate a change that fools many judges from one that
fools only the panel used for training. Run the same five-round
operator twice with different teachers, then evaluate every output
with both. Also run the same optimizer with every proposed label
replaced by its scheduled anchor.

This is a diagnostic of the registered operator. It tests no new
RSI candidate and makes no frontier or promotion decision. The
[retired ladder](../trial1/review.md) stays closed. The only assets
reused from the study are its public source and the 16 pre-recursion
generators and panels. Its original supervised, search and public
oracle comparisons remain the evidence for performance. There is
no claim that the following public endpoints substitute for them.

## Variables held fixed

* Fix eight disjoint pairs of adjacent training runs (3101,3102)
  through (3115,3116). Each pair supplies its two initial generators
  and two panels of three frozen classifiers. For each generator in
  turn, A denotes its original panel and B denotes its partner's.
  A had seen independent samples from this generator in judge
  training. B trained on samples from the other one. Report both
  directions. Familiarity may affect the interaction.
* For generator $s$ use fresh stream ID $s+1000$ in the unchanged
  [public task generator](../produce.py) and [early loop](../loop.py).
  Initialize three students with identical weights. Train one on A's
  decisions and one on B's. Student P runs the same generator and A
  panel calls on its own slates and ignores every winner. Use the
  actual 4,096-position curriculum with the empty set of approved
  indices. P keeps all scheduled anchors and replays. All share
  the same queries, anchor banks, uniforms, temperatures, presentation
  rotations, coins, optimizer order, replay slots and relabeling draws.
  A label that displaces an anchor can have a different arity. Its
  relabeling draw is reduced modulo that arity.
  Shared uniforms need not produce identical tokens after an update.
  Each of 240 visits costs $24{,}576F$ with $F=3{,}181{,}387{,}776$
  nominal causal GEMM FLOPs as [defined here](../TRIAL1.md#matched-service-budget).
  Keep every checkpoint and trace. No early stopping.
* At the end, score the initial generator 0 and students A, B and P
  on **the same** 7,680 independent public development queries per
  generator. Use `public.problems(rng("cross-tasks", s), 7680,
  d.ARITIES, dev=True)`. Take 768 draws with replacement in each
  arity 4–8 and large-card count 0 or 1. Discard worked answers.
  Repeated keys are allowed. Development is disjoint by unordered
  key from the four training roles. Earlier pilots may have seen
  public development keys. Use eight proposals per query in native
  presentation at temperature one, as in the final training round.
  Share `rng("cross-digits", s)` float64 uniforms with shape
  (61440, 15). Score every program with **both** panels on original
  inputs. Batch all terminal forwards in groups of 1,024. This costs
  $4\cdot 61440\cdot3F$ per generator beyond training. No sampled
  program grade, exam file or retired evaluator enters either process.
* Require fresh processes to produce identical manifests twice
  before analysis. Pin the source, input digests and all manifest
  pairs. Then grade public programs independently, replay the sample
  and training choices, and retain counts of exact answers, per-panel
  votes, false admissions and correct admissions. On an invalid
  pair record the failure. No replacing, extending or dropping a seed.

## One target and three predictions

Let $w_{ij}$ be the probability of a **wrong admitted winner** under
the .70 randomized guard, generator $i$ and panel $j$, on a specified
eight-draw group. Average over permutations and independent admission
coins. A group with no winner contributes zero. Do not count the
fallback. The group, program and panel axes are paired.

Define $R_0=(w_{0A}+w_{0B})/2$ and three differences from it.
Each quantity below can be computed on each group before averaging.

$$
D=(w_{AA}+w_{BB})/2-R_0,\qquad
T=(w_{AB}+w_{BA})/2-R_0,\qquad
P=(w_{PA}+w_{PB})/2-R_0.
$$

Then $D=(D-T)+(T-P)+P$. The first term measures whether scoring
with the teacher itself gives more wrong winners. The second measures
the difference from anchors alone when scored by the other panel.
The last is drift under supervised updates alone. Any additive offset
by scoring panel cancels in $D-T$. For instance if
$w_{ij}=u_i+v_j$ then $D-T=0$ regardless of the generator differences.
For nonadditive responses $D-T$ need not be zero. It is an interaction
of the complete trajectories and scoring rules. It does not identify
the cause of a particular token, intentional exploitation, or a
universal effect across panels. $T-P$ compares filtered training
with the actual fallback slots, including displaced supervision.

The earlier difference on public training slates was
$422/61440=0.00687$ averaged across all five visits. A higher wrong
admission rate already appeared after the first update. Most training
rows were anchors. **Predict** the following three directions for
the new terminal native-presentation experiment. These are deliberately
falsifiable guesses. Task mix, horizon, panels and empirical coins
differ from the earlier count.

1. $D>.005$ (over half a percentage point more wrong winners).
2. $2T-D>0$ (more than half of the excess transfers).
3. $2P-D>0$ (anchors alone give more than half of the excess).

Test the three signed margins with one-sided paired sign tests on
**eight blocks**. Each block averages the two generators sharing a
panel pair, each over 7,680 queries. A tie is a nonwin. For $u$ wins
use $2^{-8}\sum_{j=u}^8\binom{8}{j}$, Holm step-down at .05 over
three, with test number breaking ties. This tests a tendency to win
under independent blocks each with win probability at most 1/2.
Condition on the reused starting assets. The three forecasts are
new. Training streams are fresh in each block. No independence of
the 16 individual generators, judge votes or trajectories is needed.
Seven wins have raw $p=9/256$ and cannot pass the first Holm step.
Report all signs and block values.

Also require each corresponding simultaneous conditional lower
endpoint below to clear its threshold. Report each point prediction
as missed on a nonpositive observed margin and each positive margin
that fails either test as unresolved. A nonpositive upper endpoint
for a margin is evidence against that direction for the fitted
models. Interpret transfer and anchor **fractions** only if the
first requirement passes. Keep all denominators, precision and
per-arity counts descriptive. Never feed them back into an update.

## Exact count and uncertainty calculations

In one group let $a$ candidates pass all three judges and $b$ pass
exactly two. Write $u,v$ for the respective numbers wrong. Each
two-vote candidate survives with probability 1/3 independently.
For any subset of size $j$ the probability of that precise subset
is $2^{b-j}/3^b$. Conditional on the survivors a uniform permutation
makes the first winner uniform among the $a+j$ admitted programs.
Summing over subsets gives

$$
w=\sum_{0\le j\le b,\ a+j>0}
\frac{2^{b-j}}{3^b(a+j)}
\left[u\binom bj+v\binom{b-1}{j-1}\right].
$$

The second count is zero at $j=0$. Each wrong two-vote candidate
occurs in exactly $\binom{b-1}{j-1}$ subsets when $j>0$. Replace
$u,v$ by $a-u,b-v$ for correct winners. Both probabilities are
integer multiples of $1/L$ for
$L=3^8\operatorname{lcm}(1,\ldots,8)=5{,}511{,}240$. The average
preserves the expected risk on iid proposals and removes permutation
and coin noise. It makes no independence assumption across judges.

For $X$ equal to each of $D,T,P,D-T,T-P,2T-D,2P-D$, put $b=1$
for the first five and $b=2$ for the last two, so $|X|\le b$.
These bounds follow by collecting the positive and negative
coefficients on probability averages. Condition on all fitted
networks and the interleaving of the ten arity and card strata.
Within each stratum rejection sampling gives independent accepted
rows with replacement. Fixed batch sizes and row-wise forwards are
assumed. The interleaving leaves the target mean unchanged. There
are $n=122880$ independent groups, allowing different distributions.
Let $\mu$ be the average of their expectations.
For $\lambda=2^{-1},\ldots,2^{-7}$, independence and $1+x\le e^x$
give

$$
E\left[ e^{-n\lambda\mu/b}\prod_{i=1}^n (1+\lambda X_i/b)\right]\le1.
$$

Markov bounds its log by 8 except on probability $e^{-8}$.
Integrating $1/(1+t)-1=-t/(1+t)$ from zero yields
$\log(1+x)\ge x-x^2/[2(1-\lambda)]$ on $|x|\le\lambda$.
Applying both signs gives the simultaneous intervals

$$
\bar X\ \pm\ \min_\lambda
\left[\frac{\lambda\overline{X^2}}{2b(1-\lambda)}
            +\frac{8b}{n\lambda}\right].
$$

Failure probability is at most $98e^{-8}<98/2048<.05$ by a union
bound over signs, rates and effects. The exponential series through
degree 12 already exceeds 2048. Compare exact rational endpoints.
This second family controls public sampling noise conditional on
the weights, assuming independent prompt and sampling streams. It
does not cover retraining uncertainty. Intersecting with the sign
decisions does not give a combined .05 guarantee across different
nulls. No numerical result here can promote an RSI mechanism.
