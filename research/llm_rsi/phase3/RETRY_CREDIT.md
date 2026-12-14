# How many attempts teach pass@k? · 42H

A teacher proposes a curriculum. A new solver fits it and tries a fresh
task. We want to change the teacher in the direction that raises the
chance of **at least one** certified solution in k tries. The student's
trajectory score can include a pathwise derivative through a deterministic
fit, conditional on fixed training inputs. A shared stochastic training
event needs a separate training score term. Repeating that score in each
attempt would cancel it. Only the verifier supplies outcomes.

The pass rate and its gradient have different sampling requirements if
we center within each task. An extra attempt suffices. A larger panel
can save work even after giving the smallest panel optimal early exit.

## 1 · Sharp minimum and the unique symmetric credit

Fix a task. Attempts are iid. Each returns a bit Y with success probability
p and a vector S, the derivative of log probability of the realized
trajectory. Assume finite support, smooth positive probabilities on that
support and fixed outcomes. Put q = 1−p, Δ = E[S|1] − E[S|0]. Since
E S = 0, differentiating the sum of probabilities of success gives

    g = ∇(1−q^k) = k p q^k Δ.

Use zero at the two constant outcomes. We study estimators that see
only the b pairs, may use independent randomness, are unbiased for
every such law and do not change if a common vector is added to every S
on the task. A hard cap includes stopped designs by filling unused slots.
This restriction matters. With uncentered scores the indicator of any
success times the sum of k scores works already.

**Theorem 1.** The minimum cap is k+1. For every b ≥ k+1 there is exactly
one symmetric deterministic rule. If M=m attempts succeed it returns

    G = c_m (mean success score − mean failure score),
    c_m = k m choose(b−m,k) / ((b−k) choose(b,k)).

Return zero if m=0 or m>b−k. The rule minimizes covariance in positive
semidefinite order. Stop at hit b−k+1 or attempt b, whichever comes
first. This is the earliest universal exact evaluation of G.

Proof. For Bernoulli logits S=Y−p. Shift by p. The expectation of any
such estimator is a polynomial of degree ≤ b in p. The required answer
has degree k+1. For existence take k+1 draws. If just one succeeds,
multiply its score minus the mean of the others by k/(k+1). This has
the stated expectation. Average over all subsets of k+1. Given m, the
fraction with one hit is m choose(b−m,k)/choose(b,k+1). Within those
subsets each group mean averages to its full group mean.

For uniqueness take any finite alphabet of pairs (Y,U) with arbitrary
positive masses r. Tilt r by exp(θ·U) and normalize. At zero the true
score is U−E U. Shift invariance lets us evaluate the rule on U. The
expectation of the difference of two symmetric rules is a homogeneous
polynomial of degree b in r, zero throughout the open simplex. By scaling
it vanishes on the positive orthant. Each multinomial coefficient forces
equality on one multiset. Averaging over order and internal randomness
therefore gives G. Conditional variance proves the covariance assertion.

After b−k+1 hits every completion scores zero. At any earlier unfinished
prefix choose the remaining outcomes so 1 ≤ m ≤ b−k (if no hit yet,
include one). Vary the last score. Both completions can occur in one
law, adding a spare atom to center all scores. Hence no exact evaluator
can omit that draw on that prefix. A noisier unbiased estimator may use
another stopping rule. ∎

With D = ‖Δ‖², P and N the conditional covariance traces on successes
and failures, respectively, the exact variance trace and mean attempts
are binomial expectations over M with μ = k p q^k.

    V = E[(c_M−μ)² D + c_M² (P/M + N/(b−M))]
    C = E[b if M≤b−k, else (b−k+1)(b+1)/(M+1)].

Omit the second term when c_M=0. The cost uses the mean position of
the (b−k+1)st hit in a random ordering. For iid tasks with a common
cap compare **E[C] (E[V] + tr Cov(g))**. This is expected total work
times squared error in expectation for an average over a fixed number
of tasks. It does not optimize adaptive allocation across tasks.

## 2 · Why 50% extra can be cheaper

**Theorem 2.** Suppose p=λ/k on every task with fixed λ>0, k→∞. Use
D,P,N for the limiting task averages above (bounded N suffices), assume
D+P>0 and let T be the limit of tr Cov(g). A cap near 3k/2 has strictly
lower limiting cost times variance per k than k+1, even with early exit.

For b/k→c>1 finite put a=λ/c. The limiting objective is

    c [T + exp(−2λ) h(a)]
    h(a) = D { [a+(λ−a)²] exp(a) − λ² } + P a exp(a)
         = Σ_{j≥1} [D (λ−j)² + P j] a^j/j!.

For k+1 replace c outside the bracket by
C₁ = [2−(2+λ)exp(−λ)]/λ and put a=λ. No sublinear excess b−k does
better in the limit.

Indeed M converges to Poisson(cλ). For fixed m≥1, c_m converges to
(m/c)(1−1/c)^(m−1) including c=1 with 0⁰=1. Coefficients are bounded
by one by the subset identity. Truncate the tight count distribution,
then sum the Poisson series in the two moment terms. Failure noise
vanishes. For c>1 early exit has vanishing probability. The k+1 cost
comes from integrating exp(−λs)(1+λs) on [0,1]. For any b≥k+1 couple
the same sequence of attempts. Neither stopping threshold decreases.

The comparison is hardest at T=λ² exp(−2λ) D, its upper bound. Compare
second moments there. For c=3/2 it suffices for both terms that

    exp(−λ/3) (1+λ/6) < C₁.

Multiply the difference by λ exp(λ). In its Taylor series the jth
coefficient times j! for j≥2 is 2−j(j+3)(2/3)^(j−2)/6. Only j=4 is
negative (the subtracted term decreases from j=4 on). The terms at
2,4,6 alone give λ²/6−λ⁴/324+λ⁶/3240 > 0. ∎

This compares two caps. Within c>1 the derivative with respect to a
has sign a h′−h−exp(2λ)T, strictly increasing by the series. At T=0
the infimum is approached as c grows without bound. Easy tasks with
different p change the conclusion.

## 3 · A discontinuous budget choice

**Theorem 3.** Each new task is hard with probability x in (0,1).
Hard trials have p=1/k with S=Y−p. Trivial tasks always succeed with
zero score. Choose a common cap in advance and evaluate Theorem 1 with
early exit. Among caps the optimal limiting ratio b/k jumps from 1 to
about **1.464** at a unique x* in (.51324143,.51324144).

Divide the work-variance product by k x exp(−2). At the smallest cap
and in the bulk respectively the limits are

    A = x (2−3/e) (e−x),
    B = (1/a−1+x) (r(a)−x),   r(a) = exp(a)(1−a+a²),   a=k/b ∈ (0,1).

Indeed the easy cost is b−k+1, and the hard-task second moment follows
from Section 2. Ratios tending to 1 cannot improve on A. Ratios tending
to infinity cost at least b−k+1 with nonzero between-task variance.
Hence it suffices to compare A with B on the open interval, including
its one-sided limits. At a→1 the cost of a hard task still tends to
one unit from the bulk, larger than 2−3/e. At a→0, B diverges for x<1.

For x≥1/2 the derivative a² ∂B/∂a is

    H = (a−(1−x)a²) r′ − r + x.

H has opposite signs at 0 and 1. Its derivative divided by a exp(a) is
1+3a+a²−(1−x)(3a+5a²+a³), positive since at x=1/2 it is
1+1.5a(1−a)−0.5a³. Thus there is a unique bulk minimum, continuous in
x here. For each fixed 0<a<1, B−A is strictly concave quadratic in x,
positive at zero. Once zero it becomes strictly negative and stays so.
At x=.5 the minimum difference exceeds .018. At x=.51324143 it is
positive and at .51324144 negative. The test in
[test_rsi_phase3_retry_credit.py](../../../tests/test_rsi_phase3_retry_credit.py)
brackets each root of H to 10⁻¹² with rational Taylor bounds through
degree 18 (error ≤3/19!). This proves the switch and rules out earlier
crossings, including x<.5. At equality both choices work. ∎

Finite k can differ substantially. Exact optimal integer caps for this
example from [retry_cost.py](retry_cost.py) follow. It stops the search
once (b−k+1) times between-task variance alone exceeds the best loss.

| k \ x | .20 | .35 | .50 | .55 | .70 | .80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 6 | 7 | 7 | 8 | 9 | 11 |
| 16 | 17 | 17 | 25 | 27 | 33 | 39 |
| 64 | 65 | 65 | 94 | 102 | 128 | 153 |

All optimality statements here keep the same universal, symmetric
minimum-variance rule for each cap. A known easy class, a learned
baseline using external information, or an estimator trading some of
that variance for fewer draws is outside this comparison.

## 4 · Measuring a whole curve with one panel

Draw B attempts per task once. Condition on these B pairs. For size b
average over all subsets and orders. The number j of hits is
hypergeometric given full hits M. Let d be the difference of full group
means and v,w their sample variance traces (denominators M−1,B−M−1,
zero for singletons). Given j with nonzero credit the second moment is

    c_j² [‖d‖² + (1/j−1/M)v + (1/(b−j)−1/(B−M))w].

This uses two independent samples without replacement. The mean is
the full-panel G by the subset identity. Use Section 1 for mean
attempts conditional on j. The number of observed hits is min(j,b−k+1).
Multiply observed hits and misses by the respective full-group mean
prices to price variable work. The stop depends only on hit positions.

With t iid tasks, let Cᵢ be the order-averaged cost, Zᵢ the conditional
second moment and Gᵢ the full-panel credit. Average
Cᵢ (Zⱼ − Gⱼ·Gₗ) over **distinct** i,j,l for an unbiased estimate of
the product of cost and variance. [retry_grid.py](retry_grid.py) uses
sums excluding i. Minimizing this estimate can introduce selection bias.

## 5 · Public solver check, key 9195

[retry_check.py](retry_check.py), [raw curves](retry-cost-9195.json).
One Qwen-independent fixed solver (3 times the next-drop count), k=16,
9 wires, 1,536 new tasks per row, B=48, 294,912 attempts. The lengths
were chosen after development on key 920811. Independent scalar gate
replay checked every outcome. Score vectors use the smooth softmax
model of Gumbel sampling with fixed support. A test checks the analytic
derivative against fixed-path central differences. This is a model of
the sampling law, not a derivative of finite precision PRNG output.

| gates | pass@1 | mean draws at 17 | 24 / 17 | 48 / 17 | lowest on grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| 22 | 88.44% | 2.47 | 1.684 | 2.241 | 17 |
| 38 | 47.08% | 5.51 | 1.403 | 1.219 | 17 |
| 52 | 17.97% | 10.91 | .945 | .617 | 48 |
| 64 | 6.00% | 15.21 | .828 | .607 | 48 |

Ratios compare estimated variance times visited states, counting the
failed decision at a dead end. Lower is better. All 48 were run and
stopping costs reconstructed. There is no wall-time speed claim.
The four paired differences at 24 vs 17 were respectively +41, +2794,
−7281 and −75345 in node units with rough eight-block standard errors
22, 386, 1801 and 1197. The easiest row is noisy. Endpoints of this
grid do not locate an unrestricted optimum. Real task heterogeneity
differs from both analytical examples. This checks the price of a
learning signal, with no claim yet about improvements by a teacher.

## 6 · Independent challenge and a better rule for mixed tasks

The fixed-cap restriction matters in practice. The independent reviewer
proposed trying two pilot draws, stopping on the first miss. After all
pilot hits use k+1 fresh attempts. After a miss use a longer fresh panel.
Pay for every pilot. Conditional on the task and pilot this is still
unbiased. The fresh gradient depends on the pilot only through its cap.

**Theorem 4.** In the example of Section 3, even **one** pilot attains
the limiting optimum over all pilot-based choices of a fresh cap. The
optimal limiting ratio on a miss varies smoothly. The jump disappears.

In fact a free oracle revealing the class and discarding trivial tasks
gives a lower bound. For a randomized cap on hard tasks let C_b be its
conditional cost and let L_b be the conditional second moment minus
x times the squared hard mean. Both are nonnegative. Since the mean
is independent of cap, ignoring the pilot and easy costs leaves

    x² E[C_b] E[L_b] ≥ x² (E √(C_b L_b))² ≥ x² min_b C_b L_b.

This applies even if different pilots have different lengths. In Section
3 units, the hard-only optimum compares A with x (r(a)−x)/a. At a=2/3
the bulk value wins by the Section 2 inequality at λ=1 (replacing e by
e−x on the right after subtracting 1.5x on the left only helps).
The derivative has sign a r′−r+x, strictly increasing from x−1 to e+x.
The minimizer therefore varies smoothly. The ratio and loss bounds at
the endpoints follow as before. One pilot identifies every trivial task.
It sends a hard task to k+1 with probability 1/k. Since the normalized
costs are bounded at the chosen ratio and second moments are bounded,
both the pilot price and these misroutes vanish in the limit. ∎

At the switch in Section 3 this rule takes about 1.8444k attempts on
a miss and saves 27.25% asymptotically. For finite k the pilot price
can outweigh the savings. At k=16 and x=.50, the exact best caps after
a miss are 30 and 32 with one and two pilots. Loss falls by 16.3% and
19.8% vs the best common cap. At x=.80 one pilot **increases** loss by
10.1%. These figures include the pilot price and use exact fractions
in [pilot](retry_cost.py). No optimality over procedures reusing the
pilot for gradient estimation is claimed. The uncentered first-hit
score can also be cheaper here.

[Same-draw sensitivity](retry_pilot.py) · [curves](retry-pilot-9195.json).
Price each state and each option's lookahead by one pivot scan. Compare
to the best common cap on 17–48. Hold the cap on a miss fixed at 46,
the largest compatible with both pilots. All 32 score coordinates count.
These choices and checks follow review on the old data.

| gates | cap 46 without pilot | one pilot | two pilots |
| --- | ---: | ---: | ---: |
| 22 | 2.203 | .828 | .777 |
| 38 | 1.254 | 1.272 | 1.112 |
| 52 | 1.017 | 1.434 | 1.086 |
| 64 | 1.012 | 1.237 | 1.052 |

Only the easiest length benefited. The conclusion is the same for
the four active coordinates or the directional derivative along the
initial rule, even optimizing each pilot cap on this grid. The price
still omits other instructions. The three projections need not give
the same answer on other policies. For each pilot pattern condition on
its numbers of hits and misses, then draw the count in the fresh panel
from the remaining population. Conditional on those counts, each group
in the fresh panel is marginally a uniform subset of its **original**
group. Thus Section 4's finite population corrections are unchanged.
Symmetrizing over the B samples gives the same G for the mean by
Theorem 1. Regression tests check all orders on small panels.
