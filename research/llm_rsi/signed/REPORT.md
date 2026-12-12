# Cycle 12 · Signed credit brought gains and a reversal at nine tries

[Plan](CYCLE12.md) · [competition law](MONOPOLY.md) · [finite predictions](FINITE.md) · [audit protocol](REVIEW.md) · [results](results/summary.json)

**Negative for sustained RSI.** Crediting every pass and rejection
raised mean sampled pass@64 from .03545 to .89154. It beat all
five ordinary frozen search rules across the five endpoint
measures. The signed learner failed all five comparisons against
full supervision and against concentrating credit on the first
passing proposal. Only 24 of the 30 tests of successive gains
passed. No five consecutive visits met the complete growth rule.

## A reversal within the ordinary retry range

Two controls used the same noisy grader, the same 260 labeled
anchors and the same amount of dense model computation. The
signed learner sampled from its updated student on each new
visit. The uniform proposer kept drawing the first action
uniformly even as its student changed. Both recorded +1 for
each pass and −1 for each rejection. The endpoint comparison
uses the fitted students.

After six visits, signed credit with recursive proposals beat
uniform proposals on analytic whole-program pass@1 by .28455.
All 16 seed differences were positive. But signed credit lost on
analytic pass@64 by .06062. The registered sampled pass@64
comparison also went against signed credit, with only 4/16 wins.

The [retired probability arrays](../diagnostics/resolution12.json)
show where the mean advantage changes sign. For each of 1,008
seed–prompt pairs with valid path probability p, average
1−(1−p)^k. The signed advantage was +.000673088 at k=8 and
−.011607741 at k=9. For the saved dyadic probabilities this
is the **only switch over positive integer budgets**. Sort
the two vectors of miss probabilities from largest to smallest.
Uniform minus signed has 246 negative differences and then 762
positive ones. Dividing the sum of oriented power differences
by k and the appropriate separator raised to k−1 makes it
strictly decreasing by the [single-crossing proof](../diagnostics/RETRIES.md).
The two [integer enclosures](../diagnostics/retries.py) therefore
settle all budgets, conditional on those stored masses.

Signed credit won first-try probability in 744 pairs. Its worst
tail was heavier, with 120 pairs below 1% success versus 49 for
the uniform proposer. The fifth percentiles were .001307 and
.011391. In a [decomposition of the pass@64 gap](../diagnostics/paths12.json),
replacing the first position contributed +.00372 on average and
replacing the later conditional probabilities contributed −.06433.
This averages both replacement orders on the valid path. The
same offsets are used again in later positions. The decomposition
is descriptive and cannot identify a causal mediator. The budget
switch is exploratory on this retired ladder. It does not give
a confidence statement about new tasks.

## What changed between visits

| Visit | pass@1 | pass@4 | pass@16 | pass@64 | Covered | Added | Lost | Strict vs previous |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00758 | .01486 | .02296 | .03545 | 25 | – | – | – |
| 1 | .00781 | .02906 | .09289 | .22223 | 198 | 183 | 10 | 8 |
| 2 | .02090 | .07470 | .21102 | .40900 | 392 | 218 | 24 | 10 |
| 3 | .06301 | .19655 | .41995 | .62513 | 641 | 292 | 43 | 7 |
| 4 | .19827 | .45921 | .66012 | .77182 | 776 | 194 | 59 | 2 |
| 5 | .40113 | .64265 | .74562 | .81777 | 818 | 120 | 78 | 0 |
| 6 | .56202 | .74901 | .83012 | .89154 | 886 | 109 | 41 | 0 |

Covered means at least 50% analytic probability of success within
64 attempts. A strict crossing also requires that even the
optimistic token-order-preserving upper bound at the previous
visit fell below 50%, with the registered margins. These counts
concern seed–prompt pairs. The [adjacent diagnostic](../diagnostics/c12.json)
found 27 distinct strict crossings, 15 retained at every
subsequent checkpoint. Neither of the last two visits added
a strict crossing. Relative to the warm model the final count
was 371 of 437 eligible pairs, with 16 to 32 discoveries per seed.
All 25 initially covered pairs were covered at the end.

The first update missed pass@1 and pass@4. The fifth missed
pass@64 and coverage with 11/16 positive pairs on each. The
sixth missed pass@4 and coverage with 14/16 each and adjusted
p=.07317. Of 110 paired one-sided sign tests with ties as
nonwins and a single Holm correction, 75 passed, including
51/80 at the endpoint. Nineteen failed tests had a positive
mean difference and 16 a negative one. The sampling units for
training comparisons were the 16 paired seeds, conditional on
the same 63 prompts.

## Matched endpoints

| Endpoint | pass@1 | pass@64 | Analytic pass@64 | Coverage |
|---|---:|---:|---:|---:|
| Signed | .56202 | .89154 | .88596 | .87897 |
| Unshifted | .44489 | .86525 | .86478 | .86111 |
| Threshold | .56019 | .89650 | .89855 | .90377 |
| Adaptive | .48596 | .78296 | .78194 | .77282 |
| Neutral | .03663 | .52680 | .52893 | .52183 |
| Pass only | .37529 | .79248 | .78783 | .77778 |
| Winner | .81998 | .99480 | .99518 | .99603 |
| Uniform proposer | .27793 | .94587 | .94658 | .95040 |
| Frozen proposer | .04773 | .46104 | .46014 | .45933 |
| Gradient only | .27407 | .68696 | .68948 | .67560 |
| Anchor supervision | .00463 | .01160 | .01278 | .00893 |
| Full supervision | .85063 | .93674 | .93613 | .93651 |
| Frozen fallback search | .01756 | .07478 | .07306 | .06845 |
| Frozen copy-25 search | .01777 | .07457 | .07334 | .06845 |
| Privileged public training | .62928 | .87016 | .86839 | .87103 |
| Privileged frozen search | .01824 | .07613 | .07560 | .06944 |

The other ordinary frozen searches reached .03115 (rank),
.04825 (cap) and .07333 (five-call) on sampled pass@64.
Against full supervision the signed learner won pass@1 on
zero seeds and pass@64 on six. Against winner-only credit it
won on zero and one. Winner-only gives eight points to the
first passing proposal on each slate with any pass. This
changes the effective step size and all subsequent data.
Its result cannot isolate an effect of suppressing rejections.
It was a control, ineligible for promotion as the candidate.

The three extra analytic forecasts passed. Along with the
pass@1 gain over uniform, pass@1 rose by .18575 over pass-only
credit (15 positive seeds) and pass@64 rose by .42582 over
the frozen proposer (16). Mean sampled pass@64 for lengths
6, 8 and 10 was .92432, .90156 and .84874. The corresponding
values for full supervision were .96499, .95070 and .89452.
No rung regressed relative to the warm checkpoint.

## Predictions on the public scores

The [finite certificate](bound.json) bounded the joint probability
of any signed margin miss by .004783 rounded up. Each row
below compares the required true-minus-largest-wrong score
gap with the minimum across 320 inputs of that size per visit.

| Proposals per input | Source | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---|---:|---:|---:|---:|---:|---:|
| 176 | Required | 3 | 19 | 44 | 78 | 121 | 181 |
| 176 | Observed | 11 | 41 | 82 | 142 | 214 | 324 |
| 184 | Required | 4 | 21 | 48 | 84 | 132 | 199 |
| 184 | Observed | 16 | 44 | 91 | 160 | 251 | 369 |

All 3,840 comparisons passed. Mean true public proposal mass
reached .992113 for signed versus .762089 for uniform proposals.
The maximum signed body fitting discrepancy was below 5.12×10⁻⁸.
The selector taught 82,770 of 86,400 slates in this arm.
Its precision on taught actions at visit six was .99257.
At that visit a wrong answer strictly led the public scores in
19/640 unshifted and 18/640 adaptive cases. Neither signed nor
threshold had one. A finite lead is not a monopoly limit.

## Verification and diversity

The auxiliary one-vote judge was applied to exactly the same
saved whole programs at five presentation settings. All 35
registered conditional false-pass tests passed. The largest
binomial KL statistic was 1.56410 rounded up versus 8.85367.
The warm rates at 2/7 and 4/7 were 71,061/120,051 and
48,528/120,051, straddling one half. The absolute acceptance
minus validity gaps after selecting among 64 proposals remained
large. Each column is a mean over the fixed ladder and seeds.

| Visit | No shift, expected | Observed | Full shift, expected | Observed |
|---:|---:|---:|---:|---:|
| 0 | .99120 | .99405 | .98367 | .98859 |
| 1 | .98066 | .98313 | .95622 | .96280 |
| 2 | .94910 | .95486 | .89367 | .90079 |
| 3 | .85474 | .86359 | .75745 | .76290 |
| 4 | .66064 | .65179 | .52704 | .52877 |
| 5 | .47130 | .45883 | .37017 | .37004 |
| 6 | .33245 | .33730 | .26141 | .25794 |

Ordinary deployment used the 195-vote fallback verifier. Its
maximum expected absolute gaps were .013067 and .099750 at
widths 8 and 64, passing the .10 limit. The empirical gaps
exceeded .10 in zero and 15 of 112 cells respectively, with a
maximum of .18254. All eight calibration and 7,360 sampling
tests passed. The largest sampling statistic was 7.95940
rounded up versus 14.20213.

The diversity gate failed on 14 undefined ratios. Seeds 1113
and 1115 each had zero valid samples in the prescribed warm block,
so valid unique fraction divided by its baseline was undefined
throughout the seven visits. The frozen search pool contained
one and six valid samples respectively. It cannot substitute
for the prescribed block. The smallest defined retention ratios
for activation rank, weight rank, alias diversity, collision
fraction and entropy were .94927, .98878, .93382, .87917 and
.77304. There is no measured breach among defined ratios.

In a [post hoc resolution check](../diagnostics/resolution12.json),
conditional on each warm checkpoint and independent sampling,
the chance of no success is the product of (1−p)¹²⁸ over
its 63 prompts. Summing these probabilities gives an expected
1.56013 seeds with undefined baselines. Under independence
between seeds the chance of at least one is .88834. The two
affected seeds had individual probabilities .57944 and .33246.
This helps explain the failed measurement. It does not change
any test or resolve the failed endpoint comparisons.

## Evidence and scope

The [training receipt](results/training.json) and [lock](results/freeze.json)
preceded the [single recorded opening](access.jsonl) at
`d9aac48`. Both training and evaluation replicas matched.
The [retirement receipt](results/receipt.json) binds 2,016
evaluation files and 2,528 logged checkpoint batches. Training
binds 3,824 files. Each endpoint used 154,983,628,800 nominal
dense Transformer operations beyond warm-up, six updates plus
deployment or seven frozen proposals. A projected step used
7,200 ten-token proposals, 260 anchors, and, on noisy arms,
7,200 each of shift, activation and grade draws. Full supervision
used 14,560 labels per step. A scoring replica used 4,515,840
auxiliary grade decisions and 28,078,847,741,952 extra diagnostic
dense operations. Summed primary worker times were 71.10 seconds
for signed training, 67.22 for full supervision and 1,946.33 for
all evaluations. These do not include the other evidence work.

An independent GPT 6.3 Astra reviewer reconstructed every
registered sign decision, all four rung or pooled counts per
evaluation row, the numerical guards, training budgets, score
histories, masks, the three extra transfer contrasts and both
integer margin bounds. A second reviewer recomputed the retry
switch by direct rational powers and the zero-success risk
with 80-digit arithmetic. Both used saved results. Neither
queried the interpreter. The retrospective [panel and rank
audit](../diagnostics/panels4to12.json) also matched all archived
voting streams and ranking envelopes. The local journal cannot
establish what a machine administrator did outside the harness.

Run `./run.sh verify` here. From the root run
`python -m research.llm_rsi.diagnostics.adjacent signed signed unshifted`,
`python -m research.llm_rsi.diagnostics.splice signed signed unshifted threshold uniform positive winner frozen full_sft`
and `python -m research.llm_rsi.diagnostics.resolution signed`
with the retained archives. The twelfth ladder is retired.
