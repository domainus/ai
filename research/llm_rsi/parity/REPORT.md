# Cycle 14 · The effect of private grade weights depends on the starting lead

[Registration](CYCLE14.md) · [boundary](BOUNDARY.md) · [forecast](FORECAST.md) · [audit](REVIEW.md) · [results](results/summary.json)

**Promotion failed.** Quota passed 61 of 120 Holm comparisons.
At a 120-point starting lead for the favored answer, quota
beat unit weights on sampled pass@1 on 15 of 16 seeds
(adjusted p=.018417). Their sampled pass@64 estimates almost
coincided at .50015 and .50108. Full supervision reached
.94082 with the same dense model work and more labeled data.

The learner selects 22 of 176 or 23 of 184 individual grades
per public row uniformly after grading. Each selected sign
counts eight times in the first-residue update. At a fixed
proposal list with fixed grades, this preserves the expected
score of every residue. It changes the spread of the updates.
The effect on a softmax probability can go either way.

## Frozen ladder

| Visit | pass@1 | pass@4 | pass@16 | pass@64 | Covered | Added | Lost | Strict vs previous |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00660 | .01202 | .01806 | .02896 | 22 | – | – | – |
| 1 | .00770 | .02586 | .07129 | .15800 | 119 | 116 | 19 | 27 |
| 2 | .01631 | .04363 | .09938 | .19819 | 177 | 90 | 32 | 3 |
| 3 | .02390 | .06025 | .13603 | .26135 | 232 | 99 | 44 | 2 |
| 4 | .03650 | .09009 | .19105 | .33736 | 316 | 115 | 31 | 0 |
| 5 | .05166 | .12652 | .24730 | .39354 | 391 | 120 | 45 | 2 |
| 6 | .08860 | .19886 | .34568 | .50015 | 487 | 136 | 40 | 2 |

The four pass columns average unbiased estimates from 128
ordinary draws per seed and prompt. There are 16 paired seeds
and 63 shared prompts. Coverage counts pairs with analytic
probability at least .5 of success in 64 draws. The last
column uses the [previous ordering](../diagnostics/c14.json)
to rule out even favorable order-preserving changes on those
pairs. At finite logits every program has positive probability.

* Twenty-one of 30 adjacent comparisons passed. Sampled
  pass@64 failed to clear the correction at visits 2 and 5.
  Coverage passed only at visit 1. At the last step 136 pairs
  entered and 40 left the covered set. Seven previously
  covered warm pairs were missing at the end.
* Of 417 pairs eligible to cross the warm ordering bound,
  148 cleared it at the end. There were 35 distinct strict
  crossings relative to the immediately preceding checkpoint.
  Visit 4 added 115 covered pairs with zero such certificates.
  The test is sufficient and does not classify every change.
* Final sampled pass@64 at lengths 6, 8 and 10 was .68633,
  .51415 and .29998. Gains were weakest on the longest rung.

## Matched controls

| Endpoint | pass@1 | pass@64 | Analytic pass@64 | Coverage |
|---|---:|---:|---:|---:|
| Quota | .08860 | .50015 | .49387 | .48313 |
| Unit | .05407 | .50108 | .50747 | .50099 |
| Slate | .06948 | .48122 | .48363 | .47421 |
| Shuffle | .06720 | .44894 | .44837 | .44444 |
| Independent | .08922 | .47877 | .47404 | .46429 |
| Quota 75 | .23877 | .80435 | .80225 | .80456 |
| Unit 75 | .30728 | .87318 | .87226 | .86806 |
| IID grades | .05616 | .50256 | .50398 | .49008 |
| IID quota | .08298 | .48697 | .48370 | .47619 |
| Static | .04508 | .38922 | .39040 | .36607 |
| Frozen proposer | .05008 | .32285 | .32530 | .29762 |
| Gradient only | .08278 | .22380 | .22675 | .20040 |
| Anchor supervision | .01755 | .02369 | .02368 | .02282 |
| Full supervision | .87453 | .94082 | .94203 | .94147 |
| Frozen fallback search | .01400 | .06742 | .07259 | .06548 |
| Frozen copy-25 search | .01401 | .06761 | .07289 | .06548 |
| Frozen rank search | .00569 | .03121 | .02884 | .01786 |
| Frozen cap search | .00931 | .04424 | .04748 | .03472 |
| Frozen short search | .01411 | .06809 | .07314 | .06647 |
| Privileged public training | .66846 | .84201 | .84019 | .83631 |
| Privileged frozen search | .01442 | .06970 | .07535 | .07143 |

Forty of 90 endpoint contrasts passed. Quota beat every
unprivileged search control on all five measures, static on
the four sampled passes, and the frozen proposer on pass@64
and coverage. It won none against full supervision or either
75-point arm. The perfect grader supplies the public first
action only. The remainder of the program is still learned.

Both prespecified positive analytic transfers passed. Quota
minus unit at lead 120 gained .03360 on pass@1 in the mean,
with 15 positive seeds. At 75 the direction reversed.
Unit minus quota gained .07025 with 14 positive seeds. The
competing prediction of a high-budget loss **failed**. Unit
minus quota gained .01360 in mean analytic pass@64 but had
only 8 positive seeds against a requirement of 10.

Retrospectively, the [integer comparison](../diagnostics/INTEGER_RETRIES.md)
puts the first change in the pooled analytic ranking between
46 and 47 draws. Two further changes occur beyond 44 million
draws. These are statements about the saved binary64 tables.
Omitting one of the seeds can change the ranking at 64.
There were 515 sub-one-percent valid masses for quota versus
494 for unit. The [position decomposition](../diagnostics/paths14.json)
attributes .40836 of the .46214 analytic gain over warm,
.08746 of .10347 over static, and −.00665 of −.01360
against unit to later positions, averaging the two orders
of factor replacement. This is a descriptive identity.

## Public predictions and fixed-error checks

All 40 first-position forecast comparisons passed. The largest
absolute deviation was .03992 for the lead frequency under
shuffle at batch 184. The pooled advantages below use the 560
public rows on which the original extrapolation was wrong.
Every registered margin passed.

| Comparison | Correct first mass | Strict lead frequency |
|---|---:|---:|
| Quota − unit | +.09404 | +.32321 |
| Unit 75 − quota 75 | +.12264 | +.26964 |
| Quota − slate | +.04423 | +.12500 |

Across all public rows the mean correct first probability
changed from .13972 warm to .12500 at initialization.
The average total variation distance was .79550 for lead
120 and .78592 for lead 75. These are large interventions.
In the last quota update a first action passed on .99972 of
slates but the fraction with a correct passing target was
only .44882. Precision among admitted targets was .44894.

All 84 fixed-error histograms passed. The maximum binomial
deviance in the registered units was 5.97632 rounded up
versus a limit of 13.22564. There were 119,140 designated
warm errors. For panels of 16 copies the unit, slate and
row-shared weighted sums were identically zero. Shuffle
produced a mean square of 58.611 against 896/15, independent
weights 111.813 against 112, and quota 119.489 against
1792/15. At 15 copies unit gave 1, slate 7.979 against 8
and quota 112.754 against 1688/15. The 18,462,360 extra
grade decisions test conditional laws on designated errors.
They have no role in selecting training targets or answers.

## Selection and diversity

The width-64 counts condition on the selected whole program.
Each visit pools 2,016 groups. Rates divide false passes by
all selected invalid programs and false rejections by all
selected valid programs.

| Visit | False pass | False reject | FP rate | FN rate | Acceptance minus accuracy |
|---:|---:|---:|---:|---:|---:|
| 1 | 178 | 1 | .10349 | .00338 | .08780 |
| 2 | 173 | 2 | .10523 | .00538 | .08482 |
| 3 | 166 | 2 | .10850 | .00412 | .08135 |
| 4 | 151 | 1 | .10903 | .00158 | .07440 |
| 5 | 149 | 1 | .11797 | .00133 | .07341 |
| 6 | 119 | 0 | .11195 | 0 | .05903 |

Including the warm checkpoint, the expected selected gap was
at most .013061 for width 8 and .099639 for width 64. Both
met the registered .10 limit. Realized absolute gaps exceeded
.10 in 26 of 112 width-64 checks, with maximum .15873.
At width 8 the maximum was .02083.

The smallest defined retention ratios were .92388 for
activation rank, .98827 for weight rank, .93783 for
conditional aliases, .88932 for collisions, 1 for entropy
and 1 for valid uniqueness. Seed 1301 produced no valid warm
program in the designated sample. Its seven uniqueness
ratios are undefined and fail. Conditional on the saved warm
masses the probability of at least one such empty block was
.77791. This gate can reject a trial for lack of information.

## Reproduction and limits

The [training replicas](results/training.json) matched over
4,400 files. The [freeze](results/freeze.json) preceded the
[opening](access.jsonl). Scoring replicas matched across
2,912 logged batches and the [receipt](results/receipt.json)
binds 2,320 files. Verification recounted 2,032 cells and
2,289,530,880 vote bits. Eight calibration checks and 8,128
sampling checks passed.

A separate GPT 6.3 Astra reviewer checked all 6,720 hashes,
budgets, journal bindings, Holm decisions, public predictions,
copy panels, analytic transfers and 112 guard records from
saved evidence. Another independently checked the integer
retry comparisons. Neither queried the interpreter. Full
local evidence is under `parity/artifacts/c14/{training,scored}`.

The minimax timing theorem concerns an idealized continued
first-residue recursion. The trial tests its finite predictions
on one family and one frozen ladder. It cannot establish
eventual monopoly or sustained general capability expansion.
