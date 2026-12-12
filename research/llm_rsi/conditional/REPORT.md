# Cycle 15 · The better update depends on the initial lead and the retry budget

[Registration](CYCLE15.md) · [phase boundary](BOUNDARY.md) ·
[credit design](DESIGN.md) · [forecasts](FORECAST.md) ·
[audit](REVIEW.md) · [all outcomes](results/summary.json)

**Promotion failed.** Down passed 39 of 125 paired Holm tests.
It increased sampled pass@64 from .02911 to .18355 and beat
every unprivileged frozen search on that metric. Full supervision
reached .93642 at the same dense model budget with more labels.
The frozen proposer with learned updates reached .19073.

On each fixed list with fixed grades, Down, Up and Symmetric
have the same conditional mean and covariance of score changes.
Down allows rare large negative moves. Up reflects that law.
The resulting distributions differ, including their third
moments. Future proposal lists respond to those differences.
This experiment does not isolate the third moment from every
other higher moment.

## What grew over six visits

| Visit | pass@1 | pass@4 | pass@16 | pass@64 | Analytic @64 | Covered | Strict |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00326 | .00755 | .01479 | .02911 | .03135 | 21 | – |
| 1 | .00318 | .01092 | .03141 | .07969 | .08216 | 59 | 3 |
| 2 | .00402 | .01446 | .04281 | .10008 | .10224 | 78 | 2 |
| 3 | .00779 | .02419 | .05819 | .11641 | .12075 | 104 | 0 |
| 4 | .01009 | .03078 | .07148 | .13506 | .13536 | 114 | 0 |
| 5 | .01474 | .04054 | .08523 | .15543 | .15312 | 125 | 0 |
| 6 | .02395 | .05594 | .10967 | .18355 | .18114 | 157 | 0 |

The four estimates use 128 independent decisions per seed and
prompt. Analytic success integrates the saved probabilities
on the valid semantic path. Coverage requires at least a .5
chance of success in 64 independent draws. Strict counts
[covered pairs that defeat the previous ranking](../diagnostics/c15.json)
even with a favorable order-preserving recalibration. Every
softmax path here has positive mass. This is a finite-budget
test of capability.

* Only three of 30 adjacent tests cleared the family correction.
  They were pass@64 and coverage on the first update and
  pass@1 on the sixth. The monotone rise of the pooled
  pass@64 estimates hides the weak paired evidence.
* There were 244 covered pairs at some point out of 1,008.
  Sixteen of the original 21 were absent at the end.
  The last update gained 49 and lost 17. None of the last
  four updates had a strict adjacent crossing. Of the five
  distinct strict crossings, one stayed covered to the end.
  The test against the original ranking still certified
  32 of the 425 eligible pairs at visit six.
* Lengths 6, 8 and 10 gave final sampled pass@64 of .33586,
  .13730 and .07750. Full supervision gave .97044, .93561
  and .90319. Each length contributes 21 prompts per seed.

## Matched controls

| Endpoint | pass@1 | pass@64 | Analytic @64 | Coverage |
|---|---:|---:|---:|---:|
| Down | .02395 | .18355 | .18114 | .15575 |
| Up | .01087 | .19367 | .19583 | .17857 |
| Symmetric | .02320 | .19879 | .19457 | .17758 |
| Switch | .02521 | .17802 | .18074 | .15972 |
| Unit | .00576 | .12558 | .13017 | .10317 |
| Quota | .01314 | .17926 | .17525 | .15179 |
| Down 90 | .14473 | .68274 | .67876 | .67262 |
| Up 90 | .19378 | .74115 | .74831 | .74802 |
| Switch 90 | .20973 | .72607 | .72597 | .72718 |
| Unit 90 | .16546 | .81660 | .81384 | .82044 |
| Static | .00645 | .12203 | .12270 | .09623 |
| Frozen proposer | .01743 | .19073 | .18953 | .17163 |
| Gradient only | .03833 | .18808 | .17886 | .15575 |
| Anchor supervision | .00617 | .01660 | .01489 | .01190 |
| Full supervision | .86931 | .93642 | .93655 | .93452 |
| Frozen fallback search | .00927 | .07417 | .07699 | .07044 |
| Frozen copy-25 search | .00932 | .07379 | .07731 | .07143 |
| Frozen ranked search | .00277 | .02753 | .02790 | .01885 |
| Frozen cap search | .00536 | .04942 | .04943 | .03671 |
| Frozen short search | .00938 | .07563 | .07757 | .07143 |
| Privileged public training | .64568 | .83040 | .83232 | .82738 |
| Privileged frozen search | .00977 | .07800 | .07993 | .07341 |

Thirty-six of 95 endpoint comparisons passed. Against Up,
Down won sampled pass@1 on 15 of 16 seeds (adjusted
p=.025162). It won pass@64 on seven. Against full
supervision it won none of the five metrics on any seed.
The privileged public verifier grades only the first
decision. The privileged search selector can recognize
a valid whole program. Both are diagnostics.

The [registered transfers](CYCLE15.md) used analytic success.
With the favored extrapolation ahead by 180 score units,
Down gained .012492 on pass@1 over Up in the mean, with
14 positive paired differences. With a 90-unit lead, Up
gained .049409 over Down with 12 positives. Both cleared
their targets. The competing loss forecast **failed**.
At 180, Up led on pass@64 by .014682 on average with nine
positives, short of .03 and ten. The loss forecast was
advisory. It could not count as evidence for promotion.

## Where the two rules exchange places

These are retrospective calculations on the retired sample.
The [integer certificate](../diagnostics/crossings15.json)
uses the exact real complements of the archived binary64
path masses. At lead 180, Down gives higher mean analytic
success for one through 29 attempts. Up wins from 30 through
2,788,994,555. Down wins again from 2,788,994,556 onward.
At [lead 90](../diagnostics/crossings15_lead90.json),
Up wins at **every positive integer budget**. The
[enclosures](../diagnostics/INTEGER_RETRIES.md) handle the
infinite tail by sorted prefix sums. Beyond 128 attempts
these are extrapolations of the fitted distributions.

The partitions survive opposed relative perturbations of
$2^{-42}$ in every mass at [180](../diagnostics/sensitivity15.json)
and [90](../diagnostics/sensitivity15_lead90.json).
Omitting any one seed moves the first switch at 180 into the
range 23 to 39 attempts, with Up still ahead at 64. At the
second switch either neighboring budget splits eight to
eight across the 16 single-seed omissions. These
checks do not cover other ladders or training randomness.
Down had 845 path masses below .01 versus 822 for Up.
The [position decomposition](../diagnostics/paths15.json)
attributes .13770 of Down's .14980 analytic pass@64 gain over
warm to later positions, averaging both replacement orders.
Against Up the first position contributed −.01627 and the
rest +.00159. These are arithmetic decompositions of the
saved paths, with no claim of causal mediation.

## Public evidence and adverse tails

All 88 public predictions were within their simultaneous
bounds. The largest absolute error was .05270 rounded up.
The tolerances are wide, about .15 at 272 pairs and .145 at
288 pairs. The table pools the 560 public seed–row pairs
where the additive extrapolation was wrong. Lead measures
how often the truth passed the original favorite. Tail
counts correct masses below .01. Hit is the mean chance of
a correct **first** decision within 64 attempts.

| Arm | Mean mass | Lead | Tail | Hit |
|---|---:|---:|---:|---:|
| Down | .17865 | .17857 | .45357 | .67435 |
| Up | .10620 | 0 | .15000 | .80924 |
| Symmetric | .14512 | .15179 | .24286 | .77373 |
| Switch | .17843 | .21429 | .46250 | .66692 |
| Unit | .04151 | 0 | 0 | .92000 |
| Quota | .10521 | .06250 | .12857 | .81140 |
| Static | .06767 | .04464 | .15536 | .75348 |
| Down 90 | .49977 | .52321 | 0 | .99957 |
| Up 90 | .61062 | .70893 | .01964 | .98001 |

All six public directional predictions held, including two
adverse ones. Down at 180 improved the mean mass by .07245,
but raised the sub-one-percent fraction by .30357 and lost
.13489 on first-decision hit probability against Up.
At visit six, Down obtained a passing body target in .999375
of the public groups. Only .30839 of those targets were
correct. That acceptance rate is weak evidence of learning.

The 42 conditional histograms passed. Of 120,253 designated
warm errors, the size-16 panels gave third moments −443.139,
9.197 and 444.845 for Down, Symmetric and Up against
−448, 0 and 448. The largest cell penalty was 5.86865
rounded up against 12.53249. The extra 18,602,387 grade
decisions never selected a program.

## Selection and retention

Width-64 whole-program selection pools 2,016 groups per
visit. False pass and false rejection rates condition on
selected invalid and selected valid programs respectively.

| Visit | False passes | False rejects | FP rate | FN rate | Acceptance minus accuracy |
|---:|---:|---:|---:|---:|---:|
| 1 | 184 | 0 | .09834 | 0 | .09127 |
| 2 | 177 | 0 | .09646 | 0 | .08780 |
| 3 | 175 | 1 | .09711 | .00467 | .08631 |
| 4 | 176 | 0 | .09989 | 0 | .08730 |
| 5 | 171 | 0 | .09942 | 0 | .08482 |
| 6 | 175 | 0 | .10435 | 0 | .08681 |

The expected gap met its .10 requirement in all 112
seed–checkpoint checks, peaking at .013074 for width 8
and .099888 for width 64 rounded up. At width 64 the
observed absolute gaps exceeded .10 on 33 checks and
reached .14286. The width-8 maximum was .02183.

The minimum defined ratios were .94315 for activation rank,
.99150 for weight rank, .93267 for aliases, .88256 for
collisions, .94828 for entropy and 1 for valid uniqueness.
Seed 1408 produced no valid program in its 8,064 designated
warm draws. All seven uniqueness ratios for this seed are
undefined. This veto stands. Conditional on the saved warm
distributions, the [probability of at least one such seed](../diagnostics/resolution15.json)
was .92827. Missing evidence can fail this gate even when
the other retention diagnostics look healthy.

## Evidence

The [two training replicas](results/training.json) matched
over 4,688 files. The [freeze](results/freeze.json) preceded
the [opening](access.jsonl). Scoring matched across both
replicas and 3,104 journaled batches. The [receipt](results/receipt.json)
binds 2,416 files. Verification recounted 2,128 cells and
2,440,488,960 vote bits. The eight calibration and 8,512
sampling checks passed. Each training update or deployment
increment used 22,140,518,400 nominal dense model operations.
See [the audit](REVIEW.md) for non-model work and assumptions.

A separate GPT 6.3 Astra review reproduced all 2,000 paired
differences including 28 ties, the Holm decisions, pressure
histograms, 88 public predictions, outcomes, budget totals
and 7,104 file hashes. A second reviewer checked the retry
partitions with an independent integrated-tail calculation
on 64 hashed mass arrays. Neither used the interpreter.
The saved evidence cannot exclude out-of-band access.

The local evidence is under `conditional/artifacts/c15/{training,scored}`.
The experiment tests six visits on one frozen ladder. It
cannot establish an infinite-horizon monopoly theorem or
sustained general capability expansion.
