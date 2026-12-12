# Cycle 13 · Earlier verification changed which programs survived

[Registration](CYCLE13.md) · [timing law](TIMING.md) · [forecast](FORECAST.md) · [audit](REVIEW.md) · [results](results/summary.json)

**Negative for sustained RSI under the registered gates.**
The candidate improved all four sampled pass measures on each
of five successive updates, from checkpoint 1 through 6. It
lost to the compute-matched fully supervised model and missed
the final coverage test. It also lacked a defined warm
diversity ratio on two seeds. It passed 86 of 110 contrasts.

The most informative comparison is the order of verification.
The early and late arms use the same six shift probabilities,
in reverse order, to reduce a preference for an initially
favored residue. Each makes 691,200 public first-action grade
decisions across 16 seeds. The expected number of shifts is
the same, with 296,132 and 296,074 realized activations. At
the end, early verification produced .89438 sampled pass@64
and late verification .59336. The difference favored early
on all 16 seeds, with Holm-adjusted p=.0016785. The timing
effect depends on the changing proposal distribution.

## What grew

| Visit | pass@1 | pass@4 | pass@16 | pass@64 | Covered | Added | Lost | Strict vs previous |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .01094 | .01609 | .02264 | .03526 | 27 | – | – | – |
| 1 | .00973 | .03103 | .08564 | .20160 | 167 | 154 | 14 | 12 |
| 2 | .02296 | .07040 | .18539 | .35930 | 346 | 196 | 17 | 4 |
| 3 | .05711 | .16309 | .35315 | .54255 | 530 | 218 | 34 | 6 |
| 4 | .13466 | .33919 | .56105 | .69383 | 703 | 217 | 44 | 3 |
| 5 | .31433 | .59224 | .73422 | .81233 | 820 | 156 | 39 | 5 |
| 6 | .54255 | .76432 | .84169 | .89438 | 904 | 125 | 41 | 3 |

These are means of the unbiased estimates on a single hidden
ladder. A covered seed–prompt pair has at least a 50% chance
of success within 64 attempts under the checkpoint's analytic
program law. There are 1,008 pairs, with 16 independently
trained seeds on 63 shared prompts. The last column counts
crossings that the previous token ordering could not have
produced, even under favorable order-preserving changes. See
the [adjacent replay](../diagnostics/c13.json) and
[rank bound](../AMENDMENT.md). This is an operational
definition of expansion. Every finite-logit softmax here
already gives every answer positive probability.

* All 20 pass contrasts from checkpoint 1 through 6 had 16
  wins out of 16. The same holds for coverage through checkpoint
  5 in that window. The full registration includes warm to 1.
  That transition had 10 pass@1 wins with a negative mean change,
  and 14 pass@4 wins. Final coverage had 14 wins and two ties. Both
  14-win tests gave adjusted p=.05017090 against .05.
  Thus 27 of 30 adjacent tests passed. Selecting just the
  last five updates cannot substitute for the full registration.
* There were 33 distinct strict crossings relative to the
  immediate predecessor. Of those, 26 stayed covered through
  the end. Only two seeds contributed strict crossings on the
  last step. Relative to the warm model, 379 pairs crossed
  the ranking bound at the endpoint with at least 13 per seed.
  Final coverage rose by 877, yet 41 pairs lost coverage on
  the last visit and 3 initially covered pairs were absent at
  the end. There was no monotone expansion of the set itself.
* Mean sampled pass@64 at lengths 6, 8 and 10 was respectively
  .94278, .87172 and .86862. Full supervision reached .96113,
  .96156 and .91380. The endpoint deficits extend to every rung.

## Endpoints and predictions

| Endpoint | pass@1 | pass@64 | Analytic pass@64 | Coverage |
|---|---:|---:|---:|---:|
| Early | .54255 | .89438 | .89679 | .89683 |
| Late | .06780 | .59336 | .59448 | .59226 |
| Steady | .25794 | .84025 | .84073 | .84325 |
| No shift | .01464 | .02008 | .01996 | .01687 |
| Full | .59707 | .89828 | .89988 | .90079 |
| Shared | .47721 | .83038 | .83266 | .82639 |
| Moving | .53004 | .80239 | .80966 | .80258 |
| Static | .08033 | .61635 | .62023 | .61409 |
| Frozen proposer | .05004 | .41354 | .41791 | .41171 |
| Gradient only | .22668 | .59688 | .59293 | .57837 |
| Anchor supervision | .00973 | .02404 | .02189 | .02083 |
| Full supervision | .89186 | .94550 | .94704 | .94643 |
| Frozen fallback search | .01787 | .07677 | .07873 | .06944 |
| Frozen copy-25 search | .01766 | .07480 | .07903 | .07044 |
| Frozen short search | .01777 | .07682 | .07928 | .07044 |
| Frozen rank search | .00967 | .03417 | .03397 | .02381 |
| Frozen cap search | .01353 | .05103 | .05303 | .04067 |
| Privileged public training | .61081 | .82137 | .81852 | .81647 |
| Privileged frozen search | .01817 | .07904 | .08155 | .07341 |

The candidate passed 59 of 80 endpoint tests. It won all
five comparisons against every unprivileged frozen search rule,
static, frozen, gradient, late, no shift and anchor supervision.
It won none against full supervision, full shifts or the
shared-shift control. The fully supervised arm used more
public labels, but equal dense model work. Full shifts used a
larger presentation budget. The perfect public grader provides
a privileged comparison for first-position training. Even with
that feedback its fitted body can make later errors.

All three additional paired predictions held on every seed.
The analytic pass@1 gains were .47356 over late and .28378
over steady, against floors .15 and .05. Analytic pass@64
rose by .27656 over static against a floor .10. Retrospectively,
the [saved path masses](../diagnostics/resolution13.json)
also give a positive mean advantage over static for **every**
positive integer retry budget. Every sorted partial sum of
static minus early miss probabilities is positive, with smallest
sum about 5.39×10⁻⁸. Apply the [weak majorization proof](../diagnostics/RETRIES.md)
at power one. This comparison conditions on the stored masses.

Public extrapolation was wrong on 36 of 40 input rows. All
576 seed–row cases ended with the correct score strictly above
that favorite in the early arm. Mean final correct first mass
there was .96219, versus .36285 late and .74323 steady. All
32 numerical forecasts passed, with worst absolute discrepancy
.02624 rounded up. On **all** public inputs, the warm and
tilted laws had mean correct probabilities .11843 and .11812
yet mean total variation .79490. The starting intervention
substantially changed the distribution despite the similar
aggregate accuracy.

The [position decomposition](../diagnostics/paths13.json)
traces the .30231 analytic pass@64 difference between early
and late. Replacing only the first valid-action probabilities
or only those that follow, and averaging both replacement
orders, attributes .03189 to the first and .27042 to the
later positions. Against full supervision, .04972 of the
.05025 deficit also lies after the first decision. This is
an accounting identity on saved path factors. It does not
isolate a causal effect of any individual body parameter.

## Goodhart risk and collapse

Without shifts the public rate of finding a passing first
action went from .97688 to 1. Its rate of finding a **correct**
passing first action fell from .27687 to .10222. Over the same
five updates, whole-program pass@1 rose from .00833 to .01464
while pass@64 fell from .13463 to .02008. The late control
shared the first three visits, then partly recovered. Early
ended with a passing target on every slate and .93778 correct
passing targets per slate.

The following counts condition on the early model's *selected*
program at width 64. Each visit has 2,016 groups of ordinary
held-out draws. The false-positive and false-negative rates
condition on invalid and valid selected programs respectively.
They differ from the proposal rates and from the public
first-action rates.

| Visit | False pass | False reject | FP rate | FN rate | Acceptance minus accuracy |
|---:|---:|---:|---:|---:|---:|
| 1 | 163 | 0 | .09909 | 0 | .08085 |
| 2 | 139 | 1 | .10304 | .00150 | .06845 |
| 3 | 112 | 0 | .11523 | 0 | .05556 |
| 4 | 81 | 0 | .12273 | 0 | .04018 |
| 5 | 47 | 0 | .11692 | 0 | .02331 |
| 6 | 32 | 0 | .13853 | 0 | .01587 |

The largest absolute **expected** selected gap at either
registered width was .099547 rounded up, below .10. In 13 of
112 width-64 seed checkpoints the realized absolute gap
exceeded .10, reaching .13492. None exceeded it at width 8.
The expected-gap gate passed. The fixed-program stress checks
passed all 35 marginal and 28 joint forecasts. Of 118,981
designated warm errors, 63,159 reached a positive score only
in reverse order and 1,203 only in forward order. Their
difference divided by the total is .52072, versus .51965
predicted. Reversing the very same grades always preserves
the final score.

The worst defined retention ratios were .95854 for activation
rank, .98204 for minimum weight rank, .93780 for conditional
alias diversity, .88952 for collision, .76285 for entropy
and 1 for valid uniqueness. Seeds 1201 and 1207 had no valid
warm draw in the designated block. All fourteen uniqueness
ratios with those denominators were undefined and failed.
Conditional on the warm masses, the estimated probability of
one or more empty blocks was .71939. The larger search pool
cannot be substituted for the registered block.

## Receipts and limits

A separate GPT 6.3 Astra reviewer recovered every statistical
decision from saved validity flags, independently reproduced
all 32 public observations and 28 paired cells, and checked
all retained training and scoring file hashes. This review
did not query the interpreter again.

The [two training runs](results/training.json) matched across
3,824 files. The [freeze](results/freeze.json) preceded the
[opening](access.jsonl). Both scoring replicas matched across
2,528 logged batches. The [receipt](results/receipt.json)
binds 2,016 files. Verification recounted 1,840 cells and
1,987,614,720 vote bits. All eight calibration checks and
7,360 sampling checks passed. The [independent continuation
audit](../diagnostics/suffix12to13.json) matched all 68,428,800
saved training suffix tokens. Full public training and
scoring evidence remains locally under
`temporal/artifacts/c13/{training,scored}`.

The theoretical timing test uses an exogenous schedule.
A learned co-evolving verifier with history-dependent bias
does not automatically satisfy it. The six-step schedules
test finite forecasts. The held-out prompt ladder measures
compositional transfer within one generated task family.
