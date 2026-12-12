# Cycle 11 · A better order failed the frontier test

[Design](CYCLE11.md) · [ordering theorem](ORDER.md) · [fold law](FOLD.md) · [predictions](INTERVALS.md) · [audit protocol](REVIEW.md)

**Negative.** Prefix won against block on all five endpoint
tests, including 16/16 paired wins on sampled pass@64. Only two
of the 30 required improvements between visits passed after
multiplicity correction. Both occurred at the first visit.
Training with all H settings first beat prefix in mean pass@64.
That control has the same total counts of H and L but relaxes
the per-position marginal constraint. Full supervision won on
every seed for all five endpoints.

## What survived the prediction test

The verifier applied to each public input selects the first pass
from eight proposals. On each slate either H or L appears once,
the other seven times. Prefix puts the single setting first or
second at random. Block puts it last. H passes every correct and
5/8 of wrong proposals. L passes no correct and 1/4 of wrong
proposals. Order changes the type of the first pass. After the
first weight update, the different training arms need not produce
identical programs.

Here are the final public first-action masses and fractions
retaining at least the initial 1/8. Forecasts average the interval
midpoints for batch sizes 22 and 23. The [locked test](results/summary.json)
used each size separately with 320 inputs per cell.

| Order | Mean predicted | Mean observed | Retained predicted | Retained observed |
|---|---:|---:|---:|---:|
| Prefix | .14837 | .14794 | .62861 | .63281 |
| Block | .09974 | .09734 | .24588 | .24063 |
| Shuffle | .12264 | .12187 | .44285 | .43750 |
| H first | .18687 | .18469 | .81797 | .80469 |
| Mixture .32 | .13106 | .12962 | .50955 | .49531 |

All 20 pretrial comparisons passed. The largest distance to an
interval was .027676 against a simultaneous allowance .113850.
No final observations tied the initial mass. Prefix exceeded
block by .05061 and shuffle by .02608. Block reduced mean correct
mass from .125 to .09734 as expected slate acceptance increased
from .970697 to .971561. This is a reversal in expectation on
the same public rows. At visit six prefix and block accepted
97.118% and 97.139% of actual training slates, respectively.
The correct fractions among their first passes were 16.303%
and 8.722%.

On held-out programs the paired pressure experiment used the
**same** saved candidates, settings and grades at each visit.
No slate changed acceptance. All 42 calibration tests passed.
Of 16,128 final slates, 15,702 had a pass. Prefix improved
correctness over block on 38 slates and lost on seven. The
one-sided fair-coin tail was .000001561 rounded up. The observed
conditional gain share was .84444 versus a prediction of .74057.
Only the final visit had a preregistered significance requirement.
For example the corresponding share at visit one was .60000 on
35 discordances. The lower bound on conditional probability does
not bound a finite observed proportion from below.

At the final checkpoint the analytic mixture threshold on whole
programs was .505572, inside [.40,.51]. At the warm checkpoint
it was .365871. These roots describe a mean **single-update**
drift on a particular panel. They do not estimate the asymptotic
fold of the projected feedback process. The six visits cannot
test infinite-time convergence or the critical logarithmic rate.

## Where the improvement ended

Each of the 16 runs used the same ladder of 63 held-out programs.
The counts below are seed–program pairs, out of 1,008.
Coverage means analytic pass@64 at least one half. Strict
crossings require the previous checkpoint's optimistic
rank-preserving upper bound to be below one half and the new
probability above one half, with the recorded numerical margins.
Adjacent crossings and the path decomposition are supplemental.

| Visit | pass@1 | pass@4 | pass@16 | pass@64 | Covered | Added | Lost | Strict vs previous |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00771 | .01357 | .02127 | .03654 | 27 | – | – | – |
| 1 | .00364 | .01405 | .04933 | .13943 | 90 | 82 | 19 | 2 |
| 2 | .00472 | .01819 | .06385 | .17874 | 127 | 72 | 35 | 0 |
| 3 | .00539 | .02042 | .06875 | .18671 | 147 | 55 | 35 | 1 |
| 4 | .00639 | .02364 | .07626 | .19878 | 162 | 47 | 32 | 0 |
| 5 | .00629 | .02389 | .08079 | .21511 | 175 | 41 | 28 | 1 |
| 6 | .00670 | .02554 | .08708 | .22981 | 188 | 44 | 31 | 0 |

[Four distinct pairs](../diagnostics/c11.json) crossed that strict
adjacent threshold. None stayed covered continuously from its
crossing through the end. Of 448 pairs eligible under the warm
rank bound, 13 passed it at the final checkpoint in nine seeds.
Eleven were exclusive to prefix against block, two were shared
and one other pair passed for block alone. The harder programs
account for a separate failure. At length ten coverage lost six
pairs relative to warm, leaving only one of 336. Sampled
pass@64 was .52744, .13667 and .02531 at lengths 6, 8 and 10.

| Endpoint | pass@1 | pass@64 | Analytic pass@64 | Coverage |
|---|---:|---:|---:|---:|
| Prefix | .00670 | .22981 | .21874 | .18651 |
| Block | .00267 | .11283 | .11085 | .06448 |
| Shuffle | .00499 | .16485 | .15750 | .11409 |
| H first | .01190 | .29784 | .29825 | .27381 |
| Mixture .32 | .00536 | .18916 | .18074 | .14286 |
| Adaptive | .00489 | .17324 | .16966 | .13294 |
| Frozen proposer | .00873 | .12595 | .12415 | .09722 |
| Gradient only | .00636 | .11847 | .12079 | .09821 |
| Anchor supervision | .00802 | .01275 | .01402 | .01290 |
| Full supervision | .81062 | .89288 | .89148 | .88889 |
| Frozen fallback search | .01588 | .08814 | .09208 | .08730 |
| Frozen copy-25 search | .01586 | .08649 | .09244 | .08730 |
| Privileged public training | .25968 | .64377 | .64364 | .63988 |
| Privileged frozen search | .01634 | .09134 | .09538 | .08829 |

The prespecified analytic pass@64 differences were +.10789 vs
block (16 positive seeds) and +.06124 vs shuffle (14). Both
cleared their margins. The sampled comparison against shuffle
failed Holm correction (adjusted p=.15469). The endpoint beat
frozen fallback search on sampled pass@64 and coverage but won
on pass@1 in only five seeds. Of 100 Holm tests 26 passed,
including 24/70 endpoints.

A [path decomposition](../diagnostics/paths11.json) replaced
first and later conditional masses on valid histories in each
possible order. Averaging their contributions assigns .02142
of the analytic gain over block to the first position and
.08647 to later positions. Against H first those contributions
were −.01296 and −.06655. The first-position update changes the
contextual offsets as well. These accounting identities do not
identify a causal mediation effect.

## Measurement and cost

The maximum expected absolute gap on the ordinary fallback
judge was .099543 rounded up. Empirical absolute gaps exceeded
.10 in 0/112 cells at width eight and 45/112 at width 64, with
maximum .17460. The expected-gap gate passed. The smallest
activation rank, weight rank, valid alias diversity and collision
fraction ratios were .90406, .97441, .94477 and .89993.
Diversity passed. Per-seed discoveries and rung retention failed.
All 6,592 sampling checks passed with maximum statistic 5.940
rounded up versus 14.092. The maximum contextual fitting error
for prefix was below 4.05×10⁻⁸.

The [training record](results/training.json) and [weight lock](results/freeze.json)
preceded the [one opening](access.jsonl) at `b642e2e`.
Both fresh-process replicas matched. The [receipt](results/receipt.json)
binds 1,808 evaluation files and 2,144 journaled checkpoint
batches. The scored probabilities and labels are for this retired
ladder only. The independent sampling units for training effects
are the 16 paired seeds, conditional on these programs.

Each endpoint spent 154,983,628,800 nominal dense Transformer
operations beyond warm-up, six updates and deployment or seven
frozen proposals per group. One projected step sampled 7,200
ten-token programs and used 260 labeled anchors. Full supervision
used 14,560 labeled sequences. Noisy training used 7,200 grade
draws, 900 setting draws, 900 position draws and an extra 900
mixture draws where applicable. The ordinary 195-vote fallback
and 903,168 paired stress grades per scoring replica are separate
from the dense budget. Diagnostic dense work was 23,759,601,868,800
per replica. Summed primary worker times were 73.38 seconds
for prefix, 68.99 for full supervision and 1,658.33 for all
checkpoint evaluations. This excludes other evidence work.

Independent GPT 6.3 Astra review reconstructed 5,056 archive
hashes, 1,056 update budgets, 864 challenge records, 30,720
projected rows, all forecasts, 112,896 pressure slates and all
paired and numeric decisions. It used retired arrays and did
not call the oracle. It identified a reporting distinction.
The inherited field `training_selection` counts valid contexts
even on all-rejected slates, when the first proposal contributes
KL alone. Across all prefix visits 12,758 contexts were valid.
Only 12,755 of those were taught. The precision above uses
`selected.tp / learned`. Masks and tests were unaffected.

Run `./run.sh verify` here. From the repository root run
`python -m research.llm_rsi.diagnostics.adjacent ordering prefix block`
and `python -m research.llm_rsi.diagnostics.splice ordering prefix block shuffle priority frozen full_sft`.
The eleventh ladder is retired.
