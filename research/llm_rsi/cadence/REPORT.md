# Cycle 9 · Weighting reduced the lower tail but did not sustain expansion

**The two analytic transfer predictions passed. The mechanism failed
promotion.** On a fixed budget, assigning greater pressure to the larger
batches rescued 93 of 320 public rows on net from the under-5% group.
Equalizing batch sizes did better still. The sample-based held-out
gain over equal pressure missed the corrected cutoff. Only three of
thirty adjacent tests passed.

## Same public inputs and total work

The [plan](CYCLE9.md) fixed the two-slot schedules. For each focal
row the total number of slates over a pair of visits was the same
in all four treatments. After six visits the 20 focal rows per seed
had received 80 slates each. The other 20 had received 190 each.
Batch size changed within each pair. Weighting changed the strength
of the fitted prior relative to a successful demonstration.
The [limiting calculation](BOUNDARY.md) allows a correct answer
to keep receiving demonstrations on every large visit while its
mass vanishes. Six visits cannot directly test that asymptotic event.

| Schedule | Below 5%, predicted | Below 5%, observed | Mean observed mass |
|---|---:|---:|---:|
| Equal pressure | 66.32% | 208/320 | .20033 |
| Weight larger batch | 34.91% | 115/320 | .20496 |
| Invert pressure | 77.59% | 242/320 | .18043 |
| Spread slates | 35.47% | 109/320 | .21499 |

The table rounds predictive interval midpoints. Both orders were
tested separately except for spread, whose schedule is identical
in both orders. All 14 [forecast comparisons](results/summary.json)
passed on the projected rows. The bounded-variable radii were
.15750 per order or .11137 pooled. The largest observed distance
to any interval was .06362, so these tests were coarse. The separate
[scalar trial](trial.json) used 2¹⁸ paths in each of seven cells and
registered a 31.35 percentage point reduction. The neural reduction
was 29.0625 points. This is evidence of lower-tail protection. The
mean first-action probability changed little.

The largest absolute fitted semantic error was 2.56×10⁻¹⁵ on the
first-position override and 1.02×10⁻⁷ on the contextual body with
offsets. Exact target reconstruction differed by at most 1.06×10⁻¹⁵.
At inference, changing the body and the offset also affects positions
after the first. Each recursive update paid for 7,200 full proposals
and 900 first-action decisions. Rejected slates supplied no count or
cross-entropy target. They could still supply contexts for the
body's KL term. The noiseless arm had public first-action truth.
The deployment verifier was held fixed for ordinary trained arms.

## Frozen compositional ladder

All values below average the 16 seeds. Coverage counts the
seed–prompt pairs with at least 50% analytic success in 64 tries
out of 1,008. The four pass columns use the registered unbiased
estimator from 128 sampled decisions per prompt.

| Generation | pass@1 | pass@4 | pass@16 | pass@64 | Coverage | Strict vs previous |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00481 | .00856 | .01317 | .02183 | 17 | — |
| 1 | .00484 | .01811 | .06001 | .15957 | 109 | 7 |
| 2 | .00660 | .02349 | .07029 | .16161 | 133 | 1 |
| 3 | .00841 | .02941 | .08576 | .19624 | 169 | 1 |
| 4 | .01106 | .03690 | .10034 | .21859 | 190 | 0 |
| 5 | .01328 | .04420 | .11815 | .24520 | 216 | 0 |
| 6 | .01569 | .05054 | .13010 | .25806 | 237 | 0 |

[Strict crossings](../diagnostics/c9.json) rule out any decoder
preserving the old token order under the registered tie margin.
Only nine distinct pairs met the adjacent condition. Five of the
first seven remained covered through the end. Comparing the last
model directly to initialization gives 41 strict crossings with
none in four seeds. Of the 17 initially covered pairs, nine had
lost coverage by the last generation. Growth in a pooled mean
does not imply nested coverage. The softmax retains mathematical
support throughout.

| Endpoint | pass@1 | pass@64 | Analytic pass@64 | Coverage |
|---|---:|---:|---:|---:|
| Weight | .01569 | .25806 | .25581 | .23512 |
| Equal | .01373 | .19895 | .19348 | .17163 |
| Invert | .01346 | .16250 | .16848 | .14881 |
| Spread | .01751 | .28941 | .28563 | .27282 |
| Adaptive | .01735 | .27651 | .26968 | .25099 |
| Frozen proposer | .00504 | .06158 | .06319 | .04663 |
| Gradient only | .00575 | .11580 | .11507 | .08135 |
| Anchor supervision | .00471 | .00856 | .01023 | .00992 |
| Full supervision | .83465 | .90986 | .91288 | .90675 |
| Frozen fallback search | .01068 | .06388 | .06575 | .05952 |
| Privileged public training | .54454 | .84834 | .84604 | .83929 |
| Privileged frozen search | .01097 | .06673 | .06838 | .06448 |

Analytic weight minus equal was +.062330 with 15/16 seed wins.
Spread minus invert was +.117150 with 14/16 wins. Both passed
the prospective margin and direction gates. The sampled weight
minus equal difference was +.059106 with 14/16 wins, adjusted
p=.117065. Neither weight nor spread beat full supervision here.
All remaining controls and seed differences are retained in the
[summary](results/summary.json). Each ordinary endpoint costs
154,983,628,800 nominal dense operations after common warm-up.
This is seven frozen proposals per decision versus six update
budgets and one deployment. Supervision consumes many more labels.
Verifier calls, held-out pressure probes, KL diagnostics and wall
time are separate. Neither cost nor label count is interchangeable.

## Where the measured advantage came from

Descriptive decomposition after retirement, with no additional
exam access. The weight advantage over equal in analytic pass@64
was +.12262 for length 6, +.06036 for length 8 and only +.00401
for length 10. This limits the interpretation of the pooled gain.

For each stored valid path split probability into a first factor u
and remaining product v. Prior aliases yield the same next state,
so the product is exact in this task. Write H(u,v)=1−(1−uv)⁶⁴.
Combining the weighted first factor with equal's later factors
raised the mean by .008997. Combining equal's first factor with
weighted later factors raised it by .053635. Average each factor's
contribution over the two orders of changing the factors. Their sum
telescopes to the total .062330, split into .008846 for the first
step and .053484 for later steps. The [recalculation](../diagnostics/paths9.json)
uses no new draws. This attributes changes to positions, without
distinguishing learned offsets, body transfer or interactions
as causal mechanisms.

## Why the result is negative

The Holm family passed 39/95, split 3/30 adjacent and 36/65
endpoint. The adjacent passes were generation one at 16 and 64
tries and generation five at 16 tries. The retained ratios were
above .75 wherever defined. Seed 811 had zero warm valid hits
out of 8,064. Its seven unique-retention ratios were undefined,
which vetoed promotion. No substitute denominator was used.
The maximum absolute expected gap was .09974735. Absolute
observed gaps exceeded .10 in 34 of 112 width-64 cells and zero
width-eight cells. The maximum observed gap was .20635.
All calibration and 6,208 sampling checks passed. The largest
Chernoff statistic was 5.1623 against the 14.0319 threshold.

[Training](results/training.json) and [freeze](results/freeze.json)
preceded one [opening](access.jsonl) at `1220b46`. The [receipt](results/receipt.json)
binds two identical examiner digests over 1,952 journaled batches.
Independent GPT 6.3 review checked all 4,560 training and scoring
hashes, 960 update budgets, 691,200 slate decisions, 26,880
projected row updates, 1,552 score cells and every Holm contrast.
It reproduced both analytic contrasts and the position switches.
It relied on archived labels and checked the logged accesses.
No external attestation rules out an unlogged access.

For local reconstruction run `./run.sh verify`, then
`python -m research.llm_rsi.diagnostics.adjacent cadence weight equal`
and `python -m research.llm_rsi.diagnostics.splice cadence weight equal spread frozen full_sft`
from the repository root for the two Python commands. Both use
only the retired archive. This ladder is spent.
