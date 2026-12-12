# Cycle 6 · Projection transfers, harmonic regularization loses at five steps

**No promotion.** All 25 consecutive growth tests passed, each with
16/16 wins. The [registered candidate](CYCLE6.md) also beat full
supervision on pass@64 and coverage, and every ordinary inference
control on all five metrics. But 24 of 90 comparisons failed. The raw
unique-solution retention guard was undefined for one seed. The
[complete results](results/summary.json) retain all failures.

## Finite predictions

In a separate [scalar test](first_change.json) the first adverse
change crossed one half at width 61 over seven visits. That experiment
tests a different claim from the [infinite-horizon criterion](BOUNDARY.md).
The latter is conditional on exact empirical updates and an unending
sequence of visits. A slower update can protect an asymptotic limit
yet be worse at the observed horizon.

The projected Transformer assigned at least 0.66726 correct probability
on each of the 640 newly exposed first decisions after one update.
The prediction was at least 0.5−10⁻⁵. The mean was 0.82303. Across
seven projected arms and 13,440 fitted rows, the largest discrepancy
from the specified empirical solution was below 5.56×10⁻⁷ per token.
The maximum prior and stored-target discrepancies were below 10⁻⁶.
These measure the implementation. The separate transfer prediction
also passed. Exact OOD coverage exceeded gradient training by 32.64
percentage points with 16/16 wins, above the 25-point and 12-win gates.

## Hidden ladder

The ladder had 21 programs each at lengths 6, 8 and 10. The 16 paired
training seeds gave 1,008 seed–prompt pairs on this one ladder.
Percentages use the unbiased estimator from 128 independent decisions
per prompt. Counts use the analytic valid-path probability. Coverage
requires a chance at least 1/2 in 64 attempts. Certification additionally
rules out every decoder preserving the initial token ordering, with
the registered numerical margins.

| Generation | pass@1 | pass@4 | pass@16 | pass@64 | Covered | Certified |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.54% | 1.08% | 1.90% | 3.32% | 23 | 0 |
| 1 | 4.04% | 9.74% | 15.41% | 20.14% | 187 | 64 |
| 2 | 12.02% | 23.60% | 31.30% | 37.07% | 362 | 139 |
| 3 | 23.94% | 41.77% | 51.29% | 57.38% | 574 | 224 |
| 4 | 38.00% | 60.33% | 70.05% | 76.14% | 762 | 323 |
| 5 | 55.39% | 82.07% | 91.35% | 95.89% | 972 | 456 |

Of 486 initially excluded pairs, 456 crossed the certificate threshold,
with 23–42 per seed. All 23 initially covered pairs were covered at
the endpoint. Intermediate losses were 15, 14, 9, 12 and 6 versus the
previous generation. There were 64, 50, 57, 50 and 71 strict adjacent
crossings, 291 distinct. With the frozen proposer there were 308
distinct adjacent crossings and 419 final discoveries versus initial.
These [turnover diagnostics](../diagnostics/c6.json) are exploratory.
The externally expanding curriculum remains a substantial confound.

## Matched comparisons

| Endpoint control | pass@1 | pass@64 | Coverage | Candidate wins after Holm |
| --- | ---: | ---: | ---: | ---: |
| **Pulse** | **55.39%** | **95.89%** | **96.43%** | candidate |
| Constant β=0.1 | 60.70% | 98.16% | 98.41% | 0/5 |
| Always explore | 54.46% | 95.75% | 95.83% | 0/5 |
| Raw alias counts | 54.67% | 96.33% | 96.33% | 0/5 |
| Never explore | 43.81% | 85.18% | 85.32% | 1/5 |
| Frozen proposer | 27.46% | 90.57% | 90.87% | 3/5 |
| Gradient only | 20.56% | 66.07% | 63.79% | 5/5 |
| Additive anchors only | 0.71% | 1.54% | 1.29% | 5/5 |
| Fully supervised challenges | 58.63% | 76.13% | 74.90% | 2/5 |
| Best ordinary frozen search by pass@64 | 1.19% | 6.63% | 5.56% | 5/5 each |
| Privileged transition verifier | 55.75% | 96.74% | 97.52% | diagnostic |

The candidate's 15/16 endpoint wins on both pass@64 and coverage
against full supervision have Holm-adjusted p=0.006744. Pass@4 and
pass@16 each had 14 wins, adjusted p=0.050171, both failures. The
candidate had only seven pass@1 wins. Against the frozen proposer
the pass@64 and coverage gains missed significance (13 and 12 wins).
The constant-β comparison had only two or three wins per metric.
Its higher observed means cannot promote that control retrospectively.
No second family was used to rescue any contrast.

All arms paid 22,140,518,400 dense Transformer FLOPs per generation.
Projected arms exchanged 2g anchors for 8g additional forwards each
generation. They have 1,024 extra stored residual logits relative to
the uncalibrated Transformer, also stored as fixed zeros on controls.
Full supervision used 72,800 true token labels per generation. The
projection used 5(270−2g) true anchor tokens and at most 900 accepted
training targets, with 195 simulated votes per noisy candidate.
The model solves a small transducer with a reused input-indexed table.
The experiment cannot establish open-ended general LLM improvement.

## Error and diversity

There were 373 wrong targets among 50,088 admitted training targets
across 72,000 slates. At width 64, the maximum absolute expected
whole-program gap across 96 cells was 0.099802. The measured gap
exceeded 0.10 ten times (seven at generation zero, three at one).
The maximum was 0.15079. At generation five there were 20 false
acceptances and no false rejections among 2,016 width-64 winners.
At width eight the expected and sampled maxima were 0.01307 and
0.02084, with 53 false acceptances and 17 false rejections out of
16,128 winners at generation five. All eight calibration and 5,184
sampling checks passed.

All defined diversity ratios passed. The smallest was 0.87063 for
raw token entropy. The warm model of seed 510 generated **zero**
valid samples in 8,064 draws, leaving all six unique-output retention
ratios for that seed undefined. Its saved probabilities imply a
31.19% chance of that event under independent draws, by multiplying
(1−p)¹²⁸ over its prompts. By generation five that seed generated
3,416 valid samples including 2,517 distinct prompt–solution pairs. The undefined ratio fails the registered guard.
It is not evidence that diversity declined.

## Independent checks

A separate `gpt-6.3-astra` audit reproduced the 90 paired decisions,
all 800 training cost cells, both sets of token and model hashes,
and all 3,824 primary artifact hashes. A separate NumPy reduction of
the Transformer at position zero agreed on all 13,440 projections
within 4.83×10⁻⁷. Both clean training and scoring replicas matched.
The [receipt](results/receipt.json), [freeze](results/freeze.json)
and [journal](access.jsonl) bind 1,632 logged checkpoint batches.
The ladder is retired. Use `research/llm_rsi/hazard/run.sh verify`
with the recorded environment and retained evidence. No raw
checkpoint or ladder was used to change a decision threshold.
