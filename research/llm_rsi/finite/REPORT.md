# One more capped round left a measurable but shrinking advantage

**The narrow ten-step prediction passed. No schedule met the frontier
criteria.** The test involved 16 new seeds and one retired ladder of
63 instruction sequences. Each recursive generation used 900 groups
of eight proposals and 270 anchors. The intervention treats both
positive grades as equal for the specified initial rounds, then returns
to selecting the highest grade. Weights and the adaptive verifier state
continue across the switch.

## Primary outcome

For each prompt we summed the two valid token probabilities at each
correct prefix and multiplied along the path. This gives the generator's
single-draw validity without selection. The two schedules were identical
through step two. The advantage of three capped rounds over two was
**9.00 percentage points** at step three and peaked at 10.68 points
at step four. It subsequently fell each round. At step ten it was
**5.706 points** (22.550% versus 16.844%). All 16 paired differences
were positive, ranging from +1.66 to +8.98 points. The one-sided paired
sign test has p=1/65,536 against a win probability at most one half,
conditional on this ladder. The sample median was +5.86 points.

The [registration](CYCLE2.md) required a mean advantage of at least
5 points, 12/16 or more wins and retention of at least half the
positive step-three difference. The observed fraction was 63.42%.
The corresponding frozen-teacher gap was just 0.053 points at step ten,
an exploratory contrast. The primary sign test concerns win probability.
It does not put a lower confidence bound of five points on the mean.

| Initial capped rounds | Step 3 | Step 4 | Step 10 | Final expected gap at width 64 |
|---|---:|---:|---:|---:|
| 0 | 12.16% | 12.38% | 13.35% | 98.60 pp |
| 2 | 25.06% | 23.62% | 16.84% | 98.12 pp |
| 3 | 34.06% | 34.30% | 22.55% | 97.17 pp |
| 5 | 34.06% | 43.61% | 45.60% | 90.02 pp |
| 10 | 34.06% | 43.61% | 78.87% | 7.00 pp |

The first three numeric columns are means of analytic path probabilities.
The gap is probability of acceptance minus probability of a correct winner.
The large gaps after switching back are real in this simulator. For
example, the three-round arm accepted 99.97% of selected training programs
in its final round while only 21.28% were correct. In the always-capped
arm those rates were 100% and 95.45%.

There is **no evidence of a permanent basin change** from these ten
steps. The homogeneous prediction of 48.5% versus 84.4% used p=0.27,
not the actual OOD distribution, whose initial mean was 10.03%.
The neural comparison tests persistence of a contrast. It cannot identify
an asymptotic fixed point. The tabular transfer check also failed, with
40.87% and 49.72% sign agreement on the two- and three-round schedules.

## Stronger test and controls

| Policy | Sampled pass@1 | pass@4 | pass@16 | pass@64 |
|---|---:|---:|---:|---:|
| Initial | 10.10% | 33.72% | 76.44% | 97.79% |
| Two capped rounds | 16.90% | 51.07% | 92.13% | 99.96% |
| Three capped rounds | 22.55% | 62.51% | 96.63% | 99.95% |
| Five capped rounds | 45.49% | 89.50% | 99.70% | >99.99% |
| Always capped | 78.74% | 99.73% | >99.99% | >99.99% |
| Frozen teacher, always capped | 28.12% | 71.37% | 97.83% | 99.90% |
| Frozen ranked search | 3.78% | 14.13% | 44.01% | 85.68% |
| Frozen capped search | 21.24% | 58.99% | 93.74% | 99.47% |
| Privileged search | 64.78% | 95.25% | 99.45% | 99.96% |
| Privileged distillation | 86.68% | 99.51% | 99.71% | 99.84% |
| Full supervision | 99.37% | >99.99% | >99.99% | >99.99% |

The four candidates passed 19, 25, 35 and 46 of 75 comparisons in one
300-test Holm family. None passed any of the ten coverage-increment tests.
Even always-capped training passed only four of ten pass@64 increments.
It failed the gap check in 138/176 cells and the entropy check in 116.
All four candidates retained the registered minimum weight rank,
activation rank and raw distinctness. Initial coverage was already
995/1,008. The minimum initial rank envelope was 0.25, so there were
again no eligible strict discoveries. A high pass rate cannot remedy
this lack of power.

All deployments used 8,064 decisions. The frozen searches spent 11
proposals per decision at the endpoint. Dense neural FLOPs match.
Full supervision uses many more labels. All 30 initial calibration
statistics passed, with the first observed ranked search reversal again
at width six. All 9,664 integrity checks passed. Separate processes
reproduced 1,936 checkpoint slots and 3,872 logged score batches.

- [Full trajectories and paired tests](results/summary.json), [frozen inputs](results/freeze.json),
  [training hashes](results/training.json), [access log](access.jsonl),
  [receipt](results/receipt.json).
- [Projection and finite bounds](LIMITS.md), [independent checks and
  growing-batch counterexample](REVIEW.md), [pre-opening notes](NOTES.md).
- Use `finite/run.sh verify` with the project interpreter and original
  artifacts. The separate `replay` command rebuilds the retired experiment
  in temporary storage on the matched macOS runtime. It writes a fresh
  replay journal. The original exam cannot be reused for selection.
