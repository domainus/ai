# 36B · Reliable credit, one direct gain, no improvement after a reset

**Failed both public screens.** [Plan](UNIQUE_TRAIN.md) locked at
`b79ad4c3`. One source fit per mode, one matched fresh learner per
teacher. Same public tasks and random tapes across modes.

The [blind calibration](unique-calibration-9096.json) passed. Among
16,384 paired ten-column tasks it predicted 39.942% for Balance and
41.100% for rule 22. Exact recovery was 39.905% and 41.132%. The
predicted contrast missed by 0.069 points. Cross-check acceptance
overstated both rates by about seven points. The predicted paired
squared risks were .03763 for the posterior and .06128 for
cross-checking, with observed .03829 and .06122. This is the gain
from using the known training distribution to value ambiguous
transcripts. Version counting can be expensive.

## Direct tests and transfer

[Strong training](unique-strong-fit-9095.json) · [Strong deployment](unique-strong-reset-9098.json)
· [Blind training](unique-posterior-fit-9095.json) · [Blind deployment](unique-posterior-reset-9098.json).
Pooled percentages on 11 columns, 1,024 new public schemas on each of
four rungs, 16 attempts, 22 tests per attempt except Extra. Every
ordinary policy reached D*=4. Extra reached six. Practice always
accepted, so subtract @1 from 100 for its optimism in points.

| Grading | Policy | Direct @1 | @4 | @16 | Reset @1 | @4 | @16 |
|---|---|---:|---:|---:|---:|---:|---:|
| Both | G0 | 60.00 | 75.79 | 87.33 | 60.00 | 75.79 | 87.33 |
| Strong | G1 | 61.75 | 77.34 | 88.79 | 60.00 | 75.79 | 87.33 |
| Strong | G6 | 61.76 | 76.67 | 86.91 | 60.00 | 75.79 | 87.33 |
| Strong | Fixed | 61.62 | 77.06 | 88.06 | 60.00 | 75.79 | 87.33 |
| Strong | Search | 61.69 | 76.62 | 87.01 | 60.00 | 75.79 | 87.33 |
| Blind | G1 | 61.67 | 76.90 | 87.84 | 60.20 | 75.98 | 87.33 |
| Blind | G6 | 61.65 | 77.04 | 88.45 | 60.00 | 75.79 | 87.33 |
| Blind | Fixed | 61.28 | 76.76 | 88.13 | 60.00 | 75.79 | 87.33 |
| Blind | Search | 61.69 | 76.62 | 87.01 | 60.00 | 75.79 | 87.33 |
| Blind | Rule 22 | 61.41 | 76.22 | 86.52 | 60.69 | 76.42 | 87.82 |
| Both | Extra | 99.95 | 100 | 100 | 99.95 | 100 | 100 |

Strong direct @1 across G0–G6 was 60.00, 61.75, 61.00, 61.00, 61.21,
61.14, 61.76. Blind got 60.00, 61.67, 61.51, 61.40, 61.66, 61.70,
61.65. Neither made three new records on any metric under the .2-point
threshold. On five keys G6 solved 45.94% and 44.94% respectively.

The learner inputs matched exactly. Strong G0 and G6 as teachers
reversed the mean training preference for the alternative test from
+2.02 to −1.30 points. Blind went from +1.95 to −.13. Yet the best G6
edits lost on fresh juries by 2.01 and 1.74 points. Both kept Balance,
as did both G0 recipients. These data show no transferable gain on this
draw. They leave open whether a different update can exploit the grades.

## Why test spending matters

Direct G6 used 635,426 training + 1,402,177 deployment tests under
Strong, and 635,391 + 1,403,866 under Blind. Both caps total 2,079,232.
Extra reallocates the training cap as nine or ten more tests per trial.
It used just 1,632,870 tests before early stops and missed 31 attempts,
all at six keys. One extra learner visit per reset has a separate
106,240-test cap. Observed fit and reset/monitor times were 9.2 and
27.9 seconds under Strong, 14.5 and 38.1 under Blind, reusing identical
policies within mode. See [budget scope](UNIQUE_TRAIN.md). The fixed
32-program panels were already available and the grader uses a known
prior. This measures reusable test policies in a public simulator.
No sealed tasks or broad LLM capability claim.
