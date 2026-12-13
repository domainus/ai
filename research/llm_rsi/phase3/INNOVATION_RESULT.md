# 29B · Repetition found useful practice with one known plane

[Forecast and law](INNOVATION.md) c65bf6c · [two-column forecast](innovation-8511.json)
· [full measurement](innovation-8512.json) · [code](innovation.py)
· [tests](../../../tests/test_rsi_phase3_innovation.py)

The independent 42-dimensional experiment recovered both predicted
grid maxima of one-step error reduction. The teacher that only saw
its own successful assignments chose 1/4 at both caps. It retained
98.63% and 100% of the measured maximum. This is a within-cell
comparison of estimators on the same full sample. It does not show
that spending that effort to train a solver is worthwhile.

| Cap | Novel fraction | Solved | Intended | Signed mean | Reduction | Blind estimate |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 1.00000 | 1.00000 | -0.00220 | 0.00000 | 0.00459 |
| 16 | 0.015625 | 0.75427 | 0.74463 | 0.09624 | 0.01228 | 0.00884 |
| 16 | 0.03125 | 0.65759 | 0.64490 | 0.11808 | 0.02120 | 0.01926 |
| 16 | 0.0625 | 0.53101 | 0.51160 | 0.13232 | 0.03297 | 0.03451 |
| 16 | 0.125 | 0.38416 | 0.36279 | 0.13219 | 0.04549 | 0.04587 |
| 16 | 0.25 | 0.21289 | 0.19336 | 0.09773 | 0.04486 | 0.04643 |
| 16 | 0.5 | 0.06543 | 0.05408 | 0.03811 | 0.02220 | 0.02455 |
| 16 | 0.75 | 0.01587 | 0.00989 | 0.00990 | 0.00618 | 0.00000 |
| 16 | 1 | 0.00146 | 0.00049 | 0.00055 | 0.00020 | 0.00000 |
| 64 | 0 | 1.00000 | 1.00000 | -0.00220 | 0.00000 | 0.00459 |
| 64 | 0.015625 | 0.82532 | 0.81104 | 0.10794 | 0.01412 | 0.01183 |
| 64 | 0.03125 | 0.75378 | 0.73376 | 0.13771 | 0.02516 | 0.02117 |
| 64 | 0.0625 | 0.65173 | 0.62207 | 0.16543 | 0.04199 | 0.04456 |
| 64 | 0.125 | 0.53320 | 0.49622 | 0.18581 | 0.06475 | 0.06549 |
| 64 | 0.25 | 0.37219 | 0.32971 | 0.17124 | 0.07879 | 0.07721 |
| 64 | 0.5 | 0.17932 | 0.13940 | 0.10187 | 0.05787 | 0.04931 |
| 64 | 0.75 | 0.07263 | 0.04504 | 0.04375 | 0.02636 | 0.04324 |
| 64 | 1 | 0.02405 | 0.00745 | 0.01070 | 0.00476 | -0.00165 |

Each setting in the full run uses 4,096 pairs. A search that fails
before its cap reports no record. The two caps share prefix work.
The best fraction for signed mean at cap 16 was 1/16, only .00013
ahead of 1/8. The best fraction for error reduction was 1/8. At 64
the corresponding choices were 1/8 and 1/4. The estimates can be
noisy and negative, especially on rare successes. All 73,728
full searches and both cutoffs took 32.80 seconds. The 36,864
calibration searches took 14.86 seconds.

## Stress points

* Maximum absolute discrepancies across all settings were .01599
  on hit probability, .00920 on signed mean, .00459 on the paired
  dot. Every predicted and measured dot was below the .04 tolerance.
  An all-zero prediction would pass that part. The blind choice
  test would fail for zero scores with the registered tie break.
* At cap 64, the reduced forecast favored 1/8 on reduction **per
  used branch** by 4.4% over 1/4. The full sample favored 1/4 by
  1.8% on that secondary metric. The registered objective is per
  issued exercise. No timing or learning-rate optimum follows.
* The rank bound explains a bottleneck in [29A](WITNESS_RESULT.md).
  388 records over 64 worlds at 40 dimensions give a hard mean
  ceiling of 388/1280 = .303125 for the G0 student and its matched
  G6 counterpart. The test checks all archived counts, the sharper
  compressed-matrix bound on fresh fixtures, and tight plane examples.
* An independent gpt-6.3-astra skeptic examined the forecast and
  proofs before seeing the full result. It found a serious limit on
  transfer. If the supposedly familiar component is inaccurate,
  repeated trials can agree on the same **old error**. At zero
  novelty this can even reproduce the statistics of the predicted
  optimum. The next test must break that ambiguity. No end-to-end
  gain, learner change or sealed result claimed here.
