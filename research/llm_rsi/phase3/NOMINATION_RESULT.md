# 27E · A better supply of training labels is measurable

**The twenty public forecasts held.** On new reference panels,
G6 recovered all four intended answers 11,807 times out of 16,384.
First6, which used the G1 teacher from its second revision onward,
got 11,437. They are frozen [27D](SPLIT_RESULT.md) procedures.
This measures the labels those procedures can produce. No update
used those labels in this trial.

[Derivation](NOMINATION.md) df1dde0 · [protocol and raw sampler](nomination_trial.py)
ee129a7 · [forecast](nominated-8321.json) d056974 ·
[new counts](nominated-8322.json) · [recount](../../../tests/test_rsi_phase3_nomination.py).

## Prediction and observation

All rates in percent. Each group shares the same 48 nominations
across four sites. The independent approximation takes the fourth
power within each direction before averaging. One set of 32 new
worlds, four directions per world, 128 new panels per direction.

| Teacher | Reference forecast / actual | Site forecast / actual | Four forecast / actual | Independent four |
|---|---:|---:|---:|---:|
| Source alone | 12.97 / 12.99 | 15.46 / 15.23 | .10 / .13 | .06 |
| G0 | 27.73 / 27.78 | 35.58 / 35.57 | 4.19 / 3.90 | 2.97 |
| G1 | 34.57 / 34.58 | 46.81 / 46.84 | 10.31 / 10.17 | 8.11 |
| G3 | 58.44 / 58.44 | 84.72 / 84.74 | 57.50 / 57.53 | 54.54 |
| G6 | 64.30 / 64.25 | 91.31 / 91.13 | 72.44 / 72.06 | 70.48 |
| First6 | 63.28 / 63.26 | 90.29 / 90.23 | 69.91 / 69.81 | 67.77 |
| Census | — | 29.87 / 30.39 | .80 / .83 | .80 |

Maximum absolute error .005195 rounded up, simultaneous tolerance
.016875 rounded up. G3's independence approximation missed by
.0298. The source lost to Census, G6 beat Census and G1 at both
endpoints. As a secondary comparison G6 beat First6 at whole
recovery on 21 worlds and lost on 11. The 16,384 panels reuse one
trained lineage. The interval concerns sampling from fixed directions,
not a population of teachers. Across directions the thresholds must
be applied conditionally. We did not sample a homogeneous teacher
inside the narrow reversal interval.

## Controls and limitations

* Flat used all columns and no teacher with the product decoder,
  reaching 30.44% site and .81% whole. With G6 nominations and
  all columns, fixing reliability at .5 reached 91.86% and 73.78%.
  Plugging in the privileged per-direction forecast reached 92.11%
  and 74.55%. This gives a cheap fixed rule for the next trial.
* An independent gpt-6.3-astra reviewer recomputed all eight
  brackets. At zero reference acquisition cost a different baseline
  uses one uniformly random column from each of 768 independent
  references. The right row has binomial count with 768 trials and
  rate $p+(1-p)/16$. Summing against $C_{768}$ gives 30.066% per
  site, already above Census. The reported count crossings concern
  a fixed reference set. Also conditioned the asymptotic variance
  bound on the complete design as the reviewer suggested.
* The diagnostic evaluated all methods on the same dense bit tables.
  Nominee would need only 48 of the 768 columns per panel. This is
  a query count. No speed credit. Forecast 8.44 s, test 26.67 s on
  the shared M5 Max. Float64 simulation, analytical law for continuous
  Gaussian scores and ideal independent bits. No new Qwen samples.
  No sealed data, solver promotion or claim of compounding.
