# 27C · The update that looks worse until choices change

[Predictions and proof](CROSSINGS.md) · [forecast](crossings_forecast.json)
· [observations](crossings-8222.json) ·
[checks](../../../tests/test_rsi_phase3_crossings.py)

Tiny perturbations led to the correct teaching decision on
10 of 512 panels. Only 15 out of 524,288 sites changed their top
option between the two views. Forcing ties in a second set of
boards gave the correct decision 509 times. Using all the options
of the ordinary boards got it right 512 times. The better rule
withholds a vote when the top option has few links. Its advantage
is positive **linear information about the unknown direction**.
We did not use it to solve a client or to train an LLM.

| Perturbation | Predicted correct | Correct / 512 | No change / 512 | Mean grade | Panel SD |
|---|---:|---:|---:|---:|---:|
| 1/65536 | .0217 | 10 | 497 | −.2470 | 6.0483 |
| 1/1024 | .4619 | 243 | 71 | .1211 | 1.0355 |
| 1/64 | .6181 | 326 | 0 | .0812 | .2360 |
| 1/4 | .9201 | 478 | 0 | .0838 | .0572 |

The pooled grade has the wrong sign even across all 512 panels
in the first row. The population grade is positive by (4).
The jump estimate is outside its limiting regime in the last row.
The sign forecasts all held within .08. For the separate scalar
test, observed counts were 290, 1821, 3113, 3909 of 4096 in
increasing order of expected changes. Maximum absolute prediction
error .00560 against .035. The scalar archive contains summaries
only. Network panels include individual means and change counts.

| Statistic | Forecast | Mean | Panel SD | Positive / 512 |
|---|---:|---:|---:|---:|
| Skip the correction | −.8900 | −.88769 | .02811 | 0 |
| True residual | .0760 | .07646 | .02099 | 512 |
| Force top ties | .0862 | .08757 | .03503 | 509 |
| Score every option | .3336 | .33486 | .05537 | 512 |

All four means were within .012. Only signs are comparable across
all four rows. The tied grade estimates the scaled residual while
the passive statistic ranks degree thresholds up to a different
positive factor. Forced ties used 32,768 additional boards and
2,621,440 attempted length-15 Gaussian vectors. This was one
21.9-second public check. No reason here to pay for forced ties.

Independent gpt-6.3-astra review at 83087d4, without the trial,
found no blocking mathematical defect. Its independent quadrature
gave .076046 residual and .086227 scaled. The reviewer noted
that the degree rule is new and that machine cancellation can
erase a grade for identical choices at perturbation 2^−55.
The smallest trial perturbation was 2^−16. The recorded run and
forecast both used 83087d4. Future code cancels the difference
before dividing. A regression test exercises the exact example.
The raw observations remain unchanged.

The next bottleneck is to evaluate edits that consume the graph
itself. A raw degree check reusing the same links can reward a
program simply for following those links.
