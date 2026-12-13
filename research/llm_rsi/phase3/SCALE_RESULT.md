# 28A · Three well-placed probes use most of the available gain

Public measurement, key 8401. [Plan](SCALE.md), [code](scale.py)
and [tests](../../../tests/test_rsi_phase3_scale.py) at 7be98e4.
[Record](scale-8401.json). One CPU pass, 92.61 s, including a
single-precision polar retry via the existing checked fallback.
384 new worlds across 48 edits. The records include repeated
starts and displacements (45 distinct pairs). They share a parent
experiment and are unsuited to a test assuming 48 independent fits.
The two panels recovered 34,462 and 34,725 of 49,152 site labels.

| Choice | Mean matrix alignment | Fresh directions |
|---|---:|---:|
| Recorded step | .76312 | .80707 |
| Best single scale (2) | .78946 | .83210 |
| Highest scout of 0, 1, 2 | .80026 | .84161 |
| Quadratic through those three | .80538 | .84597 |
| All eight, scout | .82907 | .86735 |
| True best per edit across its eight worlds | .83097 | .86941 |
| True best per world | .83431 | .87187 |

The ceiling exceeds the best constant by .04485. Choosing a
different scale per edit captures 92.55% of that increment even
if all eight worlds must share the same scale. The early proposals
can tolerate longer steps. The best scale by revision, pooled
over histories, was 4, 3, 1.5, 1.5, 1.5, 1. That schedule scores
.80942. The quadratic overcommits on some late updates. For
revision six its mean loss vs the recorded step was .0268.

## Post hoc adversarial control

For each subset of a given size choose the highest scout mean
within that subset per world. Rank the resulting policies by
mean **true** alignment on these data. The best pair, 1.5 and
4, already reaches .82154. Three scales (1.5, 3, 4) score .82597.
Four (1, 2, 3, 4) score .82969. Selecting the best triple by
second-panel mean instead gives 1, 2, 4 (.82586). Scripts to
reproduce this sweep are in [scale_controls.py](scale_controls.py).
These choices used the data. Carry them as fixed challengers on
new problems. In particular a method that queries three scales and
runs a fourth must face the four-scale rule. Every policy here
has access to the starting solver at least to generate lessons.
These comparisons say nothing about accelerating the underlying
code. The next question is whether an update rule can also help
train its own successor, judged on fresh learner problems.
