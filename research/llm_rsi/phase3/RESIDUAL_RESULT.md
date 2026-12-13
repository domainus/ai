# 30B · One-step law held. Pooling beat all incremental rules.

[Predictions](RESIDUAL.md) and code at a1a6dbb. One public key 8611,
[full data](residual-8611.json), 26.34 s. No model, client or sealed run.
Errors below are mean squared residual per unit signal, lower is better.

## Fresh test conditional on a clean state

All nine predicted signs held over 4,096 draws per condition. Over the
63 means the largest absolute standardized discrepancy was 1.828 and
observed divided by predicted variance ranged from .930 to 1.051.
At five clean updates, the predicted Live to First crossing was between
.03005 and .03006 in noise. With root tests, observations were

| Noise | Live | First | Live with best scalar | Stop |
|---|---:|---:|---:|---:|
| .012 | .002505 | .005059 | .001783 | .004019 |
| .04  | .027157 | .024821 | .003611 | .004019 |
| .1   | .169327 | .138714 | .003948 | .004019 |

Both raw updates hurt at the higher levels. Damping matters more than
the choice of teacher in this comparison. Under this exact clean
two-gain prior the learner itself even reveals the answer. With weak
gain b, extract the projector as (B−I)/(b−1), then add 15 times that
projector to I. The conditional experiment tests a restricted update,
with no claim that further measurements are required.

## Six noisy revisions

256 rotated systems at each level, with the projection and equal
measurement counts in the [protocol](RESIDUAL.md). Each incremental
rule sees the newest measurement. Each pooled rule keeps all six.

| Procedure and test shape | .012 | .04 | .1 |
|---|---:|---:|---:|
| Current, uniform | .003254 | .033138 | .181889 |
| Current, full | .067844 | .730272 | 3.104366 |
| Current, root | .006410 | .067548 | .370688 |
| First multiplier, root | .053469 | .057142 | .078022 |
| Initial multiplier, root | .101466 | .103380 | .114247 |
| Pooled, uniform | .000668 | .006921 | .038336 |
| Pooled, root | .000979 | .010341 | .058590 |
| Known spectrum, uniform | .000579 | .006403 | .039799 |
| Known spectrum, root | .000942 | .010407 | .064951 |

Root is optimal before projection for one update, yet its six-step
residual is almost twice the uniform result. Projection alone can
change the relevant noise penalty. In a diagonal basis, symmetrizing
an off-diagonal entry before multiplication by A brings in the
transposed entry with a different test strength. Later updates can
propagate this change. The comparison does not isolate these effects.

The independent gpt-6.3-astra audit reproduced the crossover and
identified the clean-state shortcut. It also derived the same direct
control for adaptive measurements. Symmetrizing the pooled
least-squares estimate weights two sides equally even if one was
measured far more precisely. For a given two-point spectrum the
likelihood has a closed-form solution. On separate reviewer data
this reversed the adaptive loss, but freezing the test design after
the first observation almost tied the full redesign. Check both
against a quantitative forecast on fresh data. No promotion.
