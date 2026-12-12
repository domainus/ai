# Prospective retry-budget diagnostic · Cycle 7

This supplement is fixed after the [Cycle 6 analysis](RETRIES.md)
and before opening Cycle 7. It changes no learner, search choice,
ladder, threshold or promotion decision. It risks the empirical
shape of the previous result on an independent grammar and ladder.
No Cycle 7 probabilities or outcomes have been read.

For the exact stored path probabilities at generation five, pool
16 paired seeds and 63 items with equal weights. Use
`python -m research.llm_rsi.diagnostics.retries rotation rotate`.
Test these statements separately and keep the conjunction visible.

1. Against full supervision, predict a **negative** mean advantage
   for rotate at one try but a **positive** one at two, and a
   strictly positive minimum partial sum for the squared miss
   comparison. This last sufficient certificate implies a pooled
   mean advantage at every real budget ≥2 in the analytic extension.
   Also predict ≥0.15 advantage at 64, and fewer than half as many
   pairs with valid mass below 1% as full supervision.
2. Against gradient training, predict a strictly positive minimum
   partial sum for the first-power misses. This implies a mean
   advantage at every integer retry budget ≥1.
3. Predict a strictly positive first-power minimum partial sum for
   constant β versus rotate and versus full supervision. In this
   case the control wins both comparisons for **every** integer
   budget despite the candidate's extinction protection in an
   infinite-visit idealization.

A tied or negative minimum falsifies the corresponding strict prefix
prediction. It need not reverse the originally sampled metric. We
make no prediction on a six-digit or otherwise extreme crossover
against the frozen proposer. The previous value depended on one
seed–prompt pair. This exercise does not create additional accepted
contrasts, change the significance family or extend deployment cost
matching to k beyond the registered budgets.
