# Cycle 1 clarification and additional vetoes

2026-12-12 UTC. After independent challenges to [the registration](CYCLE1.md),
before the pilot, target-seed training or generating any test prompt. One
public, disposable 8-step implementation check ran on seed 765. The original
thresholds and family remain intact. These clarifications only restrict claims.

## Scope of the seal

The evaluator may infer with immutable weights. No result returns to training.
No hidden target enters any search or verifier function. The public verifier
executes each proposed transition locally against the instruction and the
**previous proposed state**. It simulates a stochastic grade, or returns a
binary grade for the privileged ceiling. The selector consumes only grades.
The deterministic hidden evaluator independently constructs the complete
correct trajectory from the initial state. It never supplies those trajectories
or validity bits to selection. Agreement between the two implementations is
an audit gate. Both use the known task semantics. The imperfect verifier is a
controlled error injection experiment. It does not measure a learned judge.

Generate one private ladder only after all checkpoints freeze. Log and fsync
before secret loading, construction and each batch of oracle comparisons.
Bind the access log to the producer and full checkpoint manifest. Disallow
another primary opening. Retire the ladder after scoring. Access control
covers the training process and ordinary evaluation path. It cannot prevent
a malicious owner with filesystem control from rewriting history.

## What counts as new finite-budget capability

**Additional veto.** For each correct prefix of a prompt, order the initial
16 logits from largest to smallest. Break ties optimistically for the two
valid tokens. If their positions are r≤s, then *any* distribution preserving
this order puts at most max(1/r,2/s) on the valid pair. Indeed a decreasing
probability vector u is a mixture of uniform top-j vectors with weights
j(u_j−u_{j+1}), taking u₁₇=0. The weights telescope to 1. Each coordinate
telescopes back to u_i. The objective is linear and a maximizing vector can
stop at r or s. This remains an upper bound if ties must stay tied.

The product U of these per-step maxima bounds path validity under arbitrary
positive temperature changes, even prefix-specific ones, or any order-preserving
truncation or redistribution. All valid aliases induce the same next semantic
prefix. With independent freedom per prefix and no tie constraint the bound
is attained. A changed decoder, prompt or tool is outside this null.

Count a **certified discovery** only if 1−(1−U)^64 < 0.5 and the new
unselected model has 1−(1−p)^64 ≥ 0.5. Use conservative ties (initial logits
within 1e−5 of a valid logit may move below it), require margins 1e−6 on
both discovery probabilities and cross-check the sampled and analytic path
calibration. For a strong frontier claim require at least one endpoint
certified discovery in **each seed**, no net endpoint coverage loss on any
rung, and report all losses of initially covered items. Also show the greedy
token path, conditional valid alias entropy and its normalized perplexity.
No result based solely on pass rates or a calibrated temperature qualifies.
This can reject a useful learner when the upper bound is loose.

## Decisions and diagnostics

- Average the 63 prompts equally within each paired seed. No prompt-level
  p-values. Keep all 100 tests and 0.05 Holm correction. Positive sample
  means supplement a **win-probability** null. The tests do not establish
  a positive population mean. At 16 seeds the first Holm threshold needs
  15 or 16 wins. A tie at a saturated rung can defeat the conjunction.
  Report every rung. Add a veto on any endpoint mean pass@64 regression
  within a rung versus initialization. Keep the raw crossing requirement.
  Calibration conditional on checkpoints tests the sampling and score law.
- At g=0…5 apply the gap gate to the exact pooled acceptance minus validity
  for the arm's selected policy at N=8,64. Also report observed rates,
  confusion counts and denominators. Use the **next** channel after update g,
  before seeing any evaluation outcomes. At g=0 the initial channel applies.
  For the fixed capped arm the N=64 gap differs from 2(1−p)/(2+3p) by
  <1e−12. Convexity forces mean p ≳18/23 for a population gap ≤0.10.
  Heterogeneous prompts can still leave room to improve. This gate is
  intentionally severe. Calibration cannot replace it.
- For transfer from g−1 to g, take the **counterfactual** fully exposed
  row at its exact old validity, α=10/13, z=1, β=1/2 and the channel
  that produced the update. These OOD rows have zero actual exposure.
  Pool agreement over prompts and increments *within* each seed, dropping
  exactly zero theoretical signs and treating observed ties as misses.
  Average the 16 fractions equally. A seed with no predictions fails.
  Compare against always predicting growth and report both sign strata.
  Scores are descriptive. Success driven by one sign cannot identify the
  dynamics. The adaptive population proof assumes identical prompts and
  deterministic feedback. Neither assumption is made for the neural loop.
- Entropy is the conditional token entropy averaged over active sampled
  prefixes. KL is the sum of conditional KLs along a sampled path, averaged
  over prompts and draws, in nats. Use singular values normalized by their
  sum and exp(Shannon entropy) for each matrix. Include every 2-D weight
  and final normalized activations on active valid prefixes, separately by
  rung and pooled. Keep the minimum weight and pooled activation checks
  separate. For frozen search, spectra and proposal KL refer to θ₀. Give
  output validity and selected-program log-density corrections separately.
- Keep the original distinct-active-valid / valid metric. Also report
  exp(sum of binary alias entropies)/2^L on the valid path. As the number m
  of correct draws grows, even perfect uniform aliases have expected distinct
  count 2^L[1−(1−2^(−L))^m], by summing inclusion indicators. Low raw
  distinctness alone cannot diagnose mode collapse. Conversely high raw
  entropy can reflect mistakes. Retain the strict original vetoes regardless.
- Compare the controlled cost of dense Transformer matrix products only.
  The supervised arm gets more labels and updates. The corresponding frozen
  capped distillation controls match labels, optimizer, KL and all forward
  and backward counts. No arm adapts on the OOD ladder. Inference groups are
  disjoint within each width. Reuse across counterfactual widths and arms
  cannot be counted as independent evidence.
