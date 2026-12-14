# What survives the independent review of 37B

The Gemini 4 Neon review of `98709eae` concerned the protocol and
math, not the eventual [results](SCOPE_UPDATE_RESULT.md). No finding
upgrades the failed screen. The original files remain frozen.

* A fresh book resets the examples, not the vocabulary, templates or
  Qwen basis. The examples could convey a metric that suppresses
  nuisance directions. The no-book identity, shuffled and self-paired
  controls cannot exclude that. Fast is fixed active learning driven by
  the current matrix. It does not rewrite the selection algorithm.
  [37C](TRANSACTION.md) lets direct metrics compete at the same budget.
* Scaling scores leaves greedy assignment unchanged and changes the
  stochastic policy. Only selected endpoints were compared after scale
  adjustment. Testing a change of writer also changes its confidence.
  A last-visit swap modifies a sixth of replay. 37C tests both scales
  for every swap and method. This fixes the deployment comparison.
  It does not equalize confidence during test design.
* The spectral bound uses the largest eigenvalue of the complete
  label's Fisher matrix. This bounds its information along **one**
  unit direction. It is not its trace. For an identity feature matrix
  and uniform probabilities on 16 labels, the covariance is the
  centered projector divided by 16. Its trace is 15/16. Every clean
  nontrivial bit has value 1/16. A noisy bit retains at most
  (1−2ε)² of this, attained at an even split. At ε=.04 that gives
  .0564267 of the full trace. The empirical .98 target for Fast has
  no universal guarantee. Rare tails can dominate the principal
  direction and have little value after noise. The implementation
  requires positive softmax outputs. 37C fails closed on underflow.
* Reuse takes practice queries from the same 96-role pool as the book.
  A role recurs with probability 1−(95/96)^80 ≈ .567. This weakens
  the analogy to deployment without exposing any deployment labels.
  Random and Full also change row choice. The alignment contrast
  measures the combined choice of row and cut. Offline changed the
  step size. No isolated effect of a cut, or of online versus offline
  updates at a fixed step size, follows.
