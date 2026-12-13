# 32B · Try to replace the evolving collector

The 32A reviewer proposed inferring likely assignments from the
compatibility graph before using DFS. If another site has m options
and independent edge probability p, a planted option gets one forced
edge and m−1 Bernoulli trials. Others get m trials. The expected
difference in degree over k−1 sites is (k−1)(1−p). This is useful
even if the graph alone does not determine the assignment.

Test on a fresh public law 8811 with the same six batches of 192
boards per arm as [32A](CURATOR.md). Use only Blind and only legal
successes. Train all with exactly the same projected update. Evaluate
after resetting on 96 public clients at 8812 with the original solver.

* **Fixed** orders by the score of the initial rule. **Gap** first tries
  the site with the largest difference between its two best scores,
  then returns to the smallest remaining domain. The C++ engine still
  takes forced choices first.
* **Messages** sets each site's log prior to that same initial score.
  On each directed edge sum compatible probabilities at the sending
  site, removing the previous reverse message from its logits before
  normalizing. Mix the new log message (mass floor 1e−12) equally
  with its old value, initially zero. After six simultaneous sweeps,
  rank each site by prior plus incoming messages. **Both** also uses
  Gap. This is a heuristic on cycles. The unit logit slope is fixed.
* **Live** uses the latest weights, as in 32A. **Adaptive** uses
  Both on the latest scores. Give the four static collectors an
  additional 24-step joint fit each from scratch as separate controls.

A bypass requires one graph or gap control with frozen collection
to match or exceed Live on all three pooled pass estimates. Separately
measure Adaptive minus Live. Keep every result. This tests sufficiency
of a shortcut under equal DFS caps. Messages adds up to
6 × 16² × 24² compatible-mass terms per training board. Count actual
branches and training example evaluations and record timing. No claim
of equal FLOPs. No LLM or private access. Reproduce with
`python -m research.llm_rsi.phase3.belief_trial` without its output.
