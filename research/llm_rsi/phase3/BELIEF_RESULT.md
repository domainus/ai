# 32B · A stronger fixed collector wins

[Plan at 32528dd4](BELIEF.md) · [counts](belief-8811.json) · [message updates](belief.py)

The reviewer's proposed bypass succeeded on a fresh public law.
Even with the initial ranking weights held fixed, six rounds of
compatibility messages **on each board** produced more useful
training data than the evolving 32A collector. This tests a change
to training. Every row uses plain 64-step search on fresh clients.

| Training scores | Legal / 1152 | Branches | Gradients | Hits / 10752 | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 73 | 71,177 | 1,112 | 2,512 | 23.36% | 33.26% | 41.96% | 0 |
| + gap first | 106 | 70,341 | 1,620 | 3,628 | 33.74% | 46.60% | 56.99% | 0 |
| + messages only | 477 | 52,483 | 6,744 | 7,057 | 65.63% | 84.29% | 93.90% | 48 |
| + messages and gap | 557 | 49,404 | 8,048 | 7,107 | 66.10% | 84.98% | 94.05% | 64 |
| Evolving scores | 226 | 64,932 | 2,260 | 5,457 | 50.75% | 68.10% | 78.72% | 20 |
| Evolving + messages and gap | 1,057 | 23,431 | 13,868 | 7,689 | 71.51% | 91.36% | 98.21% | 64 |

A final joint fit from scratch on each static archive produced
2,803 / 3,823 / 7,073 / 7,136 hits in table order. Both message
variants also cleared all three rates with this update. Given the
law, the solver got 8,451 hits. Without any training it got 565.

The stronger fixed collector and its adaptive version used the same
number of messages and DFS caps. The latter produced 500 more legal
witnesses and 582 more successful reset searches. The strongest static
collector's 557 solutions included 32 alternatives to the planting.
Adaptive had eight. No illegal solution passed. All 13 sets of
per-client counts, rung summaries and budget caps were checked.

These costs differ. The two static message arms shared 2.23 seconds
of inference. Fitting and searching with both static cues took another
0.71 seconds, excluding the shared initial score calculation. The
adaptive variant including messages took 3.40 seconds. The comparison
to plain Live (0.30 seconds) spends extra inference. These are coarse
timings with warm caches and different allocations, including C++
startup in the first arm. Total elapsed 22.17 seconds. No LLM cost.

Keep these stronger baselines. A fixed algorithm still explains all the
improvement. Test edits to the learning procedure across fresh source
populations. One public law only. No private access or promotion.
