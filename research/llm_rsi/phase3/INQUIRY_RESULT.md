# Even choosing separately on every attempt lost to a fourth round

[12B plan](INQUIRY.md) at `3741314` · [public run 6802](inquiry-6802.json)
· [recount](inquiry_screen.py). The screen rules out training a
one-policy-per-build chooser for this menu on these starts. No
trained system, private observations or promotion.

| Selection | Proofs / 1,344 | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| Original Joint | 639 | 47.54 | 54.35 | 59.52 | 5 |
| Structural priority alone | 725 | 53.94 | 57.39 | 59.52 | 5 |
| Neighborhood, avoid recently queried regions | 813 | 60.49 | 65.39 | 69.05 | 6 |
| Spread, best fixed policy at one try | 822 | 61.16 | 66.59 | 70.24 | 6 |
| Hindsight per build, five preplanned policies | 854 | 63.54 | 70.49 | 73.81 | 6 |
| Hindsight per build, all 16 | 884 | 65.77 | 71.53 | 75.00 | 6 |
| Hindsight per graph, all 16 | 962 | 71.58 | 77.82 | 79.76 | 6 |
| Hindsight per start, all 16 | 994 | 73.96 | 78.31 | 79.76 | 6 |
| Neighborhood with four rounds instead of three | 1,025 | 76.26 | 79.18 | 80.95 | 8 |

Only one forecast held. Per-build hindsight lost to extra search.
Allowing all 16 instead of five bought **30 starts (2.23 points)**,
above the predicted two-point limit. Even taking the union over
all policies per start lost 80 starts and won 49 against the fourth
round. That control has a third more deployment allowance. This
screen has no teaching spend to reallocate, so it is a stress test,
not a compute-matched win. The union reaches only 67 of 84 graphs.
The fourth round reaches 68. Its rung scores are nonmonotone.

An independent GPT-6.3-Astra checker tested the trigger on 73,935
pairs, checked the maxima on small exhaustive cases and flagged
two limits. Different metric maxima need not share one assignment.
Also Spread charges repeated neighborhood exposure and uses outcomes.
The corresponding repeated-count control alone was absent. The
observed menu difference cannot isolate the value of answers. Panel
order checked separately in [teaching.py](teaching.py).

Single run, 22,848 starts with 14,628 distinct proofs checked within
jobs. Zero invalid acceptances. Wall time 29.76 s. The initial Joint
offers agree across policies. Only the 16 structural variants share
their first executed question. Next let discovery change what can
be proved in a step. Retain the reset test on the discovery procedure.
