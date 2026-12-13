# Better probe labels helped. The system did not learn a better way to use them.

[11B plan](SHORTLIST.md) at `a2e6460` · [one public pass](shortlist-6702.json) ·
[recount](shortlist_trial.py) · [equal-size swaps](peers-6702.json).
**Failed.** Keep the sealed gate closed. The views share proposals,
half the review cases, all six reset builds and 210 transfer graphs.

| Teacher | Hits / 3,360 | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| Old, allow duplicates | 2,012 | 59.88 | 71.08 | 81.90 | 5 |
| G0, unique pairs | 2,151 | 64.02 | 74.43 | 82.38 | 6 |
| G0 plus search | 2,358 | 70.18 | 81.99 | 90.00 | 6 |
| Hand, productive by common neighbors and paths | 2,378 | 70.77 | 81.54 | 89.05 | 6 |
| Full, first edit | 2,249 | 66.93 | 77.77 | 85.24 | 6 |
| Full, evaluate edits separately then stack | 2,316 | 68.93 | 79.17 | 84.76 | 6 |
| Full, replace whole rules | 2,123 | 63.18 | 74.75 | 84.29 | 6 |
| Full G6, archive | 2,275 | 67.71 | 75.46 | 82.86 | 6 |
| Full G6, rotate labels | 2,113 | 62.89 | 71.15 | 77.62 | 6 |
| **Full G6** | **2,207** | **65.68** | **74.46** | **80.00** | **6** |
| Scout, evaluate edits separately then stack | 2,294 | 68.27 | 77.00 | 83.33 | 6 |
| Scout, replace whole rules | 2,123 | 63.18 | 74.75 | 84.29 | 6 |
| Scout G6, archive | 2,232 | 66.43 | 75.30 | 82.86 | 6 |
| Scout G6, rotate labels | 2,132 | 63.45 | 70.67 | 76.19 | 5 |
| **Scout G6** | **2,237** | **66.58** | **75.46** | **82.38** | **6** |

Full improved on four transitions with 2,151, 2,249, 2,251, 2,260,
2,211, 2,201 and 2,207 hits. Scout scored 2,151, 2,077, 2,158,
2,158, 2,158, 2,202 and 2,237. All three forecasts held. G0 gained
139 over Old, Full changed four of five post-first decisions from Bank
and lost 68 to Archive. Changes to the learning procedure mattered.
The winner of Full's fourth contest added six practice points by
penalizing shared facts for similar degrees and paths. On transfer
it lost 49 hits. Compared with G0, Full added 224 starts and lost
168, losing all successes on ten graphs. It reached rung six with
245 hits out of 480. Hand had 308 there and 182 at seven.

## Did a student need its own records?

Rotating the labels cost 94 and 105 hits for Full and Scout. This
breaks some feature associations. It leaves each graph's rates
intact. Archive changes both amount and source of data. Following
independent GPT-6.3-Astra review we ran a separate **post hoc**
[swap](shortlist_peers.py). Keep every menu, base policy, proof key
and test graph. Give each G6 and Hand reranker each of the other five
288-observation tables in turn. No additional model calls.

| Method | Own @1 | Other @1 | Own @4 | Other @4 | Own @16 | Other @16 |
|---|---:|---:|---:|---:|---:|---:|
| Full | 65.68 | 66.36 | 74.46 | 75.70 | 80.00 | 82.48 |
| Scout | 66.58 | 66.91 | 75.46 | 76.52 | 82.38 | 82.57 |
| Hand | 70.77 | 70.45 | 81.54 | 79.95 | 89.05 | 85.71 |

Other is the mean of five cyclic permutations. All five exceeded
Full's own pass@1. They reuse the same six builds. Hand suggests
a possible benefit on retries. This tests only fitting the residual.
The base policy always learns from its own probes. No evidence here
that the evolved recipes exploit student-specific information.

## Cost and checks

123.05 s (39.71 setup, 4.72 review, 13.86 reset, 64.76 transfer).
Practice reviews ran 1,692 starts, 1,332 distinct certificate checks
within the batches. Transfer ran 70,560 starts, 39,823 checks. The
separate swaps took 59.87 s for 50,400 starts and 33,914 checks.
Zero invalid completions. A checker disagreement aborts by design.
No timing or hardware speedup assumed. The protocol charges every
reserved trial, including identical policies run once per batch.

The reviewer supplied a pass@4 boundary case where rounding could
reject an exact two-point gain. After the run, we switched the gate
to rational arithmetic and added that example. All decisions are
unchanged. For a receipt recount without search or model execution,
run `python -m research.llm_rsi.phase3.shortlist_trial --seed 6702 --check`
and `python -m research.llm_rsi.phase3.shortlist_peers --check`.
No private data. Next test feedback specific to a changing proof state.
