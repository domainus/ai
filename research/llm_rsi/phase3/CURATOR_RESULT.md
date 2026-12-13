# 32A · Better training data survives the reset

[Plan frozen at 7fbed4a8](CURATOR.md) · [public records](curator-paths-8802.json)
· [practice calibration](curator-curve-8801.json)

On one public population the blind loop built better solvers six times
in a row. Replaying all its data from scratch gave an even better
result. The learning algorithm stayed fixed. Its two uses of a learned
weight vector were both consequential.

## Reset the solver after every edit

Each row uses the same 96 new report batches in a different dimension
and seven harder network widths per batch. Search starts are paired.
The first two columns count new training successes out of 192 and
cumulative examples. No planted assignments or true training directions
went to Blind. The strong teacher reveals the direction on success.

| Blind | New | Total | pass@1 | pass@4 | pass@16 | D* | Best swap @1 / @4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | | 0 | 4.75% | 7.12% | 9.08% | 0 | |
| G1 | 8 | 8 | 5.39% | 7.80% | 10.27% | 0 | |
| G2 | 20 | 28 | 10.48% | 14.64% | 17.71% | 0 | |
| G3 | 25 | 53 | 16.64% | 23.97% | 30.06% | 0 | 13.28% / 19.27% |
| G4 | 43 | 96 | 27.29% | 39.53% | 48.81% | 0 | 23.33% / 33.32% |
| G5 | 61 | 157 | 39.15% | 54.33% | 66.82% | 12 | 33.44% / 46.61% |
| G6 | 87 | 244 | 50.54% | 67.86% | 78.27% | 20 | 44.07% / 60.62% |

Each swap starts from the same incoming program and replay archive.
At G6, collecting with G0 or G1 dropped @1 to 43.85% or 44.07%.
Changing the reader alone dropped it to 43.45% or 43.67%, with identical
fresh assignment hashes. That second comparison measures the price of
stale gradient factors. The learner does ordinary projected optimization.
A fixed algorithm implementing that objective reproduces Live exactly.

## Which part carries the result?

| Blind final policy | pass@1 | pass@4 | pass@16 | D* |
|---|---:|---:|---:|---:|
| G0, double search | 8.08% | 10.67% | 12.65% | 0 |
| G0 collector | 16.59% | 22.68% | 28.12% | 0 |
| G1 collector | 26.76% | 37.45% | 47.47% | 0 |
| G0 reader | 28.77% | 39.66% | 47.77% | 0 |
| G1 reader | 30.25% | 41.99% | 52.08% | 12 |
| Fit from G0 on G0 collection | 18.13% | 26.00% | 32.29% | 0 |
| Fit from G0 on G1 collection | 28.64% | 40.22% | 50.60% | 0 |
| Live | 50.54% | 67.86% | 78.27% | 20 |
| Fit from G0 on Live collection | 52.23% | 70.25% | 80.65% | 32 |
| Given true law | 75.58% | 96.53% | 100.00% | 64 |

**Blind passed its diagnostic, Strong missed D*.** Strong achieved
75.22%, 96.22%, 99.85% and width 64. Its best restricted rates were
72.67%, 93.96% and 99.26%. Both reached the last rung. Keep that failure.
All six joint increases and four fork wins also held in Strong.

Blind had no invalid accepts. All 244 training successes happened to
recover the planting. The final 5,434 legal starts out of 10,752
included 24 alternative witnesses. At @16 the final solver lost 6 of
61 initial boards and 16 from G5. Growing coverage does not imply
retention on each board. A paired recount checked 61 sets of raw counts,
cost caps, source hashes, per-rung estimators and intervention receipts.
The run took 50.72 seconds.

Live used 63,967 training branches and 2,344 example-gradient evaluations.
Fixed used 71,626 and 836. The joint fit on Live used 5,856 gradient
evaluations and depended on its adaptive collection. These are diagnostic
ablations with the same search caps and different update costs.

An independent gpt-6.3-astra critic found no fork or counting error.
It proposed using the extra expected degree of planted options to rank
candidates before DFS. Test this shortcut with identical branch caps
and a verified-only archive. For algorithm transfer, discard **all**
source weights too. Require the edited procedure to learn new sources
on a different population faster than this fixed optimizer and its
graph-informed variants. No language model was needed here. Keep the
sealed ladder closed.
