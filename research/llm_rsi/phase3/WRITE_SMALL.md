# 34G · Smaller edits preserve some gains but cannot explain the margin

[Replay](write_small.py) · [mean rates, installed words and juries](write-small-9060.json)
· [original experiment](WRITE_RESULT.md). Post hoc on public 9052–53.
Use 9060 only for shuffling. At each of the six **actual** starting
programs, recompute the recommendation from its 48 trials. Change
1, 4, 8 or 16 disagreeing instructions with highest absolute score.
Also use the same caps on one shuffled order. Exact ties keep the
initial bit. Apply the original strict jury, then measure every
previously unscored survivor on the same 12 resets. This costs extra
evaluations. Later starts are unchanged. These are isolated
interventions, **not** eight new training paths.

Mean change over the incoming program in pass@1 percentage points,
including zero when the jury rejects. Distinct arms share cases.

| Mode and role | Full | 1 | 4 | 8 | 16 | Shuffled 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Strong direct |−.074|−.140|−.081|−.364|−.301|−.270|−.040|−.356|−.139|
| Strong recipient |+.115|+.284|−.053|+.157|+.108|+.179|+.092|+.059|+.116|
| Blind direct |−.009|+.002|−.045|−.115|+.332|−.008|+.064|+.141|−.031|
| Blind recipient |+.060|+.171|+.003|+.098|+.059|+.039|+.015|+.081|−.098|

One ordered change helped reset editors on average. In Strong only
G4 and G6 survived. Both hurt direct solving. In Blind the one-bit
gain cost .141 points of mean recipient @16. The largest **single**
recipient @1 among all installed sparse alternatives across all
six decisions was 33.057% Strong and 18.996% Blind. Neither could
beat the pre-existing fixed ridge by a point (33.924 and 19.758%
required). Randomizing over these procedures before seeing a case
cannot exceed the largest rate. This bound excludes new trajectories,
new probes and per-case selection. No general impossibility claim.

Extra public scratch 9061, 320 installations at 64 streams, sizes
3–10. The best observed mean @1 over 11 fixed ridge strengths was
41.93% / 20.27%. Starting from either the leader or ridge, testing
disjoint random group flips and merging strict improvements missed
those values under all 14 schedules tried. Tuning scratch only.
No private access. The archived replay took 208 seconds.
