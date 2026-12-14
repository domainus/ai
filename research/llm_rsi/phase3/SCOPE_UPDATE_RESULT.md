# 37B · The pupil learned a better rule. Updating its test writer did not help.

[Precommit](SCOPE_UPDATE.md) at `98709eae` · [Strong evidence](lesson-strong-9118.json)
· [Blind evidence](lesson-blind-9118.json) · [checks](lesson_review.py).

**Stop before replication.** The advantage over G0 was real on this
public draw even after matching score scale. It did not require the
writer to improve. A frozen writer beat the evolving one on all three
pass rates in both modes. Replacing just the writer for the final
update helped too. The observed D* stayed at six. Neither mode
qualified. The private ladder was never used.

## Whole vendors on fresh pupil resets

Percent, equally weighted across the five sizes. D* uses @1. The
internal judge requires every row to choose its top match, so the
gap (acceptance minus exact success) can be strongly negative. FP is
the percentage of all trials both accepted and wrong. Scale is @1
after matching the G0 assignment score norm. One fit seed with four
books and 960 vendors. These contrasts are descriptive.

| Rule | Clean @1 / @4 / @16 | D* | Noisy @1 / @4 / @16 | D* |
|---|---:|---:|---:|---:|
| g0 | 37.99 / 47.24 / 53.33 | 6 | 35.09 / 44.16 / 50.73 | 6 |
| g1 | 39.88 / 48.37 / 54.48 | 6 | 36.13 / 44.72 / 51.46 | 6 |
| g2 | 41.50 / 49.99 / 55.73 | 6 | 37.48 / 46.03 / 52.60 | 6 |
| g3 | 43.64 / 51.80 / 56.77 | 6 | 38.29 / 46.58 / 53.54 | 6 |
| g4 | 45.53 / 53.28 / 58.13 | 6 | 39.61 / 47.65 / 54.58 | 6 |
| g5 | 45.92 / 53.43 / 58.23 | 6 | 39.91 / 47.40 / 53.65 | 6 |
| g6 | 47.08 / 54.10 / 58.85 | 6 | 39.62 / 46.79 / 52.71 | 6 |
| frozen | 47.12 / 54.18 / 59.69 | 6 | 40.96 / 48.36 / 54.27 | 6 |
| first | 47.59 / 54.67 / 60.10 | 8 | 39.90 / 47.35 / 53.33 | 6 |
| half | 47.81 / 54.83 / 60.10 | 6 | 40.34 / 47.66 / 52.50 | 6 |
| half0 | 47.23 / 55.21 / 60.94 | 6 | 40.13 / 47.64 / 53.44 | 6 |
| top | 41.80 / 48.74 / 54.17 | 6 | 35.89 / 43.45 / 49.17 | 6 |
| random | 36.93 / 44.26 / 49.79 | 6 | 30.21 / 36.76 / 41.77 | 4 |
| full | 40.05 / 47.21 / 52.60 | 6 | 33.76 / 41.45 / 47.08 | 6 |
| reuse | 48.07 / 55.31 / 60.42 | 8 | 38.89 / 46.66 / 52.29 | 6 |
| offline | 45.03 / 51.26 / 55.42 | 6 | 37.41 / 43.89 / 48.85 | 6 |
| long | 45.01 / 51.28 / 55.52 | 6 | 37.36 / 43.87 / 48.96 | 6 |
| isotropic | 40.05 / 46.62 / 52.08 | 6 | 36.09 / 42.45 / 47.71 | 6 |
| zero3 | 43.31 / 51.70 / 57.29 | 6 | 38.04 / 46.40 / 53.23 | 6 |
| one3 | 43.43 / 51.71 / 57.40 | 6 | 38.15 / 46.42 / 53.54 | 6 |
| zero5 | 46.36 / 53.85 / 59.06 | 6 | 40.57 / 47.54 / 53.85 | 6 |
| one5 | 46.52 / 54.02 / 58.75 | 6 | 40.09 / 47.17 / 53.54 | 6 |
| lag5 | 46.18 / 53.77 / 58.44 | 6 | 39.76 / 47.26 / 53.65 | 6 |
| zero6 | 47.27 / 54.12 / 58.75 | 6 | 39.89 / 47.22 / 53.12 | 6 |
| one6 | 47.43 / 54.36 / 59.27 | 6 | 39.75 / 46.99 / 52.40 | 6 |
| lag6 | 46.97 / 53.88 / 58.85 | 6 | 39.51 / 46.60 / 52.71 | 6 |
| selfg0 | 19.21 / 24.11 / 28.12 | 4 | 19.21 / 24.11 / 28.12 | 4 |
| selfg6 | 28.12 / 31.94 / 35.00 | 4 | 27.86 / 31.86 / 34.58 | 4 |
| shuffleg0 | 12.61 / 18.34 / 23.85 | 0 | 12.74 / 18.57 / 24.27 | 0 |
| shuffleg6 | 8.80 / 12.16 / 15.42 | 0 | 8.80 / 12.42 / 16.04 | 0 |
| emptyg0 | 21.67 / 28.14 / 33.75 | 4 | 21.67 / 28.14 / 33.75 | 4 |
| emptyg6 | 21.67 / 28.14 / 33.75 | 4 | 21.67 / 28.14 / 33.75 | 4 |

<details>
<summary>Unperturbed success, gap, false accepts and scale control</summary>

| Rule | Clean MAP | Gap | FP | Scale | Noisy MAP | Gap | FP | Scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| g0 | 40.83 | -24.47 | 1.33 | 37.99 | 38.23 | -22.50 | 1.60 | 35.09 |
| g1 | 42.71 | -25.43 | 1.32 | — | 38.96 | -23.48 | 1.13 | — |
| g2 | 43.44 | -26.11 | 1.78 | — | 38.96 | -24.85 | 1.41 | — |
| g3 | 46.35 | -28.88 | 1.33 | — | 40.31 | -25.63 | 1.33 | — |
| g4 | 47.50 | -30.68 | 1.25 | — | 41.77 | -26.43 | 1.24 | — |
| g5 | 47.81 | -30.27 | 1.15 | — | 41.67 | -26.41 | 1.31 | — |
| g6 | 48.02 | -31.93 | 1.22 | 44.06 | 40.83 | -25.47 | 1.54 | 37.55 |
| frozen | 48.12 | -31.43 | 0.82 | 44.30 | 41.77 | -25.81 | 1.67 | 38.76 |
| first | 49.38 | -31.87 | 1.15 | 44.61 | 41.56 | -26.44 | 1.43 | 37.48 |
| half | 48.65 | -32.02 | 0.58 | 44.73 | 42.08 | -26.89 | 1.22 | 37.68 |
| half0 | 49.58 | -30.95 | 1.03 | 44.26 | 41.98 | -27.03 | 1.03 | 37.92 |
| top | 42.81 | -28.73 | 1.21 | 40.01 | 38.44 | -24.80 | 1.35 | 34.02 |
| random | 37.19 | -25.57 | 1.17 | 35.43 | 31.67 | -20.08 | 1.94 | 29.11 |
| full | 41.46 | -27.45 | 0.90 | 38.82 | 35.00 | -23.95 | 1.09 | 32.79 |
| reuse | 49.69 | -32.56 | 1.22 | 45.38 | 39.90 | -26.97 | 0.70 | 37.01 |
| offline | 45.94 | -31.00 | 0.72 | 41.17 | 38.65 | -25.48 | 1.04 | 34.84 |
| long | 45.94 | -31.09 | 0.72 | 41.18 | 38.75 | -25.43 | 1.04 | 34.82 |
| isotropic | 41.56 | -26.58 | 1.63 | 38.22 | 37.40 | -24.55 | 1.80 | 34.34 |
| zero3 | 45.21 | -28.75 | 1.32 | — | 40.62 | -25.99 | 1.48 | — |
| one3 | 45.83 | -29.25 | 1.32 | — | 40.52 | -25.77 | 1.31 | — |
| zero5 | 47.71 | -29.95 | 1.15 | — | 42.50 | -27.20 | 1.04 | — |
| one5 | 48.02 | -30.21 | 1.35 | — | 41.87 | -26.36 | 1.30 | — |
| lag5 | 47.81 | -30.83 | 1.04 | — | 40.83 | -26.35 | 1.10 | — |
| zero6 | 48.96 | -31.50 | 1.12 | — | 41.25 | -25.48 | 1.54 | — |
| one6 | 49.06 | -31.39 | 1.12 | — | 40.52 | -25.54 | 1.45 | — |
| lag6 | 48.02 | -31.30 | 1.22 | — | 40.73 | -25.74 | 1.41 | — |
| selfg0 | 20.21 | -12.03 | 2.27 | — | 20.21 | -12.03 | 2.27 | — |
| selfg6 | 29.06 | -18.48 | 1.43 | — | 28.33 | -19.29 | 1.51 | — |
| shuffleg0 | 13.96 | -7.56 | 1.36 | — | 13.75 | -7.98 | 1.30 | — |
| shuffleg6 | 8.33 | -4.93 | 1.65 | — | 9.27 | -5.87 | 1.57 | — |
| emptyg0 | 23.65 | -12.62 | 1.41 | — | 23.65 | -12.62 | 1.41 | — |
| emptyg6 | 23.65 | -12.62 | 1.41 | — | 23.65 | -12.62 | 1.41 | — |

</details>

Clean @1 at eight tables reached 49.61%, narrowly missing the
threshold. Reuse reached D*=8 and the highest @1 by splitting
144 complete pairs into a book of 80 and 64 labels. The noisy
G6−G0 changes were +4.531, +2.630 and +1.979 points. The last
misses the registered two points. Noisy @16 peaked at G4 and fell
twice. The live minus strongest same-state swap differences on @1
at G3, G5 and G6 were +.208, −.592 and −.345 points clean and
+.137, −.658 and −.267 noisy. No intervention reached +.5.

Shuffling partners damaged the learned pupil. Replacing each
partner with the description itself gives a caution. Even that
pupil gained 8.91 clean points and 8.65 noisy points over its
own starting point. Those records carry feature geometry without
valid pairings. The empty-book equality verifies the data path.
It cannot exclude a learned similarity transform mediated by
unlabelled input. The pair-specific gain remains unresolved.

## Good local measurements, weak causal effect

| Diagnostic | Strong | Blind |
|---|---:|---:|
| Mean Fast / best over 1,536 rows | .99924 | .99561 |
| Worst observed ratio | .92863 | .85259 |
| Mean best / spectral upper limit | .93024 | .86621 |
| Predicted mean inner product | .08084 | .06007 |
| Actual mean inner product | .11755 | .09081 |
| Full label squared gradient | .18102 | .18194 |
| Actual with random splits and rows | .03097 | .02360 |
| Actual with Half on same parent | .10941 | .08760 |

All three diagnostic predictions passed. Inner products use the
[stated convention](SCOPE_UPDATE.md) and integrate over reply noise
at actual public labels. The leading-direction search nearly
maximized local model information. The simpler Half strategy gave
nearly the same measured alignment. Neither diagnostic prices
transfer to new roles.

Post hoc, the two writers' G6 questions coincided on 33/64 clean and
36/64 noisy rows counting complementary splits as identical. For
each set form the Gram H of its realized row gradients at the same
Live parent. The participation ratio tr(H)²/tr(H²) was 43.98 vs
34.59 clean and 45.95 vs 42.36 noisy for Live vs Frozen. Low
within-batch gradient diversity looks unlikely to explain the
last-step deficit. Cross-visit redundancy remains possible.

## Replay

Run `python -m research.llm_rsi.phase3.lesson_review` with the
[37A environment](SCOPE.md). It checked each recorded bit, all
reported rates from packed whole-vendor decisions, the gates and the
six Live hashes in each mode. The 37B trial module uses exclusive
creation. The two result files already exist. Reproduction needs a
clean destination. Strong and Blind took 11.02 and 11.00 seconds
after feature preparation. Live source training took .372 and .348
seconds, Frozen .370 and .344, Reuse .154 and .109. Each figure
for one arm excludes separate interventions and diagnostics.
No inference-time speedup is assumed.
