# 42B · The rule transferred, but later self-edits did not win

**Public screen failed on Exact.** Stop here. Leave 9185–87 unused.
No sealed tasks or model updates. A new optimizer did help a new solver.
Most of that effect depended on which Qwen edits were available.
One early update beat six at finding single-attempt solutions.

[Locked design](RADIUS.md) · [two search histories](radius-fit-9182.json) ·
[fresh starts](radius-reset-9183.json) · [public outcomes](radius-test-9184.json)

| Search used to train a fresh solver | pass@1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|
| G0 | 42.71 | 66.03 | 82.91 | 48 |
| G1 | 44.19 | 67.60 | 84.15 | 48 |
| G2 | 44.45 | 68.22 | 85.22 | 48 |
| G3 | 44.58 | 68.41 | 84.94 | 48 |
| G4 | 45.33 | 68.66 | 84.70 | 48 |
| G5 | 45.76 | 69.41 | 85.45 | 48 |
| G6 | 45.31 | 69.23 | 85.69 | 48 |
| Fixed outer search | 44.22 | 68.31 | 84.96 | 48 |
| Freeze outer search at G1 | 45.91 | 69.48 | 85.64 | 54 |
| Slope | 43.54 | 66.78 | 83.32 | 48 |
| Flat, continue | 48.82 | 69.60 | 83.82 | 54 |
| Flat, keep winner | 49.87 | 70.83 | 84.08 | 54 |
| Restart, continue | 47.14 | 70.15 | 84.80 | 54 |
| Restart, keep winner | 46.93 | 71.86 | 86.91 | 54 |
| Demonstrations | 48.95 | 72.36 | 87.30 | 54 |
| Next options | 39.33 | 65.06 | 82.23 | 48 |
| Beam, raw | 39.26 | 63.09 | 81.45 | 48 |
| Beam, distinct | 40.63 | 62.11 | 80.86 | 48 |

All figures are percentages except D*, the largest gate count with
at least 50% pass@1. Beam cells are single runs at widths 1, 4 and 16
within the corresponding expansion caps. All other cells use the
hypergeometric pass estimator on 16 restarts per map. Two banks of
32 Qwen programs share training maps, reset draws, tapes and 512 public
transfer maps. Six paired resets per bank measure sensitivity to the
pupil training draw, with only one outer training draw.

## What changed

* In bank A, pass@1 went from 42.35 to 43.42. Only two of six
  fresh fits improved. In B it went from 43.07 to 47.19, with six
  improvements. The effective number of directions, the reciprocal
  sum of squared normalized exp(2L) weights **before** normalizing
  each Gaussian probe, went from 32 to 4.77 and 4.61.
* Only G1 and G4 set half-point records. At G3, G5 and G6 replacing
  only the outer searcher for one step gave Live margins of
  −0.10, +0.70 and −0.26 points over the better of zero and lag.
  Only one intervention cleared half a point. Freezing the editor
  at G1 still updates the target rule for six rounds.
* G6 gained 14,237 attempts and lost 11,688 vs G0 out of 98,304.
  Of 6,144 reset–map pairs, 329 went from at least one hit under
  G0 to none in 16 attempts under G6. At depth 54 G6 scored 49.45%, Flat
  with continued search 53.30%, demonstrations 54.69%.
* The unused one-input test would have overestimated G6 by **14.44
  points**. Exact replay checked every circuit. No wrong circuit
  earned an exact pass.

A radius is unsigned but bank-specific. Concentrating it can point
to a good edit without carrying its sign. Flat could keep both the
sign and the magnitude. Its winning solver lost 1.05 points when
given the same three extra updates. The stronger result is the
frozen one. Demonstrations used 512 known construction paths and
serve as a shortcut with different information.

Fit took 70.5 s for all arms and forks, resets 21.3 s, and scoring
185.3 s for all stochastic solvers plus 2.4 s for beams. Check
[fit](radius_fit.py), [reset](radius_reset.py), [score](radius_score.py).
A separate count from the hit histograms reproduced every row and
checked paired changes, expansion caps and the two file links.

## Independent challenge

Gemini 4 Neon reproduced the duplicate-free example J and flagged
clipping as a possible source of apparent protection. Checking the
actual six Live update lengths gives 1.82, 1.82, 1.82, 1.82, 1.76,
1.18 in A and 1.82, 1.82, 1.65, 1.46, 1.74, 1.58 in B. A constant
shift of L does not change the directions but can change future
clipping. Adding a stay-put comparator leaves **no** fork above
half a point. The changes from the preceding version were +0.13,
+0.43 and −0.46 points at G3, G5 and G6.
The actual Slope rule floors 8 and 7 coordinates out of 32 at −2.
It discards the signs, later gradients and all jury scores. Restart
compares scores on different juries. Flat uses only each visit's
winner. Neither comparator is an upper limit on direct search.

The protocol set both shortcut multipliers before the fit. The
demonstration sample size and regularized conditional fit were
implementation choices recorded with the reset. They do not affect
the negative decision. The training input hashes omit the seed
helper and menu reader, both unchanged since the design commit
`fb01d513`. No fresh model generations or learning-rate sweep
followed the transfer result.
