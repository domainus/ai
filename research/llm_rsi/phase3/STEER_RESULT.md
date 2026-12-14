# 41B · A parent can steer a replacement and still lose by 11 points

[Locked plan](STEER_SQL.md) at `e28169c4` · [law](STEERING.md) ·
[clean replies](steer-strong-9173.json) · [4% flips](steer-blind-9173.json)

All five forecasts held in both modes. With 64 questions, choosing six
successive groups of questions instead of one raised final
pass@1 by 8.13 points clean and 6.60 with noise. **The best shortcut
beat this replacement by 11.87 and 11.09 points** and reached width
12 instead of 8. It simply used the source model to select lessons
with logits near 2. It needed zero additional database answers.
No promotion. A fixed policy produced these feedback gains.

## Results

Each of 32 pools measures the squared gradient residual at the target
and the Euclidean parameter error. Only the first two pools in each
direction teach a learner on the opposite fold. Lesson precision,
whole-migration pass rates, signed acceptance gap and unconditional
false accepts are percentages on these four runs. D* uses pass@1.
Direct policies are repeated within direction for averaging. One
source draw and one shared fold-7 panel of 1,344 vendors, 16 draws
each. Pools overlap and the four handoffs share data.

### Clean

| Rule | Residual² | Error | Precision | @1 | @4 | @16 | D* | Gap | False |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 409.98 | 1.054 | 94.73 | 43.40 | 48.23 | 51.80 | 8 | -0.56 | 7.67 |
| uncertain | 160.14 | 0.753 | 48.05 | 30.30 | 34.52 | 37.57 | 6 | -0.15 | 6.86 |
| batch | 120.57 | 0.706 | 75.78 | 38.55 | 43.33 | 46.78 | 8 | -0.82 | 7.39 |
| pair | 47.71 | 0.421 | 85.40 | 43.20 | 48.50 | 51.92 | 8 | -1.05 | 7.43 |
| even | 15.01 | 0.285 | 95.41 | 46.44 | 51.54 | 55.23 | 8 | -2.28 | 6.70 |
| six | 3.61 | 0.256 | 98.44 | 46.68 | 51.63 | 54.97 | 8 | -2.17 | 7.14 |
| online | 2.23 | 0.189 | 97.41 | 45.55 | 50.54 | 54.00 | 8 | -1.96 | 7.08 |
| batch65 | 144.42 | 0.681 | 95.65 | 44.90 | 49.66 | 53.09 | 8 | -0.74 | 7.83 |
| six65 | 111.89 | 0.359 | 97.71 | 46.05 | 51.19 | 54.65 | 8 | -3.05 | 6.84 |
| prior | — | — | 98.73 | 46.19 | 51.27 | 54.87 | 8 | -1.96 | 7.28 |
| tied | — | — | 99.61 | 52.68 | 57.64 | 60.94 | 12 | 5.68 | 12.20 |
| band | — | — | 84.08 | 58.55 | 64.34 | 68.04 | 12 | 0.92 | 9.88 |

### 4% flips

| Rule | Residual² | Error | Precision | @1 | @4 | @16 | D* | Gap | False |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 412.73 | 1.056 | 93.70 | 43.34 | 48.32 | 51.73 | 8 | 0.01 | 8.09 |
| uncertain | 251.42 | 0.795 | 61.52 | 34.90 | 38.89 | 41.85 | 8 | -0.95 | 6.90 |
| batch | 173.90 | 0.703 | 80.52 | 40.36 | 44.60 | 47.69 | 8 | -0.60 | 7.04 |
| pair | 68.18 | 0.462 | 92.82 | 43.74 | 48.44 | 51.80 | 8 | -1.00 | 7.56 |
| even | 22.17 | 0.337 | 92.53 | 44.56 | 49.45 | 52.79 | 8 | -0.81 | 7.78 |
| six | 14.06 | 0.300 | 97.61 | 46.96 | 51.94 | 55.17 | 8 | -0.75 | 7.71 |
| online | 5.18 | 0.220 | 96.68 | 44.91 | 49.69 | 53.01 | 8 | -1.12 | 7.94 |
| batch65 | 108.71 | 0.797 | 87.70 | 43.68 | 48.76 | 52.05 | 8 | -1.48 | 7.00 |
| six65 | 7.50 | 0.384 | 97.36 | 45.33 | 50.49 | 53.76 | 8 | -1.99 | 7.40 |
| prior | — | — | 97.17 | 45.26 | 50.25 | 53.65 | 8 | -1.71 | 7.67 |
| tied | — | — | 99.02 | 53.25 | 58.59 | 62.28 | 12 | 6.10 | 12.43 |
| band | — | — | 90.33 | 58.05 | 64.03 | 68.01 | 12 | 5.42 | 12.02 |

## Three different comparisons

* Six decreasing batches beat one on residual in all 32 pools in
  each mode and beat six even batches on 29 and 25. Pass@1 beat
  one in all four handoffs per mode but lost to Band in all four.
  Reading every reply before the next test improved residual again
  while **reducing** pass@1 in both modes. The schedule is fixed.
  The [law](STEERING.md) optimizes residual under stronger assumptions.
* Changing .30 to .65 preserves the source ranking. Yet clean six65
  had six residuals above 200, two above 900. This dominates the
  average. In a post-run check, both recipient feature matrices
  had rank 10 of 13. The proposal is a linear combination of three
  features, total differences equal the absolute imbalance plus twice
  the smaller difference, and the smaller bag size equals that smaller
  difference plus shared words. Centering and rescaling preserve these
  dependencies but change their coefficients across rooms. Project
  the target onto the null space of the recipient design. Its squared
  norm times the squared penalty is an unavoidable part of the
  residual, regardless of answers. With clean source this contributes
  just .123–.125 at .30 or .579–.586 at .65. It rules out exact
  coefficient copying and cannot explain the large errors by itself.
* Tied's clean lessons were 99.61% correct. Band's were 84.08% correct
  and trained a better solver with the same 512 pairs. This does not
  identify whether coverage, difficulty or another property helped.
  A pooled acceptance gap can hide broad errors. Band's largest
  absolute per-handoff rung gap was 29.9 points clean and 18.5 noisy.

[Runner](steer_trial.py) · [selection](steer.py). About 39 s per
condition after shared input construction. No new Qwen calls. I also recomputed every reported hit,
gap and false acceptance from the stored bits and checked all recorded
code digests against the worktree. The replacement received no coefficients or soft labels. The parent knew
the target, which could also be applied directly. These data do not
show learning how to improve the question policy or a gain from
replacing a capable parent.

## Independent challenge · post hoc

The Gemini 4 Neon High reviewer reproduced the exact table and found
no counterexample to the three theorems. I clarified the fractional
quantifier, the menu and the parity argument in [the proof](STEERING.md).
The original one-batch rule omitted the variance cost of selecting
each row. Add the estimated term $p(1-p)\|x\|^2$ at every choice,
for both schedules. This greedily minimizes predicted squared error
if the batch ended after that choice. It does not optimize the full
schedule. [Replay](steer_variance.py) · [results](steer-variance-9173.json).
The same pools, flip coins, splits and target .30. The replay
checked that the old mode reproduced all 128 original selections
of 64 rows for these arms.

| Mode | Batches | Residual² | Error | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 1 | 10.05 | .263 | 43.02 | 47.77 | 51.17 | 8 |
| Clean | 6 | 1.57 | .208 | 43.91 | 49.07 | 52.64 | 8 |
| Flips | 1 | 37.29 | .381 | 31.65 | 35.72 | 38.82 | 6 |
| Flips | 6 | 2.61 | .233 | 41.72 | 47.34 | 51.26 | 8 |

The clean single batch cut its residual by a factor of twelve.
Feedback retained a large residual advantage in both modes. Its
pass@1 increment was now **.89 points clean and 10.06 noisy**.
The clean two-point forecast fails under this change. Both new
six-batch rules lost to the original six, both lost to Band and
the noisy six even lost to random selection. The policy may correct
miscalibration on a fixed graph. These runs cannot separate that
effect from correcting label noise. Fitting scale and intercept may
spend questions for no ranking benefit. Neither the size of the clean
gain nor a general relationship between residual and transfer is robust.
