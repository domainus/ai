# 37C · A full-label baseline beat the learned lesson writer

[Precommit](TRANSACTION.md) at `286bfda7` · [Strong](transaction-strong-9121.json)
· [Blind](transaction-blind-9121.json) · [replay](transaction_check.py).

All ten directional and interval forecasts held on one public draw.
**The teaching screen failed at both noise levels.** The six clean
steps improved the model. The interventions give no reason to credit
an improving test writer. A simpler system could spend the same number
of reply bits on direct labels and do substantially better. No sealed
test or promotion.

## Value of joining tests

* Of 384 transactions, Live joined 19 clean and 14 noisy. Total
  predicted information divided by that of the best 64 individual
  questions each visit was 1.00446 and 1.00315. Requiring every
  transaction to test both vendors gave .883 and .860 relative to
  each forced policy's own single-test comparator.
* At common assignment scale the Live advantage over Single at @1
  was +.19 / +.55 percentage points. Giving the writer twice as many
  individual replies at the same maximum SQL challenge count added
  2.74 / 2.39 points over Live. Direct beat Live by 6.66 / 8.12 points.
  Direct0, which keeps its initial question generator, beat Direct
  by another .81 / 2.63. These contrasts include training noise.
  Pricing optimality is local to the working product model.
* All spent 576 replies per visit on 144 fully indexed examples,
  fitting a symmetric scoring correction on the raw base K. It
  reached D*=8 at both noise levels, while Live stayed at 6.
  This baseline uses 144 instead of 128 dense gradient rows per
  visit-equivalent and fewer SQL challenges. It also bypasses the
  transfer book. No FLOP superiority follows.

## Equalized score scale

Whole-vendor pass rates in percent over five equally weighted rungs.
All fits finished before their respective public evaluations.
Zero, One and Lag plus a number indicate a one-visit writer swap
from the same parent with identical older training history. Lowercase
names match the JSON. The extra Direct trajectory is m0 through m5,
then direct. G0 here already has the common 128-example transfer book.

| Method | Clean @1 / @4 / @16 | D* | 4% noise @1 / @4 / @16 | D* |
|---|---:|---:|---:|---:|
| g0 | 37.09 / 45.72 / 52.92 | 6 | 33.82 / 42.50 / 49.90 | 6 |
| g1 | 38.97 / 48.41 / 56.67 | 6 | 34.51 / 43.52 / 50.94 | 6 |
| g2 | 40.50 / 50.82 / 59.27 | 6 | 35.18 / 45.10 / 53.23 | 6 |
| g3 | 41.56 / 52.38 / 60.94 | 6 | 35.26 / 45.25 / 53.33 | 6 |
| g4 | 42.99 / 54.39 / 62.81 | 6 | 36.13 / 46.00 / 54.17 | 6 |
| g5 | 43.46 / 54.89 / 63.13 | 6 | 36.07 / 46.14 / 54.58 | 6 |
| g6 | 43.83 / 55.43 / 63.33 | 6 | 35.56 / 46.04 / 53.96 | 6 |
| fixed | 42.99 / 54.49 / 62.29 | 6 | 34.49 / 44.50 / 52.19 | 6 |
| one | 44.08 / 55.38 / 63.54 | 6 | 34.99 / 45.35 / 53.33 | 6 |
| single | 43.64 / 55.51 / 63.75 | 6 | 35.01 / 44.50 / 52.60 | 6 |
| pairs | 42.56 / 53.00 / 60.42 | 6 | 35.03 / 44.88 / 52.60 | 6 |
| twice | 46.57 / 57.67 / 66.25 | 6 | 37.95 / 48.03 / 55.00 | 6 |
| direct | 50.49 / 62.58 / 70.83 | 8 | 43.68 / 54.82 / 63.54 | 6 |
| direct0 | 51.30 / 63.10 / 71.56 | 8 | 46.31 / 57.79 / 65.42 | 6 |
| scaled | 51.80 / 63.28 / 70.83 | 8 | 45.78 / 56.31 / 63.75 | 6 |
| metric | 35.10 / 44.16 / 51.25 | 6 | 33.44 / 42.44 / 49.69 | 4 |
| all | 62.59 / 74.16 / 81.35 | 8 | 52.12 / 63.40 / 71.67 | 8 |
| reuse | 44.25 / 55.17 / 62.92 | 6 | 33.04 / 42.75 / 50.21 | 4 |
| half | 37.19 / 47.09 / 55.21 | 6 | 32.92 / 42.37 / 49.38 | 4 |
| identity | 35.18 / 44.70 / 53.33 | 6 | 30.92 / 40.05 / 47.60 | 4 |
| zero3 | 41.67 / 52.48 / 60.83 | 6 | 35.23 / 45.08 / 52.81 | 6 |
| one3 | 41.98 / 52.82 / 61.15 | 6 | 35.39 / 45.77 / 53.75 | 6 |
| zero5 | 43.31 / 54.63 / 63.02 | 6 | 35.81 / 45.94 / 54.17 | 6 |
| one5 | 43.38 / 54.82 / 62.81 | 6 | 35.90 / 45.95 / 54.06 | 6 |
| lag5 | 43.52 / 54.97 / 63.02 | 6 | 35.84 / 45.88 / 54.27 | 6 |
| zero6 | 44.24 / 55.69 / 64.17 | 6 | 34.95 / 45.48 / 54.06 | 6 |
| one6 | 44.25 / 55.66 / 63.65 | 6 | 35.54 / 46.01 / 54.48 | 6 |
| lag6 | 44.11 / 55.77 / 63.96 | 6 | 35.20 / 45.82 / 55.10 | 6 |

Live lost all three clean swaps to at least one earlier writer. Its
largest noisy advantage against the best swap was .18 points at G5,
below .50. Native versus fixed-scale Live G6 @1 was 46.62 vs 43.83
clean, 37.58 vs 35.56 noisy. Both scales failed the rung, margin,
greedy and intervention tests. Both noisy paths also failed growth
and coverage. The all-row approval test undercounted successes by
26.17 / 23.14 points for fixed-scale Live G6. Joint wrong approval
was 1.58 / 1.15% of all attempts. A low false-approval rate alone
does not establish a calibrated verifier.

The clean and noisy experiments took 12.7 and 13.2 seconds after
common feature setup. The named fit times in the JSON exclude extra
swaps. The check reconstructed all training and transfer bit answers,
compared stored hashes across records, and checked rates and decisions.
It did not refit the models. The independent math review is separate.
