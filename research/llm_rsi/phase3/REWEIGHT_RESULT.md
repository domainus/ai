# 20A · Six gains with fixed evidence

[Plan](REWEIGHT.md) at eba032e · [update record](gradient-rules-7601.json) ·
[public checks and solves](gradient-hits-7601.json). All eight mechanism
checks passed on one public key. The procedure itself stayed fixed.

| Peer weights | Correlation with correction | pass@1 | pass@4 | pass@16 | D* |
|---|---:|---:|---:|---:|---:|
| G0 | .273 | 48.97 | 51.89 | 52.95 | 20 |
| G1 | .355 | 52.92 | 56.07 | 57.47 | 20 |
| G2 | .503 | 58.81 | 62.86 | 64.06 | 24 |
| G3 | .616 | 62.72 | 65.90 | 66.84 | 27 |
| G4 | .681 | 63.37 | 66.07 | 66.84 | 27 |
| G5 | .728 | 65.98 | 69.44 | 70.83 | 27 |
| G6 | .762 | 67.48 | 71.05 | 72.22 | 27 |
| Best by blind validation | .754 | 67.57 | 71.02 | 72.05 | 27 |
| Static | .367 | 53.77 | 56.98 | 58.33 | 24 |
| First | .502 | 58.01 | 61.28 | 62.33 | 24 |
| Dense eigenvector | .075 | 37.71 | 40.17 | 41.32 | 20 |
| Sparse eigenvector | .152 | 41.81 | 43.97 | 44.79 | 20 |
| Double G0 search cap | .273 | 49.11 | 51.95 | 52.95 | 20 |
| Local only | — | 45.29 | 48.14 | 49.13 | 20 |
| Known correction | 1 | 77.82 | 81.18 | 82.12 | 32 |

Pass rates in percent. 48 new panels, two new solvers per panel,
six tasks each, 16 paired starts per task. G6 found 6,219 checked
assignments in 9,216 starts vs 4,513 at G0. At @16 it gained 136
tasks and lost 25. At rung 30 G6 got 49.15%, close to a threshold.
Of 48 panels 28 ended above .90 correlation and six below the
initial .273. No invalid cover. The largest absolute standardized
residual on the fresh agreement check was 1.284 rounded up.
The validator used only reports to pick Best. Knowing the correction
still leaves errors in the reports and finite search failures.

## What the comparison means

Astra's independent source review caught that First tries the default
transform only at step one. Its remaining variants omit the exact
G2 update. So also compare G6 with G2 directly. G6 won 35 panels on
the number of starts solved, lost 12 and tied one. It gained 67 tasks
and lost 20 at @16. This comparison uses more update steps. Only
Static and First match all six update and seven validation passes.

The review also identified a sharp scope limit. By the fresh first
moment, the population vector is a scalar times the Walsh spectrum
of the hidden correction. Normalizing eliminates a positive scalar
above the numerical floor. All panels permute and sign the same
spectrum, with ten tied largest magnitudes including the constant
and the eightfold product. The update commutes with invertible bit
changes and translations. Enumerating the 256 sign words gives
.994366 correlation after the first population step and the same
after every later step. Gains from reusing the observed matrix
therefore concern **finite data**. The nominal nine-coefficient
shrinkage prior is only an approximation. See [independent count
and moment checks](../../../tests/test_rsi_phase3_gradient_report.py).

51.53 seconds on the M5 Max, including 13.89 through lock. All
arms faced the same reports. Dense alternatives use a separate
eigensolve. Starts stop on success and elapsed times may differ.
No LLM edits, statistical confirmation or sealed access. Next
erase the panel weights too. Learn code for the update and try
that code from scratch against this fixed six-pass procedure.
