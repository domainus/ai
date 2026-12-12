# What the ten-point bound measured

The [registered test](CYCLE3.md) compares **expected** acceptance minus
winner validity, conditional on each frozen model and the fixed 63 prompts.
The [report](REPORT.md) uses this quantity in its first paragraph. The
sample difference can exceed the bound. At width 64 there are 126 sampled
groups per seed and generation. The acceptance and validity indicators
are paired on the same winner.

| Width | Expected gaps outside ±0.10 | Observed gaps outside ±0.10 |
|---|---:|---:|
| 8 | 0 / 96 | 0 / 96 |
| 64 | 0 / 96 | 39 / 96 |

The largest observed absolute difference at 64 was 20/126, or 15.87%,
in seed 210 at generations 3 and 4. This is a significant distinction for
deployment. A uniform bound on a conditional mean supplies no guarantee
that every small batch stays below ten points.

A GPT 6.3 Astra checker reconstructed the outcomes from the retired files.
The two strictly certified endpoints were seed 202 row 25 and seed 204
row 9 (zero based). Their initial rank-preserving probability bounds were
0.001953 and 0.001323. Final path probabilities were 0.242831 and
0.013256. The three defined raw distinctness failures were seed 210 at
generations 3 and 4 and seed 214 at generation 5. The smallest unadjusted
paired p-value was 0.10506. All adjusted values were 1. No decision changed.
