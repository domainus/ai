# 38A · Gains in matching did not survive the optimizer reset

[Protocol](CARRY.md) at 59244f82. One public fit in each channel on
the same random vendors. [Strong receipt](carry-strong-9130.json)
and [Blind receipt](carry-blind-9130.json) hold the replies, digests,
timings and paired outcomes. **No promotion.** Both channels missed
the direct and second-reset gates. The private ladder remains unused.

| Exact pass@1 (%) | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strong new heads |9.70|19.25|36.70|52.25|61.13|65.20|67.25|
| Blind new heads |9.70|18.70|33.78|47.32|55.72|59.84|61.50|
| Strong new optimizer |21.85|21.81|21.49|20.81|20.15|19.38|18.61|
| Blind new optimizer |20.24|20.29|20.12|19.71|19.19|18.64|18.17|

## Which intervention mattered?

Direct pass@1 and pass@4 rose at every visit. Against the ordinary
log optimizer the final @1 differences were **+.28 and −.30 points**.
Replacing only the direction transform at the second step of G3,
G5, G6 cost −.08, +.04, +.07 points in Strong and −.07, −.07,
−.18 in Blind against the best of three replacements. These are
one-draw differences. No replacement cleared the .5 point test.
D* reached 16 / 12, tied by Log. With just the transformation
transplanted into a new optimizer, D* stayed at 4. The final
change from a fixed identity update was −3.25 / −2.07 points.

| Final pass@1 / @4 / @16 (%) | Strong | Blind |
|---|---:|---:|
| G0, oracle envelope at 4/16/64 |12.15 / 14.08 / 15.70|12.15 / 14.08 / 15.70|
| Live |67.25 / 77.83 / 84.30|61.50 / 71.29 / 78.42|
| Log |66.97 / 77.26 / 83.63|61.79 / 71.48 / 78.50|
| Long |65.83 / 76.84 / 83.56|61.72 / 72.33 / 79.39|
| Plain |64.03 / 72.86 / 79.02|55.25 / 63.04 / 69.20|
| Flat |56.27 / 65.73 / 71.73|47.38 / 54.92 / 60.27|
| Static |65.04 / 75.48 / 82.22|59.57 / 69.02 / 75.67|
| Early |66.98 / 77.46 / 84.08|61.57 / 71.43 / 78.57|
| Inverse |65.67 / 75.88 / 82.59|61.22 / 70.97 / 77.68|
| Stress |66.90 / 77.47 / 84.00|60.41 / 69.91 / 76.79|
| New optimizer, identity |21.85 / 25.80 / 28.50|20.24 / 24.32 / 27.83|
| New optimizer, final Live |18.61 / 22.15 / 25.07|18.17 / 21.86 / 24.55|

The all-row checker missed the gap limit. At G6 approval minus
success was −45.38 / −42.43 points. Wrong approvals accounted for
.42 / .44 points of all draws. At n=20 and 24 there were no
approvals despite exact solves. The failure is excessive rejection.
Approval is diagnostic and never changes assignment selection.

## Direction and prediction

The last incoming log width was 7.571 / 7.271. Self-application
moved the normalized direction .274 / .297 (angle bounds .612 /
.596 in distance units). The estimated spectral effective rank
of incoming P fell from 128 to 34.1 / 37.4. Each channel met the
five coarse forecasts including head growth, proximity to Log
and the one-sided transfer test. The last test allowed a loss.
Forecast success supplies no positive evidence for the mechanism.

[Replay](carry_check.py) checked input bits, angular bounds,
paired searches and all packed rates without relearning the weights.
Training all arms took 1.18 s per channel, second resets 1.41 /
.95 s and assignment tests 19.86 / 20.21 s after common feature
loading. This compares logical budgets on cached Qwen features.

**Next question.** The self-update gives extra weight to directions
that rotate widely separated eigenvectors. How much of that energy
reappears in an independent practice gradient? Test a filter that
retains reproducible components, then check if the filter can improve
the next filter on unseen SQL data.
