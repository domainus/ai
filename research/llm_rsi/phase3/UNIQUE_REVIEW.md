# Independent scope checks on the SQL reset and budget

Gemini 4 Neon at `2c1e82ab` confirmed [36B](UNIQUE_TRAIN.md)'s
conditional identity and [36C](UNIQUE_CAPACITY.md)'s hard-depth
region, rounded bounds and simultaneous uncertainty calculation.
These are diagnostics. No claim of promotion.

## One reset can hide gains

The earlier [summary](UNIQUE_TRAIN_RESULT.md) reported a selection of
rows. All recipient scores follow, including the best learned control.
Their data are in the [Strong](unique-strong-reset-9098.json) and
[Blind](unique-posterior-reset-9098.json) files. Each triplet is
@1 / @4 / @16 in percent.

| Teacher | Strong | Blind |
|---|---|---|
| g0 | 60.00 / 75.79 / 87.33 | 60.00 / 75.79 / 87.33 |
| g1 | 60.00 / 75.79 / 87.33 | 60.20 / 75.98 / 87.33 |
| g2 | 60.02 / 75.99 / 87.74 | 60.00 / 75.79 / 87.33 |
| g3 | 60.02 / 75.99 / 87.74 | 60.00 / 75.79 / 87.33 |
| g4 | 59.45 / 75.45 / 86.77 | 58.62 / 75.08 / 87.04 |
| g5 | 60.00 / 75.79 / 87.33 | 60.00 / 75.79 / 87.33 |
| g6 | 60.00 / 75.79 / 87.33 | 60.00 / 75.79 / 87.33 |
| fixed | 60.00 / 75.79 / 87.33 | 60.00 / 75.79 / 87.33 |
| first | 60.00 / 75.79 / 87.33 | 60.94 / 76.31 / 87.30 |
| qwen | 60.00 / 75.79 / 87.33 | 60.00 / 75.79 / 87.33 |
| search | 60.00 / 75.79 / 87.33 | 60.00 / 75.79 / 87.33 |
| lm22 | 60.35 / 76.01 / 87.21 | 60.69 / 76.42 / 87.82 |
| extra | 99.95 / 100.00 / 100.00 | 99.95 / 100.00 / 100.00 |

First freezes the **teaching** policy after G1 but continues to fit
its solver for all six visits. Its Blind terminal recipient gained
.934 points @1 over G0. Both G4 recipients regressed. Strong G1 lost
the reset jury by one case. The common incumbent got 43.75% there vs
39.90% on a different calibration draw. Blind G0 grades vary with
its opponents because their tests change the common posterior. These
are shared draws, so no conclusion about the population of new juries
follows from the identical G0 and G6 selections.

Recomputing the correlation across the 12 logged teachers of average
lesson advantage with best jury edit gives −.716 Strong and −.773 Blind.
The first input contrast is nonpositive by design. The fit lacks an
intercept, then coefficients are clipped and rescaled. This correlation
could involve scale as well as a change in downstream test values.
The conditional squared-loss identity cannot adjudicate that or
predict the winner of a noisy jury. Its calibration tolerances were
larger than the grade difference, and the contrast tolerance followed
from the two marginal tolerances. The grader uses the training prior,
which excludes three keys. Deployment scores use exact matching.

## Average and maximum cost differ

The reviewer supplied a sharp warning. The 36C restriction is on
**every attempt**. With arbitrary binary questions and an expected
cost limit, allow lengths 17,20,24,27 for k=3,4,5,6, shortening
6,717,0,9,5 leaves respectively by one. For counts m and shortened
counts s the sum Σ(m+s)2^(−length) is exactly one. Place leaves in
order of increasing length on consecutive dyadic intervals. All
left endpoints align, so these are disjoint codewords. Query their
bits. Expected length Σ(length−s/m)/4 equals
508733807/23191740 = 21.93599… for perfect recovery. This is an
unrestricted code. SQL legality would need a separate construction.
The case for an extra deployment test in 36C uses the actual fixed
cap of 36B. The 24-query @1 estimate also cannot locate a population
crossing precisely. The uncertainty radius exceeds the forecast margin.
