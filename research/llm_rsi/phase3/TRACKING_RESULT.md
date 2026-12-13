# 31C · What does a revision buy?

[Public protocol](TRACKING_TRIAL.md) 7db8c309 · [single pass](tracking-8711.json)
· [finite certificate](SIX.md) · [proof](CHAIN.md).

A fixed algorithm that rewrites a measurement rule six times reaches
at least .99565 success probability in the 72-reading model.
Every method limited to five planning rounds has prior success
probability below .007796. Both are finite inequalities. Simulated
success was 65,493/65,536 for 10 + 2 and 65,053/65,536 for 8 + 4.
The result **separates opportunities to revise**. It cannot separate
a learned revision procedure from a fixed algorithm making good use
of those same opportunities. The dependency between successive
calibration programs was imposed in this construction.

## Does noise accumulate as predicted?

The full chain is harder than predicting each first revision.
Each cell shows the fraction attaining signed correlation at least
one half on that link. Final absolute counts are in the last column.

| Reads | First forecast | 1 | 2 | 3 | 4 | 5 | 6 | Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 + 4 | 0.05293 | 0.05249 | 0.00002 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0 |
| 4 + 4 | 0.63372 | 0.63731 | 0.28448 | 0.11575 | 0.04596 | 0.01791 | 0.00768 | 503 |
| 5 + 4 | 0.90662 | 0.90784 | 0.79556 | 0.69194 | 0.59932 | 0.52219 | 0.45323 | 29703 |
| 6 + 4 | 0.97696 | 0.97765 | 0.95117 | 0.92549 | 0.89987 | 0.87581 | 0.85260 | 55876 |
| 7 + 4 | 0.99433 | 0.99409 | 0.98798 | 0.98189 | 0.97577 | 0.97026 | 0.96465 | 63219 |
| 8 + 4 | 0.99860 | 0.99863 | 0.99721 | 0.99638 | 0.99535 | 0.99411 | 0.99263 | 65053 |
| 10 + 2 | 0.99990 | 0.99980 | 0.99960 | 0.99951 | 0.99944 | 0.99933 | 0.99934 | 65493 |

All first-link forecasts were within .00360. All four endpoint
inequalities held. These are snapshots. A later link can recover from
a miss, as the last two counts for 10 + 2 illustrate. No multiplication
of marginal success rates or first-failure censoring enters the estimates.

## Axis and one-round checks

[Tracking model](TRACKING.md), 16,384 paths per cell. Units are
scaled where the raw limit vanishes. All eight tolerances held.

| Quantity | Prediction | d = 2048 | d = 32768 |
|---|---:|---:|---:|
| Below · d E R | 2.666667 | 2.644349 | 2.698677 |
| Equality · √d E R | 0.477989 | 0.484442 | 0.472738 |
| Onset · E R | 0.171112 | 0.171206 | 0.170433 |
| Switched · E R | 0.271286 | 0.271103 | 0.271221 |

[Optimal static calibration](STATIC.md), 4,096 panels per row.
Mean squared signal after spending a fraction on pilot measurements.

| d | Worlds | Equal | Pilot weighted | Given true strengths |
|---|---:|---:|---:|---:|
| 16777216 | 42 | 0.34333 | 0.85280 | 0.99040 |
| 1099511627776 | 682 | 0.33298 | 0.96231 | 0.99646 |

At the larger dimension pilot weighting reached 96.57% of the
known-strength statistic, 2.89 times equal weighting. Both thresholds
held. This samples exact sufficient-statistic laws with floating point
arithmetic. A panel at dimension 2⁴⁰ did not execute that many
individual probes. Simulation took 7.86 seconds. It provides no GPU
speed or real task performance claim.

Four independent gpt-6.3-astra checks covered the tracking derivation,
adaptive lower bound, static converse and finite proof with sampler.
The chain reviewer proposed the pilot strategy. We extended its
optimality proof to unrestricted inner probes in a single round.
The last reviewer recomputed the bounds at high precision, including
the smallest derivative bound above 1.21. Seven focused tests include a
coupled vector step, raw pilot reduction and the exact certificate.
Use the moving-direction lesson as a design constraint, not a new
benchmark. Next compare competing revision procedures with the same
adaptation rights on actual solver resets. Public only, no promotion.
