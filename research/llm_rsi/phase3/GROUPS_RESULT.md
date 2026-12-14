# 37D · A better solver, a verifier that helped once

One public fit, [precommit](GROUPS.md) e878f9f3.
[Strong](groups-strong-9124.json) and [Blind](groups-blind-9124.json)
store the SQL paths, verifier coefficients, checkpoint digests and paired
outcomes. **Both screens failed.** No sealed test.

## Credit assignment

| Scale-matched pass@1 (%) | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strong solver |21.27|28.14|33.50|39.93|45.41|49.86|53.63|
| Blind solver |21.27|27.77|31.50|38.14|43.57|48.15|52.55|
| Strong new pupil |37.60|35.20|40.69|41.17|41.59|40.03|41.02|
| Blind new pupil |35.99|35.07|38.19|38.57|39.49|40.74|39.73|

The original solver crossed from D*=4 to 8. At G3, replacing only
the active verifier on the same guesses cost **2.57 / 1.70** points
against the best older replacement (Strong / Blind). At G5 the
corresponding differences were +.14 / −.34. At G6 they were −.14 / +.05.
At raw scale the three effects were +2.73, −.25, −.17 and +1.73,
−.58, −.09. Only the early intervention cleared half a point.

Every reset pupil started at zero and learned on a common outside
proposer's guesses on fresh vendors. The G6 verifier improved all
three rates over the G0 verifier, but the best fixed grouping rule
matched or beat G6 on @1. D* stayed at 6. The test measures the value
of verifier changes on a different proposal distribution. It cannot
separate useful calibration from a lucky selection on this draw.

| Deployment (%) | Strong @1 / @4 / @16 | Blind @1 / @4 / @16 |
|---|---:|---:|
| Original solver G6 |53.63 / 66.30 / 73.75|52.55 / 64.61 / 72.50|
| Fixed starting solver as collector |43.67 / 54.68 / 61.56|41.95 / 52.44 / 60.21|
| Active, current confidence |50.38 / 62.20 / 69.69|49.22 / 60.18 / 68.23|
| Hedge |52.52 / 64.88 / 72.81|53.50 / 65.97 / 73.85|
| Learn2 |53.63 / 66.30 / 73.75|52.82 / 64.38 / 71.67|
| Yield |48.20 / 60.51 / 68.33|51.48 / 63.91 / 72.60|
| All, 128 replies |39.45 / 50.03 / 58.02|34.13 / 43.92 / 50.73|
| Extra, 512 replies |59.21 / 71.04 / 78.23|47.53 / 59.36 / 67.81|
| Reset G0 |37.60 / 47.22 / 54.06|35.99 / 46.12 / 52.60|
| Reset G6 |41.02 / 51.72 / 58.75|39.73 / 50.53 / 58.54|
| Reset Hedge2 |41.13 / 51.13 / 59.06|40.33 / 50.78 / 58.13|
| Reset Extra |42.66 / 53.85 / 61.56|38.62 / 49.17 / 56.77|

G6 internal acceptance minus ground-truth solve rate was −29.41 /
−29.67 points, wrong and accepted 1.46% / 1.03%. On reset those
were −23.99 / −24.51 and 1.14% / 1.26%. The unanimous row-max
diagnostic remains far too conservative. Direct G6 raw @1 reached
57.64% / 55.96%, reset 43.91% / 42.71%. No raw-scale pass either.

## Forecast and budget

Both noise settings gave the same exact anonymous width sequences.
All vendors gave **1, 1, 2, 2, 2, 3, 3**. The higher-confidence
half gave **2, 2, 2, 3, 4, 4, 4**. All predicted accuracies were
within .045. The top-half G4 forecast failed in both settings.
We forecast .736, only .014 below the asymptotic switch. Instead
3,196 and 3,149 of 4,096 guesses were correct, both above
3(4,097)/4. The fourth slot added .0572 / .0339 intact rows per
anonymous group before flips. Point error tolerance alone cannot
certify the width. These anonymous forecasts concern a separate pool.

In actual teaching, the difficulty discount suppressed almost all
width changes. Live used 768 pairs in Strong and 728 pairs plus 40
singletons in Blind. Its Strong G6 weights matched Learn2 exactly.
It used 1,536 / 1,496 individual SQL tests for 768 replies each and
taught 918 / 854 examples with 0 / 17 errors. Yield bought 1,079 /
1,153 examples yet trained worse. Hedge used 1,582 / 1,579 tests.
All used 768 and Extra 3,072. All had 24 learner steps, with
different numbers of training examples. Live training including
eight swap branches took .67 / .73 s, Hedge .31 / .30 s. Total
including monitors was 14.17 / 14.46 s after common feature loading.
The reply-matched comparison favors learning on specific tests over
full labels. It supplies no FLOP-matched win.

[Audit](harvest_check.py) replayed the bit paths and packed rates
without refitting, checked proposal hashes across resets and swaps,
and checked the First/G3 intervention identity. The next question is
whether *optimizing a change to the learner itself* against later
examples can improve what new learners do with the same information.
