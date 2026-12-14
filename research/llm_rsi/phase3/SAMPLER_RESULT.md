# 45B · A stable importance weight was insufficient

**Public, one chain. Failed.** [Plan](SAMPLER.md) ·
[measurement](sample-proof-9225.json). Bounded weights protected
the reset. The last sampler delivered 353 successes with effective
count 334.7. The passive collection policy delivered 353 and
334.5. A pupil trained on G6 beat the exploratory policy by
4.66 points at @1 but lost 1.30 to the first pupil. No weak run.

| Teacher | C ratio | SE Δ (pp) | Hits | Effective | @1 | @4 | @16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| g0 | 1.0000 | 0.00 | 332 | 332.0 | 43.62 | 81.90 | 97.92 |
| hot | 1.2630 | 0.41 | 382 | 255.0 | 43.91 | 82.14 | 98.44 |
| demo | 2.0000 | 0.65 | 595 | 162.0 | 44.60 | 82.61 | 97.40 |
| g1 | 0.9910 | 0.11 | 338 | 331.2 | 44.66 | 83.24 | 97.40 |
| passive | 0.9902 | 0.16 | 353 | 334.5 | 43.65 | 81.75 | 97.92 |
| active | 0.9844 | 0.15 | 346 | 331.1 | 43.16 | 81.39 | 96.35 |
| clone | 1.1117 | 0.32 | 370 | 286.4 | 43.78 | 82.51 | 97.92 |
| raw | 0.9939 | 0.13 | 350 | 337.9 | 43.59 | 82.84 | 98.44 |
| g2 | 0.9893 | 0.13 | 347 | 335.7 | 44.34 | 83.35 | 98.44 |
| g3 | 0.9895 | 0.13 | 347 | 333.6 | 44.21 | 82.60 | 97.40 |
| g4 | 0.9923 | 0.15 | 349 | 332.2 | 43.39 | 82.48 | 97.92 |
| g5 | 0.9898 | 0.16 | 346 | 327.1 | 44.04 | 82.60 | 97.92 |
| g6 | 0.9866 | 0.15 | 353 | 334.7 | 43.36 | 82.26 | 97.40 |
| plain | – | – | – | – | 38.70 | 76.84 | 94.79 |
| prior | – | – | – | – | 78.06 | 93.27 | 96.88 |

The common 4,096-case reference sample gave 916 successes.
The SE is for the paired difference in **second moments** in
hundredths, before dividing by the reference. For G6 the estimate
was −.00300 ± .00153 (one SE). Its ratio to Passive was .9963,
far short of the 5% gate. The Demo mixture almost doubled the
estimated second moment despite producing the most successes.
Teacher hits and effective counts come from the separate 1,536
reset attempts. Effective count is squared sum over sum of squares
of path weights, not a count of independent training decisions.
G6's largest pupil weight was 1.6014, below the bound 2.

The last three columns are percentages on new larger problems.
Plain and Prior deploy the exploratory and unscaled Demo policies
directly. Every pupil and Plain reached 28/32/0 gates on
10/12/16 wires. Prior reached 36/48/64. All 21,107 accepted
deployments passed replay. Zero validity gap. G1 was the only
half-point record. All three forecasts held. Small paired
differences on this single public trajectory carry no claim of
statistical superiority.

### Cost and limits

Each trained sampler used 6,144 attempts. Charge the identical
shared G1 in full. Mixed, Passive, Active, Clone and Raw evaluated
1,579,793 / 1,570,238 / 1,587,748 / 1,602,097 / 1,579,140 legal
actions. Generation plus fit took 4.03 / 3.91 / 4.33 / 4.09 /
2.67 s. Passive also scored the changing proposal for correction.
The entire public test took 72.3 s. Timings vary with menus,
success and execution order. Fits used a finite step budget.
27 of 28 logged source fits reached the 40-step cap. The Qwen
programs were reused from 9181, so this measures a fitted head
over existing features. There were no new model calls.

Teacher adaptation here preserves the pupil's population target.
It can change the variance and finite-fit bias. Even a perfect
sampler for this objective would still teach imitation of
exploratory successes, and estimating the mean well need not
estimate the gradient well. [44D](RESIDUE_RESULT.md) also largely
rewarded sharpening, as the independent 44D review noted.
Its fixed count of draws allowed different amounts of distinct
information. Neither experiment establishes a general limit.
