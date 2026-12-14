# 38C · Certifying the wrong pairing

**All 19 public diagnostics met. No recursive claim.** The old
model retained every company order it had just trained on, even
when the orders were random (1,920 clean company draws across
seven sizes). At small sample sizes refitting broke that lock by
making poor edits. A fixed regularizer alone removed much of the loss.

[Forecast and derivation](REFIT.md) at `91c8e9cd`, ledger 308.
[Receipt](refit-9137.json) with key 9136 Gaussian comparisons,
9137 practice panels and 9138 public transfer. One run, 35.88 s
including feature load. Each point uses 24 panels. Repeated roles,
multiple swaps per panel and paired channels preclude treating all
swaps as independent replications.

## Square boundary

For a prespecified swap at truth the Gaussian cost had these values.
The reduced mean integrates over the swapped rows. The reduced sign
rate uses actual sampled contrasts.

| Contrast shape | Reduced mean | Full mean | Reduced wins | Full wins |
|---|---:|---:|---:|---:|
| Common | 0.000 | −0.036 | 50.34% | 50.10% |
| Estimated from source roles | 1.380 | 1.489 | 60.99% | 62.11% |

On actual Qwen features at eight companies the true order survived
83.59% of individual swaps in the clean experiment, with mean cost
2.044. The second-moment model leaves 22.60 percentage points unexplained.
At sixteen it survived 99.94%. A favorable average comparison can
still yield a bad minimum among 28 candidates.

## One attempt to correct each company

Initial percentage of correct latent links and change in points.
The old-model test made zero edits. Both alternative tests refit the
model for each proposed swap, with λ=.0001 or .5 for selection only.
All final learners use the same readout.

| Companies | Clean initial | Refit | λ=.5 | Noisy initial | Refit | λ=.5 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 89.19 | -8.33 | -5.73 | 86.33 | -10.61 | -6.71 |
| 7 | 87.05 | -11.09 | +2.60 | 84.82 | -12.43 | +1.34 |
| 8 | 90.17 | -16.47 | +0.33 | 88.22 | -15.66 | +0.62 |
| 9 | 89.47 | -12.56 | +2.49 | 86.81 | -11.78 | +1.48 |
| 12 | 88.80 | +2.86 | +5.03 | 86.83 | +1.93 | +4.19 |
| 16 | 90.40 | +5.11 | +5.27 | 87.35 | +4.88 | +5.16 |
| 24 | 88.87 | +6.86 | +6.79 | 87.13 | +6.69 | +6.67 |

## Whole SQL assignment on new companies

Each final fit gets eight new companies per rung, sixteen tries.
Numbers are percentages. Gap is acceptance minus exact success in
points. At eight practice companies **no** method cleared the
50% threshold on even the easiest rung. At sixteen all cleared
only the four-pair rung. Exact pass rates depend on readout ridge,
which here is particularly unfavorable near the square boundary.

| Practice | Channel | Rule | @1 | @4 | @16 | Gap | False accepts |
|---:|---|---|---:|---:|---:|---:|---:|
| 8 | Clean | Old | 2.10 | 2.99 | 3.87 | -1.80 | 0.29 |
| 8 | Clean | Refit | 1.48 | 1.98 | 2.68 | -1.26 | 0.15 |
| 8 | Clean | λ=.5 | 2.51 | 3.33 | 4.17 | -2.29 | 0.15 |
| 8 | Noisy | Old | 2.00 | 2.81 | 3.65 | -1.56 | 0.29 |
| 8 | Noisy | Refit | 1.31 | 1.85 | 2.46 | -1.08 | 0.15 |
| 8 | Noisy | λ=.5 | 2.89 | 4.12 | 5.28 | -2.59 | 0.22 |
| 16 | Clean | Old | 18.44 | 22.84 | 25.74 | -15.26 | 0.22 |
| 16 | Clean | Refit | 20.92 | 25.58 | 29.02 | -17.61 | 0.19 |
| 16 | Clean | λ=.5 | 21.16 | 26.05 | 29.69 | -17.66 | 0.31 |
| 16 | Noisy | Old | 16.39 | 19.91 | 22.54 | -13.93 | 0.15 |
| 16 | Noisy | Refit | 18.59 | 22.72 | 26.19 | -15.19 | 0.22 |
| 16 | Noisy | λ=.5 | 18.47 | 22.78 | 26.26 | -15.22 | 0.37 |

The large negative gaps come from a stringent row-maximum check.
It rejects valid global assignments. These results give no basis
for a sealed run. The next learner needs both an independent test
of a proposed match and a better way to use a small panel.

[Readback](refit_check.py) checked all probe bits, stored orders,
clean latent counts, deployment bits and gates. NumPy emitted
floating-point warnings in `slogdet`. The artifact has only finite
values. Full Cholesky refits on 784 alternatives agreed on all
28 sampled menu decisions, including both channels and ridges.
Independent QR volumes for all 2,048 direct Gaussian panels gave
the identical aggregate win rates and mean differences below
5 × 10⁻¹⁴. No duplicate GPU run or sealed access.
