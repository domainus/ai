# 38D · A good fit to the data produced a poor verifier

[Lock](TIED.md) at `1c71a94a`, ledger 310. [Receipt](tied-9141.json).
**26/26 numerical and empirical checks passed. The feedback mechanism
failed.** Its negative forecast was that using its own new estimates
would make little difference. This was one public pilot in 67.7 s.

## Which comparison got easier?

Under the Gaussian model with known ρ=.16503, the exact invariant
binary test had a 97.07% predicted chance of identifying the better
order at eight companies. Requiring a choice among 29 hypotheses
reduced the expected accuracy to 88.72%. Simulation gave 88.43%.
Predicted 29-way rates at four, five, six and sixteen were 3.45%,
55.39%, 74.90% and 96.30%. At four, all invariant choices tie.

For the separate-scatter mean identity, direct 16-dimensional QR
at 9,16,32 rows gave .019, −.058, .033 (standard errors .011,
.055, .006), versus compression predictions .014, .027, .027.
The square check is too noisy to even establish the sign.

On 256 actual Qwen panels with seven correctly aligned companies
supplied by the organizer, the privileged source moment and the
fitted coefficient each got 205/256 correct. Confidence was 85.85%
and 84.87%, respectively. High (.96) got 251/256, with 99.93%
confidence. These tests have a known single-corruption design.
They are **not** an estimate of the training acceptance precision.

## Six opportunities to correct each company's pairs

No privileged background in this experiment. Fit re-estimates ρ.
Frozen uses its round-one value. Old and Separate use the two
regularized 38C scatters with fixed and refitted tests. Regular is
the pooled .96 rule with .25 ridge. Trace uses a source role statistic
for comparison only. Links measures latent old–new accuracy. The pass
columns score exact whole assignments by new learners. All rates in
percent. Gap is acceptance minus pass@1 in points. FP is the joint
fraction accepted and wrong.

| SQL | b | Rule | Links | @1 | @4 | @16 | Gap | FP | D* |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 8 | start | 89.39 | 17.38 | 20.70 | 23.66 | -14.23 | 0.80 | 4 |
| Clean | 8 | old | 89.39 | 17.38 | 20.70 | 23.66 | -14.23 | 0.80 | 4 |
| Clean | 8 | trace | 75.00 | 14.00 | 16.94 | 19.35 | -12.15 | 0.22 | 4 |
| Clean | 8 | fit | 75.00 | 13.99 | 17.01 | 19.57 | -12.14 | 0.22 | 4 |
| Clean | 8 | frozen | 74.93 | 13.96 | 16.95 | 19.42 | -12.10 | 0.22 | 4 |
| Clean | 8 | high | 93.23 | 18.35 | 21.65 | 23.96 | -14.72 | 0.52 | 4 |
| Clean | 8 | regular | 97.33 | 19.00 | 22.20 | 24.93 | -14.65 | 0.67 | 4 |
| Clean | 8 | separate | 93.16 | 18.16 | 21.40 | 24.26 | -14.47 | 0.80 | 4 |
| Clean | 16 | start | 88.87 | 24.20 | 28.62 | 31.32 | -19.11 | 0.13 | 6 |
| Clean | 16 | old | 88.87 | 24.20 | 28.62 | 31.32 | -19.11 | 0.13 | 6 |
| Clean | 16 | trace | 80.57 | 20.53 | 24.23 | 27.16 | -17.19 | 0.15 | 4 |
| Clean | 16 | fit | 80.79 | 20.50 | 24.25 | 27.08 | -16.86 | 0.15 | 4 |
| Clean | 16 | frozen | 80.70 | 20.51 | 24.21 | 27.01 | -16.80 | 0.15 | 4 |
| Clean | 16 | high | 99.67 | 29.39 | 34.43 | 38.69 | -22.21 | 0.58 | 6 |
| Clean | 16 | regular | 98.83 | 29.06 | 33.97 | 38.02 | -21.96 | 0.50 | 6 |
| Clean | 16 | separate | 99.54 | 29.40 | 34.29 | 38.24 | -22.00 | 0.58 | 6 |
| Noisy | 8 | start | 86.91 | 17.07 | 20.14 | 22.17 | -13.84 | 0.65 | 4 |
| Noisy | 8 | old | 86.91 | 17.07 | 20.14 | 22.17 | -13.84 | 0.65 | 4 |
| Noisy | 8 | trace | 73.01 | 13.36 | 16.00 | 18.30 | -11.43 | 0.30 | 4 |
| Noisy | 8 | fit | 73.21 | 13.32 | 16.02 | 18.38 | -11.54 | 0.30 | 4 |
| Noisy | 8 | frozen | 72.95 | 13.22 | 15.76 | 18.08 | -11.44 | 0.30 | 4 |
| Noisy | 8 | high | 88.38 | 16.89 | 20.08 | 22.54 | -13.27 | 0.79 | 4 |
| Noisy | 8 | regular | 94.30 | 18.26 | 21.57 | 24.11 | -14.26 | 0.67 | 4 |
| Noisy | 8 | separate | 88.54 | 17.81 | 21.15 | 23.88 | -14.57 | 0.80 | 4 |
| Noisy | 16 | start | 85.38 | 22.68 | 26.65 | 29.32 | -17.51 | 0.35 | 6 |
| Noisy | 16 | old | 85.38 | 22.68 | 26.65 | 29.32 | -17.51 | 0.35 | 6 |
| Noisy | 16 | trace | 78.52 | 19.97 | 23.42 | 26.12 | -16.34 | 0.15 | 4 |
| Noisy | 16 | fit | 78.61 | 19.88 | 23.36 | 26.04 | -16.02 | 0.15 | 4 |
| Noisy | 16 | frozen | 78.61 | 19.88 | 23.36 | 26.04 | -16.02 | 0.15 | 4 |
| Noisy | 16 | high | 96.06 | 27.31 | 32.54 | 36.38 | -21.00 | 0.37 | 6 |
| Noisy | 16 | regular | 95.15 | 26.83 | 31.59 | 35.27 | -20.24 | 0.44 | 6 |
| Noisy | 16 | separate | 96.37 | 27.42 | 32.74 | 36.53 | -20.68 | 0.66 | 6 |

The maximum Fit vs Frozen pass@1 difference was .11 points. In all
four cells the old-model regularized check retained the starting
orders. Stronger static rules solve almost all the latent links with
sixteen clean companies and still leave over 70% of deployments
unsolved on a single draw. The direct bottleneck is now the rule
that uses the recovered links. Measure that rule on independent
SQL requests, with a fresh learner for every practice panel.

Readback regenerated the 256 challenge indices and all public SQL
replies. It checked the packed trajectories, identical first steps
in Fit and Frozen, clean link counts, deployment estimates and gates.
The deployment verifier's high rejection rate remains unresolved.
No promotion, additional model calls or sealed access.
