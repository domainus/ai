# 34E · Lower test error did not pick the best planner

[Locked predictions](PANEL.md) at 0c87958f ·
[all 192 public installations](panel-9041.json) ·
[exact checks](panel_certificate.py)

All four predictions passed. Relative error in mean squared score
error was at most 1.36%. On new client reports, averaging exactly over
fresh fallback, the exchanged design with a shared code improved
7.51 percentage points over random testing. Moving from one to six
partitions gained 2.13. Shared beat fresh by .35 on expectation
and trailed it by .03 on realized pass@1. No noisy arm lifted D*
above four. The results agree with the rank obstruction. These
comparisons change more than rank, so they do not isolate its effect.

| Calibration and test procedure | Predicted / measured MSE × 10⁶ | Expected | @1 | @4 | @16 | D* | Practice − @1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random, exact | 0 / 0 | 46.84 | 46.82 | 78.36 | 94.30 | 4 | 11.24 |
| Exchange, exact | 0 / 0 | 49.76 | 50.22 | 79.20 | 93.96 | 5 | 11.18 |
| Random, iid guesses | 1378 / 1395 | 38.07 | 38.30 | 73.61 | 94.11 | 4 | 7.85 |
| Exchange, iid | 1378 / 1386 | 40.98 | 41.26 | 75.25 | 93.98 | 4 | 8.52 |
| Exchange, balanced | 269 / 270 | 45.36 | 45.41 | 77.14 | 94.32 | 4 | 10.64 |
| Exchange, shared code | 244 / 240 | 45.58 | 45.62 | 77.28 | 94.51 | 4 | 10.92 |
| One partition | 224 / 223 | 42.96 | 43.15 | 76.65 | 94.47 | 4 | 9.86 |
| Two partitions | 224 / 223 | 44.76 | 44.85 | 76.99 | 94.65 | 4 | 10.88 |
| Six partitions | 224 / 225 | 45.09 | 44.99 | 76.80 | 94.08 | 4 | 11.11 |
| Exchange, fresh code | 224 / 225 | 45.23 | 45.65 | 77.20 | 94.26 | 4 | 10.48 |

Rates in percent. Last column in points, using the final independent
practice check with ordinary iid guesses in noisy arms. No broken
certificates. All 80 SQLite spot checks agreed. The forecast of
the paid client schedule's success differs from realized @1 by
at most .47 points. Average client scores use all reports. The
@k columns average 1 − C(16−hits,k)/C(16,k) per report from
the stored base-17 counts. All comparisons reuse the same portfolios.
Reports and trials are dependent. One public key, no significance
claim. Total 5.8 seconds including the rank checks. Templates were
reused, no equal wall-time claim. The hashes bind the original run
at 0c87958f, before clarifying one certificate docstring.

## Further consequences from independent review

An independent GPT-6.3 Astra reviewer reimplemented the exchange
rule by minimizing squared overlap with other rows. Centered ranks
for unrestricted, one, two and six partitions were 47, 41, 47, 47.
The least unresolved Gram eigenvalues were about 6.8983, 0,
2.3662 and 4.3717. The reviewer independently reconstructed
the forecast by expanding in products of signs.

* **Rigidity at the maximum rank.** Under the hypotheses of (2),
  if zero excess and centered rank n−m+1 both hold, Z has rank
  exactly m−2. All column outer products lie in a space spanned
  by Z and P of dimension at most m−1. Choose m−1 independent
  signs on one optimal trial. Their outer products are independent
  and hence span that space. In coordinates of this basis every
  other outer product is diagonal under congruence, so every sign
  vector is a signed copy of a basis element. In the sum giving
  u m P/(m−1), scale the basis vectors by square roots of their
  multiplicities. On the range of P the resulting square matrix
  times its transpose is scalar identity, so its columns are
  orthogonal with equal length. All multiplicities are u/(m−1)
  on this trial and on every other optimal trial. This proves the
  necessity of the partition structure for attaining this rank.
  An unused stream after arbitrary balancing would give one
  extra independent constraint on the centered rows. Its group
  contains a used stream, so its indicator is outside the span
  of the m−1 group indicators. Equality excludes this.
* **Scalar scores.** For independent sign flips shared across
  reports, conditional on the missing sets, each covariance is
  2⁻ᵗ times (1) for the c common unresolved coordinates under
  uniform placement. So a simultaneous minimizer of (1) also
  minimizes this sum given the sizes, among these placements.
  Cross-trial covariances are different. Independent fresh flips
  kill them, shared flips need not. No ordering of the final
  learned schedules follows. Exact scores are a reference.
* **Limit on tightness.** At m=6, u=5, r=2 the integer lower
  bound in (1) is zero. Four possible words cannot each occur
  1.5 times. Counts 1,1,2,2 minimize the loss, giving 1/144.
  Choose five different balanced columns modulo sign. On every
  pair the intersection of the two three-sets is either one or
  two, attaining these counts. This corrects an overbroad
  docstring. The proof only used the guaranteed construction.

These are fixed tests. The next question is whether learning to
choose the experiments that generate a revision helps the system
make its next revision. A comparison to fixed adaptive methods
and a reset of the recipient remain necessary.
