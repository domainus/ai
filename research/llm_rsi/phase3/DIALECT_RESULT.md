# Six improving rounds can come from a fixed learner

**19A · feedback forecast passed, fixed alternatives stronger.**
[Protocol](DIALECTS.md) at 7ff7c1d · [training and maps](dialects-7501.json)
· [transfer](dialects-counts-7501.json) · [code](dialect_screen.py).
One public seed. No LLM, meta-training or sealed exam.

Updating the collector after each block gave **159 → 244 → 374
→ 592 → 695 → 915 → 1,173** solved starts out of 2,304 on the
same 144 larger tasks. At 16 starts, the number of covered tasks
grew 19 → 26 → 32 → 44 → 53 → 65 → 84. Each step lost some
previously covered tasks, including nine at G5. D* went from no
rung to 14. The collector, fitted from its own successful pairs,
solved 24, 37, 49, 56, 75 and 87 of 144 new practice destinations
per block. This is feedback on a solver under one fixed estimator.

| Method | Solved pairs | Alignment | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|---:|
| G0 | — | 0 | 6.90 | 10.65 | 13.19 | 0 |
| G0, extra search | — | 0 | 9.55 | 13.39 | 15.28 | 0 |
| Static | 130 | .294 | 28.82 | 31.96 | 34.03 | 10 |
| First | 200 | .432 | 35.03 | 39.28 | 41.67 | 10 |
| Self | 321 | .572 | 50.91 | 55.68 | 58.33 | 14 |
| Trace | 259 | .466 | 40.28 | 45.38 | 47.92 | 12 |
| Hybrid | 423 | .697 | 55.03 | 58.37 | 59.03 | 14 |
| Fixed Norm collection | 423 | .762 | 64.76 | 69.90 | 72.92 | 18 |
| Easier training data | 652 | .854 | 68.19 | 71.77 | 72.92 | 18 |
| Privileged training constructions | 864 supplied | .916 | 78.60 | 82.46 | 84.03 | 20 |
| True U | — | 1 | 82.81 | 85.12 | 86.11 | 20 |

Solved pairs require both witnesses. Alignment is the mean
Frobenius inner product with the generating U divided by 12,
computed after learning, with no normalization of abstentions.
Swapping Self's maps among schools reduced final pass@1 to 8.07%.
The formula Norm on its own at deployment got 36.24%. Each
learner sees 36 training pairs in each of 24 schools with new
hidden relations, and each destination size uses a fresh market.
On paired pass@1 Self won 19 schools and lost four vs Static.
It won six and lost 15 vs Norm. Extra has 28 additional selections
on each of 2,304 starts vs 41,472 total practice selections in cap.
The run took 9.04 seconds after kernel load. Self used 29,208
practice selections vs 27,922 for Norm. Costs in the records
include source work during training, with separate source counts
during testing. No invalid assignment passed the checker.
Caps are matched among data collectors, actual costs differ.

## A stronger fixed learner can skip the practice search

Independent GPT-6.3 Astra review of the mathematics, generator
and proof extraction supplied this objection. Reproduced after
the first comparison. [Implementation](profile_bp.py) ·
[intervention](dialect_review.py) · [observations](dialects-bp-7501.json).
For row i let qᵢ=Pᵢᵢ and v=(I−P)y. Both are computable from X.
Given construction membership j in {0,1}, the row equals
(j−vᵢ)t plus an independent Gaussian vector of coordinate variance
qᵢ since PPᵀ=P. After integrating t its coordinate variance is

    hⱼ = qᵢ + (j−vᵢ)²s²/d.

For positive variances the log density ratio for membership vs
nonmembership is

    (d/2) log(h₀/h₁) + (||Zᵢ||²/2)(1/h₀−1/h₁).

The code uses a 1e−9 variance floor. This is a marginal signal
where both events are possible. It ignores the prior odds and
correlations. Correction to the protocol wording at Norm.
Under zero shift the squared norm has mean dqᵢ and SD
sqrt(2d)qᵢ. The specified score used its fixed centering and
scale verbatim. It is not standardized under that null.

Use this signal clipped to ±6 or a fixed comparator in the
[18B messages](CREW_SCREEN.md). At each of 12 sweeps floor the
denominator at 1e−5, divide return messages by their geometric
mean, clip to [1e−4,1e4] and take the geometric mean with the
old messages. Recompute outgoing worker masses. For each worker
average its fraction of the total mass at each job it supports.
This p sums to b by counting br job masses divided by r. It
need not give a feasible fractional solution. Use Zᵀp on both
sides of all 864 pairs. Infer the map from those summaries.
Deployment is unchanged, including source searches.

| Signal | Alignment | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| Zero | .298 | 18.88 | 22.92 | 27.08 | 0 |
| Norm | .735 | 65.19 | 68.86 | 70.14 | 18 |
| Row ratio | .775 | 67.10 | 70.87 | 72.22 | 18 |

These use no training selections. Each uses 12 message sweeps
and a final flow computation over 663,552 edges in total across
the tables, plus matrix work. The three fits together took 6.84 s,
8.44 s including tests. This is a substantive alternative use of
the same data, with different operations. A future matched trial
must charge both kinds of work. No selection of a winning action
from test answers. The two comparisons set public engineering
targets only.

The next test should vary the rule that learns U from a blank
start on fresh schools. Strong comparisons include recomputing
that rule from static soft evidence and directly blending fixed
Norm with map guidance. Improving the estimates of U in the
same school is insufficient.
