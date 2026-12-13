# 34D · Rewarding better edits did not produce sustained gains

[Plan](EFFECT.md) · [Qwen programs](tutor-menu-9030.json) ·
[training lock](effect-fit-9031.json) · [Strong](effect-strong-9033.json)
and [Blind](effect-blind-9033.json) direct counts · corrected recipient
[Strong](effect-40-strong-9033.json) and [Blind](effect-40-blind-9033.json)

**All four public screens failed.** With noisy feedback, optimizing
for the next optimizer helped it slightly relative to the direct
objective. The same procedure lost 4.50 points on planning. With
exact feedback both differences were negative. No late revision
beat all four replacements by the required .2 points on recipients.

## What the objective changed

Pass@1 / pass@4 / pass@16 in percent. Each row averages two
training paths on the same 16 public recipients, each with eight
sizes and 32 reports per size. One recipient gets one edit for the
whole ladder. Reuse the same reports across 16 restarts.

| Mode and job | G0 | G6 direct objective | G6 editing objective | D*, editing G0 → G6 |
|---|---:|---:|---:|---:|
| Strong planner | 45.46 / 78.43 / 95.08 | 47.61 / 79.01 / 95.03 | 45.79 / 78.56 / 95.00 | 4 → 4 |
| Strong recipient | 46.74 / 78.82 / 95.01 | 46.90 / 78.83 / 94.92 | 46.61 / 78.73 / 94.96 | 4 → 4 |
| Blind planner | 36.62 / 73.30 / 95.59 | 38.01 / 74.01 / 95.81 | 33.51 / 70.49 / 94.80 | 3 → 3 |
| Blind recipient | 36.44 / 72.90 / 95.57 | 36.44 / 72.92 / 95.54 | 36.63 / 72.96 / 95.30 | 3 → 3 |

Unedited recipient @1 was 44.49% Strong and 35.80% Blind. The G0
editor already beat both. Strong accepted zero and three self-edits
in its two paths. Blind accepted three and two. Blind recipient @1
went 36.442 → 36.442 → 36.442 → 36.457 → 36.513 → 36.537 → 36.630%.
Both training paths favored the editing goal here by .183 and .189
points over the direct goal at G6. Neither pooled job cleared the
three-record test. G6 Blind recipient practice optimism was 16.71
points, evaluator forecast gap .15 points, zero broken certificates.

Every path used the same exogenous 69 sets per round and fresh paired
juries. Each tested program received both rewards. The direct reward
uses a different bank of 96 installations. The editing reward includes
an intervening training step for eight separate students using 69
configurations on 12 installations and 12 new follow-ups apiece.
Both banks were run for each arm. Changing the reward changes which
feedback is used, which proposals follow and which ones pass.

## Could a better selector have passed with these choices?

Let y(a,i,d) be mean pass@k for deployed procedure a, recipient i,
size d. Any selector choosing once per recipient, even after seeing
the data, averages at most

    mean_i max_a mean_d y(a,i,d).

For each recipient its score is bounded by the largest row mean.
A distribution over rows gives a convex combination and obeys the
same bound. Choosing each maximizing row attains equality. This
includes mixing fits. The ceiling applies only to the 57 Strong or
58 Blind **reset-evaluated** procedures plus no edit. It excludes
other programs, including intermediate control states. See
[integer computation](effect_bound.py) and [held-out check](effect_cross.py).

| Mode and k | Best fixed | Per-recipient ceiling | Short of fixed + 1 pp | Hindsight by size¹ | Held out by size² |
|---|---:|---:|---:|---:|---:|
| Strong 1 | 46.983 | 47.772 | .211 | 48.785 | 46.687 |
| Strong 4 | 78.942 | 79.547 | .396 | 80.498 | 79.009 |
| Blind 1 | 36.871 | 37.737 | .135 | 38.858 | 36.630 |
| Blind 4 | 73.293 | 74.160 | .133 | 75.620 | 73.204 |

Strong's best fixed procedure used raw covariance. Blind's used
covariance with an indicator for the best score. Blind **could** beat
the weaker fixed ridge by one point in hindsight. ¹Select a single
row per recipient and size to maximize the sum of @1 and @4. This
uses outcomes. ²For each k choose per size from the other 15
recipients only. It lost the large hindsight gain. This check tests
one specific rule. The evidence does not exclude other designs.

## Correction and audit

The first recipient run used 36 streams and cost 14 during its
workshop instead of 40 and 16. An independent GPT-6.3 Astra
reviewer caught this. That run gave G6 @1 of 46.34% and 37.24%
under the editing objective and 46.46% and 37.06% under the direct
one. Its [extra range experiment](effect-range-9033.json) shares
the mismatch. Keep both as off-plan evidence. In particular the
original ceiling relative to ridge does not carry over to Blind.

The [correction](EFFECT_REPAIR.md) at 7dbf8540 changed only the
affected workshops. It preserved the [training lock](effect-fit-9031.json),
the cases, the variant assignments, the deployment tapes and
every unedited control count. All 32 corrected workshop receipts
show 40 streams, cost 16, 16 installations. A second independent
GPT-6.3 Astra audit recomputed the four deficits, conditional bounds,
held-out rates and objective differences at 297cec5e. The results
share public data already seen during diagnosis. No private access.
