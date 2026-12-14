# 46B · A right answer about the program can be poor advice for its learner

[Prefix theorem and forecasts](FACTOR_MERGE.md) ·
[raw trials, counts and policies](factor-merge-9243.json).

The proof passed its checks. The forecast about **where** to
teach failed. Avoid beat Reward on length and one attempt for
both hand starts, missing on plain Qwen. It lost to Early on
all three. At 16 attempts Avoid lost to Reward every time.
Replace did lose to Avoid. Penalizing the proved step can help,
but learning to prefer one of its substitutes made things worse.

One reason to try a simpler rule next is an exact count. Against
the shortest sibling, the number of proved penalties is the
observed length gap plus the number of additions the merge saved
over that sibling. In 186,368 such comparisons, **44,640 of
44,924** penalties were already accounted for by the length
gap. The location still requires work. Early, however, uses
only the number and the first free disagreements with that
sibling. A version using just the gap would have missed 284
penalties on these trajectories. Its training path could differ.
Next instead compared paired attempts, saving an additional
110 over their better parents in 32,768 comparisons.

| Policy | @1 | @4 | @16 | D* | Excess | Tags | Fit candidates | Fit s |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| start | 15.43 | 31.21 | 47.92 | –/16/20 | 1.979 | – | – | – |
| both | 32.62 | 53.37 | 74.48 | 16/24/32 | 1.054 | – | – | – |
| best1 | 37.30 | 49.92 | 62.50 | 16/20/24 | 0.963 | – | – | – |
| best16 | 31.58 | 53.44 | 74.48 | 12/20/32 | 1.083 | – | – | – |
| qwen_reward | 30.14 | 45.09 | 57.81 | 12/16/24 | 1.172 | – | 9,158,651 | 10.51 |
| qwen_avoid | 29.36 | 41.09 | 50.52 | 12/20/20 | 1.196 | 2,663 | 9,136,058 | 9.29 |
| qwen_random | 30.76 | 43.75 | 53.13 | 12/16/20 | 1.196 | 2,887 | 9,189,456 | 8.79 |
| qwen_early | 32.26 | 44.39 | 55.73 | 16/16/24 | 1.153 | 2,774 | 9,154,187 | 8.17 |
| blend_reward | 33.14 | 56.24 | 77.60 | 12/24/32 | 1.053 | – | 9,351,011 | 5.15 |
| blend_avoid | 37.34 | 59.56 | 76.56 | 16/24/32 | 0.965 | 3,437 | 9,353,926 | 8.09 |
| blend_random | 33.40 | 53.16 | 72.40 | 12/24/32 | 1.045 | 3,250 | 9,341,230 | 8.92 |
| blend_early | 40.40 | 63.08 | 80.73 | 16/24/32 | 0.911 | 3,331 | 9,340,631 | 9.01 |
| blend_late | 34.80 | 55.00 | 72.40 | 16/24/32 | 1.047 | 3,236 | 9,361,268 | 6.97 |
| blend_replace | 20.64 | 41.60 | 59.38 | 12/20/24 | 1.800 | 7,005 | 10,088,335 | 6.04 |
| blend_next | 38.15 | 60.01 | 77.60 | 16/24/32 | 0.977 | 1,597 | 9,353,191 | 5.20 |
| blend_rejected | 39.88 | 62.96 | 80.21 | 16/24/32 | 0.907 | 8,379 | 9,350,186 | 6.77 |
| direct_reward | 35.12 | 57.68 | 76.04 | 16/24/32 | 1.006 | – | 9,332,011 | 3.39 |
| direct_avoid | 36.56 | 58.22 | 75.52 | 16/24/32 | 0.948 | 3,150 | 9,418,244 | 6.61 |
| direct_random | 36.98 | 60.93 | 80.73 | 16/24/32 | 0.946 | 3,329 | 9,303,379 | 7.30 |
| direct_early | 37.47 | 59.83 | 76.04 | 16/24/32 | 0.934 | 3,215 | 9,430,079 | 6.34 |
| direct_late | 35.61 | 58.74 | 77.08 | 16/24/32 | 0.994 | 3,353 | 9,396,363 | 5.95 |
| direct_next | 35.19 | 56.05 | 74.48 | 16/24/32 | 0.978 | 1,524 | 9,434,476 | 5.65 |

D* lists the maximum widths at half success for each retry
budget. The dash means no width reached half. Rates are in
percent. Excess is the mean number of additions beyond the
feasible reference. Best1 and Best16 refer to 46A's hand-rule
winners. Tags count individual penalties, including all free
disagreements for Rejected on charged paths. Each trained row
uses 16,384 trajectories. Candidate counts omit the extra
matching and gradient work. Fit seconds include that work and
warmup. Reuse the same 26,496 frozen Qwen tokens as in 46A.
Elapsed time after loading was 198.43 s. The argument for
exchange is about code length. Neither a location nor a loss
count is an unbiased credit estimate for the policy.

294,912 training programs, 219,136 combinations and 67,584
evaluation programs passed symbolic replay. All 22,552
within-budget acceptances were valid. Recomputed pass rates,
frontiers and excess from saved lengths and checked all 192
reference programs. No hidden access. Three new focused tests.
One public training draw. No learned updater or promotion here.
