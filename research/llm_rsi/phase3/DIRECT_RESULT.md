# 31B · Longer fixed collection removes almost all remaining room

[Prediction and method](DIRECT.md) 0004058 · [public measurements](direct-8703.json).
After reallocating the same 2,880 ordinary readings to 192 exercises
of 15 readings each, a fixed G0 collector and one joint fit reached
39.09% at one attempt, 55.40% at four. Blind Greedy reached 29.79%
and 42.91%. The prediction held. Even the old pooled moment at that
allocation beat Strong Greedy. The adaptive advantage over short
static collection does not survive this challenge.

| Reads | Worlds | Visits | Moment @1 | Joint @1 | Joint @4 | Joint @16 | Source correlation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 576 | 3456 | 19.39 | 26.58 | 38.35 | 47.54 | .8184 |
| 11 | 261 | 3132 | 33.61 | 38.97 | 55.28 | 66.82 | .9969 |
| 11 | 288 | 3456 | 34.19 | 38.99 | 55.29 | 66.89 | .9976 |
| 15 | 192 | 3072 | 34.31 | 39.09 | 55.40 | 67.04 | .9989 |
| 15 | 216 | 3456 | 34.57 | 39.09 | 55.40 | 67.04 | .9990 |
| 23 | 125 | 3000 | 34.08 | 39.09 | 55.42 | 67.11 | .9990 |
| 23 | 144 | 3456 | 34.84 | 39.10 | 55.42 | 67.11 | .9992 |

Rates in percent. Shorter rosters for each length obey both budgets.
Giving the joint fit the true tests made no difference. The estimated
tests and coefficient hashes matched in all seven cases. Even at five
readings the new estimator raised @1 by 7.19 points on the same data.
Across the four full allocations the average diagnostic signal strength
rose from .00556 to .13022, .27145 and .43191. The controller could
gain information simply by probing longer.

All comparisons use fresh tasks with the same public law as 31A.
Known program 8,417/21,504, 15-read joint fit with both caps 8,405,
Strong and Blind Greedy 7,164 and 6,407, Strong and Blind Qwen 3,863
and 1,697. The known program, both Greedy arms and every longer joint
fit reached width 12. This differs from 31A for Greedy, showing how
crossing a single empirical threshold can change with the client draw.
No invalid assignments. Three estimator tests. Total 51.82 seconds.
A comparison of observation use only. The extra regression work is
charged in time. Each fit took 24 accepted local steps.

Next keep long static collection and let the latent solver direction
change at each reading. Derive a tracking limit before using drift
as evidence that a new procedure can help. No private access.
