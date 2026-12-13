# 23A · A usable calibration record matters

**Public mechanism screen passed.** [Plan and moments](CONVENTIONS.md)
· [counts and work](convention-screen-7901.json) ·
[implementation](convention_screen.py) · [checks](../../../tests/test_rsi_phase3_conventions.py).

One public pass in 22.03 s. Simulated independent recoding errors.
144 schools with six assignment tasks each. 13,824 starts per row.

| Accuracy per recoding | Hits | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| 50% | 4,582 | 33.15 | 34.63 | 35.30 | 16 |
| 80% | 5,119 | 37.03 | 39.02 | 39.93 | 20 |
| 90% | 7,487 | 54.16 | 57.44 | 59.03 | 24 |
| 95% | 9,900 | 71.61 | 75.48 | 76.50 | 32 |
| 98% | 10,721 | 77.55 | 80.91 | 81.71 | 32 |
| 100% | 10,878 | 78.69 | 81.72 | 82.52 | 32 |
| True conventions | 10,889 | 78.77 | 81.72 | 82.52 | 32 |
| Swap schools after 100% | 4,715 | 34.11 | 35.20 | 35.65 | 20 |
| Ignore advice | 5,961 | 43.12 | 45.71 | 47.34 | 20 |
| Ignore, double cap | 5,964 | 43.14 | 45.76 | 47.34 | 20 |

The 98% decoder cleared both margins and the depth check.
Double cap used 1,047,555 actual search steps vs 474,076 with
the 98% decoder. These are bounds on useful signal in this
example only in the informal sense. The 100% and true rows
are privileged references, with no optimality claim. In
particular, the shared local search uses the assignment matrix
even without lessons. A **random** lesson direction made that
search worse on average. D* is right-censored at 32.

At depth 8, 90% individual accuracy predicted 63.94% correct
conventions. Observed 65.67%. With 98% the same numbers are
95.93% and 96.18%. Across 18 cells the largest absolute raw
projection error divided by its predicted standard deviation
for an average of 48 schools was 1.64 or less. No independence
assumed across cells. Three focused tests passed, including
enumeration of error subsets, a convention-flip intervention
and fresh simulations.

A GPT-6.3-astra reviewer independently reproduced the majority
polynomial and Gaussian moments from the model description.
The reviewer could not run the repository tools. The swap
law averages over the receiving school's independent conventions.
It does not condition on that school's own calibration and need
not hold across all schools jointly. The reviewer suggested
testing an actual decoder against raw probe statistics and
counterfactual recodings that preserve superficial marginals.

Next make the system synthesize the decoder, use it to produce
further tests and strip it of all fitted school conventions
before measuring fresh learning. No learned procedure, Qwen
run or private exam in this screen.
