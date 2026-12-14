# 39A · The easiest verified pairs taught less

[Plan](SIEVE_TRIAL.md) · [law](SIEVE.md) · [packed results](sieve-9148.json).
All seven directional checks passed in the single public run. The new
descriptor metric never saw the evaluation release. The run used cached
Qwen features and about 24 seconds for the two regimes after loading.
No language model weights changed.

With exact replies, keeping the highest similarity pair for every anchor
lost 17.94 points of downstream pass@1 against uniform choice, and 26.34
at pass@16. Replacing half of those choices with random ones recovered
13.92 points at @1. Selecting the hardest pair reached rung 16, versus
8 for the easiest pairs. Precision alone cannot identify a useful
teaching policy. Even the fixed Raw scorer beat the updated Easy scorer.

With 4% answer flips the pool had 15 true candidates out of 3,071
before verification. Easy lifted retained precision by 74.81 points
over Random and @1 by 34.55. But an **intermediate** width won among
the tested noisy arms. Screening just the first 15 approvals instead
of all approvals sacrificed 24.87 points of precision and gained 10.50
points of @1. That interior peak and the comparison with Raw are
exploratory. They were outside the registered checks.

## All final cells

Percent except for distinct unordered pairs and D*. Every book has
1,536 rows. Gap is internal acceptance minus actual success. FA is
the joint frequency of acceptance and failure. Max is the largest
absolute gap on any rung. The common start gives 11.18 / 13.69 /
15.70, D*=4, gap −8.95, FA .52 and max 36.59.

Mode | Selector | Correct pairs % | Distinct | @1 | @4 | @16 | D* | Gap | FA | Max
---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:
strong | easy | 100.00 | 1276 | 46.07 | 53.25 | 58.11 | 8 | -33.07 | 0.29 | 57.85
strong | easy15 | 100.00 | 1276 | 46.07 | 53.25 | 58.11 | 8 | -33.07 | 0.29 | 57.85
strong | easy4 | 100.00 | 1451 | 63.19 | 74.36 | 80.88 | 12 | -45.36 | 0.06 | 71.13
strong | half | 100.00 | 1440 | 59.99 | 71.55 | 78.57 | 12 | -43.09 | 0.19 | 66.96
strong | hard | 100.00 | 1507 | 67.86 | 80.75 | 87.57 | 16 | -49.40 | 0.07 | 73.01
strong | random | 100.00 | 1502 | 64.01 | 77.03 | 84.45 | 12 | -45.50 | 0.12 | 67.81
strong | raw | 100.00 | 1315 | 50.65 | 58.64 | 64.21 | 12 | -35.97 | 0.36 | 59.64
blind | easy | 86.59 | 1307 | 40.11 | 45.75 | 50.07 | 8 | -28.65 | 0.37 | 55.44
blind | easy15 | 61.72 | 1505 | 50.61 | 59.94 | 66.74 | 12 | -36.97 | 0.19 | 61.95
blind | easy4 | 27.93 | 1532 | 18.87 | 22.54 | 25.82 | 4 | -15.97 | 0.37 | 52.93
blind | half | 45.96 | 1472 | 22.34 | 26.23 | 28.94 | 4 | -18.27 | 0.37 | 51.20
blind | hard | 5.47 | 1535 | 1.11 | 1.59 | 1.93 | 0 | -1.11 | 0.00 | 7.68
blind | random | 11.78 | 1536 | 5.56 | 7.22 | 8.71 | 0 | -5.12 | 0.14 | 26.86
blind | raw | 72.92 | 1372 | 35.17 | 40.58 | 44.12 | 8 | -25.85 | 0.45 | 54.98

The approval rule at deployment rejects many valid assignments because
a row may need its second choice for a globally optimal matching.
The small FA does not establish calibration. The direct checker rebuilt
every question pool, selection and training matrix, compared collision
answers to SQLite, and recomputed all metrics from saved outcome bits.
It did not rerun deployment. The Strong Easy15 row duplicates Easy by
construction.

## What this establishes

The public neural task exhibits a cost to selecting easy lessons even
under exact verification. This is compatible with the population result.
The run does not estimate its exponent or isolate its mechanism.
Reciprocal duplicate counts, alias coverage, precision and distance all
vary. The solver has many directions and a different objective. One
training key cannot establish reproducibility across runs.

This exercise also spends 4,717,056 public bits per arm. An actual
improver must decide which probes to make **before** seeing any answers.
Next use one bit per anchor and prevent repeated unordered pairs.
Test the resulting curriculum on a fresh learner with separate practice
roles and include static teachers that seek novel examples.
