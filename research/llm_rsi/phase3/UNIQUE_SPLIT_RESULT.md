# 36D · Better experiments with a fixed algorithm

All four [public predictions](UNIQUE_SPLIT.md) at `288d9522` passed.
[Raw histograms, call counts and hashes](unique-splits-9100.json).
The constructive strategy moved D* to five with about half the
candidate slots of Balance. It did not preserve Balance's @16.

| Strategy | @1 | @4 | @16 | Five keys @1 | Six keys @16 | Calls | Mask slots | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| balance | 60.04 | 75.87 | 87.74 | 41.03 | 50.98 | 1,402,743 | 22,443,888 | 1.41 |
| short | 61.41 | 76.84 | 87.99 | 45.18 | 51.95 | 1,404,315 | 22,469,040 | 1.37 |
| review | 61.46 | 77.30 | 88.84 | 45.20 | 55.37 | 1,404,474 | 22,471,584 | 1.39 |
| offered | 53.04 | 73.47 | 88.79 | 30.07 | 55.47 | 1,419,083 | 22,705,328 | 1.23 |
| exhaustive | 65.88 | 77.66 | 85.86 | 59.89 | 43.46 | 1,405,128 | 2,877,702,144 | 7.38 |
| stars | 64.07 | 77.80 | 87.30 | 53.00 | 49.22 | 1,410,689 | 11,966,234 | 0.66 |
| all_stars | 65.46 | 77.54 | 85.72 | 58.31 | 42.87 | 1,406,257 | 1,414,223,140 | 3.26 |

Rates in percent, 1,024 independent public schemas per rung with
16 trials each. Practice accepted all proposed schemas. Thus the
single-attempt gap was 35.93 points for Stars. All seven methods
had 22 requests per trial. Seconds are single measurements including
auditing, excluding compilation. Slots count proposed masks before
scoring. Wall time and operation counts differ across methods.

Replacing the 16-offer split after a failure with a constructed
question raised five-key @1 from 30.07 to 53.00. Replacing the
exhaustive split instead reduced it from 59.89 to 58.31. The
gain depends on which tests were available. With six keys the cheap
Review score recovered 567 distinct schemas in 16 tries and Stars
504, so the new method is a control, not a general improvement.
[Isolation checks](../../../tests/test_rsi_phase3_unique_split.py)
covered every nonempty truth assignment within every candidate
graph on five columns and every singleton placement on six columns.
The experiment is fixed, with no transfer or private evaluation.

[Independent 36B–C review](UNIQUE_REVIEW.md) includes every reset
result and an expected-cost counterexample. Next learn to generate
tests inside a fixed online cap and account for the offline work.
