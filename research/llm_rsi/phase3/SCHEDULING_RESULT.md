# 16A · many useful questions, some unavoidable misses

[Plan](SCHEDULING.md) at 18439d0 · [public 7201](calibration-7201.json).
Both capacity predictions held. The last two rungs gave Bisect33
917 valid plans in 2,048 starts and Fixed33 zero. Four extra tests
raised Bisect's pooled pass@1 by 1,409 / 6,144 or 22.93 points.
Bisect is a hand-written test planner. Neither method changed
itself. This authorizes only a public investigation of learning
to design calibration experiments.

| Tests | pass@1 | pass@4 | pass@16 | D* blocks | Invalid / internally accepted |
|---|---:|---:|---:|---:|---:|
| Fixed29 | 0 | 0 | 0 | 0 | 4,934 / 4,934 |
| Bisect29 | 57.39% | 81.83% | 97.40% | 4 | 1,405 / 4,931 |
| Fixed33 | 0.10% | 0.39% | 1.56% | 0 | 4,935 / 4,941 |
| Bisect33 | 80.32% | 93.88% | 99.74% | 6 | 0 / 4,935 |

No false negatives in these observations. Internal success minus
true success in table order was 80.31, 22.87, 80.32 and 0 points.
The 29-test binary planner's false acceptances were 295/1,024,
298/1,022, 298/1,018, 271/965, 172/612 and 71/290 by rung.
The raw array stores [valid, false positive, false negative] by
platform and rung. One calibration per platform is shared across
six graphs. Retries independently sample a compatible profile
then a schedule. pass@k is conditional on that calibration.
This is one exploratory seed with 64 paired platforms.

The 3.95 s wall time includes acquisition, decoding and scoring in
eight processes. Per-row timers measure only scheduling and checking.
Same test and list counts, different arithmetic. All randomness
derives from public seeds. The present trusted calibration function
receives the profile but uses it only in the test and for the size.
For learned agents restrict the interface to test replies, with no
access to the keys, truth or scheduler randomness. No private access.

## Population ceilings on the harder graphs

A blinded GPT-6.3-Astra review identified two sharper counts.
[Exact reproduction](profile_bound.py) also agrees with enumerating
all permutations through six types in the small tests.

* Fixed. Row labels within each threshold group are exchangeable.
  Place the smaller group of types on distinct ranks, remembering
  only their answer bins and the counts of remaining ranks per
  other bin. Deduplicate these records. Each record permits exactly
  the multinomial number of assignments of those counts to the
  remaining labeled rows, since each rank goes to one type. Different
  records give disjoint transcripts. There are 417,900 and 789,600
  transcripts at budgets 29 and 33. Even an optimal decoder using
  these particular tests has pass@1 at most 0.165% at 33 on b ≥ 5.
* Bisect. Halving j possibilities makes a full binary tree with
  leaves at h−1 and h, h=ceil(log2 j). After h−1 splits every
  surviving cell has size one or two. The number of short leaves
  is therefore 2^h−j, also zero for j=1. Multiply the depth
  polynomials for successive types because deleting any identified
  rank leaves the same problem on the remaining ranks. A leaf at
  depth d contributes 2^−max(0,d−29) to the count of transcripts
  truncated at 29. For every unresolved prefix the contributions
  add to one by splitting mass equally between children. The exact
  count is 336,182,272 or 70.184% of profiles. Only 51.854% are
  already singleton cells. Posterior sampling and optimal guessing
  have the same mean exact identification in each uniform cell.

These ceiling percentages describe population means of a single
attempt, with 12! equiprobable profiles. Finite panels can exceed
them. A correctly identified profile can still miss the deadline.

## Even an ideal binary second stage must fail sometimes

[Program](threshold.py) · [independent small-tree tests](../../../tests/test_rsi_phase3_threshold.py).
Give the planner h threshold tests, then allow arbitrary binary
questions for the remaining 29−h. For a state S of surviving
profiles, let L(S,k,h) be the fewest profiles missed with k
total tests left. With h=0, L is max(0,|S|−2^k) since arbitrary
partitions can give any 2^k profiles distinct codes. With h>0
minimize the sum of L on the two branches of one threshold, each
with k−1 and h−1. Each tree must start with such a cut. Independently
optimal subtrees suffice. A constant question is dominated by
any nonconstant cut since one may ignore its answer. Distinct
profiles always admit a separating threshold.

Represent a state by the allowed rank interval of each row.
To count profiles, assign one rank to a shortest row, delete
its column from every remaining interval and sum over choices.
Relabeling rows and reversing all ranks preserve the test set
up to answer inversion. Only the volume calculation removes
columns. If |S| ≤ 2^(k−h), the unrestricted final questions alone
suffice. The larger branch already costs at least its size minus
2^(k−1), so in order of increasing imbalance we can stop when
that bound reaches the best loss found. No split beats the bound
for k unrestricted bits.

| Mandatory initial thresholds h | Minimum profiles missed / 12! |
|---:|---:|
| 5 | 0 |
| 6 | 6,095,872 |
| 9 | 7,520,512 |
| 11 | 8,499,872 |

The reviewer independently reproduced h=6 by inclusion-exclusion
without reflection. They checked the method for h=11 without
recomputing that count.

At least 30 threshold tests are needed for worst-case identification.
At 29, **98.226%** is an upper bound on average identification
and on hard-rung pass@1 even with an unrestricted decoder. We do
not know if it is attainable. The 70.184% Bisect ceiling leaves
space for better questioning. Falsify learned gains against
posterior balancing as well as Bisect and a frozen updater.
