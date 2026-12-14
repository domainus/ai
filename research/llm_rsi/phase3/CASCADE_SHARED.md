# 40B · A single shared rule can teach the solver

Post hoc falsification of [40A](CASCADE_RESULT.md). Same public
9159–62 tapes, outcomes, Qwen cache, two reset rooms and deployment.
No new questions. [Exact](cascade-shared-strong-9159.json) and
[noisy](cascade-shared-blind-9159.json) results. Each row reports
pass@1 / 4 / 16 in percent and D*. Averaged over the two schools.

|Rule and source of replies|Clean|4% flips|
|---|---|---|
|Original G6|63.86 / 70.69 / 74.48 · 12|61.76 / 67.66 / 70.72 · 12|
|Static features, Live|42.42 / 48.55 / 52.46 · 8|42.83 / 49.05 / 52.98 · 8|
|Static features, Random|43.46 / 49.56 / 53.68 · 8|43.68 / 49.40 / 53.12 · 8|
|Once, Live|50.67 / 57.04 / 60.68 · 12|50.92 / 57.28 / 60.90 · 12|
|Repeat, Live|45.15 / 51.08 / 54.54 · 8|45.84 / 51.31 / 54.65 · 8|
|Tied, Live|64.96 / 70.66 / 73.36 · 12|64.38 / 70.22 / 73.03 · 12|
|Tied, Random|66.48 / 73.11 / 76.04 · 16|62.61 / 69.79 / 73.33 · 12|
|Init, Live|64.06 / 70.00 / 73.03 · 12|63.67 / 69.73 / 72.69 · 12|
|Init, Random|66.95 / 72.99 / 76.08 · 16|63.72 / 70.34 / 73.55 · 12|
|Second, Live|60.49 / 65.90 / 68.68 · 12|60.27 / 65.78 / 68.56 · 12|
|Second, Random|64.62 / 70.56 / 73.55 · 12|63.62 / 69.53 / 72.47 · 12|

[Implementation](cascade_shared.py). Each source supplies 1,152
replies. Static uses 12 fixed features and an intercept. Once fits on
the initial graph. Repeat then runs that same check six times.
Tied instead takes six full-data fits of the Batch procedure, stacks
the six input matrices, repeats each answer six times and fits one
25-parameter check to all 6,912 records. It applies that one row six
times from the original reset state. Init keeps the first Batch row
for one step before using Tied five times. Second refits Tied once
on its own six input matrices. As in 40A the penalty is 3 for every
fit. Stacking also reduces regularization relative to the data term.

**Six distinct rows at handoff are unnecessary for this score.**
With random questions, Tied beats G6 at all three retry budgets
in both conditions. Its @1 advantages are 2.62 and 0.85 points,
with paired vendor standard errors 0.29 and 0.33. Compute the mean
difference over both rooms and all attempts per vendor. Sum the seven
independent rung sample variances divided by 192, take the square root
and divide by seven. These conditional errors exclude variation in
training, roles and the reset rooms. No significance claim.

The difference between Repeat and Tied is material. On the same
noisy Live replies it is **18.54 points**. Both are frozen at
handoff. The poor comparison against Repeat mainly tests whether a
fit on the first graph works on later graphs. Tied itself required
the six source stages and an extra fit. This does not rule out a
need for iterative learning at the source. It refutes a need to
ship each revision to a new student. No tied arm cleared the original
.15 maximum absolute acceptance gap. No promotion or sealed access.

The script checks every summary from saved bits, the example
books and sampled deployment decisions. The focused tests compare
the training graph sequence to 40A, check the full-answer indices
and confirm that Tied and Second each transmit one repeated row.
The ten added controls took 24.3 and 23.4 seconds including checks.
Ledger 324.
