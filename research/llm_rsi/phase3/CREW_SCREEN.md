# 18B · can a new market teach a solver anything?

[18A](COVER_SCREEN.md) left little room for learning on small
portfolios. Here the bottleneck is provisioning the workers
themselves. This is a synthetic model of qualifications. No
data from real employers, duration model or field validation.

[Public inputs](catalogue.py) · [search](crew.cpp) · [checker](crew.py)
· [measurement](crew_screen.py) · [raw counts](crew-screen.json)
· [exhaustive tests](../../../tests/test_rsi_phase3_crew.py).

## Matched work units and checker

There are b slots, br job types and mb workers, each supporting r
types. A cover uses each job exactly once because the total capacity
of b workers is br. At each step choose a job with fewest remaining
providers, breaking ties by a seeded 64-bit draw modulo tie count.
Try eligible workers in descending score order, rounded to 1e-8 with
random tie keys. Selecting one removes every worker with overlapping
support. Backtrack on a dead end. Stop after 2b selections or a
cover. A miss says nothing about feasibility. Check every returned
list for b indices in range and a true bit in each column of their
union. Any repeat or overlap then makes a job impossible.

To model many small markets start with b groups of r job types.
Reserve a complete crew per group. With exchange fraction u,
shuffle either round(ubr) types or the members of round(ub)
entire groups between the reserved workers. For each additional
worker draw r types without replacement, locally from a union of
two random **original** groups with probability f and globally
otherwise. Shuffle both axes. The system receives only the Boolean
matrix. Thus co-occurring types can point toward **or away from**
a solution. We added exchange after finding a strong shortcut with
unaltered groups. The reserved workers give one guaranteed cover.
Other covers count equally.

For each worker i with incident jobs J(i) take a fixed weight w(i)
equal to exp of a score clipped to [−6,6]. At every fork initialize
all job-to-worker messages m(j,i) at one. Send

    a(i,j) = w(i) ∏_{k in J(i) except j} m(k,i)
    m_new(j,i) = 1 / max(10⁻⁶, ∑_{l ≠ i serving j} a(l,j)).

Normalize the new messages together to mean one and clip to
[0.001,1000]. The final score is log w(i) plus the sum of incoming
log messages. On a tree, considering a worker either used or unused,
the relative mass for using it is its weight times the ratios at
each other job. A job with its parent unused needs exactly one
other worker, so the reciprocal of their total relative mass is
the message to the parent. This motivates the iterations. We make
no exact marginal claim for clipping, truncation or loops. For
unit w the first pass ranks by minus the sum of log(d−1), where d
is remaining job degree. At a fork all d ≥ 2 and normalization
contributes a common shift since row widths match. This identity
holds algebraically before clipping, floating error and rounding.

## What can a witness transmit?

Let X be the worker by job matrix, y the indicator of any complete
assignment. Then Xᵀy=1. For any column scores v the sum of Xv
over the chosen workers equals the sum of v, independent of y.
Consequently an exponential distribution over complete assignments
is invariant under adding Xv to its log weights **before clipping**.
The truncated solver need not be. The tests contain a four-job
example in which that change alone flips a greedy choice. Removing
additive terms is a diagnostic, with no optimality implication.

The reviewer supplied a stricter counterexample, now tested with
the actual four sweeps and 2b cap. List workers by the jobs they
cover, in order, as 01 ×4, 12, 02 ×4, 03, 34 ×4, 35 ×4, 45.
The only complete assignment is 12, 03, 45. With key 1, unit
weights get it in three selections. Adding Xv with
v=(−2,2,2,0,0,0) boosts every complete score by two. The search
now tries all four copies of 02, each of which strands job 1.
Two selections remain and search times out. This also illustrates
why a timeout cannot label a task infeasible.

One public screen after development, key 7400. Sixteen independent
draw indices for each of 16 parameter settings
(f in {0.5,0.9}, u in {0,0.25,0.5,0.75,1}, both exchange schemes
for interior u). Each market gets four fresh small problems at
(b,r,m)=(10,4,8), one four-sweep unit-weight search each. Of
1,024 searches, 628 succeeded. Six markets got zero solutions.
Average the mean features of the workers in each validated solution
to obtain g, defaulting to zero. F has 17 standardized columns
including degree, co-occurrence and common-neighbor statistics.
Z removes least-squares fits on X from F. Use the same operation
on each task separately for the residual variant.

Score four starts on a new task at each size in each market.
The size columns give (b,r,m). Counts are solved starts out of
1,024 each. Reuse of markets and tasks makes these dependent.

| Weight rule | 24,4,8 | 24,5,12 | 32,5,14 | Total |
|---|---:|---:|---:|---:|
| Plain, minus sum of degrees | 303 | 141 | 21 | 465 |
| BP, four unit-weight sweeps | 373 | 155 | 37 | 565 |
| Long, twelve unit-weight sweeps | 320 | 116 | 19 | 455 |
| Co, +1.5 times repeated pair count (standardized) | 429 | 279 | 162 | 870 |
| Anti, negative of Co score | 371 | 342 | 236 | 949 |
| Sign, Co score × sign of practice pair signal | 640 | 553 | 355 | 1,548 |
| Local, Fg/3 | 707 | 629 | 397 | 1,733 |
| Residual, Z times corresponding practice signal /3 | 715 | 609 | 401 | 1,725 |
| Debias, F times residual signal /3 | 633 | 493 | 327 | 1,453 |
| Known, Sign from **reserved** practice solutions | 653 | 562 | 367 | 1,582 |
| Cheat, Sign from **reserved target** | 655 | 564 | 367 | 1,586 |

All weighted methods use four sweeps. The last two are privileged
diagnostics, with no claim of optimality. The checker is exact for
the submitted witnesses. There were zero false acceptances. Each
entry has the same selection cap. Pass counts, early stopping and
preprocessing cost vary. Actual selections, live rows scanned
when recomputing degrees, forks and elapsed time are in the raw
file. These are exploration counts, not a matched training trial.

The large gain is from a **fixed adaptation rule**. Require any
learned procedure to compete against Local and Residual. Evaluate
at fresh markets where each procedure has to learn a priority from
new practice evidence. Never carry a market's fitted weights into
the next market. No model training or private access here.

## A stronger four-start control

An independent GPT-6.3 Astra review suggested splitting starts
between Co and Anti. On each of 768 distinct public tasks draw a
uniform pair of the four recorded Co starts, independently a pair
of the four Anti starts. For observed counts c,a the probability of
no success is C(4−c,2) C(4−a,2) / 36 by counting the two subsets.
Summing one minus this gives 4208/9 expected tasks covered.
Sign covered 457, Residual 500 and Local 518. Thus adaptation by
sign alone already loses this retrospective four-start comparison.
The pairing is over subsets of recorded attempts. It need not equal
four fresh independent draws or the pooled single-start metric.
The portfolio ceiling in 18A is also pooled. Within just the
six-slot 32-task stratum alone three more successes were possible
out of 96. The recorded 18A six-restart controls for maximum gain
with and without a forced rare job covered 1,180 and 1,174 of
1,536 respectively.

## Next operator

[Prototype](market.py) · [test](../../../tests/test_rsi_phase3_market.py).
Given calibration context u (an intercept followed by the mean
practice signal) and a new worker feature matrix Z, predict scores
ZWᵀu. Use a public verified assignment y as target my. For L such
examples minimize

    (1/L) Σ ||ZWᵀu − my||²/(mb) + λ ||W||².

The row design is the concatenation of u_i times each feature
row. Expanding its squared error gives a normal matrix contribution
uuᵀ ⊗ (ZᵀZ/(mb)) and right side u times the mean of Z rows
in the selected cover. Add Lλ to the sum's diagonal and solve.
Positive λ makes this strictly convex. The explicit row design
and the compressed computation agree on a synthetic fixture.
This target learns to imitate a complete assignment. It need
not optimize finite search success. In unregistered tuning on
practice keys 747100–1 I tried both signals, both output bases,
two penalties and scales, and targets from reserved, BP or Local
solutions. These exploratory settings inform the next protocol.
Exclude these keys from subsequent comparisons.
