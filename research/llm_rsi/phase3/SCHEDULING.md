# 16A · can a better question buy a better schedule?

Public capacity test, seed 7201. Last time even the best choice
of the next test was worth [less than half a point](DECISION_VALUE.md)
on the restricted graph table. Keep graph synthesis and change
the observation. A platform runs twelve kernels with distinct
integer durations, a uniform permutation of 1 through 12 ticks.
To calibrate, launch kernel i at zero and a sentinel on the same
worker at delay t. The harness reports only whether the two fit
without overlap, i.e. whether d_i ≤ t. No time or example from a
target schedule is returned. A given platform is calibrated once.

Now schedule a fresh precedence graph on three identical workers.
No preemption. Each block has 36 jobs, three of each type, with
a barrier between blocks. Deadline 78b + 4 for b blocks. Within
a block, randomly partition the twelve types into three groups
of four. In each group independently permute the types on each
of three lanes. Draw edges along each lane and from earlier groups
to later groups across lanes. Shuffle job IDs and discard the
construction. Finishing a group on all three lanes takes the same
time on each, so the graph admits a 78b schedule for *every*
permutation. The job graph is independent of calibration truth.
The solver receives types and constraints. It must emit integer
start times and workers. An independent scan checks dependencies,
availability, barriers and the deadline under the actual durations.

## A necessary information budget

Sort jobs on each worker by start time. Each job can consume at
most the gap to the next start on that worker, or to the deadline
for its last job. For a fixed witness valid under two duration
vectors d and e, every such gap must therefore be at least the
larger duration of that type. The sum of gaps is at most three
deadlines. Thus

    3b ∑ max(d_i,e_i) ≤ 3(78b + 4).

Different permutations have max sum at least 79. For b ≥ 5,
no schedule works for both. This statement permits any scheduler.
It would fail with start times determined at runtime by a worker
that observes actual completion. We require absolute starts.
An example at b=4 without internal edges uses the same type order
on all workers and takes the larger time at each position for
two profiles differing by one adjacent duration swap. It fits
with equality.

A fixed list of B tests asking m_i thresholds about type i
distinguishes at most ∏(1+m_i) answer vectors. Moving a test from
a count at least two higher to a lower count increases that product.
For uniform profiles the best possible pass@1 at b ≥ 5 is at most

    (a+2)^r (a+1)^(12-r) / 12!     for B = 12a + r, 0 ≤ r < 12.

Condition on any independent graph and random tape, including a
random schedule of tests and decoder. Each response vector admits
at most one win. Average the bound. At B=33 this is 7,077,888
over 479,001,600 (under 1.48%). In contrast, find each type's
duration by splitting the remaining sorted values in half and
deleting the known value. At most ∑ ceil(log2 j) = 33 tests suffice.
This guarantees identification, not successful list scheduling.
Any binary policy with B tests has the analogous bound 2^B/12!.
These comparisons assume a uniform profile and a test interface
without side information.

## Experiment fixed before launch

Use 64 independent platforms. Give Fixed evenly spaced thresholds
at balanced counts and Bisect sequential halving in ID order. Pad
short transcripts with a known test. Compare at 29 and 33 tests.
The 29-test budget is just over log2(12!). Each restart samples
uniformly from compatible profiles with exact matching counts.
Schedule by descending estimated critical path with independent
jitter, keep the best of four lists per block. Score at b=1,2,3,4,6,8
on 16 independent starts per graph. Disclose internal acceptance
minus true success and every false certification. No retrial after
seeing outcomes. Logical tests and list budgets match. Log elapsed
time separately. The well-informed scheduler is the result of
Bisect at 33. No model use or private access.

Expect Bisect at 33 to beat Fixed by >10 pass@1 points on the
last two rungs pooled. Expect >5 pooled points of pass@1 left
between Bisect at 29 and 33. If either fails, diagnose before
training a test policy. This is a capacity check. Hand-coded
adaptation is a mandatory control for any later recursive claim.
