# 13B · can an assessor judge edits to itself?

One public pilot, 6901. Split the previous proof search at the step
of finding a typed occurrence of an uncolorable pattern. A hit maps
each type to one host vertex and makes every required edge present.
Verifying membership takes one pass over the edges. A miss under a
limit says nothing about impossibility.

At each pattern edge the two endpoint partitions have q blocks of d
vertices. Equal block indices make an edge. Ordinary edges reuse a
partition at each type. A random 22.5% of edges use fresh partitions
at both ends. A new schema draws the critical graph and this subset.
A new host resamples all the partitions. P plants a joint solution
and shuffles indices, H puts its choices last and N omits planting.
Programs see neither class indices nor the generating subset. Even
edges with identical degrees can have different pruning power.

## Two levels of the same rule

A school starts over on a new schema. Its one familiarization host
has q=6,d=2. Identify distinct partitions by equality of row masks.
Build 16 plans with four connected type orders, two tie draws and
two dynamic priorities. Every search forward-checks, assigns a
smallest domain next and skips values with equal blocks at all
unassigned neighbors. Half prefer higher residual degree before the
learned order. Debit an assignment even on immediate failure. Check
all hits independently with block indices.

The assessor scores a plan on six 96-assignment tests. Use P at
(d,q)=(3,4),(3,7) and N and H each at (2,6),(3,6). A signed digit
weights a feature on one pair or the average of all three pairs.
Features are win rate, unused budget, pairwise cost rank, deepest
level, late work and early exhaustion. G0 favors unused budget on P.
A teacher chooses one plan by the largest score. To **judge a
teacher**, score its chosen plan on a second six-test panel, in the
same language. Ties favor earlier slots. No generated code runs
outside this interpreter.

Six rounds, 24 new schools per round, critical cores drawn with size
parameter 21. Frozen Qwen draws six two-instruction edits per round
using the same input across arms. These are changes to the scoring
program. They have no access to the solver or target. Each proposal
chooses a solver on the first panel. Screen proposals on the second
panel with the incumbent assessor (Self), the original assessor
(Static), or the all-channel mean (Pooled). Flat always applies edits
to G0 and screens with G0. Everyone compares the top challenger with
the standing champion on the same public jury. Keep more hits, then
less cost, else the incumbent. Strong sees eight shuffles per jury
host. Short sees the first two. These are distinct within-budget
comparisons. Jury hosts use d=4, q=5,8,11,14 and 120 assignments.
Each group reuses the immutable plan table, with identical logical
work and proposal streams. Write out edits, screens and promotions.

## Two resets

Freeze all programs. Generate eight fresh Qwen batches, each paired
with eight new schools using size parameter 23. Direct gives the
saved program only the first panel to build a solver. Double starts
six teachers from scratch at G0 plus the six new edits. Each uses
the first panel. The saved program can only judge those teachers
on the second panel. Its winner supplies the solver. No saved
student, examples or program terms are copied into that solver or
its teacher. Fix both decisions before any transfer scores. This
tests one further revision from a clean start on the same schema.

Transfer to fresh P hosts with d=4, q=5,7,9,11,13,16. Within a host
randomize the value order independently 16 times. Score pass@1,4,16
by the without-replacement estimator and D* at 50% pass@1. Also
report losses of covered tasks and invalid hits (abort on any).
For each endpoint separately, bound what any judge could achieve
by choosing with hindsight within each school, from all plans for
Direct and only the offered graduates for Double. D* uses a separate
maximization per rung since qualifying on just that rung suffices.

Extra spends the six-test panel budget on the first plan instead,
96 extra assignments on every transfer attempt per panel. Compare
within this deployment workload. Include the fixed all-channel mean
and relative rank judges. All controls can use the same model draws
and development bank. The search counts are allocated upper limits.
Report elapsed time. No wall-clock or FLOP equivalence is assumed.

Forecast that Self beats G0 on Direct and Double pass@1 in both
regimes and changes at least one Double solver relative to Static
in each. Advance only if in all four comparisons it rises on at
least three transitions, retains initial pass@16, beats Static,
Pooled, Flat, both fixed pooled judges and Extra by at least two
points on pass@1 and pass@4 and beats all on D*. Require at least
one changed screen affecting a promotion. No sealed access.
