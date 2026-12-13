# 18A · can choosing a solver portfolio be a useful self-improvement problem?

Phase III public scheduling. A worker supports a subset of required job
types. Provision at most b workers to support them all. Now each solver
program covers the problems on which it finds a valid assignment. Pick
a portfolio covering every problem. The same optimization problem
arises twice. Overlap is allowed. Here we drop time and concurrency
constraints to isolate that choice.

[Generators](cover_family.py) · [exact comparator](cover_opt.py)
· [script](cover_screen.py) · [results](cover-screen.json).
Retrospective development after pilot counts. No model training,
private access or statistical claims. Tasks and policies recur.

Supply 5b workers, including b groups of five that jointly cover all
5b jobs. Extra supported jobs can overlap. Shuffle both axes.
Distractors draw uniform subsets, draw with the last group partly
excluded, or draw within two random groups. Select by maximum new
coverage or the largest sum of inverse job frequencies, each with
and without requiring a random least-supported job still needed.
Resolve ties with seeded jitter. The other rules use random linear
scores on ten cues. Repeated selections have no effect.

## Three measurements

1. **Most problems solved.** In each of 24 panels of 128 problems
   at b in {4,6,8,10}, run 32 programs. Choose four. Greedy got
   1,843 across all panels. Enumerating all 35,960 subsets per
   panel got 1,861. They tied on 17/24. Largest difference seven.
2. **Preserve every success and add one.** Evaluate 32 programs on
   288 workloads at b=6. Sample 24 to 192 tasks and an initial
   portfolio of 4, 6 or 8. Take its successes plus one random
   remaining task solved by another program. Resample if none
   exists. On 1,200 draws a single exchange sufficed 1,160 times.
   Any feasible new portfolio existed 1,171 times.
3. **Cover a suite completely.** Evaluate 48 programs on 384
   workloads at b=5. From the workloads with at least two successful
   programs, draw 96 suites of each of 16, 32, 48 and 64 tasks.
   Ask for complete coverage with 4, 6, 8 or 10 programs. Four
   fixed attempts succeeded on 1,186/1,536. All 20 tried rules
   reached 1,190. Exact search found 1,194. At six slots and 48
   tasks, the largest-gain rule got 60/96, inverse frequency 70,
   four rules together 72 and exact search 74. The work budgets
   differ. Exact search took 0.38 s vs 6.82 s for all 20 vectorized
   rules across these small panels excluding table construction.
   This timing is implementation specific.

## Why infeasibility is informative

For remaining requirements J and k slots select a least-supported
element of J. Every solution has a provider i of that element.
Recurse on J minus its support with k−1 slots. Stop successfully
on the empty set. If k times the largest remaining single coverage
is less than |J|, subadditivity rules out a solution. If a previously
failed branch left a subset of this residual, any putative cover
here would cover that subset with the same slots, a contradiction.
Memoize by residual and slots. Slots strictly decrease. Induction
gives an exact decision on every finite input within memory and
recursion limits.

Recheck positive witnesses. [Tests](../../../tests/test_rsi_phase3_cover.py)
compare both signs to exhaustive enumeration across 1,080 small
cases including empty and non-byte-aligned universes. The largest
of the 1,536 third-test searches used 101 distinct states. On this
fixed set the maximum improvement over the four attempts is
8/1,536, below the two-point target. This bounds only success at
portfolio construction. It does **not** bound the quality difference
between feasible portfolios or downstream transfer. Retire this
small-table objective.
