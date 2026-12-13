# 14C · what can a better teacher change before seeing the host?

Public diagnostic 7003. No new model draws. A necessary check before
further edits to the 14A upper rule. The item under test is the
information available to *any* root selector, regardless of how it
learns. A preliminary screen on retired 7001 and 7002 found a loose
bound. Granting every school its own weight perturbation of norm at
most .55 and checking each rival separately left room for success.
For linear root scores a_j·(e1+x), j can only beat i if
(a_i−a_j)·e1 ≤ .55 ||a_i−a_j|| by Cauchy. This ignores agreement
between inequalities and between schools. No claim of attainability.

## Repeated structures

Keep the 14A graph, execution and six rungs. Give 48 new public
schemas 12 independent panels each. Each panel has one new host per
rung and 16 independent shuffles per host. Each first type receives
the identical shuffles and 52 assignments. No solver sees a panel
before making its root choice. Give a hindsight oracle the outcomes
of all choices, requiring it to reuse one choice on contiguous groups
of m=1,2,3,4,6,12 panels within a schema. It never changes root
between rungs or shuffles in a panel. Only m=12 respects the original
decision granularity across these hosts.

For c successes and retry budget k the integer reward is
C(16,k) − C(16−c,k). On a fixed panel array, sum this reward across
rungs and group members per root, then maximize per group and add.
Divide by 48 × 12 × 6 × C(16,k). Every policy receives at most the
maximum in each group. Independent maximizers attain all of them for
that k, so randomizing over such policies cannot improve the value.
It cannot increase under nesting of the groups. For D*, maximize on
each rung separately. The largest rung that clears half alone is
attainable by the policy optimized for that rung. These need not be
jointly attainable across metrics. This bounds a committed root per
schema on this finite array. It excludes choosing again per restart
or inspecting the target masks first. It is not a population bound.

Compare at each endpoint against the best of the ten individual
14A fits on 24 separate public practice schemas (four shuffles),
max degree, Simple, and Extra with 54 assignments. Forecast that
sharing the choice across 12 panels loses at least four points on
pass@1 vs a separate hindsight choice per panel. Forecast less than
two points of room on at least one of pass@1 and pass@4 or a tied
D*. If so, change the decision surface before trying to improve the
learner again. This ceiling is descriptive regardless of outcome.
