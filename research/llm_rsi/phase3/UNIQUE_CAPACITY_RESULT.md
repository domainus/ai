# 36C · One extra query rules out a common 22-test win

[Bound and prediction](UNIQUE_CAPACITY.md) locked at `2c1e82ab` ·
[raw counts, bounds and forecasts](unique-budget-9099.json).
One public sweep on 4,096 new schemas per rung with 16 tapes apiece.
Elapsed 19.27 seconds. The overall doubling forecast **failed**.

| Queries | G0 @1 | G0 @4 | G0 @16 | Mean | Paid per attempt |
|---:|---:|---:|---:|---:|---:|
| 22 | 60.09 | 75.89 | 87.49 | 74.49 | 21.40 |
| 23 | 67.60 | 82.96 | 95.11 | 81.89 | 22.08 |
| 24 | 75.18 | 90.15 | 99.29 | 88.21 | 22.69 |
| 25 | 82.33 | 96.22 | 99.97 | 92.84 | 23.22 |
| 26 | 88.78 | 99.18 | 100 | 95.99 | 23.68 |
| Any common 22-test policy, population ceiling¹ | 75.31 | 80.12 | 95.90 | 79.02 | |

¹Percentages rounded upward for the bounds. Each bound is separate.
The mean bound uses one common success allocation across retry metrics.
A finite sample can exceed a population limit.

@1 first exceeded its ceiling with 25 queries, against a forecast of
24. At 24 the estimate was just .12 points below the bound, well inside
the 1.591-point simultaneous uncertainty radius. The largest forecast
error was 2.75 points on @4 at 24, exceeding the registered 2.5.
The crossings at 23, 24 and 23 for @4, @16 and the mean were as
predicted. All four first crossings also cleared the respective
bound after subtracting the simultaneous radius. This gives sufficient
costs. It does not prove the minimal population crossing for each.

For example G0 at 23 has an @4 lower endpoint of 81.37%, compared
with a common 22-test upper bound of 80.111%. Hence the 36B deployment
menu already contains a budget-feasible fixed procedure which a
22-test policy cannot dominate on all three metrics, at the stated
confidence under the public population assumptions. One extra test
is affordable up to 637,440 attempts using that training allowance.
At 65,536 attempts even three are affordable and 25 tests clear
all three separate limits. This obstruction needs no assumption
about how well an algorithm could learn. Extra training with much
larger reuse, variable-length pooled budgets, new task side information
or observation types require separate analysis.

## Independent checks and next control

A Gemini 4 Neon reviewer at `cee6c305` reproduced the [35D](PULSE.md)
retention thresholds and [36A](UNIQUE.md) posterior counts. The
adjusted 35D arm did not stress rare-action variance. Both initial
split refinements in 36A coincide with the elementary ceiling at our
deployment sizes. The 36C bound instead couples the rungs and makes
the population restriction explicit.

The reviewer also found a fixed split heuristic outside the 16 offers,
and two simpler scores within them. These are new challengers, pending
our own run. The short [Qwen prompt](unique_menu.py) omitted the offer
law, dimensions and rate. Its G and A cues divide by one plus the
clause count. D counts clauses, possibly sharing a forced key, and
K only scores a test contained in a clause. The menu probes noisy
heuristics. The tiny rate-selection set favors the training density
and the 36A fixed-rule prediction concerned Qwen only. The native
kernel requires 4–11 columns. The theoretical counting law has a
wider domain. Intervention logs the actual choice and keeps one base
probability. SQLite equivalence and maximal deduction were checked
separately on small cases. Exact counting may be exponential.
A separate review of 36B–C is pending. No sealed data or promotion.
