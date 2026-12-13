# The rejection and the proposed tests changed how a new learner acquired proofs

**Cycle 8C · public 6402 · gate failed.**
[Plan](BIT_TRANSFER.md) at `a1db888` · [measurements](matcher-6402.json)
· [exact conditional diagnostic](ties-6402.json). All learned tests
were removed before deployment. No original graph or proof crossed
the learning boundary.

| Procedure transferred | New facts / 84 | Hits / 1,344 | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 52 | 426 | 31.70 | 33.08 | 34.52 | 2 |
| Strong live and delayed | 79 | 612 | 45.54 | 47.36 | 48.81 | 2 |
| One live | 84 | 644 | 47.92 | 49.74 | 51.19 | 4 |
| One delayed | 80 | 612 | 45.54 | 47.36 | 48.81 | 4 |
| Five random triples | 79 | 618 | 45.98 | 47.37 | 48.81 | 2 |
| Neighbor-degree digest, five bits | 78 | 612 | 45.54 | 47.36 | 48.81 | 4 |
| Sorted degrees | 83 | 628 | 46.73 | 48.55 | 50.00 | 4 |
| Neighbor degrees, live or preplanned | 84 | 644 | 47.92 | 49.74 | 51.19 | 4 |
| G0 with extra search | 0 | 653 | 48.59 | 55.16 | 59.52 | 3 |

Full feedback produced the same five tests with or without activation,
despite 68 vs 61 facts in the original course. The graduates rose
426 → 487 → 535 → 554 → 580 → 612 on the live Strong path.
Live One went 426 → 506 → 554 → 586 → 644 → 644. G1 has no errors
to learn from and equals G0. The gain over delayed One is just two
attached problems in the same line. All library arms scored 87 on
independently drawn clients vs 235 with extra search. Every success
replayed. One saw 18 false matches vs 333 for Strong. Every live
round after G1 had a positive-scoring offer. Forecasts 1 and 3 held,
the second part of forecast 2 failed. Wall time 55.7 s.

## Isolating the change

The first three One tests were DEQ, DQH and PSH. In wave five
only three error descriptors in the live history survived these
tests, encoded as 8, 1882 and 428 in [alphabet order](motif.py).
Delayed had only 8 and 1882. Both Qwen menus included DHP first,
DHS fourth. The extra error 428 differed in E,T,Q,H,P. Thus DHS
separated it, DHP did not. On the two common examples both scored
one. On the live set DHS beat DHP by one. DHN tied DHS later
in the menu. Removing just 428 with the live menu fixed selects
DHP. Different prompts also changed another offered triple.
Under the actual tie rule the two first-place contenders suffice
to explain the change only **with the live menu fixed**.

**Correction after independent review.** Crossing the two recorded
menus with both error lists shows an interaction. An earlier version
gave too much credit to the extra rejection. The delayed menu offered
CHN instead of CHP in position three. With error 428 included, CHN
gets two, ties DHS and wins on order. Without 428, DHP wins for both
menus. The value in each cell below is the exact perfect-run chance
after the fourth test on this course.

| Remaining errors | Delayed menu | Live menu |
|---|---|---|
| 8 and 1882 | DHP, 1/6 | DHP, 1/6 |
| Also 428 | CHN, 1/6 | DHS, 1 |

Both interventions matter. This crossing holds the *recorded offers*
fixed. It does not simulate generating a different prompt. Of the
14 possible triples separating all three live errors, only VTS gives
a perfect-run chance of one. Eight of 24 perfect choices have zero
training score. Reproduce the [crossing](../../../tests/test_rsi_phase3_collision.py).
Five bits is the width **per graph**. The ordered exported masks can
encode up to log2(220^5) ≈ 38.9 bits before equivalent transformations.

**Counterfactual.** Keep raw case keys fixed. Replace each shortlist
shuffle by a fresh fair permutation. On an unresolved goal, compute
the raw case result once. If no slot survives, return that result.
Otherwise average over every surviving slot of largest order with
multiplicity. A false map gives the raw result. A true one gives
the success probability for the remaining subgoal with one fewer
split. A goal already proved returns one even at zero remaining
splits. An unresolved goal with no fuel returns zero. Conditioning
on the first selected slot proves the recurrence by induction.
Conditional on every preceding job succeeding, the next wave has
a fixed ordered list of statements. Proof contents cannot affect a
lookup. There are 84 distinct jobs. Multiply the conditional
probabilities in order, with a frozen index within each wave.
This computes the chance of **all** successes. It does not give the
expected size after a miss.

All practice goals start at most 6 × 14 + 1 = 85 vertices and a
legal fold strictly shrinks them. The raw 128-vertex limit never
binds. The counterfactual probabilities assume independent uniform
tie orders, separately from the observed keyed solver.

[Exact fractions](collision.py) give 1/12 after the three common
bits. As the fourth bit, DHP gives 1/6 and DHS gives 1. Only 24 of
220 possible triples give 1. Swapping final bits leaves the DHS
prefix perfect with either ending. The DHP prefix gives 1/3 with
the delayed ending, 1/6 with the live ending. These are post hoc
diagnostics with 900 additional raw split slots and 1,034 map
checks, outside the deployment comparison.

## Transfer challenge, fixed before the new courses

Freeze the 6402 programs and all tactic menus. On 6403 and 6404,
exclude practice statements from either prior 6402 course and
repeated statements within each new course. Keep every other
[reset and measurement rule](BIT_TRANSFER.md). No new Qwen draws.
Also measure conditional miss mass, the sum of each job's failure
probability given all previous jobs succeeded. This fixed-inventory
sensitivity remains defined by inserting all previous statements
even when a perfect run is impossible. Compare DHS and DHP with
no fifth bit. Anticipate a tie or reversal on at least one course
in this miss mass, and a tie or reversal at final One pass@1 on
at least one course. Require the live bit to beat the delayed bit
on both courses in both miss mass and pass@1 before attributing
a portable benefit to this error. This is a test of one frozen
teacher, not another independent model fit.
Run `python -m research.llm_rsi.phase3.carry`.
