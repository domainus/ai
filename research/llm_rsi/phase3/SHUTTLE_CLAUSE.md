# 54C · A necessary test about a swap that has not happened yet

A token with distance d must take steps 1 through d. For each step,
form a clause of all surviving swaps that could perform that step.
A valid solution contains exactly one event in each clause. A second
family uses each required horizontal and vertical boundary crossing
in place of the step number. Both constructions use the original
start and the goal, never the generating path. Rank and Axis each
assign two clause memberships per event.

## Why a prefix can disqualify a future swap

Take an event e with input facts a, b and output facts c, d. Immediately
before e, every true fact is a, b, or a placement compatible with both
inputs in the forward table and both outputs in the backward table
([54B](SHUTTLE_TABLE.md)). Mark these candidates. Close the marks
backward along each token's individual surviving edges.

If e occurs later, the fact about each token at *any* earlier instant
must be marked. Follow that token's actual path to just before e to
prove this. So a newly placed token on an unmarked fact can rule out e
permanently on this branch. Maintain the intersection over all facts
created so far. Omitting the initial facts only weakens the check.
Remove obligations satisfied by the proposed swap before testing
the remaining clauses. If any has no remaining event, reject the move.
This is necessary even when some clauses overlap. A nonempty clause
does not guarantee a feasible continuation.

The [packed checker](shuttle_step.cpp) stores each clause in a contiguous
field within a 64-bit word. OR the high bit into each field of the
candidate word z, subtract a 1 from each field and OR with the original
z. The high bit is set exactly for nonempty fields. No borrow can escape.
This also works for a single bit and a full word. An earlier scalar
implementation agreed with packed Rank on statuses, successful paths and
search counters for 3,584 public development attempts on 5 to 10 sides
(key 9360). Both counters then included partial non-sink ballots.
The new walk establishes closure of a component before checking moves.

## Two stronger fixed alternatives

* **Coupled** retains a mask of possible bystander facts for each event.
  Intersect it with the four-row condition above after every pair of
  sweeps. In the next sweeps allow only these bystanders to persist
  through that event. **Arc** also requires each bystander to be
  compatible, forward and backward, with at least one remaining placement
  for every other persistent token whose domain has at most four facts.
  A real path supplies all these witnesses. Both variants intersect
  forward and backward rows for search. The future test itself still uses
  ordinary pair sweeps on surviving events.
* **Split** asks which comes first for one token, its p-th horizontal step
  or its q-th vertical step. While only one threshold has been reached,
  the order is known and cannot reverse. Delete all events touching a
  fact incompatible with the branch, run Stay separately, and union the
  surviving events and pair rows across non-refuted branches. Intersect
  the result with the incoming table. A valid path survives in its own
  branch. Repeat up to four times with distinct questions. Random samples
  from the available menu. Balanced maximizes the product of the numbers
  of events directly excluded in the two cases. One split on token 7 at
  (1,1) refutes the 4×4 Match witness in [the test](../../../tests/test_rsi_phase3_shuttle_clause.py).

The independent 54A/B reviews motivated feedback of the bystander masks,
small-domain consistency, delayed ballot work and a fixed-size ladder.
On every nonterminal 3×2 permutation the tests compare all three clause
families and every available single split with exact reachability.
Coupled and Arc also preserve every positive on this census.

## Public key 9364

One draw of 48 fresh boards at each of eight distances on a 9×9 grid.
H runs from 112 to 140 in steps of four. D* is the greatest H at 50%
on each retry metric. All arms share the boards and first 16 search
seeds. A trial gets a 2H node cap except as shown. Two and Four run
all short searches, each capped at H, and count the group as one
trial. The remaining seeds are independent of split selection. Each
board shares its table across 16 trials. Each solve call includes clause
packing, compilation and search. Preparation, search and independent
literal replay are timed separately. Trials only count sorted boards
with exactly H swaps. A timeout gives no proof of impossibility.

| Fixed method | @1 | @4 | @16 | D* (1/4/16) | Prepare s | Solve s | Nodes M |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stay | 28.66 | 49.64 | 68.75 | 116/124/132 | 2.38 | 2.64 | 1.35 |
| Rank | 38.56 | 60.83 | 78.39 | 120/132/132 | 2.37 | 3.72 | 1.28 |
| Axis | 38.38 | 60.86 | 76.82 | 120/132/132 | 2.27 | 3.66 | 1.28 |
| Both | 39.03 | 61.47 | 78.91 | 120/132/136 | 2.32 | 4.34 | 1.27 |
| Coupled + Rank | 39.01 | 61.32 | 79.43 | 120/132/132 | 2.62 | 3.54 | 1.27 |
| Arc + Rank | 40.53 | 63.14 | 82.55 | 120/132/136 | 7.70 | 3.93 | 1.26 |
| Random + Rank | 42.37 | 64.19 | 80.73 | 120/132/136 | 13.38 | 3.90 | 1.25 |
| Balanced + Rank | 40.85 | 62.21 | 78.91 | 120/132/132 | 12.15 | 3.56 | 1.26 |
| Rank at 8H | 41.23 | 63.52 | 80.47 | 120/132/132 | 2.36 | 8.41 | 4.14 |
| Two × H | 34.03 | 54.22 | 70.83 | 116/124/132 | 2.40 | 5.08 | 1.55 |
| Four × H | 44.63 | 63.18 | 78.12 | 120/132/132 | 2.34 | 9.02 | 3.10 |

Rank gains 9.90 ± 0.59 percentage points at @1 over Stay. Both adds
0.47 ± 0.12 over Rank. Arc adds 1.97 ± 0.41 at nearly twice the
combined preparation and solve time. Random gains 3.81 ± 0.57 on
Rank, beating Balanced by 1.51 ± 0.65. Four short attempts beat Random
by 2.26 ± 0.83 at @1 in less time but lose at @4 and @16. Two short
attempts lose to one deeper one at equal node cap. These are paired
board standard errors stratified by H. No inference across training
seeds. No learned test or sealed evaluation.

[Raw results](shuttle-clause-9364.json) record per-board trial masks,
successful word digests, event counts before and after splitting, timer
breakdowns and work totals. Common generation and graph construction
took 1.75 s. Work columns count successful individual walks (including
multiple successes in a restart group), nodes, examined exchanges in
sink components, rejected moves, branching nodes and children. The
three setup counters aggregate closure sweeps, event visits and occupancy
checks, including both split children. Extra sweeps inside the clause
compiler are in solve times, outside those counters. Of 30,527 reported
successes, all replayed correctly. Caps, effective work and wall times
differ. Use `python -m research.llm_rsi.phase3.shuttle_clause_trial`
in a checkout with a fresh output path.
