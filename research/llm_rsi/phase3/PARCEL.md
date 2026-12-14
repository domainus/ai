# 53A · What can a full repair tree teach?

Public development only. [Three-replay search](parcel.cpp) ·
[training](parcel_fit.py) · [trial](parcel_trial.py) ·
[9356–57 readout](parcel-9357.json).

**Stop at Strong.** Scoring all edits, including unseen later ones
during public practice, raised first-try performance over untrained
search. Recomputing labels with the current solver cost 31 successes
against leaving the teacher uniform. This is a direct solver screen.
There is no evidence for crediting the improvement procedure or for
advancing to a new pupil or a sealed study.

## Test

Start at the first failed Air10 schedules from [52E](ORDER.md).
Try at most three new schedules per attempt. Keep all untried siblings.
Propagate each proposed order and reject contradictions before spending
a replay. At a failure add that node's surviving children to the queue.
A queue entry includes its whole path of required orders. Each replay
starts at the original board and uses the same original noise tape.
Success ends the attempt. Depth priority uses +1000 per level,
breadth uses −1000, flat uses zero. Add the candidate score and a
fresh Gumbel per pending candidate at each selection. No replacement.
A retry starts with the original failure and a new selection stream.

We materialized the complete bounded public tree once per job.
[The simulator](parcel.py) exposes scores only on open nodes.
The score inputs are the existing seven prompt fields, depth, and
26 numbers available *before* that replay. They include the last
time the requested push was legal, its change to accessible area
minus twice its change to traffic, the first scheduled push that
the new order would disallow, its alternatives and the size of the
order closure. The tied 634 contexts on the [six-push case](ORDER_TREE.md)
have scores −3 and +1 on that first measure. It selects a winning
two-edit path. An install failed on 8/57,166 source proposals and
2/31,718 test proposals, so skipping contradictions helps little here.

Development key 9355 compared queue orders, score scales, label types
and scopes. Depth did best among the simple policies. The training
draw 9356 uses 1,536 failures at 18 loads and 52 pushes with four walls.
9357 uses 192 new failures on each of 14/36, 16/42, 18/48, 20/56 and
22/64, five walls, with two fifths of the schedule made in reverse.
All 16 attempts use the same job as each other. Report the probability
of at least one win among k of the 16, averaged across jobs.
D* is the largest load count at or above 50%. A vote for a schedule
requires physical replay. All 7,976 source and 4,619 test winning paths
passed independent simulation and every imposed order (5,069 and 2,896
distinct job-word pairs). Zero invalid approvals. No deployment truth,
generator solution or branch outcome is an input to a decision.

## What receives feedback

Train a 48-hidden-unit SiLU head plus the [52E Qwen3-4B adapter](ORDER.md).
Initialize the output and adapter residual to zero. Standardize using
only source rows. Use six rounds of eight full-batch AdamW steps at
.012 for the head and .0006 for the adapter. Fit binary cross entropy
on **all** installed orders. A success is worth one. At an internal
node, take the exact expected success of choosing one child with the
previous round's logits times two and continuing down that branch.
A childless failure is zero. This teacher follows one path. Deployment
can fall back on siblings. The two objectives can differ. All controls
get the same public trees. Uniform uses zero teacher logits throughout.
Early freezes the teacher after two rounds. Immediate labels only
immediate wins, Root also removes all non-root menus. Reachability
takes the best bounded continuation for every node. Brief omits the
26 new cues and depth. Net drops Qwen. Linear also removes the hidden
layer and uses .04. All learned arms deploy at score scale two with
depth priority unless suffixed soft (one) or hard (four).

| Search | @1 | @4 | @16 | D* @1 |
|---|---:|---:|---:|---:|
| Uniform breadth | 63.74 | 69.39 | 71.46 | 20 |
| Uniform flat | 65.51 | 77.86 | 84.58 | 20 |
| Uniform depth | 66.95 | 81.33 | 87.81 | 20 |
| Last feasible push score | 69.30 | 75.37 | 78.85 | 22 |
| 52E Prior | 70.87 | 79.72 | 83.96 | 22 |
| Root | 73.56 | 80.26 | 84.38 | 22 |
| Immediate | 74.54 | 81.38 | 84.69 | 22 |
| Reachability | 74.00 | 82.56 | 86.46 | 22 |
| Uniform teacher | 74.31 | 82.84 | 86.56 | 22 |
| Early | 74.15 | 82.87 | 86.46 | 22 |
| Brief | 71.95 | 81.59 | 86.56 | 22 |
| Linear | 72.61 | 82.42 | 86.56 | 22 |
| Net | 74.18 | 82.63 | 86.67 | 22 |
| Live G1 | 71.88 | 80.28 | 84.48 | 22 |
| Live G2 | 74.19 | 81.54 | 85.52 | 22 |
| Live G3 | 73.15 | 82.25 | 86.88 | 22 |
| Live G4 | 73.72 | 82.18 | 86.15 | 22 |
| Live G5 | 74.26 | 82.98 | 86.56 | 22 |
| Live G6 | 74.11 | 82.86 | 86.56 | 22 |

The G6 minus Uniform teacher difference at @1 was −0.20 ± 0.12
percentage points. Against Early it was −0.05 ± 0.05, against Brief
+2.15 ± 0.48, against Net −0.07 ± 0.18. These are descriptive paired
standard errors over jobs on one training draw. D* saturated. The
soft G6 and soft Uniform teacher both reached 87.81% @16. Hard Net
and hard Immediate shared the best @1 at 75.68%. No scale rescues
the claim. After the last update the expected labels differ from the
uniform teacher by .01687 on average. Only 2,741/57,158 differ by
more than .10. This is a test of changing the evidence given to the
optimizer under shared features, fixed trees and equal optimization
steps. The targets have limited room to move.

The source tree took 3.65 s after generation. The five test trees
took .90 s total. Training took 1.70 s for Live, 1.31 s for Uniform
and .84 s for Net on the M5 Max. These measurements share the
[existing cached Qwen prompts](ORDER_RESULT.md). The 15,360 G6
attempts used 28,980 logical replays and 5,316,339 push options.
Uniform teacher used 28,868 replays. The cap matches. Actual work
varies. Queue and full-tree score timings in the JSON are for the
offline simulation. They exclude producing the trees, so they cannot
be read as live search throughput. Run the module
`research.llm_rsi.phase3.parcel_trial` with the 52E cache in a clean
output location. The writer refuses to overwrite results.
