# 42B · Can a search procedure learn where to change itself?

**Public Tier 1.** Two small Qwen edit banks and fresh optimal XOR tasks.
Keep the [checker](XOR.md) and feedback budgets fixed. Test whether the
ability to find a new solver transfers when we throw the old solver away.

## A program changes the search that will change its next version

Each bank contains 32 four-term corrections from the frozen, local
Qwen3-4B-Instruct-2507, MLX 4-bit. See [prompt](radius_menu.py) and
[draws](radius-menu-9181.json). The banks have ranks 27 and 28.
Charge each arm for its 32 × (448 padded input + 13 output) tokens,
generated once per bank. Standardize cues by within-state option
deviation floored at .2 and corrections by their deviation, on the
recorded 9180 calibration. Use both banks as paired conditions. They
are neither independent seeds nor new draws at evaluation.

A solver starts with five times the count of next options. Break ties
and explore with unit Gumbel noise at every step. A 32-vector c changes
its score by adding each Qwen correction times the corresponding c.
A teacher stores only 32 log radii L, initially zero. For eight standard
Gaussian directions z set d = unit(exp(L) ⊙ z). Evaluate a positive and
negative edit along each. Move along the unit vector parallel to

    Σ d [pay(positive) − pay(negative)].

Zero credit makes no change. Use the unit chord for edits clipped at
the boundaries. This paired rule is the **same function at both levels**.

* A pupil starts at c=0. Run three updates with probe radius 1.8
  and step 1.08. Each uses 48 fresh 8-wire, 32-gate tasks. Grade
  the final solver on 192 fresh 9-wire, 36-gate tasks. Each pay is
  the approval rate plus .15 times mean fraction of gates completed.
* At each of six visits the target of editing is now **L itself**.
  Use probe radius 2.6, step 1.82 and clip log radii to [−2,2]. Pay
  is the resulting fresh pupil's jury score. Start all candidates
  with identical problems, random directions and solver tapes. Reset
  all three at the next visit. For Live, current L determines the
  edit directions on itself. Each proposed L determines its pupil's.
  Only the new L goes to the next visit. No signed solver edit or
  solver weight is passed directly. Radius choice still identifies
  specific Qwen directions, so this is a bank-specific optimizer.
* Exact compares all output rows. Spot compares all output bits on
  a single uniform binary input. A stopped solver returns its partial
  program, with no free repairs. A wrong map of difference rank r
  passes with probability 2^(−r) since the input must lie in its kernel.
  Spot is a deliberate restriction. Exact verification is cheap and
  a length check alone catches a stalled solver on this distribution.
  Always record both. The trainer sees only the active score.

## Falsifiers and budget

Fixed tunes L with the original spherical rule throughout. Early
uses the first updated rule for further teacher edits. At visits
3, 5 and 6 fork Live with the identical installed L, noise and tasks,
changing only the rule proposing its own edits to zero or the preceding
one. A swap can change the edits themselves. Slope estimates priorities
from mean first-step solver credit over the 96 Restart searches,
taking log absolute mean times √32 before clipping, with a .05 floor.
It never performs teacher search.

Flat spends all those trials on direct solver search, starting each
visit's 16 independent three-step runs from the preceding jury winner.
Restart starts from zero every time and keeps the highest jury score
over all visits. Each full arm spends 221,184 training attempts and
18,432 jury attempts per bank, with identical problem counts, gate caps
and within-visit tasks. Direct controls have independent inner mutation
draws per candidate to avoid identical trials. These are logical caps.
Record actual elapsed time. The extra swap branches are diagnostics
only. The two other shortcuts use next-option score 8 and a linear
demonstration fit with score 3 plus next-option score 5. Also score
fixed beams with distinct matrices and width k at k times the expansion
cap. Count either distinct or all next operations. Beam success at width
k is a separate budget comparison, not k independent attempts.

## Decision fixed before fitting

Keys 9182/83/84 for exact fit, reset, transfer. Reserve 9185/86/87 for
Spot if Exact shows promise. Development used 9180 and the published
9181 banks. On six fresh paired resets per bank, discard all solver
state from teacher arms. Give each frozen rule one three-update pupil
and measure its actual success at n=12, t=36,42,…,78, with 64 fresh
maps per rung, 16 independent restarts on a shared monitor. Give each
direct control the same further three updates from its stored solver
using spherical search. Include its frozen version too. Average over
rungs, resets and banks. Never feed transfer results into the loop.
Report exact pass@1/4/16, highest t with at least 50% pass@1 (D*),
per-rung false acceptance and lost successes. Use paired tapes, including
over resets. Replication is conditional on one set of training problems.

Advance only for three pass@1 records above all prior generations by
at least half a point, including one after G3. Require G6 at least
two points above G0, Fixed, Early, Slope, direct and shortcut controls
at @1 and @4, strictly higher D* and no @16 loss. Include beam in its
own width column. At least two of three interventions must beat both
swap alternatives by half a point at @1. Require no faulty exact
approvals and an overall Spot gap under .10 when used. Improvement
over G0 alone licenses no sealed work. A negative Exact stops the
screen. Any broader test needs a new draw and review.
