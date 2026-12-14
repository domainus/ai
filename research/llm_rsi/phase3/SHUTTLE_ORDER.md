# 54G · Prove two swaps cannot occur in that order

A route is a list of H adjacent swaps sending the tokens to their goals.
Here H is half the sum of their Manhattan distances. Every participating
token must get one step closer at each swap. The [old verifier](SHUTTLE_JUMP.md)
uses a pair of paths to check what could come after a prefix. This
experiment asks what we gain by requiring a third event to fit in time.
All rules in 54G are fixed.

## A flow can be impossible to schedule

A fact is a token at a site. An event consumes two facts and produces
two others. Select events with 0/1 variables and require, at every fact,

    outgoing moves − incoming moves = 1[start] − 1[goal].

Draw an arrow between two selected events if the first produces a fact
consumed by the second. **A solution exists exactly when a balanced
selection exists with no directed cycle.** For each token, distance
strictly decreases, so its flow is a single unit path. Every actual
schedule must respect the arrows. Conversely take a topological order.
On each token path the input of the next event is still in place. The
two tokens therefore occupy the specified neighboring sites, and the
swap is legal. The path endpoints give the required permutation.

This distinction survives strong pair tests. On the following 4×4
board, entries are destinations and sites are numbered from zero.

     9 15  7 14
    13 12  2 10
     0  4  1  5
     6 11  3  8

Stay leaves 104 events. The weak closure below leaves exactly H = 24,
one per required step of each token (each event covers two steps).
They balance every fact. Three of them force a cycle. A token is named
by its initial site.

    4 at 8 swaps with 15 at 9       → 4 at 9
    4 at 9 swaps with 12 at 13      → 12 at 9
    12 at 9 swaps with 15 at 10     → 15 at 9, required by the first swap

Even checking every rank with weak closure leaves this selection.
Requiring chronology just on neighboring steps deletes all 24. The
regression test verifies the selection, balance and three arrows.

## Which event must support this pair?

Start with a directed bit R(i,j) for “i could occur no later than j”.
Set the diagonal. For distinct events require both outputs of i in the
[backward closure C(j)](SHUTTLE_JUMP.md). This is a necessary condition
only. A path using i and j in that order keeps the bit. R need not be
transitive. Write L(i) for column i and U(i) for row i as sets of events.

For each noninitial input of i require some event g producing it.
Only use g in L(i). Let Q be the list of those producers. Symmetrically
each nongoal output needs a consumer with time reversed. Optionally
require **every** token step (rank) on the board, in either order
relative to i. For a rank allow g in L(i) or U(i) and include equality.
Call those two permissions early and late. For a producer disable late
even if U(i) also contains g.

In each requirement intersect L(i) and U(i) with the following unions
over its permitted g.

    left support  = union of L(g) and, if early, U(g)
    right support = union of U(g) and, if late, L(g)

The weak ablation allows both sets on both sides for a permitted g.
It loses the implication g ≤ i ≤ j ⇒ g ≤ j. For example, when i
requires a producer, an event j after i cannot be supported by
j ≤ g alone. Delete the incident bits of any absent diagonal.

**Soundness.** Fix a solution. For each event i in it, take the actual
producer, consumer or rank witness g. The total order of the solution
puts every j before i into the left union, and every j after i into
the right union. Equality is covered by the diagonal. Induct across
individual intersections. Each update only removes bits, and increasing
any input relation can only enlarge support. Fair iteration therefore
gives the greatest common fixed point below the initial table. Every
deleting sweep removes at least one of m² bits on m events. Stopping
early is safe.

**What a surviving pair means.** C(j) can acquire facts of a participant
of j only along backwards paths from that participant's input. The initial
bystanders exclude participants by the pair tests, and later additions
follow the same token one step back. Thus comparable distinct events on
one token respect increasing rank. Consecutive ranks must join at the
same site. In particular two alternatives for one rank cannot both occur.

At the ordered local fixed point take a surviving pair i ≤ j. For either
participant of i, a full path exists through i whose steps individually
fit relative to j, with at most one switch from before to after j.
Walk forward using a supported consumer with j as the other event.
Once past j, the ordered test requires every next consumer to stay
past j. Walk backwards likewise. Every choice advances a rank toward
the corresponding endpoint. If j touches this token, the path has to use
j at its rank by exclusivity. Reversing the argument covers participants
of j as well. Different paths can still disagree, and the proof makes no
claim about distant pairs of steps away from the fixed event. The
unconditional rank tests include local tests at convergence since an
adjacent rank of the same token is forced to the correct side and site.

The implementation keeps both packed orientations. Beyond construction,
each local sweep visits at most four requirements per event and at most
twice the sum of indegree times outdegree over facts in candidate joins.
Each visit or join scans ceil(m/64) words. Testing all ranks adds up
to 2m² candidate joins per sweep. Transpose deletions cost O(m²) total.

## Use the proof during search

Keep only live diagonals and recompute the four rounds of route
messages on that menu. Pack the corresponding rows in [required-step
order](SHUTTLE_CLAUSE.md). Maintain the intersection of the future
rows of selected events. A proposed event must leave a candidate for
each pending step, **including its own** two steps, before discharging
them. Its reflexive bit is the only possible witness for those steps
after the intersection. At failure the same selected rows explain the
lost alternatives. [Backjumping](SHUTTLE_JUMP.md) still applies since
deleting unrelated moves preserves each marked exclusion.

Checks cover every ordered pair in all 7,124 solutions on the six-site
grid, explicit triple enumeration on eight 4×2 boards, and multiword
packing and replay on six 7×7 boards.

## One public development ladder

Key 9371 was used to develop the checks and try message scale 1 and
2. Key 9372 draws 32 new boards per H = 124,128,…,152 on 9×9 using
the path-biased sampler from 54A. Each method sees the same boards
and first 16 random tapes. Score by sampling subsets of 1, 4 and 16
out of 16 attempts per board. D* is the largest tested H at 50% for
each column. Every win goes through literal replay. A timeout is a
miss. An exhaustive rejection on these solvable boards would stop
the experiment. Every attempt has 2H nodes except where specified.

Base uses 54D with backjumping and twice the standard BP logit scale.
Long uses an 8H cap. Two and Four pool two or four searches **per
attempt**, alternating double and standard scale with fresh tapes.
All four searches are charged even for an early success. The rest
each run a single search per attempt. Weak ignores the order in the
support unions. Short uses four ordered local sweeps. Links allows
128 local sweeps. Random removes BP from Links. Delete uses the same
event deletions and BP as Links but runs the old prefix tests afresh.
All includes the additional rank tests on every sweep.

| Method | @1 % | @4 % | @16 % | D* | Prep s | Walk s |
|---|---:|---:|---:|---|---:|---:|
| base | 22.73 | 39.13 | 53.91 | 124/132/136 | 4.19 | 6.20 |
| long | 24.46 | 41.01 | 54.69 | 128/132/136 | 4.19 | 16.44 |
| two | 31.42 | 49.78 | 66.80 | 128/136/144 | 4.19 | 12.91 |
| four | 40.94 | 59.70 | 76.56 | 132/136/148 | 4.19 | 26.63 |
| weak | 35.03 | 52.15 | 64.84 | 132/136/140 | 7.60 | 5.12 |
| short | 42.31 | 60.14 | 77.73 | 132/140/148 | 6.37 | 4.84 |
| random | 43.87 | 63.00 | 80.08 | 132/140/148 | 7.60 | 4.58 |
| delete | 42.50 | 58.62 | 71.88 | 132/136/144 | 7.52 | 6.07 |
| links | 49.32 | 67.27 | 81.64 | 136/144/148 | 7.97 | 4.54 |
| all | 60.84 | 77.20 | 89.45 | 140/148/152 | 69.83 | 3.43 |

Preparation charges common board compilation, Stay, proofs, packing
and applicable messages once for a block of 16 attempts. Walk includes
the native call, per-call setup and output buffers. Old Guide reconstructs
its fact closure at each call. All methods reuse the printed setup for
the block. Two and Four invoke Guide separately per group. These are
measured component times, with shared work charged to each user.
Generation, C++ compilation, replay and summary overhead are excluded
from those columns. No equal wall-time claim. Whole pilot 180.0 s.
The [receipt](shuttle-order-9372.json) retains masks, replay digests,
work counts, timing, and per-board proof sizes. Panel field `side` in
this receipt is the H rung for the shared summarizer. Width is always 9.

* Links beat Four by 8.37 ± 1.78, 7.57 ± 1.98 and 5.08 ± 2.50
  percentage points. Against Weak the @1 gap was 14.28 ± 1.42, and
  against Delete 6.81 ± 0.76. Thus using the pair relation during
  search contributed beyond dropping impossible events. The comparison
  with Delete also changes the old prefix check and its setup cost.
* All beat Links by 11.52 ± 1.29, 9.93 ± 1.43 and 7.81 ± 2.06.
  These are paired board differences and one standard error stratified
  by H. This sample measures public headroom. There is no comparison
  with 73 seconds of optimized Links restarts. All reached the top
  rung @16, censoring D*.
* Across the 256 boards, Links retained 185,779 of 212,069 events
  and 134.1M of 177.0M ordered pairs. All retained 179,524 and 122.0M.
  The two used 37.5M and 1,610.3M successful joins respectively.
  Their slowest closures took 51 and 12 sweeps. All short runs stopped
  before convergence. All 18,664 successful search paths replayed
  exactly, including shared first attempts counted within restart
  controls. No internal acceptance gap, no invalid refutation.

This is a fixed verifier gain, with no model update. The next test
should ask whether the learner can use proofs to improve which proofs
its successor obtains, under the same budget as a fixed allocator.
Reproduce in a copy without the result file using
`python -m research.llm_rsi.phase3.shuttle_order_trial`.

## Review of 54F

Astra and Gemini challenged the link from validation loss to better
search. In particular the full marked bound reduces to cross-entropy
minus presentation entropy. Omitting the policy-dependent KL need not
preserve the ordering of policies. Validation scored raw logits while
deployment normalized them. The G6 minus outer Adam @1 difference also
varied across the two recipient groups (+2.55 and −0.45 points).
They saw different boards, so the split cannot isolate initialization.
The negative gate stands. No blind or sealed trial.
