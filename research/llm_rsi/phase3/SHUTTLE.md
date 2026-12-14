# 54A · Which mistakes require a joint test?

The next experiment needs a verifier that can acquire new tests and then
use those tests to build stronger ones. First measure the opportunity for
a fixed verifier. This is an exact small-board study, with no model fit.

## Routing and the fixed solver

Put a permutation on a rectangular grid. Entry `s[i]` names the destination
of the token at site i. Restore identity using adjacent swaps in

    H = sum_i Manhattan(i, s[i]) / 2

steps. H is integral (total positive and negative displacement match on
each axis). A swap can remove at most two units of distance. Both tokens
must therefore take a shortest step at every swap. Tokens already home
cannot move. Each remaining token stays inside its own rectangle between
start and destination. The checker simply counts steps, checks adjacency,
executes the word and compares with identity. Its cost is linear in board
area plus word length, using the grid's distance table. No complexity
lower bound on finding a word is assumed.

Reverse any solution word to get a solution of the inverse permutation.
For public practice, start at identity and take uniform random adjacent
swaps that increase H by one, restarting a walk if stuck. Expose only
the resulting board. This creates a solvable, path-biased distribution.
The census instead grows *all* possible walks, merging equal states.

**Cut.** Make a vertex for each unfinished site and point to every
possible first destination of its occupant, excluding fixed sites.
Take any nonempty set closed under these arrows. The first swap touching
the set in a solution must be an internal reciprocal pair. Every earlier
swap is disjoint from it, so it can be first globally. Thus a search can
choose the smallest ballot of reciprocal pairs over successor closures
and discard all swaps outside that ballot. A closure with none refutes
the board. The same rule works from the other end using the inverse.
Removing directions proved impossible by another sound test preserves
the argument.

## What an additional test can prove

Index each moving token by its initial site i. A fact (i,u) says that i
is now at u. Each geometrically possible event consumes two facts a,b and
creates the reversed pair c,d. The old facts specify adjacent positions
of the two tokens and the new ones move both closer. All other facts
persist. Include every event inside the rectangles except moves involving
a fixed site.

A width-k test tracks sets of at most k facts, asking if they can hold
*at the same instant* in any legal prefix. Initialize with all such subsets
of the initial state. For each event and each possible set T of persistent
facts disjoint from a,b, add the tracked subsets of

    T ∪ {c,d}      if every tracked subset of T ∪ {a,b} has been marked.

Only T of size below k is needed to get a new mark. Iterate to closure.
Every real prefix is included by induction on its length. Extra marks
are allowed. The same argument works for any sparse family of tracked
sets if the update considers every needed T, including untracked T.
The empty test is always true.

At k=1, accept a step when both inputs have been seen. At k=2, require
the input pair, then copy the intersection of their co-occurrence rows
to both new facts after removing the two consumed facts. Mark the output
pair too. The diagonal encodes individual facts. Neither level needs to
enumerate complete token arrangements.

For solution testing also run in reverse, starting with goal facts.
Delete events whose inputs cannot occur together in the current
direction. Recompute to stability in both directions, rejecting if any
required subset of the opposite endpoint is absent. In a real solution
all events survive every sweep by the prefix argument applied to the word
and its reverse. A rejection is conclusive. Survival gives no guarantee.

## A bound in terms of competing histories

A **trace** is a maximal legal history up to exchanges of consecutive
disjoint swaps. Maximal includes failures ending with no legal move.
Let m be the number of traces from a board. Then the one-direction
width-k closure is exact on all its tracked sets if **k ≥ 2m**.
This is a sufficient condition. Counting traces may itself be expensive.

1. Fix one maximal history. Order its events along each token and take
   transitive closure. Every linear extension is executable. Immediately
   before each event both tokens have undergone exactly their specified
   earlier moves and so are at the required adjacent sites. Conversely
   incomparable events use disjoint tokens and commute when both ready.
   Thus the possible prefixes of this trace correspond to order ideals.
   Recording the sequence of sites for every token identifies the trace.
   In fact the next visit of a token to a new site could seem ambiguous
   if one only stores the site lists. At any common prefix each token
   has at most one next partner under those lists, the current occupant
   of its next site. Enabled mutual exchanges are disjoint, so one can
   move any chosen enabled exchange to the front of either history.
   Induct on the remaining length.
2. A token never returns to a site. Within one trace a fact either never
   holds, or requires including its arrival and excluding its departure,
   with missing endpoints unconstrained. If every pair of facts and
   every single fact in a set can hold, the downward closure of all
   required arrivals excludes all forbidden departures. A violation
   would already involve at most two facts. This proves joint feasibility
   in the trace.
3. Every actual prefix extends to a maximal history since H decreases.
   If a set is unreachable, each of the m traces supplies an impossible
   singleton or pair within it. The union is still unreachable and has
   size at most 2m. Therefore, inductively, whenever the closure marks a
   set based on already correct checks, its full predecessor set must
   be realizable. Executing the indicated event realizes the new set.
   This proves the reverse inclusion.

The factor two in the obstruction-size bound is attainable even at
m=2. On four columns take `(0,1,4,6,2,7,3,5)`. The two maximal traces
begin with (2,6) or (6,7). No prefix realizes the four facts (3,3),
(4,4), (5,7), (7,5), yet each three can hold. The regression test
enumerates all prefixes. This concerns the size of a minimal conflict,
not a need for width four to decide this board.

In particular if no reachable state ever offers two swaps sharing a
token, all choices commute until their turn and m=1. This includes
boards with just one possible geometric route per moving token after
removing fixed sites. For this last claim restrict to moves completable
on that token's route, deleting any other events first. If there is no
route, reject immediately. With unrestricted events a move can instead
strand the token on a dead spur.

This is also a prescription for a small complete verifier vocabulary.
Include **all inclusion-minimal unreachable sets** as tests, plus any
questions of interest. Every attempted false derivation has a predecessor
containing one of those tests, so the same induction makes the tracked
answers exact. Finding that vocabulary is the hard part. Sparse learning
can omit checks and lose power without licensing an unsound rejection.

## Exhaustive public check

[Boards and source digests](shuttle-9361.json) ·
[grid](shuttle.py) · [checker](shuttle_proof.py) · [census](shuttle_check.py).

Count distinct bad states reachable in one legal step from any solvable
state. 'Mixed' counts solvable boards with both safe and fatal moves.
Each rejection column gives the first test that caught the state, in
order from left to right.

| Grid | Solvable | Mixed | Bad | Cut | Singles | Pairs | Triples |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2×2 | 20 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3×2 | 376 | 36 | 30 | 18 | 12 | 0 | 0 |
| 4×2 | 10,820 | 3,032 | 3,638 | 1,412 | 1,458 | 766 | 2 |
| 3×3 | 98,647 | 37,628 | 41,894 | 13,174 | 21,792 | 6,928 | 0 |

Every nonterminal solvable board retained a safe move in its cut.
The two-sided pair test retained every safe first event. On four columns,
`(3,6,4,5,7,2,0,1)` has H=11, passes pairs and fails triples.
Its 180-degree rotation is the other survivor.

On all 720 permutations of six tokens we also enumerated maximal
histories and checked the fast rows against the set reference. All 404
boards with m=1 had exact forward pair answers. Four of the 176 with m=2
had extra pairs. On `(2,5,3,1,4,0)` the pair (2,5) and (0,2) is one such
false positive. Width three removes it. This counts joint questions
anywhere in a prefix, a different measure from accepting a whole board.

Run `python -m research.llm_rsi.phase3.shuttle_check` with assertions.
The next step is to measure residual errors and costs on larger grids
before training any rule. No evidence of recursive gain yet.
