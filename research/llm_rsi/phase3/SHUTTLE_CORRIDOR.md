# 54K · Require one path through all the tests

This is a fixed verification control for learning from entire routes.
Given two proposed swaps in order, allow each other token to choose a
different path around them. But that token must use **one whole path**.
Earlier tests could use mutually inconsistent steps of the same token.

## The check

Start from [Links](SHUTTLE_ORDER.md). Let R(i,j) mean that we have
yet to exclude event i at or before j. A live diagonal allows the
event. For each token draw an arc for each live event g moving it from
site u to v. Each arc advances one step from the token's origin so the
graph is acyclic. Parallel arcs with different partners are distinct.

For R(i,j) to survive, every moving token must have a path from start
to goal and two ordered cuts in that path. Permit empty segments.

| Segment containing arc g | Required bits |
|---|---|
| Before | R(g,i) and R(g,j) |
| Between | R(i,g) and R(g,j) |
| After | R(i,g) and R(j,g) |

The inequalities are inclusive. If g equals an anchor it fits at
the corresponding cut. If a diagonal dies remove its row and column.

**Soundness.** In any solution containing i before j, take the real
token paths, cutting them at the two events. The order of the solution
witnesses every required bit. This also works for i=j. Induction
preserves every ordered pair and every diagonal used in a real route.
All updates are monotone deletions on a finite relation. Fair iteration
therefore gives the greatest common fixed point below the starting
relation. No more than m² deleting rounds are possible for m events.
Stopping early or skipping tokens preserves soundness.

**Strength at convergence.** With all tokens, every surviving pair
has one such path per token. A path crosses each required rank and
each required row or column boundary exactly once. Use that arc as
the witness in the earlier independent step test. On a participant
of i, the path must use i at its rank because the starting relation
excludes any other choice at that rank from coexisting with i.
Its adjacent steps join at the correct sites and occur on the correct
side of i, supplying the two local Links witnesses. The same argument
holds for j. Thus this fixed point is contained in the joint closure
under Links, all ranks and all boundaries. We do not infer the same
containment for a partial sweep. Paths for different tokens can still
disagree about a partner or order.

## A strict separation

In the [independent review examples](../../../tests/test_rsi_phase3_shuttle_corridor.py),
entries are destinations in row-major order, starting at zero.

    10 11 12  8             14 10  4 13
     5  0  2  9             11  3  8  9
     7 13  3  4              6  7 12  1
     6 14 15  1              2  5  0 15

On the left there are 127,583,399,627 solutions by independent
recursion over physical moves. The joint step test allows 3,231
ordered pairs, the path test 3,230. Consider token 0 swapping with
3 at sites 5 and 6, then token 1 with 11 at sites 10 and 11
(events 19 and 114). Under this hypothesis token 8 must get from
8 to 7. Its individually permitted arcs are 8→9 in any segment,
5→6 between or after, 9→10 and 10→6 after, and 6→7 before.
The only connected path would have to go backwards in time.

On the right the joint test leaves 243 events and 26,566 pairs.
Starting from Links, 45 deleting path sweeps leave none. Literal
search finds no route in 150,086 states. A simpler check that also
requires boundary crossings had caught both original development
examples, which is why it is included in the comparison.

## Implementation and audit

For a fixed first anchor i, store a bit for every second anchor j.
At each site maintain three masks of reachable prefixes whose last
segment is **at most** 0, 1 or 2. Initialize all masks at the origin.
Along each arc intersect the incoming masks with the corresponding
permissions. Take cumulative unions across the three stages, then OR
into the destination. Induction in distance order gives exactly the
paths and cuts above. Intersect row i with the final mask at the goal.

First anchors with identical arc permissions for this token share
one computation. With W=ceil(m/64), a token with a arcs, v sites
and b distinct anchor patterns takes O(W(b(a+v)+m)) word operations
for a full scan, including visits to inactive arcs.
The extra DP space is O(vW). Packed order storage is O(mW).
After the first sweep, deleting R(i,j) marks pivot j on the two
participants of i and pivot i on the two participants of j. Clearing
dead rows and columns follows the same rule. If neither pivot changed
on a token, its surviving witness still works. Revisit changed rows
and columns using reversed paths and transposed order for the latter.
Use a full scan when at least half the pivots changed. All reads
within one sweep share the same snapshot.

* [Native rule](shuttle_corridor.cpp) · [wrapper](shuttle_corridor.py)
  · [exhaustive check](shuttle_corridor_check.py). The 40,320 4×2
  boards include 10,820 feasible permutations and 8,433,641 words.
  All 895,860 literal ordered pairs survive. The path rule removes
  28 more pairs than rank alone on 18 boards. Four unsupported pairs
  remain across four boards. The census prints them.
* Independent GPT-6.3 Astra review supplied the stronger fixed
  control, both separating boards and a false rejection with NumPy
  integer widths. The width had promoted the distance buffer to
  64 bits while C++ read 32. Reproduced, fixed and retested before
  the public comparison. Python integer widths were unaffected.
  The tests compare enumerated cuts, repeated fresh sweeps, a token
  subset, the two width types and multiword replay.

## Public comparison

Development 9379 included fractional path balance, conditional
matching, the DP and a two-board rehearsal. Use 9380 to fit one
Deep and one Raw network on the same 48 supplied 8×8 routes at
H=108, seed shared for initialization and batches. Use the [54J
direct training procedure](SHUTTLE_RULER.md), 144 AdamW steps
and board SD 10. Deep uses the same frozen Qwen dictionary, Raw
uses numeric inputs. Freeze both networks before 9381.

Use 24 new 9×9 boards at each H=136,140,…,164. For each procedure
try 16 tapes at 2H assignments and report pass@1/4/16 and D*.
Compare Links, rank plus axis, one path sweep, full paths up to 128
sweeps, and Delete (new surviving events with only the original pair
tests). Rebuild the neural inputs on each surviving graph. Compare
flat Skip, Deep and Raw on each. Also run four independent Links
searches per attempt for each ranking. Charge all four even after
success. Report elapsed time and assignments separately.

I expect full paths to improve first attempts over Links, less with
a trained ranking than with uniform choices. Four restarts should
still beat them. If the extra proof work helps, test whether it can
teach a cheaper procedure. This experiment tests no learned change
in how a successor trains. No sealed access.

Run `python -m research.llm_rsi.phase3.shuttle_corridor_trial` with
the [54J environment](SHUTTLE_RULER_RESULT.md) and dictionary in a
copy without the result file.
