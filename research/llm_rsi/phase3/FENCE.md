# 42C · Which branches actually need a test?

A bad move can be proved impossible without trying all other gates.
A second solver can reuse that proof after unrelated changes. Both rules
are exact. The largest practical gain here comes from the first rule.
This is a fixed compiler for generating feedback in a later experiment.

## Mandatory choices

Use the [nearest-neighbor XOR task and bound H](XOR.md#task-and-exact-budget).
Call a state tight if a program of length H exists. A **drop** removes
one unit of H. Every prefix of a shortest reduction from a tight state
leaves another tight state. Either side alone suffices. Given a product
of H elementary matrices, undo it in order on the left, or in reverse
order on the right, transposing gate indices when using columns. In
particular either side can independently certify impossibility.

Number the wires from zero. In the row problem, let $p^-$ be the
leftmost pivots from the bottom-up scan and $p^+$ the rightmost pivots
from the top-down scan, both indexed by original row in original column
coordinates. H is the sum of their inversion counts. A downward drop
(rows i+1 XOR i) sorts one adjacent inversion of the first permutation.
An upward drop sorts one of the second. Each leaves the other unchanged.
Use the identical construction on the transpose for the column problem.

**Theorem 1.** The following construction returns at least one group on
each side if H is positive. For **each** returned group, some member
starts an optimal reduction whenever the state is tight. Thus one can
branch on the smallest group alone. An empty group refutes tightness.
A singleton is safe to take on the promise of tightness.

For one side, mark boundary i active in direction p when
`max(p[:i+1]) > i`. Use a single vertex per active boundary, combining
directions. From i put arrows to the adjacent boundaries using these
tests, taking the union over its active directions.

* Left if some h < i has p[h] > p[i].
* Right if some h > i+1 has p[h] < p[i+1].

Take each sink component, an interval with both arrows on each internal
link and no outgoing arrow. Its group is **all current drops** on that
side at its boundaries. [Implementation](fence.cpp) uses two linear
scans after elimination.

**Proof.** In a sorting completion every active boundary has to be
crossed in the indicated direction. Otherwise the wrong prefix set never
changes. An inactive direction stays inactive because no inversion
crosses a correct prefix set. An arrow's destination is active in
the same direction by the crossing inversion.

Fix a sink and a completing word on this side. Take its first gate in
the interval. It exists by activity. If its left neighbor in the same
direction occurred earlier, consider the first such neighbor. Until
then p[i] is unchanged, and the entries on its left have only permuted.
The neighbor needs a larger entry on its left, hence a left arrow. This
puts the neighbor inside the interval, a contradiction. The right
argument reverses the inequalities. The opposite gate at the same
boundary is already in the interval. These exhaust the possible
noncommuting earlier gates. Move the chosen gate to the front. Total
length still equals H, so the gate is already a drop. Finally, a nonidentity
matrix has H positive and every nonempty finite graph has a sink. □

## Which edits preserve a refutation?

Keep two masks of directed gates, one per side. For a chosen row
interval record the following reads. Reverse sides for a column interval.

1. Both directions at each internal **boundary** i (including both
   endpoints) on both sides.
2. For each direction active at i, record that row direction at the
   neighboring boundaries i−1 and i+1. For each of p[i] and p[i+1],
   say j, record the opposite column direction at j−1 and j.
   Omit indices outside the wire range.

**Lemma.** Applying any gate outside these masks preserves this interval,
its entire group, and the stated read masks. That gate commutes with all
actions in the group. The edit need not be a drop.

**Proof.** For the downward scan let R(a,b) be the rank of rows
`[a,n)` on columns `[0,b)`. It counts their pivots below b.
A row edit can change it only by adding from above across a−1 and
a column edit only by adding from the right across b−1.

* Activity is R(i+1,i+1)>0. For an active direction, p[h]=j follows
  from differences R(h,b)−R(h+1,b) for b=j,j+1. Check h=i,i+1.
  The left arrow compares the number of pivots ≤p[i] in rows before i
  with i. The right arrow counts pivots <p[i+1] in rows after i+1.
  These counts use the same rectangles and complements.
* A downward drop requires the two leading positions to agree when
  reducing the rows separately against rows after i+1. For the source
  use the submatrix of rows `{i} ∪ [i+2,n)`. Its rank increment over
  the suffix at b=p[i+1],p[i+1]+1 tests equality. An edit into this
  set can additionally cross boundary i in the reverse direction,
  already marked.

Reverse both axes for the upward scan. No incoming arrow from outside
affects whether the interval is a sink. All same-side noncommuting
gates are explicitly marked. Opposite-side actions commute. □

**Theorem 2.** At an empty group record its reads as the support of a
refutation. At a nonempty group whose children all have refutations,
take the union of its reads with all child supports. Then any finite
sequence of gates outside this support preserves nontightness.

Induct on the proof tree. The lemma keeps the same group and moves
every edit past each branch gate. The child proof still refutes that
branch. Apply Theorem 1. This induction uses **proof height** because
edits can change H. Equivalently the proof excludes the entire set
obtained by multiplying on either side by products of the unmarked
generators. If a child's support omits the gate just taken, that same
involution returns to the parent. Use the child proof there unchanged,
skipping all remaining siblings. A timeout never supplies evidence.

## Exponential separation even with an exact state cache

Break ties in group size by rows first, then left endpoint. Try drops
by increasing local ID (down 2i+2, up 2i+1). Count expanded nonterminal
states. Use row bit masks in little-endian order and direct sums.

    P = (2,14,6,11)        H=9
    A = (12,13,11,3)       H=8
    D = (2,14,8,11)        H=8

**Theorem 3.** P followed by m copies of A is tight. Ordinary cut DFS
expands `15·2^m + 9 + 8m` states. Lifting expands `24 + 9m`.
Even an unlimited cache of identical dead matrices leaves at least
`2^m` distinct expansions for ordinary DFS.

P offers row gates 4 and 5. Gate 4 leads to D. D offers 2,3,5, all
dead. Here is its entire tree, one path per empty-group leaf. Numbers
after the prefix are local gate IDs. Add 8 for a column gate.

    2  9 10 14
    3  5  6  2
    5  2  6
    5  6  2

There are 14 nodes including the empty groups. All descendants after
the first choice have group size ≤2. A offers 1,6. The two resulting
states (1,13,11,3) and (12,13,11,8) have minimum group size 3, rows
first. All boundaries between blocks stay inactive. Thus after P's
wrong choice, DFS makes one binary decision on **every** untouched A
before examining D. Each resulting assignment is a different matrix.
D wins the size-3 tie and its proof touches no internal gate of any A.
The failed subtree costs `2^m−1 + 14·2^m`, or `m+14` with lifting.

P's gate 5 instead leads to (2,14,13,11). The successful path in that
block is `3 6 4 1 2 6 4 5`, with one additional empty-group expansion
after trying 5 in place of 6 immediately after 3. A solves on its
first path `1 2 9 3 6 5 4 3`. Untouched A blocks again take a first
decision before the size-3 tie. Then each remaining block finishes in
order. Including the P root adds `10+8m` in both searches. □

This separates two branching algorithms. A compiler that explicitly
factors direct sums also avoids the blowup. Neither this example nor
the [option-count traps](XOR.md) lower-bound all search policies.

## Checks and development results

[Independent rectangle-rank enumeration](fence_check.py) checks every
invertible map on 2–4 wires. It tries every elementary gate to compute
which children actually admit a completion. Among 20,160 four-wire
maps, 13,292 are tight. A singleton is available on 5,312 of those.
An empty group immediately refutes 2,235 of 6,868 others. Across the
three sizes every group passed, as did 17,184 edits outside local masks
and 2,386 edits outside whole refutations. The four-wire gadgets are
also tested in products through 32 wires.

[Development draw 9188](fence-dev-9188.json) uses 512 planted circuits
in each of (wires,H) = (12,48), (12,72), (16,64), (16,100), (20,120).
Rank siblings by the same 512-example demonstration fit plus Gumbel noise
keyed by attempt and matrix. Caches hold 4,096 exact failed states,
direct-mapped. Every reported success passed independent program replay.
The denominator is 2,560. Columns give counts solved within one search.

| DFS | H nodes | 4H nodes | 16H nodes | scored or forced actions at 16H |
|---|---:|---:|---:|---:|
| All drops | 821 | 821 | 821 | 6,611,911 |
| All + cache | 821 | 826 | 837 | 18,064,094 |
| Cut | 684 | 1,230 | 1,321 | 2,565,003 |
| Cut + lift | 684 | 1,235 | 1,325 | 2,568,459 |
| Cut + cache | 684 | 1,384 | 1,541 | 3,064,962 |
| Cut + lift + cache | 684 | 1,388 | 1,550 | 3,074,324 |

At the cheapest cap a single bad choice is fatal. Restricting choices
hurt. With room to recover, the restriction and cache did most of the
work. Lifting added **9 net successes** to cached cuts. That small gain
does not establish a timing advantage. The six implementations ran
concurrently. Their wall times include contention. A node cap leaves
different numbers of actions to score and cache probes to perform.
These are development data, including sizes used during algorithm
design. They measure neither independent retries nor learned improvement.

Run `python -m research.llm_rsi.phase3.fence_check` for the finite
certificates. [Generator](fence_dev.py) records the single development
draw and refuses to overwrite it.
