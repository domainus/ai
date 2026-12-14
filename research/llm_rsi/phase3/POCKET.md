# 49A · Can a proof compiler use its own output to improve?

Two [public chains](pocket-9312.json) gained 17 successful tilings on
12,288 attempts over the fixed compiler. **Every selected proof already
occurred in the fixed compiler's raw output**, at every generation on
both keys. This is evidence about selection. It fails the headroom
check for spending pretrained proposals on this mechanism.

## Transferable proofs

Cover each free cell of a punctured rectangle once by translated,
rotated or reflected L tetrominoes. A certificate lists placements.
The [checker](pocket.py) removes four still free cells at each step and
requires an empty remainder. No need to find another solution. The
[search](pocket.cpp) supports up to 15 by 16 and backtracks on the
first cell of minimum remaining domain. Try placements in increasing
order of contacts with the remainder, randomizing ties by job key
and state. Only intra-attempt failures enter the memo table. Reuse of
a memoized full state is free in the node account. A library lookup
always pays the node entry. Report its extra reads and time separately.

Each marked cell has 32 possible rooted placements on the infinite
lattice. A rule gives offsets and allowed masks at up to eight marks,
including the pivot. It asserts that no disjoint placement set covers
these marks using only the masks. A placement covering several marks
must be permitted at **each**. This is checked by independent exhaustive
search on just the marks, ignoring the board and all unmarked demands.
The rule transfers under every square symmetry and translation where
the marks remain free and their actual domains are subsets of the masks.

**Composition.** A blocked mark is a proof with mask zero. To refute a
pivot with domain D, put its actual mask D in the parent. For every
placement t in D obtain a proof after removing t. Copy each child
condition at h, adjoining every rooted placement at h that intersects t.
Intersect the resulting masks on repeated marks. Discard a derivation
if a child lacks a local proof or the union exceeds eight marks.

All copied marks survive in the parent and every actual parent placement
at them satisfies the lifted constraints. Removing t can only delete
placements that intersect t. Conversely any disjoint cover of all parent
marks obeying the constraints must choose a t in D. Its other placements
cover the marks of that child, all outside t. They cannot use a newly
adjoined option. They contradict that child's proof. This also works
when the child invokes an earlier library. A final checker need not
trust the builder or its proof history.

**A redundancy theorem.** Suppose the search already discards a move
immediately when it empties the domain of another free cell. Remove all
two-mark rules at deployment. This preserves node count, status and
successful paths, even with a hard node cap and intra-attempt memoization.
Indeed, when a removed rule matches, no legal pivot placement t can
cover both marks. It would satisfy the rule by itself. Every legal
placement on the other mark must intersect t, since a disjoint pair
would also satisfy it. So every pivot move dies in the precheck with
no child entry. If another rule fires instead, it also returns failure
immediately. Both paths cache the same negative state. Ties use no
variable-length random stream. Induct on search events. Time, work
inside a node and the proof **emitted during training** can still change.

## Experiment

[Runner](pocket_trial.py) and [native interface](pocket_engine.py).
Development used 9310–11. Six rounds on keys 9312 and 9313, 128
fresh boards per round, 11×10 and 10×10 alternately, 96 nodes each.
Both compilers keep counts on independently checked, symmetry-reduced
proofs with at most four pivot options. Keep the 48 most frequent,
earliest on ties. Static always compiles with the original solver.
Live uses the last library and counts a hit for the matched proof
instead of walking the subtree. Descendants can cite a hit. The
reported depth is the smallest observed construction height at the
time of selection, using the earlier bank's recorded heights. It
does not establish a need for earlier proofs.

Sample about 92% free cells, conditional on equal checkerboard counts
and parity of the number of free cells on odd rows matching the tile
count. Each L covers two of each color and an odd number on odd rows.
Apply these checks and divisibility by four per connected component
during testing. Suppress component pruning in both builders to collect
more local explanations. Some test boards are impossible. Only a
checked tiling scores. A timeout never counts as a proof of failure.

Per key and width, 128 fresh square boards with 16 paired attempts at
160 nodes. Widths 10, 12, 14 include a familiar size. Average the chance
of at least one hit in a uniform k-subset of the 16 attempts per board.
The table pools keys. Seconds cover the timed native calls only.

| Solver | Hits | @1 % | @4 % | @16 % | Nodes | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| No move precheck | 4,212 | 34.28 | 44.53 | 48.70 | 936,254 | 0.98 |
| G0 with precheck | 4,511 | 36.71 | 45.67 | 49.35 | 850,515 | 1.41 |
| First library | 4,514 | 36.74 | 45.70 | 49.35 | 845,145 | 1.24 |
| Static 6 | 4,515 | 36.74 | 45.70 | 49.35 | 844,963 | 1.24 |
| Live 6 | 4,532 | 36.88 | 45.88 | 49.61 | 840,753 | 1.27 |
| G0, double cap | 4,974 | 40.48 | 47.95 | 50.39 | 1,388,265 | 1.92 |

Live hits rose 4,511 → 4,514 → 4,516 → 4,518 → 4,524 → 4,527 → 4,532.
Static reached 4,515 by round two. Live made 146,533 library hits
but saved only 4,210 nodes vs Static. Both ended at width 10 for every
k on both keys. Only one and three of Live's final slots respectively
had recorded depth above one. Every successful path replayed. The
independent packing test covers all 16,511 nonempty 4×4 masks with
area divisible by four.

Static and Live builder times were 0.100 and 0.100 native seconds
(7.32 and 5.76 seconds with Python and validation). At deployment
the totals with Python were 1.68 and 1.74 seconds. Timings use one
pass and include order effects, shared validation caches and runtime
noise. No speed claim. The artifact records work and wall time by arm.

## Test of the explanation

On [one further key](pocket-size-9314.json), [trim](pocket_size.py)
two-mark rules after training. Exact status, node counts and every
successful path stayed identical on all 6,144 attempts for each compiler.
Static kept 22 rules and Live 30. Refilling with the next most frequent
larger rules raised Static from 2,337 to 2,346 hits. Weighting counts
by marks minus two reached 2,349, ahead of original Live's 2,347.
Applying the same weighting to Live reached 2,356, at 0.636 native
seconds vs Static's 0.628. Every variant solved the same fraction of
boards within 16 attempts (49.22%). This targeting change is post hoc.
The remaining seven-hit difference cannot establish compounding growth.
No sealed use, model call or promotion.
