# 52D · One failure gives a short order clause

A delivery robot can hear an alarm long after the choice that trapped it.
On 663 failed schedules the last relevant push preceded the stall by
9.89 pushes on average. Each failure yields a list of order changes.
Every valid schedule makes at least one of them. Even if the robot can
make one change, the rest of its schedule can still fail.

[Model](PALLET.md) · [extractor](gap.cpp) · [witnesses](gap_law.py) ·
[public check](gap_check.py) · [data](gap-9349.json)

## 1. A tight bound for a single failure

Name every push by load and occurrence. The search space consists of
total orders extending every track and the necessary precedence facts
already installed. During branch search, any extra assumptions in these
facts also condition the conclusion. A clause is an OR of comparisons
$a<b$ between events. There are no auxiliary variables.

At a prefix, erase some loads outright. Keep walls, the robot and the
remaining loads at their current progress. Keep all implied inequalities
between their pending events. Any successful continuation would survive
this projection, since the robot can walk each deleted push instead.
We can therefore refute a continuation when no retained first move is
possible, or even one of the relaxed tests in [52A](PALLET.md) fails.

**Theorem.** Let a refuted projection retain $k$ loads and let $e$ be
the last push of a retained load in the failed prefix. For each other
retained load $i$, let $a_i$ be its last performed push and $b_i$ its
next push. Omit missing events. Every valid order satisfies

$$
 \bigvee_i (e<a_i)\quad\lor\quad \bigvee_i (b_i<e).
$$

This uses at most $2(k-1)$ comparisons. In the worst case even arbitrary
pairwise comparisons need that many to separate one specific complete
but invalid order from all valid orders.

**Proof.** If no retained push exists, the same projection already
refutes the root. Otherwise a violation puts every retained load at
exactly the specified progress right after $e$. The robot stands at
the origin of $e$. In the observed prefix, any intervening deleted
pushes and walking give a path from that origin to the observed robot
cell on the projected floor. Walking is reversible. Hence the projected
continuation from either cell is impossible. Comparisons contradicted
by existing precedence can be removed. This proof also justifies
undoing every push back through $e$ in chronological search. It does
not justify banning $e$ after a different prefix.

**Matching example.** Take $m=k-1$ ordinary passages and one last door.
On a 5 by $4m$ grid, rows 0 and 4 are open halls. For each $x=1,5,\ldots,4m-3$,
open column $x$, cells $(1,x-1),(2,x-1),(2,x+1),(3,x+1)$ and nothing
else in the middle apart from the last column, which is open.
The robot starts in the upper hall. Each ordinary load moves down from
row 1 to 2 to 3 in its column, by pushes $a_i,b_i$. Its passage is
blocked only at row 2. The last door load moves up from row 3 to 2
on $e$ and leaves the robot below. Side cells permit passage around a
load in rows 1 and 3. There is no diagonal motion.

The word $a_1\ldots a_m\,e\,b_1\ldots b_m$ fails just after $e$.
Move any single $a_i$ to just after $e$, or any single $b_i$ to just
before $e$. Each new word can finish. The affected passage permits
the return upstairs. The $2m$ sets of reversed comparisons are pairwise
disjoint. Moving an $a$ reverses its order with later $a$'s and $e$,
moving a $b$ with earlier $b$'s and $e$. A valid clause false on the
original word must hit every set. This proves sharpness.

## 2. Any exact list of such clauses can be exponentially long

**Theorem.** For any integers $r_i\ge1$, there is a job with $m+2$
loads and $2\sum_i(r_i+1)+3$ pushes for which every conjunction of
order clauses defining exactly the legal words needs at least
$\prod_i(r_i+1)$ clauses. Four pushes per variable load suffice for
$2^m$. This is about rectangular grids of growing width and tracks
that may revisit cells. The public random sampler is more restricted.

**Construction.** Add one spare ordinary passage with two pushes. For
load $i$ insert $r_i$ excursions $2\to3\to2$ after its first push.
For each vector $0\le t_i\le r_i$ form one bad word.

1. Move every ordinary load including the spare to row 2 in index order.
2. Do the first $t_i$ excursions per load, grouped by increasing index.
3. Close the last door. Then try the spare's final push.
4. Put the remaining excursions in index order, followed by all variable
   loads' final pushes in index order.

Before step 3 both halls communicate via the last door. Immediately
after it all passages are blocked. The spare's support is upstairs.

Take two distinct vectors. Perform step 2 with their coordinatewise
minimum. In the first differing coordinate perform just the outward
half of the next excursion. Now close the door and use that open
passage to reach the spare's support. Push the spare, leaving its
passage permanently open. Finish the remaining half and whole
excursions in the prescribed index order, then the final pushes.
This is legal and respects every comparison common to the two bad
words. To see this, the common prefix excursions precede every
noncommon one in at least one word. Among the rest, every pair in
index order occurs that way in at least one word, since the later
member is in the tail of at least one word. The half moved ahead of
the door is the first noncommon outward half in one word. Its inward
half stays in the ordered tail, including after any earlier common
tail. Comparisons with the door and spare also agree whenever forced.
Thus a clause false on both bad words would also reject this good
word, a contradiction.

For scale, with $\ell_i$ pushes per load and $k$ loads one can always
use at most $(k+1)^2\prod_i(1+\ell_i)$ clauses. Enumerate progress
vectors, possible last events $e$ and next events $f$, allowing a
start sentinel. Forbid each physically invalid transition. Its
antecedent says all performed events other than $e$ precede $e$,
$e<f$, and $f$ precedes every other pending event. This fixes the
robot cell and all load positions, so its negation is one clause.
Treat impossible positions as invalid. The first illegal step of any
invalid word is caught. Any valid word escapes them all. This gives
the same exponential order in $m$ for bounded track length.
A simulator or a search with state variables is outside the lower bound.

## 3. Development check 9349

On 192 generated jobs per row of [the panel](gap_check.py), start with
the 52C Air10 policy. Match its moves exactly in a second implementation.
Use the same per-step, per-load Gumbels after each order change. At a
stall, greedily erase loads in index order if the projected stall still
holds. Alarm instead starts at the earliest stall or failed peel or solo
check and permits these tests during erasure too. This is a sufficient
core. No minimum size is claimed. For each surviving comparison separately
install it, close the order, and replay from the start. No recipe enters
the search. Independently replay every original recipe and every changed
prefix, enforce the installed ordering and check the recipe satisfies
the clause. All passed. Retain only failures of the same initial draw
for the following counts.

| Loads / pushes / walls | Failed | Stall any | Alarm any | Air | Wind | Full |
|---|---:|---:|---:|---:|---:|---:|
| 12 / 24 / 5 | 13 | 11 | 11 | 4 | 5 | 9 |
| 14 / 36 / 5 | 52 | 33 | 32 | 21 | 30 | 39 |
| 16 / 40 / 5 | 70 | 46 | 48 | 32 | 37 | 50 |
| 18 / 46 / 5 | 117 | 71 | 72 | 37 | 44 | 68 |
| 20 / 52 / 4 | 119 | 55 | 54 | 37 | 48 | 54 |
| 22 / 56 / 3 | 136 | 52 | 52 | 34 | 44 | 54 |
| 22 / 64 / 3 | 156 | 60 | 59 | 34 | 39 | 62 |

Stall and Alarm each solve 328/663, with 18 unique to each. Uniform
selection of one literal would average 32.62% and 34.23% respectively.
Stall needed 2,615 alternatives and Alarm 1,992. Exactly 79 and 106
clauses had one forced repair. The native sweeps over all jobs including
their starts took 0.118 and 0.140 s. Air, Wind and Full each got one
fresh attempt per failed job at the original push cap. Their Python
calls took 0.272, 0.478 and 2.662 s including repacking. These are
coverage checks with different costs. They do not establish a speedup.

Each data row records job index, initial legal length, detection length,
zero-based pivot time, retained load count, two literal counts and a
little-endian mask of successful alternatives. Enumerate later and then
earlier changes in increasing event order. This development key was used
while building the check. Reproduce with
`python -m research.llm_rsi.phase3.gap_check` in an empty output location.
A useful next test would let one repair rule generate verified training
examples for its successor. Static restarts, deterministic rules and
exact search have to be able to beat it. No learned gain or sealed run.
