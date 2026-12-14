# 48A · Write a change as a failing test

How can a solver use its own capabilities to improve the search that
builds its successor? One approach is to express proposed changes as
programs with constraints, then ask the solver itself to find a program
that meets them. This requires an exact interface between the two
tasks. Here is one on ordinary comparisons. It works even if the solver
never sees the proposed change in source form.

Every gate compares wires i < j, leaving the smaller key at i. A layer
is a matching. A prefix P feeds a known sorting suffix whose last gate
was deleted. A solver must supply a binary input that leaves the output
unsorted. Replay costs linear time in the number of wires plus gates.

* With two prefix layers we can count all failures in O(n) arithmetic
  operations.
* Three layers suffice to express **any conjunction of clauses of one
  to three literals** with 5 wires per literal occurrence, or 8 with
  every layer a perfect matching. Every failure decodes to a satisfying
  assignment. Every satisfying assignment has a constructive lift.
* Uniformly sampling failures can severely bias proposed changes.
  The exact distortion in the 5-wire construction is given below.

These are results about the prefix before a particular known suffix.
The whole faulty program has more than three layers. None of this
requires an assumption that finding a failure always takes exponential
time. In particular it gives no evidence for recursive gains.

## 1 · Target a single pattern with a single omission

Let y be any unsorted binary word. Let A be its set of a ones, B its
set of b zeros, u the first position of A and v the last position of B.
Using zero-based indices, u < b ≤ v. Compute min(A) at u and max(B)
at v by tournaments within each set. Sort the n−2 other wires together
in increasing index order, then separately sort the first b and last a
wires. Omit the final comparison (b−1,b).

Consider an input z to this suffix with m ones, z different from y.

* For m ≤ a, the minimum at u is zero. At most a−1 ones remain
  outside {u,v}, since if m = a then B contains a one. Hence the
  first b−1 sorted residual wires are zero. The left block is all zero.
* For m ≥ a, the maximum at v is one. At least a−1 ones remain
  outside {u,v}, since if m = a then u holds zero. The right block is
  all one.

For y itself the left block has just one one and the right block just
one zero. The missing comparison fixes precisely this inversion.
Restoring it sorts inputs over any totally ordered alphabet. Otherwise
threshold an inverted pair at its larger value. Thresholding commutes
with every comparison and would expose a binary inversion. No ascending
network can fail on an already sorted binary target.

[fault.py](fault.py) expands the sorter into gates. For the sort
subroutine, pad with high ones to a power of two, sort the halves and
recursively merge the alternating subsequences of the two sorted halves.
The even-index subsequence has zero to two more zeros than the odd one.
In the interleaving only a gap of two causes an inversion, from odd index
to next even. The last parallel comparisons fix it. Phantom wires always
contain ones and their gates can be dropped. The suffix uses O(n log² n)
gates and O(log² n) parallel depth. Thus any prefix P fails exactly on
the preimages of y. Everything below can be checked by actual execution.

## 2 · Two matchings

Name one intermediate binary variable per wire. The first layer gives
a factor on each of its edges, with entries in order 00,01,10,11.
Its counts are (1,2,0,1). The second gives an indicator on each of
its edges requiring the comparison to produce the target bits. Pin
unpaired second-layer wires directly. An unpaired first-layer wire has
one preimage for either value.

Every component is a path or cycle, including isolated points and
parallel edges. Multiply the 2×2 matrices in order, transposing an edge
when traversed backwards, inserting diagonal pins at their vertices.
Sum all four entries at a path end or take the trace on a cycle.
Multiply across components. Expansion of the products sums each valid
intermediate labeling with exactly its number of input words. This is
[fault_count.py](fault_count.py). Zero or one layer can be padded with
empty matchings. Integers can be n+1 bits long. Saving predecessors
would also reconstruct a witness in linear many operations.

## 3 · Three matchings

[The compiler](fault_clause.py) accepts literals with repetitions,
both polarities, unit clauses and variables with a single occurrence.
Assume at least one clause. Number the L occurrences in clause order.
Give occurrence i a copy z_i of its variable. Link copies of each
variable in a directed cycle with next index j. The implication clause
(¬z_i or z_j) on every link forces all its copies to agree, including
the harmless case j=i.

Lay out the wires from left to right.

1. One selector s_i per original occurrence.
2. Two adjacent selectors per implication, in order ¬z_i, z_j.
3. Two adjacent rails per copy, in order positive, negative.

Layer one compares each original selector with its literal's rail.
Layer two compares the two selectors of each implication to the
corresponding rails. No rail is used twice in this layer. Also compare
the first two original selectors in each clause of size at least two.
Layer three compares the two rails of each copy, the two selectors of
each implication, and the second and third selectors of each triple.

Require output 01 at each pair of rails and at each implication pair.
Require the original selector group in each clause to end in a single
one following zeros. The target is unsorted since it has a one before
a zero rail. The three layers are parallel matchings.

**Decode.** Read the positive rails immediately before layer three.
One rail per copy is true. A selector still high after touching a rail
certifies that rail high, since rails only increase until layer three.
Consequently the selected implication literals are true and the cycles
enforce agreement. The comparisons within each original group conserve
the number of ones. Each group has picked one true literal.

**Lift.** Start the rails at their truth values. Mark one true selector
in each original clause and each implication. All selector–rail gates
are already ordered. On a triple with one mark, the first comparison
moves any first mark to second, the next moves a second mark to third.
This produces exactly the target, including for units and pairs.

**Perfect layers.** Add 3L reusable wires at higher indices with targets
all one. Each layer pairs its idle real wires with distinct high wires
and pairs the rest of the high wires among themselves. There are 3L
idle real wires in the first layer and at most L thereafter. The even
total width ensures parity. The previous lift works with all extra
inputs one. Conversely, real wires idle in layer one are free before
their first use. In layers two and three only original selectors can
have these extra comparisons. They can only lose marks. A final mark
still requires an original true literal. This proves the equivalence
even if extra wires started low.

**Reverse reduction.** For a min output c from x,y use clauses
(¬c or x), (¬c or y), (c or ¬x or ¬y). For max, complement all
three variables in those clauses. Reuse names for idle wires. Pin the
outputs by units. This is a linear translation to clauses of size at
most three. Each input has exactly one internal computation.

### Exact bias of failure sampling

For the unpadded compiler the number of failure inputs decoding to a
fixed satisfying assignment is

    product over clauses C of t_C · 2^(t_C − 1),

where t_C counts true occurrences with multiplicity. Indeed exactly
one implication selector is eligible on each link. It must survive, so
every true rail is already high before layer two and every false one
is low. The inputs to layer two on these pairs are forced. In an
original clause choose any one true occurrence to survive layer one.
Its inputs must be 11. A false occurrence needs 00. Each remaining
true occurrence needs one of 01 and 10. These choices are independent.

Thus a clause contributes 1, 4 or 12. A sampler of uniformly drawn
failures would not in general sample uniform solutions. Replicating
each clause r times raises these weights to the rth power. In fact an
exact counter for the unpadded three-layer problem suffices to count
satisfying assignments under polynomially many queries. With m clauses,
all distinct nonzero weights are of the form 4^i 12^j, i+j ≤ m.
They are distinct by their exponents of 3 and 2. Query r from 1 up to
the number of these weights. The counts give power sums with unknown
multiplicities. The linear system is a Vandermonde matrix times a
nonsingular diagonal matrix. Solve and sum the multiplicities. The
largest instance and integer bit lengths are polynomial in m. As in
the compiler, count only variables that occur, or multiply by two per
unused Boolean variable.

Padding preserves existence only. The independent review found that
the shared high wires even break occurrence symmetry. For a single
positive clause on three variables, a backwards enumeration gives
128 padded failures for 011, 144 each for 101 and 110, and 960 for
111. A two-literal clause followed by a unit on a third variable
gives 256 failures at 111, or 288 with the clauses reversed. These
are now regression cases. The native search returns one preimage
and has no uniform sampling guarantee.

## Public checks · 9291

[Runner](fault_check.py) and [counts](fault-9291.json). Checked all
83,284 (target,input) pairs for the omission through eight wires and
347,976 (target,ordered matching pair) counts against enumeration
through six. Across all 256 ways to split three signed occurrences on
two variable names into clauses, every one of the 8,388,608 words was
checked. All 1,120 failures decoded and all multiplicities agreed.
For perfect layers on 192 small public formulas, all five branch orders
exhausted the 80 impossible cases and found a checked witness for each
of the other 112, with no timeouts under a 4n branch cap. This is an
implementation check with a very easy distribution.

[The inverse solver](comparator.cpp) tracks the four possible input
pairs at each gate. It propagates a port as soon as all surviving
pairs agree. It branches on free internal wires, undoes changes on
backtrack and returns a distinct timeout status. At a leaf, first-layer
inputs can use the already sorted output pairs. [The wrapper](comparator_search.py)
replays each returned prefix. The census also executes the ascending
faulty sorter. [Network](comparator.py) permits arbitrary permutations
between perfect layers for other controls. Its alternative verifier
groups the target ones first, sorts the two blocks and merges by
insertion, withholding the last comparison. That comparison can swap
only if every first-block key is one and every second-block key is
zero. None of the reductions needs a free permutation.

This opens a test of self-application. Freeze a rule-building problem,
give both the current solver and the initial solver the exact same
constraints and budget, and compare the new rules they can construct.
Check those rules on fresh jobs. A speedup on the solver alone would
leave the improvement loop untested.

Use the rule language directly for that test. The suffix reveals its
wire partition, and a static solver can use the known clause reduction.
The native 20,000 wire-layer cap would also limit a three-layer perfect
encoding to 833 literal occurrences. A small inversion benchmark would
say little about how well a solver builds its own replacement.
