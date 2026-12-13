# Cycle 6A · Can a proof compiler judge its own replacement?

Public Tier 1, seed 6201, one pass. No sealed data. Freeze before
drawing any study agenda or model offer. The unit that should
transfer is the **rule for learning a proof library**. Erase every
proof before measuring it. To identify the extra effect of changing
how the system learns that rule, hold the model offers fixed and
replace just the reviewer with its original version.

## Why library quality can compound here

Stay with graph three-coloring. The new goal is a proof that no
coloring exists. A terminal is an odd wheel or an explicit isomorphism
to a registered, checked theorem. An odd cycle needs three colors,
so its adjacent hub needs a fourth. An internal step supplies
nonadjacent vertices u and v separating two sets with no edge
between them. In the first child keep the first side and add uv.
In the second keep the rest and identify u and v. Both include
the separator, with no lost or merged edges allowed apart from
this prescription. Different colors at u and v would color the
first child. Equal colors would color the second. Two refutations
therefore refute the parent. The checker scans displayed maps,
edges and partitions. Search must find them, and choose which
theorems will be available for later calls.

For a graph with n vertices and m edges let \(D=2n-1-m\).
Every wheel has D = 1. The children together have n+1 vertices
and m+1 edges, hence their D values add to their parent's. By
induction a proof's D equals the sum charged at its terminals.
With L terminals and largest known D equal to H, no proof can
exceed LH. Starting at wheels, g waves of registration followed
by one application therefore give a ceiling \(L^{g+1}\).
No call to an earlier theorem during registration gives at most
\(L^2\) at deployment, regardless of the number of waves. Both
bounds are sharp for L ≥ 2 and g ≥ 1 with at least one write per
wave. Join L copies of a largest theorem with L−1 binary steps
and repeat, or join wheels only at registration. The construction
below preserves admissibility. A flat proof without calls needs
exactly D terminals whenever it exists.

To build a join, delete uv from A and split a vertex z of B into
u and v. Every edge of a wheel admits a three-coloring after its
deletion. Use such a coloring of B minus one incident edge of z.
In B minus z all three colors occur on its neighbors, since otherwise
z could be colored. Give u and v distinct colors and route each
neighbor to an endpoint of a different color. Both sides get
neighbors. Deleting any remaining A edge now allows the coloring
of A minus that edge, with the split B coloring permuted to match.
Deleting a B edge allows the coloring of B minus that edge with
both copies of z equal, matching A minus uv. Thus the join itself
retains witnesses for every deletion. It is connected even after
one vertex deletion. Otherwise its vertex-deletion components
plus the cut vertex could be colored separately and permuted to
agree, since each is a proper subgraph.
Deleting endpoints of an edge
cannot disconnect such an edge-critical graph. If it did, color each
component plus the two endpoints and the edge separately, permute
to agree on the two distinct endpoint colors, then combine. Hence
both sides of our planted split are connected. This guarantees a
recoverable two-component separator. Nothing here proves a general
lower bound for three-coloring. In particular an unbounded checker
can simply unfold the proof DAG.

## Scarce registration

A preliminary 72-request screen with unrestricted registration
saturated under a fixed rule. A toy dependency simulation suggested
that valuing distant clients might matter under scarce writes.
Those screens informed the design and provide no test evidence.

Each world starts with three wheels of rim lengths 3,5,7. Six rounds
each offer 12 graphs of D = 2,4,8,16,32,64. One more list of 12
at 128 provides public demand signals. At most eight names may be
registered in each of the first six rounds. Each proof uses two
terminals. Children are drawn independently from the preceding
list with probabilities proportional to inverse rank, with a fresh
random permutation of ranks per layer. Use uniform wheel weights
for the first round. Resample duplicates up to isomorphism within
each layer. Fresh applications at D = 4 through 128 use the same
demand distribution, eight per rung, excluding any support or
earlier application isomorph of that rung in the same world.
For public transfer change rims to 5,7,9, the demand exponent to
0.85 and bias splitting toward high-degree vertices and balanced
sides. In all cases relabel vertices independently.

Give the common parser only graph edges. Enumerate equal-D splits
and match against previous claims by explicit bijections. Check
each conditional derivation with a separate proof checker.
At deployment the claimed prerequisites must actually have been
registered at the preceding round. A hypothesis alone earns
nothing. The compiler sees **only** the resulting support
dependencies. Never pass construction labels, client graphs,
client dependencies or demand ranks as compiler input. Policy
states are frozen before sampling transfer worlds. All support
purchases are frozen before grading transfer clients. This tests
reuse within a new family, not unrelated problems. A same-degree
colorable graph at every client level must have no proof. Check
its coloring explicitly. Report false acceptance separately.
No sealed ladder or confidential material is used.

## What changes itself

The compiler ranks each feasible eight-name subset. If fewer are
eligible, take all. Its score is an integer linear combination
of eight features. A through F count goals reachable one through
six rounds later, assuming no subsequent write limit. Zero beyond
the visible lists. P counts individual next-round prerequisite
slots covered and R counts distinct covered pairs. G0 maximizes
A. Ties use paired independent random subset orders per start.

Each of six generations Qwen3-4B-Instruct-2507 writes six edits
of three signed terms each. The prompt is independent of winners
to pair the actual offers. Add each edit to the current compiler.
Apply all six to four fresh support worlds from empty libraries.
For each candidate sum the eight features of the subsets it
actually chose across all its rounds and worlds. **Self uses the
current compiler again** to rank those six vectors. Only two
challengers receive a client trial against the incumbent, with
a fresh tie stream in each of the same worlds. Promote the best
strict improvement in total client proofs, breaking equal margins
by earlier offer. Strong observes all eight clients per rung.
Sparse observes the first two. No trial labels reach the candidate
scoring code. The winner becomes both compiler and reviewer.

* Static learns the same compiler with the G0 reviewer forever.
  First freezes only the reviewer after the first contest.
* Flat starts every edit at G0, screens with G0 and retains its
  champion on the same paired trials. Sum freezes the reviewer
  at equal weights on A through F. Random samples two uniformly.
* Transfer also compares G0 unchanged, uniform tie search, immediate
  popularity P, and the fixed sum of A through F as compilers.

Each learning arm per regime pays for 36 sequences, 384 input
and ten output tokens each, fresh cache per batch and 14,148
logical forward positions. Each pays for 144 scout and 72 field
resets, plus 3,456 strong or 864 sparse client requests. Identical
frozen draws, conditional proofs and tie orders are physically shared.
Each reset offers 48 writes, at most 495 subsets per round and two
terminals per certificate. Report realized writes. Budgets match
opportunities, not seconds, CPU instructions or equal amounts of
useful work. Fixed comparators use less authoring compute. Per
transfer start the no-reuse flat proof ceiling with **pooled**
certificate credit is 192 terminals (48 writes plus 48 clients,
two each). Even perfect knowledge can pay for only the cheapest
8+8+6 = 22 clients. This upper bound is for one start, with no
sharing at all. It does not constrain Static, which can call proofs.

## Predictions and decision

Predict fixed future count beats G0 on one-start mean by at least
five points, Self changes at least two shortlists on its own later
states relative to G0, and the resulting Self compiler beats Static
at six edits in each regime. A single early jump or equal transfer
by a fixed reviewer fails the self-improvement claim.

On 24 fresh public worlds, 16 paired starts with all proofs reset,
report the usual without-replacement pass@1,4,16, each rung and D*
(largest D at one-start mean at least 50%). These are descriptive
world-clustered measurements. Use the [original gate](DESIGN.md)
with at least three rising transitions, two percentage points at
both @1 and @4, strictly higher D*, retained initial @16 and no
inconsistent proofs. Require the margins over G0, Static, First,
Flat, Sum and fixed future count, and at least one changed shortlist
on the same state. Both regimes must pass. No claim of genuine
loop improvement without an advantage over a frozen reviewer
and independent public replication and audit.
