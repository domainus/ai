# 13A · Eleven necessary updates can hide one reusable rule

Public constructive diagnostic. Chosen after search. No inference
about training speed, significance or held-out improvement.

A different rule is necessary at each of eleven consecutive steps
**relative to the growing library below**. Yet a fixed compiler that
reads the first successful proof finds one small rule sufficient for
all eleven and twelve more. Counting dependencies or forcing a system
to use yesterday's output can overstate the learning it needs.

## Proof language

Each rule is a graph P with two nonadjacent terminals and a claim that
all proper three-colorings make their colors equal or different.
Certify it by refuting P plus the opposite relation, using already
certified rules only. A difference adds an edge and an equality
merges two vertices. The base procedure removes vertices of degree
below three and merges two common neighbors of adjacent vertices,
rejecting an edge between those neighbors. The former can always be
colored on return. The latter must both take the remaining color.

An injective map of P into a graph preserving edges transports the
claim by restriction. Extra edges are allowed. One proof step displays
the rule index and all vertex images. [horn.py](horn.py) replays base
reductions and each displayed map without calling the [matcher](horn.cpp).
The input library must already be certified. Order and fuel can affect
discovery. We never infer logical impossibility from fuel exhaustion.

## Construction and edge minimality

[derivation.py](derivation.py) extracts an eight-vertex equality A
and a seven-vertex difference B by greedy edge deletion from two public
graphs. Both have base proofs. Let H₀ be A with the missing edge e₀
restored. Form Hᵢ₊₁ by replacing eᵢ in Hᵢ with B. Share only the
terminals, with all other vertices fresh. Take eᵢ₊₁ to be the least
edge of Hᵢ other than eᵢ. The orders and edge counts are 8+5i and
13+9i. The finite harness stops at i=23.

Each Hᵢ is uncolorable, and deleting **any** edge makes it colorable.
Check H₀ and the following two facts directly on B by finite coloring
search. B has a coloring with distinct terminals. Deleting any edge of
B allows a coloring with equal terminals. That B forces a difference
also follows by replaying its base proof. Now any coloring after
substitution would restrict to a coloring of the old graph. For a
deletion outside B, color the damaged old graph and align B with its
two distinct terminal colors by a permutation. For a deletion inside
B, color the old graph minus the replaced edge. The terminals must
agree, so the damaged B can again be aligned. This induction has no
depth limit.

## What actually depends on the previous proof

Let Eᵢ have premise Hᵢ minus eᵢ and head equality on eᵢ. Its premise
is colorable by the deletion property, and certifying it asks for a
refutation of Hᵢ. E₀ is A. At each i=1,…,11 the input Hᵢ survives
base reduction unchanged. A single displayed use of Eᵢ₋₁ closes the
proof with base reductions. No premise among E₀,…,Eᵢ₋₂ embeds at all.
The separate Python recursion exhausts distinct images, discarding
only vertices with insufficient degree or a missing required edge.
Thus deleting just the newest rule blocks even the first step in this
language. E₀ through E₁₀ are installed in order. The final 63-vertex
graph is a query. In a larger language that may split a nonedge into
two cases, 18 pairs at level one and nine at level two close both
cases by base reductions alone. None do at levels 3–11. This says
nothing about deeper splits.

### Why the obstruction persists for arbitrary depth

In the unrestricted-size version of this exact construction, for
all i ≥ j+2, Eⱼ cannot embed into Hᵢ. A copy of Eᵢ₋₁, on the other
hand, is displayed by construction. Merging its terminals closes the
copy of B. This proves a separation between **two acquisition rules**
on the same sequence. It does not lower-bound the best possible prover.

To see this, each substitution consumes the oldest neighbor of
vertex 0 from a queue initially containing 1,2,4,5 and appends
three new neighbors. All have larger labels than existing vertices.
Removing 0 exposes a tree of blocks. The root A minus 0 has seven
vertices. Each child B minus 0 has six, meeting the old graph only
at the consumed neighbor. Each block remains connected upon deletion
of any one vertex. The queue visits the slots in breadth-first order.
Eⱼ has the same blocks as Hⱼ, but lacks the edge to the next slot.
Vertex 1 has degree five after the first step. Each other noncentral
vertex starts with degree three and can gain just one, by being
consumed once. [Finite checks](derivation.py) verify these ingredients.

* E₀ requires three common neighbors. From H₂ on, every pair has
  at most two. Check H₂ and B directly. On substitution no old pair
  can acquire a new common neighbor since the terminals in B have
  none. A fresh vertex shares at most the two terminals with an
  old nonterminal, and pairs inside B cannot gain outside neighbors
  in common if one is fresh.
* E₁ needs two vertices of degree at least five with two common
  neighbors. Only 0,1 qualify by degree. They have only one in H₃.
* For j ≥ 2 the center of Eⱼ has degree 3+2j, so must map to 0.
  After deleting 0 each block must map inside one block. Otherwise
  a single shared vertex disconnects its image. The seven-vertex
  root therefore fills the root, and by induction each child fills
  a child at matching depth. All earlier ancestor blocks are full.
  The only new blocks incident to a vertex of a filled block are
  attached at one of its own slots. In particular the attachment
  vertex of a nonroot block cannot spawn another sibling there.
  The root maps by an automorphism, fixing vertex 1, its unique
  degree-three vertex outside a triangle in the root with 0 removed.

  If eⱼ and eⱼ₊₁ address slots of the same depth, Eⱼ already contains
  all blocks there. Count edges from 0 to the **new vertices** of
  those blocks (all vertices for the root). This set of vertices
  must map onto itself. Hᵢ lacks at least one further edge to it.
  If they straddle a depth boundary, the last slot lies in root
  branch 5 and the next in branch 1. Eⱼ already contains the
  entire next layer *within branch 1*, which must again map onto
  itself. All of its slots are live in Eⱼ but at least the first
  has been consumed in Hᵢ. Both cases contradict edge preservation.

## A compiler that bypasses that dependence

On the first successful use of A in H₁, subtract the displayed
premise edges. Ask whether the remaining edges imply the *opposite*
terminal relation. Promote only if an independent base proof replays.
When the two sides share just the terminals, both are colorable and
the whole is uncolorable, their possible terminal relations must be
disjoint. Otherwise a permutation aligns two colorings. Extra shared
vertices invalidate that gluing argument, so always check the residual.

The recovered difference rule has seven vertices and ten edges.
There is also a short proof at **every** depth if we may choose the
application order. Reverse the substitutions, using B to add the
missing terminal edge once per level. Keep all used copies. H₁
has minimum degree three and no adjacent pair with two common
neighbors. Replacing an edge by B preserves these properties since
B with the terminal edge has them and that edge is in no triangle.
The same argument works when keeping that edge. No base step can
intervene while the remaining core is Hᵢ for i≥1. In the restored
H₀, adjacent 0 and 1 force 2,4,5 together, giving a four-clique
on the merged vertex and 3,6,7. The proof can ignore extra edges.
This is an existence argument with explicit images and unbounded
graph size. It gives no guarantee for a greedy matcher.

Apply just that rule from scratch to one independent vertex permutation
per level 1–23. The greedy matcher found 23 replayable refutations
in at most 21 calls each with a cap of 100,000 attempted vertex
assignments per graph. The generator uses precisely this kind of
substitution, so the result measures recovery of a common ingredient.
It cannot show that a system improves the procedure for finding it.
Compare discovery on diverse fresh compositions after erasing every
learned rule, against this inexpensive fixed compiler.

Reproduce [derivation.json](derivation.json) with
`python -B -m research.llm_rsi.phase3.derivation`. The chain images
are stored. The relabeled fixed proofs are regenerated and replayed.
