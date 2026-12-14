# 42G · How far can an exact rewrite reach?

A local teacher can rewrite pieces of a solved [XOR circuit](XOR.md) to
find other optimal decisions. How large must a piece be? On $n\ge4$ wires,
some choices need a rewrite of **all $2n+1$ gates**, even with unlimited
shorter rewrites and arbitrary reversals of self-inverse pieces. A rule
for inserting a wire can generate this entire family
from six examples on four wires. This is a structural result. The rule
below is hand derived.

Products below are in matrix order, so the rightmost instruction runs
first. Write $D_i$ for adding wire i to wire i+1 and $U_i$ for the reverse
direction. Tight means implementable in exactly H gates, the two pivot
inversion counts from [42A](XOR.md#task-and-exact-budget). All inputs are
independent bits. There are no spare registers.

## 1. An exact bill for a complete rewrite library

Fix n. A rule exchanges two concrete equal products of equal length
in any contiguous position. Count a rule once for both directions.
Registers are fixed. A rule schema with variables, symmetry or a
procedure that computes identities has a different cost.

For each tight matrix M with $h=H(M)\ge2$, make a bipartite graph.
Its left and right vertices are the possible first and last symbols
of its h-letter products. Add an edge for each attainable pair. Let
$c(M)$ count connected components, ignoring unused vertices.

**Theorem 1.** With *every* shorter rule available, the equivalence
classes on M are exactly these components. The minimum number of
concrete rules connecting all tight products on n wires is
$\sum_M(c(M)-1)$ over those matrices.

**Proof.** Stripping either end of a tight product leaves a tight
product because a row or column operation saves at most one.
Repeat for any contiguous factor. A proper rewrite preserves at least
one endpoint, so it stays in a component. Conversely words sharing
either end differ by at most one rewrite of length $h-1$. Follow a path
of edges. Only full-length equations for M can bridge components.
Take a spanning tree of $c(M)-1$ such equations. Induction in h
then gives completeness for all targets. Empty and one-letter products
are unique.

[Exact enumeration](bridges.py) computes possible final symbols
recursively. For each viable first gate join the final symbols of its
child into one block. The [census](bridges.json) gives 0, 10 and 388
necessary and sufficient equations on two, three and four wires. On
four wires seven equations have length 12. A separate [test](../../../tests/test_rsi_phase3_bridges.py)
builds components directly on all tight 3-wire words.

## 2. A transfer rule with a converse

Let a terminal shear on n wires have top rows implementing an invertible
map B on the first $n-1$ wires and final output $z+w x$, where z is
the last input, x the others and w a nonzero binary row. Insert one
wire to obtain
$$
  (x,z,y)\mapsto (Bx,z,y+z+wx).
$$
Call the new matrix E(M).

**Theorem 2.** $H(E(M))=H(M)+2$. E(M) is tight if and only if M
has a tight word using the last boundary **once**. In every tight
word of E(M), the subsequence on the two last boundaries is exactly
$D_{n-2} D_{n-1} D_{n-2}$. Retaining either outside copy and deleting
the other two letters gives a tight word of M. Conversely replace a single
terminal crossing in M with those three gates. If no single-crossing
word has the terminal gate at either end, the tight words of
E(M) and the single-crossing tight words of M have identical attainable
endpoint pairs.

**Proof.** In the bottom-up leftmost scan the last pivot p is before
z. The inserted row has pivot z. After taking its span, deleting its
coordinate gives exactly the old suffix ranks on the remaining columns.
The old pivot z becomes y. In the new permutation, p is below z and the
new y pivot above it. This adds two inversions. The top-down rightmost
scan simply appends a fixed pivot. The last boundary in M and the
last two in E(M) are inactive in that scan
and stay so by [the sorting argument](FENCE.md). Thus a tight word has
no upward crossing there.

Call a write into z an import and a write from z into y an export.
Exports occur an odd number of times by the coefficient of z in y.
Each import adds the current last coordinate of B's evolving input
block into z. To remove z, keep exactly the imports followed in execution
order by an odd number of exports and retarget them directly to y.
These contribute precisely wx. The complementary imports do too, since
the total imported vector is zero. Either contraction implements M
and each keeps at least one import because w is nonzero.

The lower bound for M allows deletion of at most two gates. Each
contraction deletes all exports and at least one import. Hence there is
one export and exactly one import on each side of it. Replacing a single
terminal gate by a contiguous import, export and undo proves sufficiency.
If an import is at an end then one contraction retains it at that end.
This proves the endpoint assertion under its hypothesis. Without that
hypothesis, take $M=(3,2,6)=U_0 D_1=D_1 U_0$. Its two tight words
lift to four, including $D_1 U_0 D_2 D_1$. This adds the pair
$(D_1,D_1)$ and merges the components.

In the small census, 643 out of 833 tight four-wire terminal shears
remain tight after insertion. Blindly stretching a solved example can
therefore introduce an impossible target. The census checks this equivalence
on tight shears through four wires. The tests also check every contraction
and the conditional endpoint statement on all shears through four wires.

## 3. Unbounded equations even with free reversal

Use $A=U_0,\ B=D_0,\ C=U_1,\ D=D_1,\ F=D_2$. Binary matrix
rows are written as integers, bit zero first. Start with
$M_4=(5,2,6,11)$ and set $M_{n+1}=E(M_n)$.

**Theorem 3.** For every $n\ge4$, $H(M_n)=2n+1$. Exactly $2n-2$
tight words exist, in two components with endpoint pairs
$(C,D)$ and $(D,B)$. They differ in the number of A's. Even adding
free reversal of arbitrary self-inverse factors to all proper rewrites
cannot connect them.

**Proof.** A nine-step calculation gives the complete base list.

~~~text
CABD F DBCD          CABD F DCBD
DBAD F DCAB          DBD F DACAB
DBDA F DCAB          DBD F ADCAB
~~~

This finite step can be checked by hand or with
`list(witnesses(asymmetric(4)))`. Compute H=9 (eight is too short).
For each of the six neighboring row additions, retain the child only
if H falls by one, then recurse to identity. Every optimal word must
follow this recurrence. All six use F once, internally.

Extension preserves the terminal shear form. The new last gate occurs
once, between two imports, so the internal-crossing hypothesis and
the two endpoint pairs persist by Theorem 2. Project any solution onto
boundaries 2 and above. We claim the result is the palindrome P going
from $D_2$ up to $D_{n-2}$ and back, listing the peak once. This is F
at n=4. For the step from n to n+1, either contraction gives P, whose
peak has a fixed position. A projected gate between the two imports
other than the export would give two different peak positions. Thus
the new projection replaces just the peak by import, export and undo.

P has length $2n-7$. Deleting the interior tail by
successive contractions can retain either the first or the last F.
Both placements must be legal in the base list with the *same*
sequence on the first three wires.

Four base words have a unique placement for their top sequence, forcing
the entire P into that slot. The other two have top sequence
`DBDADCAB`. The intervening A may occur anywhere across P since their
wires are disjoint. This gives $4+(2n-7)+1=2n-2$ words, all realized.
The first pair has one A and every other word has two. Theorem 1
separates the two classes. Reversal preserves letter counts so cannot
supply a missing step.

For comparison, `bridge(n)` returns a simpler pair of length $2n-1$.
With $S=D_0\cdots D_{n-2}\cdots D_0$ (peak once),
$A S D=D S A$. Both write $x_0+x_1$ to wire zero,
$x_2+x_1$ to wire two and the parity of all inputs except $x_1$
to the last wire. Other outputs are unchanged. The bottom-up pivot
permutation swaps the ends and swaps 1 with 2. The other scan swaps
0 and 1, giving H=$2n-1$. At four wires descending enumeration
gives only these two words. Extension preserves the count because
each of their two distinct top sequences has only one position for F.
Here reversal of a self-inverse circuit *does* suffice.

## What this buys a teacher

A four-wire solution pair can produce arbitrarily long verified
alternatives. It can also specify a harder target where a particular
first gate is impossible. A fixed controller with the same theorem
can do both. The obstruction only concerns fixed-size windows at
optimal length. It does not exclude longer intermediate programs,
a global solver, a conditional rule schema or extra wires. Self-improvement
requires a measured change in the system's ability to generate useful
new rules or lessons on independent targets, beyond that fixed controller.
