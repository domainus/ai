# 51D · Two routes to the same exchange

An AND on 1,024 flags in six lanes needs at most **80,384 reads**.
The construction uses a shorter recursion than [51C](TOWER.md).
Its exponent is \(1+1/\log_2(2+\sqrt2)=1.56447638\ldots\).

There are two optimality results. The first holds at **every size** in
a class of recursive programs. The second tests that restriction against
arbitrary interleavings. It proves a sharp **finite** bound for the first
14 gap inputs, conditional on the first six prices. The unrestricted
asymptotic optimum remains open.

## 1 · One shared target

Use the [51A](AND.md) register model and product order. A letter
conditionally exchanges two disjoint pairs of lanes. Programs must work
on arbitrary register contents, with no initialized storage. Write

\[
 A=(01)(23),\quad B=(04)(15),\quad C=[A,B]=(01)(45).
\]

A **gap** \(V\) for two noncommuting anchors \(a,b\) is a word of
conditional letters. It is identity with no active flags. Otherwise
\(VbV^{-1}\) must commute with \(a\). For the top gap, activate a
flag when the corresponding AND input is absent. Return
\([A^x,V B^y V^{-1}]\). The first two inputs cost two reads each.
Every occurrence in the gap costs four. [The emitter](and_word.py)
pushes unconditional factors to the right to recover positive input
tests. The final constant is identity, by evaluation at all zeros.

A **wing** \(Q(g,c)\) sends \(g\) to \(c\) by conjugation on every
nonempty activation. The top gap is

\[
 V = Q(A,C)^{-1} Q(B,C).
\]

Split the flags evenly between the wings. The two conjugated anchors
are now \(A\) or \(C\), and \(B\) or \(C\). Since \(C\) commutes
with both, any activation suffices.

Here is the entire recursion. For distinct commuting double exchanges
\(g,c\), the product \(d=cg\) is another double exchange. Choose a
double exchange \(h\) with \(hgh=c\). There are two choices by
[the local check](tower_check.py). Thus \([h,g]=d\), and \(d\)
commutes with both \(h\) and \(g\). For empty input return identity.
Otherwise take the first flag \(j\) and partition the rest evenly.

\[
 W=Q(h,d)^{-1} Q(g,d),\qquad
 Q(g,c)=(h W^{-1}h)\ h^j W.
\]

The parentheses conjugate letters in place, costing no extra reads.
For \(j=1\), the result is \(h\). For \(j=0\) and a nonempty
remainder, \(WgW^{-1}\) commutes with \(h\). Hence
\(Q g Q^{-1}=hgh=c\) again. No search or stored seed word is needed.

## 2 · Optimality within recursive splits

Allow a gap to split into two such independently acting wings. They
may have arbitrary compatible targets, share flags and have unequal
sizes. Each nonempty wing must have a singleton flag. On deleting that
flag, require the two resulting gap subproblems below to be recursive
splits again. Empty gaps are allowed. Subprograms can differ at every
occurrence. Use the usual tree model, where installing a child program
charges its full length at each read, with arbitrary relabeling and no
post-inlining cancellations.

**Why two subproblems are necessary.** Write any such wing as
\(U h^j W\), sending \(g\) to \(c\ne g\). With \(j\) alone,
\(hgh=c\). With any nonempty remaining set, compare \(j=0,1\).
Then \(WgW^{-1}=U^{-1}cU\) commutes with \(h\). Therefore \(W\)
and \(U^{-1}\) are gaps for \((h,g)\) and \((h,c)\). Both pairs
fail to commute at rest. Every other flag must occur on both sides.

**Finite price theorem.** In any gap in this class, every \(k\)
distinct flags together cost at least the sum of the first \(k\)
entries of

    1 1 | 2 2 2 2 | 4 × 8 | 8 × 16 | ...

Induct on the construction. In a wing the singleton costs one and any
\(k-1\) others pay twice the inductive prefix sum. If the chosen set
omits the singleton, the bound only increases. In a gap, assign each of
the \(k\) chosen flags to one containing wing. The two nondecreasing
price lists merge most cheaply by alternating between them. This gives
the displayed list, and §1 attains every prefix simultaneously.

After multiplying by four and prepending the two anchors we obtain
prices \(2,2,4,4,8,8,8,8,\ldots\). Assign the most expensive children
to the cheapest slots. Summation by parts against nonincreasing child
costs shows that the prefix inequality suffices for optimality at every
node. This also rules out gains from changing how each copy of a gap
assigns its repeated flags.

**Tree cost.** Apply the [heap argument](AND.md) to this infinite
list. Count slots of price \(2^j\) by \(z^j\). In the full tree,
the numbers of nodes at accumulated prices \(2^j\) have generating
function

\[
 L=2z+2z^2/(1-2z),\qquad
 \sum a_jz^j=\frac{1}{1-L}=\frac{1-2z}{1-4z+2z^2}.
\]

Starting at one read, take the \(n-1\) cheapest leaf increments. At
level \(j\) there are \(a_j\) splits of price \(3\cdot2^j\) and
\(a_{j+2}-2a_{j+1}\) extra slots of price \(4\cdot2^j\). The
subtraction removes the first two children of each parent one level
above the new slot. Every prerequisite is no dearer, so ties can be
taken in dependency order. Since
\(a_j=((2+\sqrt2)^j+(2-\sqrt2)^j)/2\), cumulative leaves and reads
through level \(j\) grow respectively as \((2+\sqrt2)^j\) and
\((4+2\sqrt2)^j\) up to constant factors. This proves the stated
exponent. [hinge.py](hinge.py) uses only integer operations for costs.

## 3 · A finite test outside that class

**Theorem.** Take *any* six-lane gap for \(A,B\) containing two
singletons and four doubletons. Every further flag costs at least
four occurrences. At most eight cost exactly four. Both bounds are
sharp. The corresponding 16-input single instruction costs 172 reads.
A whole tree on 16 inputs needs only 112.

Here and throughout this section one can delete unexamined flags by
setting them inactive. The [finite certificate](hinge_bound.py) uses
two small searches. It imposes no nesting or reflection on the word.

**Incidence.** Identify a letter with an edge. Its point is the
omitted pair, and its line is the perfect matching formed by adjoining
that pair to its two swaps. Two letters commute exactly when they
share a point or a line. Conjugating permutes both endpoints. A letter
\(r\) fixes exactly the three points of its line and the three lines
through its point. These facts also follow by inspection of all 45
letters. Two distinct points lie together on at most one line, so two
edges with neither endpoint in common have at most one common neighbor.
Two distinct edges sharing an endpoint have as common neighbors just
the three edges at that endpoint, counting the edges themselves.

**The two searches.** Insert the doubletons in order of first occurrence,
trying all positions and all letters. Check each new nonempty mask,
including the new flag alone. Also try the relaxed task of sending one
point to *any* point on a specified line that excludes it, on every
nonempty activation. Test its dual by interchanging point and line.
All nonincident point-line pairs are equivalent by relabeling the
lanes. None of the three tasks admit three singletons. The counts of
words retaining the two singletons are

| Doubletons | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Gap | 4 | 176 | 1,024 | 1,408 | 256 | 0 |
| Point to line | 4 | 212 | 2,852 | 1,600 | 256 | 0 |
| Line through point | 4 | 212 | 2,852 | 1,600 | 256 | 0 |

All 256 saturated gap words have flag order
\(23\,0\,32\mid45\,1\,54\), with 16 distinct halves on either side.
Write the whole word including any insertions as \(U r^i V s^j W\),
where \(i,j\) are flags 0 and 1 and \(r,s\) are their letters. Thus \(U,W\) are the outer parts,
and \(V\) is everything between the singleton letters.
For fixed other flags let \(X=U^{-1}AU\), \(Y=WBW^{-1}\).
On any nonempty setting of those flags both \(X,rXr\) must commute
with both \(VYV^{-1}, VsYsV^{-1}\).

**Flags confined to one side.** With \(W\) inactive, \(B,sBs\)
are distinct and share point \(p_B\). Hence
\(U^{-1}p_A=V p_B\) is a fixed point of \(r\).
Neither \(p_A\) nor \(p_B\) is fixed by \(r\). So \(U^{-1}\) and
\(V\) separately solve the point-to-line task. Each already has two
singletons from flags 2 and 3 when we restrict to this side. Thus any
new flag avoiding \(W\) costs at least two letters in each part. At
most four new flags cost exactly four. The same argument with \(U\)
inactive uses the common line of \(A,rAr\), and the line-through-point
task on \(W,V^{-1}\). The endpoint conditions hold for every seed.
This also excludes a flag confined to \(V\).

**No mixed flag of cost at most four.** Suppose a new active flag
touches both outer parts. If each has one new letter, there is a
setting of bits 2 and 3 making the point of \(X\) move under \(r\).
Otherwise \(U^{-1}\) solves the relaxed task with three singletons.
Independently choose bits 4 and 5 so the line of \(Y\) moves under
\(s\). Now both pairs of edges are distinct. All four cross
commutations require a shared endpoint, impossible because the first
pair differs in point and the second differs in line.

Otherwise at least three letters are outside. Split the word at the
displayed bar, assigning any insertion at the bar to either side.
One half has no new inner letter and only one or two new outer letters.
For this last case the certificate uses a small table. Starting from
that half's anchor, conjugate from the outside to the bar in all eight
settings of the old local flags. Keep the letters commuting with
**every** image. For each of the 16 halves on each side insert one or
two unconditional letters among the first two outer letters in this
traversal. This is \(3\cdot45+6\cdot45^2\) cases per half. On each
side 144 cases retain one common neighbor, 9,360 retain three, and
the rest retain none. Every retained set is a **subset** of the
unmodified half's common neighborhood.

The other half has at most three new letters. Its flags are independent
of the first half's old ones. Each of its images must therefore already
commute with every unmodified image across the bar. Delete the new
letters in the first half. The result still passes every active mask,
and the inactive masks have not changed. This gives a flag of cost
at most three confined to one side, a contradiction. This completes
the finite proof.

## 4 · Replay and scope

[Public record 9338](hinge-9338.json) and [tests](../../../tests/test_rsi_phase3_hinge.py)
include the census, flat programs on every input through arity 20,
independent tree convolution through 80 and 1,090 replay checks on the
1,024-input tree. Run `python -m research.llm_rsi.phase3.hinge_check`
in a fresh output tree. The reader counts are exact. At one million
inputs the program was priced, without allocating its flat expansion.

| Inputs | 51A | 51C | Shared target |
|---:|---:|---:|---:|
| 45 | 600 | 568 | 560 |
| 64 | 1,088 | 1,024 | 992 |
| 1,024 | 94,720 | 87,552 | 80,384 |
| 1,000,000 | 6,261,309,440 | 4,891,344,896 | 3,574,857,728 |

The Astra review of 51C supplied a 14-flag witness and checked the
finite maximum independently via compatibility cliques. Gemini derived
the shared-target recursion independently. Its review also corrects a
qualification in 51C §1. Synchronizing each channel's two choices is
sufficient. Channels 2 and 4 in that particular seed can also vary
independently across occurrences. The 51C checks only need sufficiency.

This is a stronger **fixed control**. No learned system produced this
proof. A learned builder using only recursive splits cannot beat the
price theorem at any size. The separate experiment on learning from
a changing compiler [failed its transfer screen](WRAP_RESULT.md).
