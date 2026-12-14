# 51C · A six-lane compiler that can reuse its own construction

With two cheap reads and four repeated controls, [51A](AND.md) stopped
at eight inputs. Gemini's independent review suggested wrapping a
control with another commutator and found four simultaneous extensions.
Iteration gives one new input per control per level. We can do better.
**A single new control can accept a whole copy of the construction.**
Four independent copies then supply the next level. The register count
stays at six. Every generated instruction still reads just one input.

| Admitted templates | Growth exponent | Reads at 64 | 1,024 | 1,000,000 |
|---|---:|---:|---:|---:|
| Eight-input seed | 1.617249 | 1,088 | 94,720 | 6,261,309,440 |
| Linear wrapping | 1.596592 | 1,024 | 89,344 | 5,346,476,032 |
| Recursive substitution | 1.587463 | 1,024 | 87,552 | 4,891,344,896 |

These are exact optima for three specified tree libraries. The last is
an upper bound for general six-lane programs. This is a mathematical
baseline. The system has yet to discover an improvement to its own search.

## 1 · Replacing an input by a procedure

Use product order. Each letter exchanges two disjoint pairs. For
\(a=(01)(23), b=(04)(15)\), a **gap** is a list \(V\) of letters
controlled by missing-input flags. With none active it is identity.
With any nonempty set active, \(V b V^{-1}\) must commute with \(a\).
Then \([a^x,V b^y V^{-1}]\) implements AND, with two reads each for
\(x,y\) and four per gap letter. Push constants right to use positive
reads only. As proved in [51A §2](AND.md), any two letters with a
double-swap commutator can serve as anchors. Relabel the six lanes and
reverse the gap if the anchors exchange roles.

Keep the seed order **2 3 0 3 2 4 5 1 5 4**. The singleton letters
are 24·35 and 05·23 at 0 and 1. Each of 2 through 5 can independently
emit identity both times, use its original pair or use an alternative.
Here a four-digit code lists the two swaps. Columns show both
occurrences in order.

| Channel | Original | Alternative |
|---|---|---|
| 2 | 0415 0213 | 0514 0312 |
| 3 | 0125 0134 | 0134 0125 |
| 4 | 0423 0123 | 1523 2345 |
| 5 | 1234 1324 | 1324 1234 |

**Finite lemma.** These choices satisfy the gap condition whenever
any input or channel is active. Each alternative \(d\) is a distinct
letter commuting with the original \(g\). To verify, try both settings
of the singletons and all three choices per channel. Multiply the ten
entries, omitting inactive ones. Conjugate \(b\) by this product and
check commutation with \(a\) iff some setting is active. There are 324
cases. [The implementation](tower.py) finds the table by searching all
commuting alternatives for one channel at a time, then checking them
jointly. The choice must agree across both occurrences of a channel.

For each such \((g,d)\) pick a letter \(h\) with \(hghg=d\).
In fact all \(45\cdot4\) ordered distinct commuting pairs on six lanes
have exactly two such letters, which commute with one another. Check
all 45 candidates or reduce to \(g=0123\), with \(d=0213\) giving
\(h=0245,1345\), or \(d=0145\) giving \(h=0415,0514\).

**Substitution theorem.** Given a gap \(V\) oriented for \((h,g)\),
introduce two missing flags \(i,j\) and emit the signal
\[
 R=h V^{-1} h^{1-j} V,\qquad S=R g^{1-i} R^{-1}g.
\]
This costs one occurrence of \(i\), two of \(j\), and four copies
of \(V\). In fact \(R=(hV^{-1}h)h^j V\) and
\(S=R g^i(gR^{-1}g)\). Each parenthesized conjugation simply renames
the letters. There are no paid or hidden unconditional gates.

If \(i=1\), \(S=g\). Otherwise \(S=d\) when \(j=1\), since then \(R=h\).
If both vanish and \(V\) is active, \(V^{-1} h V\) commutes with \(g\),
so \(R g R^{-1}=hgh\) and again \(S=d\). With no active flags \(S=I\).
Thus both occurrences of a channel agree on which variant to use even
when the lane renamings, centers and gap orientations differ. Make a
separate recursive call for each channel's later flags. Stopping after
any number of inputs is legal by setting unused missing flags to zero.

The linear control instead realizes \(R\) by another signal over all
remaining flags using the two possible centers as its outputs. Either
center gives \(d\) when \(i=0\). This proves the iterated wrapper for
arbitrary depth, including joint use across all four seed channels.

## 2 · Why four copies?

A local converse explains the recursion. Suppose an arbitrary signal
uses only controlled letters. It returns identity on empty and either
\(g\) or \(d\) on every nonempty setting. Require one singleton \(i\)
and one other input \(j\) used twice. Rename colors so the singleton
alone gives \(g\). Write the signal as \(U g^i W\). For any nonempty
setting of the other flags, \(UW\) and \(UgW\) are distinct. Their
left and right quotients both equal \(K=gd\). Thus both \(U\) and
\(W^{-1}\) send \(g\) by conjugation to \(K\) on every such setting.
Each needs every other input, hence exactly one occurrence of \(j\).

Write either of these two maps as \(A h^j B\). Then \(hgh=K\).
For any nonempty setting of later flags, the two values of \(j\) show
that \(B g B^{-1}=A^{-1} K A\) commutes with \(h\). Hence \(B\) and
\(A^{-1}\) are gaps with anchor pairs \((h,g)\) and \((h,K)\).
Both commutators are \(d\). The later inputs really must appear in
**four** gaps, even with arbitrary interleaving and arbitrary assignments
of the two output colors.

For example, at fixed number of later inputs and positive \(p\), write
\(M\) for the largest gap score \(\sum c_i^{-p}\) using occurrence
counts \(c_i\) on those inputs. A signal with the two specified cheap
flags has score at most \(1+2^{-p}+4^{-p}M\). Apply convexity to each
input's average count across the four gaps. The substitution above
attains this bound by using the same optimizing gap four times.
Equivalently use suprema throughout. This is a conditional optimum for
one signal. It does not require, or prove, that general gaps split
into four independent channels.

## 3 · From local prices to the whole program

Let \(G(z)\) count inputs of the unbounded gap by their log-base-two
multiplicity, one coefficient per price. Define \(S(z)\) likewise for
one signal. In the recursive construction
\[
 G=2+4zS,\quad S=1+z+z^2G,\quad
 G=\frac{2+4z+4z^2}{1-4z^3}.
\]
For linear wrapping \(S=1+zS\), giving \(G=2+4z/(1-z)\). In either
case the AND template has price polynomial or series \(L=2z+z^2 G\).
The recursive coefficients start **2, 2, 4, 4, 8, 16, 16** at prices
**2, 4, 8, 16, 32, 64, 128**. Splitting all flags after the two singletons
round-robin across four channels preserves this order by the recurrence.

The cheapest-event proof in [51A §4](AND.md) works unchanged since
only finitely many events have any bounded price. Let \(a_j\) count
nodes of price \(2^j\) in the full tree. Then \(A=1/(1-L)\). At level
\(j\), take \(a_j\) events at \(3\cdot 2^j\), then
\(a_{j+2}-2a_{j+1}\) events at \(4\cdot 2^j\). The subtraction excludes
first and second children, already charged on splitting a leaf. Stop
after \(n-1\) events. Both rational functions give constant-order
recurrences, so exact pricing uses \(O(\log n)\) integer operations
on \(O(\log n)\)-bit numbers. Full code emission still pays every read.

For the recursive family the crossing \(L(r)=1\) solves
\(2r+2r^2+8r^3-4r^4=1\), with \(r=0.307309779645\ldots\).
In both families the crossing is strictly inside the radius of \(L\),
is simple and unique on its circle by positivity and the degree-one
term. Removing the simple pole of \(A\) leaves a rational series with
larger radius. Thus \(a_j=\Theta(r^{-j})\) and total cost is
\(\Theta(n^{1-1/\log_2 r})\). Linear first improves on the seed at
41 inputs. Recursive first improves on linear at 141.

[Certificate 9337](tower-9337.json) · [flat generator](tower_tree.py) ·
[verification](tower_check.py) · [tests](../../../tests/test_rsi_phase3_tower.py).
Both families passed literal bit-sliced replay on every assignment of
each template through 20 inputs, plus 1,090 checks each of the inlined
1,024-input trees. The latter are samples. The all-size guarantee comes
from the induction. Independent root-partition dynamic programming
agreed with the price recurrence through 180 inputs. Public only.
