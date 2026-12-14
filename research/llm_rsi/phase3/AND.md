# 51A · When an inefficient instruction makes a better compiler

A six-lane instruction for eight conditions costs **44** reads. There is
already a **40**-read way to do it. Yet admitting this family of instructions
reduces the optimum in a recursive compiler from **147,456** to **94,720**
reads at 1,024 conditions. The first savings are at eleven conditions.
This gives us a way to test whether a system can improve how it builds
tools. Judging new tools by their immediate standalone performance can
throw away the useful ones.

This is a public analytic control and a small exact search. No trained
model or sealed exam enters. We make no priority claim about group programs.

## 1 · Machine and floor

An instruction reads one Boolean input and, if true, swaps two disjoint
pairs of lanes. A program is a fixed list. It must preserve arbitrary
register contents when any input is false and realize a specified double
swap otherwise. We write permutation products with the rightmost acting
first. Relabeling every lane can deliver any double swap of our choice.
Consequently a whole program can replace a read of a conjunction in
another program. We charge **every** inlined read.

Call a program balanced if the number of reads of each input is even.
Call an input cheap if it is read twice. For width \(w\ge6\) put

\[
 K=\max(2,1+\lfloor(w-6)/2\rfloor).
\]

**Theorem 1.** For \(n\ge2\) the balanced minimum is at least \(4n-4\).
It equals that floor exactly for \(2\le n\le 2+K\). Every program with
two cheap inputs, even without balance, has length at least

\[
 4+4\big[k+(k-K)_+\big],\qquad k=n-2.                 \tag{1}
\]

On six lanes (1) is attained exactly for \(2\le n\le8\) within the
two-cheap-input class. No lower bound beyond this class or balance is
implicit. For example the 40-read program above need not have two cheap inputs.

**Proof.** An input read once could change the result with another
input false. All inputs are essential. When fewer than two are cheap,
balance gives at least \(4n-2\). For any two cheap inputs \(x,y\),
fix the others true. Push constants right using \(c g^x=(cgc^{-1})^x c\).
Their total is identity at \(x=y=0\). The two reads for each bit now
cancel when the other bit is false. Thus they must alternate or the
entire result would be identity. Rotating the list only conjugates each
output, so the same argument applies starting at any of the four reads.

Write the product as \(a^x U b_0^y V a'^x W b'^y Z\). Once all other
inputs have been assigned, pushing constants right as above shows that
the output at \(x=y=1\) is

\[
 [a,U b_0 U^{-1}],\qquad [a,b]=a b a^{-1} b^{-1}.
\]

Every other bit must appear in the gap \(U\), since changing it alone
from all true must turn this nonidentity into identity. The four gaps
therefore use each of the \(k\) remaining bits at least once. This
already gives \(4n-4\) and rules out a third cheap input.

In one gap fix any subset of bits to true. Replace each remaining
\(g^z\) by \(g^{1-z}g\), then push constants right. Write
\(U=P U_{\rm all}\) with \(P\) the ordered product on missing bits
and set \(b=U_{\rm all} b_0 U_{\rm all}^{-1}\). The exact condition is

\[
 [a,b]\text{ is a double swap},\qquad
 [a,P b P^{-1}]=1\quad\text{for every nonempty set of missing bits}.       \tag{2}
\]

A bit used twice in this gap activates *both* of its letters or neither.
Fixing further bits true just deletes their letters from \(P\).

Conversely, given (2), emit
\([a^x,P b^y P^{-1}]\) and push constants right to convert missing-bit
reads back to positive reads. The constants cancel since \(x=y=0\)
gives identity. Each letter of \(P\) costs four reads. This construction
is balanced.

## 2 · How many single reads can a gap carry?

Any pair \(a,b\) in (2) uses six lanes. In the union of the two matchings
a path of \(j\) alternating edges gives a \((j+1)\)-cycle of \(ab\)
(follow the even and odd vertices in opposite directions). A doubled edge
or alternating square contributes identity to \((ab)^2\).
With just four edges, getting a double swap from the square requires
a three-edge path and an isolated edge. Up to exchanging endpoints
and renaming, take \(a=(01)(23), b=(04)(15)\). Exchanging endpoints
reverses the missing-bit list since commutation is symmetric and the
letters are involutions.

Keep only bits with one read in this gap. Each nonempty subsequence
must satisfy the commutation test. The following finite classification
is enough. A legal single \(g\) is of one of three types.

- E sends 0 and 1 to two outside lanes (indices at least 6).
- R sends the pair 4,5 onto 2,3.
- B exchanges 0 with 5 or 1 with 4.

In product order the only possible ordered pairs are EE, EB and RB.
The two E letters in EE use disjoint outside pairs. These are necessary
tests. No sufficiency assumption about longer words is needed.

**Finite proof.** At most eight outside lanes occur in any two letters.
Rename them to a subset of lanes 6 through 13. The following exhaustive
test, implemented by [classify](and_word.py), therefore proves the
classification for all widths. The three single types are disjoint.

```
G = all three pairings of each four-subset of {0,...,13}
C(p) = (a p == p a)
L = [g in G where C(g b g)]
for each g in L check E or R or B
for each ordered g,h in L including repeats
    if C(g h b h g) check the allowed pair and disjointness condition
```

Of 3,003 letters, 164 pass. Among their ordered pairs, 1,680 EE,
5,712 EB and 180 RB pass. A list containing R has length at most two.
Otherwise there are at most \(\lfloor(w-6)/2\rfloor\) escapes and
one final B. Thus at most \(K\) bits cost one in this gap, proving (1).

To attain two take \(R=(24)(35), B=(05)(23)\) in order. To attain a
larger bound take E letters with disjoint pairs followed by B.
B alone changes \(b\) to \((45)(01)\). With or without B the rightmost
selected E moves 0 and 1 entirely outside the support of \(a\), and
earlier escapes leave the moved endpoints alone. Deleting letters
covers all shorter lengths, proving the first two assertions.

## 3 · Six lanes, repeated conditions

To saturate (1) beyond four inputs, each gap must have exactly two
singletons and every other control twice. At width six only RB works
as the ordered singleton pair. Try all four possibilities for RB,
with singleton names fixed in order. Add one control by inserting two
letters into all ordered pairs of slots, including the same slot. Choose
both letters independently among the 45 double swaps. Check (2) on
the new missing bit alone and in conjunction with each nonempty old
subset. Old cases are unchanged. Label repeated controls by increasing
position of first occurrence. Removing the last such control gives
its unique enumerated parent. This proves completeness, including
interleaved pairs, and makes an empty level terminal.

| Repeated bits | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Lists | 4 | 176 | 1,024 | 1,408 | 256 | 0 |

One maximum [witness](and_word.py) has bit sequence
`2 3 0 3 2 4 5 1 5 4`. The ordered letters are

```
04·15  01·25  24·35  01·34  02·13  04·23  12·34  05·23  13·24  01·23
```

Delete repeated bits to get each smaller witness. The converse in §1
proves attainment. This finishes Theorem 1.

## 4 · Price the whole program

Consider a restricted compiler. Leaves are distinct inputs. Children
feed disjoint conjunctions into a template, with no cross-node rewrites
or sharing. The library offers every length-at-least-two prefix of

\[
 (2,2,\underbrace{4,\ldots,4}_{f},
       \underbrace{8,\ldots,8}_{e}).
\]

Each number multiplies a child's total length. For six lanes the
binary, singleton and extended libraries use \((f,e)=(0,0),(2,0),(2,4)\).
The latter two have literal implementations by §§2–3.

**Theorem 2.** Let \(2x+f x^2+e x^3=1\), \(p=-\log_2 x\).
The optimal length is \(\Theta(n^{1+1/p})\). The exact optimum is
available with \(O(\log n)\) integer operations.

**Proof.** Start with one leaf of price 1. Splitting a leaf of price
\(C\) into the first two costs \(3C\) for one extra leaf. Each further
child costs its price, \(4C\) or \(8C\), again adding one leaf.
In the infinite full tree every event has fixed cost and every
prerequisite costs at most that much. Thus the globally cheapest
\(n-1\) events can be taken in prerequisite order. No tree can do better.

The full tree has \(a_0=1\) nodes of price 1 and
\(a_j=2a_{j-1}+f a_{j-2}+e a_{j-3}\) of price \(2^j\), with
negative indices zero. Take \(a_j\) increases of \(3\cdot 2^j\)
then \(f a_j+e a_{j-1}\) of \(4\cdot 2^j\), for successive
\(j=0,1,\dots\), stopping as soon as the budget of extra leaves is
filled. The counts at least double. Further, \(x^j a_j\) is a convex
combination of the preceding three values once \(j\ge3\), so stays
between two positive constants. Summing the geometric counts and
costs, including the preceding completed level for the lower bound,
gives the exponent.

| Library | Exponent | 8 inputs | 11 | 64 | 1,024 | 1,000,000 |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 2 | 64 | 136 | 4,096 | 1,048,576 | 1,023,108,186,112 |
| Singletons | 1.689663 | 40 | 68 | 1,344 | 147,456 | 16,236,675,072 |
| Extended | 1.617249 | 40 | 64 | 1,088 | 94,720 | 6,261,309,440 |

The new five-through-eight-input instructions cost 20, 28, 36 and
44, worse individually than 18, 24, 32 and 40. They let the compiler
put big subproblems into the two cheap sockets while buying extra small
ones at a flat price. A direct greedy choice by arity and standalone
length misses this. The analytic optimizer above is a **fixed control**
available to every arm. It does not demonstrate self-improvement.

[Enumeration and replay](and_census.py) · [Tree optimizer](and_tree.py) ·
[Public certificate](and-census-9330.json) ·
[Checks](../../../tests/test_rsi_phase3_and_word.py).
Recompute the counts in memory by calling
`research.llm_rsi.phase3.and_census.verify()` from the project root.
