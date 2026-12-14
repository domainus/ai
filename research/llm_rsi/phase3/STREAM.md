# 47A · A small specification can force an exponential state space

Public starting point. A compiler should invent **tools for building
and checking new tools**. Here is a case where reusing a short proof
changes what that compiler can check. The construction below is a human
control. Do not credit it to a learner.

## Program synthesis over event streams

X and Y are unsigned words. Each bit position carries an up and a down
request, low bit first. Simultaneous requests cancel. Generate a word
of overflow indications for a counter starting at zero with capacity
$h\ge1$. At each event, report an uncancelled up request when already
full. Then apply the net request, saturating at both ends.

A single finite straight-line program must work **at every word
width**. Use zero, all ones, X, Y, bitwise Boolean operations,
left shift by one, addition and subtraction modulo the width. No
loops, branches, signed semantics, variable shifts or lookup tables.
Width is unbounded. A public input here is the *specification*,
not the secret history of one counter.

[The checker](stream_word.py) interprets a program as a Mealy machine.
Each shift stores its previous low-side input. Every addition or
subtraction keeps its carry or borrow. Visit the reachable pairs of
implementation and specification states from zero. A differing output
gives a shortest counterexample by breadth first search. Exhaustion
proves equality for all words by induction. A size limit is **unknown**,
never a proof. A second interpreter uses actual unsigned word arithmetic.

## The cost of remembering

Order the registers topologically. The next value of bit $i$ depends on
the letter, earlier bits and itself, and is monotone in itself. In fact,
for fixed earlier bits it is either constant or the identity. This is
true for a delay, a carry and a borrow. Substituting across positions
shows the same property for **any fixed input block**. These properties
also apply to circuits with arbitrary stateless Boolean logic.

First, if at most $d$ registers occur along any dependency path, then
after $d$ repetitions of any block, the next repetition cannot change
the register vector at block boundaries. For depth one the block acts
by constants or holds. Induct on depth. Once earlier registers repeat
at block boundaries their whole trajectories within the block repeat.
One more constant or hold makes each dependent bit repeat too. Hence
running parity cannot be compiled. On repeated up requests overflow
requires $d\ge h$.

**Theorem.** Every correct program has at least $\binom hq$
distinct reachable register vectors representing each level $q$.
In total it needs at least $2^h$ reachable vectors, even though the
minimal specification has just $h+1$ states. These bounds and the
depth bound are simultaneously sharp.

**Proof.** Restrict inputs to the two letters up and down. All
levels are reachable, and a suffix of up requests distinguishes
any two by the first overflow. Thus the level is a function of
the reachable register vector even if particular bits are not
functions of the level.

Prove the counting assertion for any such triangular register
machine with a projection onto the counter commuting with the
two actions. It suffices to use any nonempty finite set closed
under those actions. Its projection is automatically onto. For
$h=0$ the assertion is immediate. Otherwise restrict to a bottom
strongly connected component. Consider the first bit varying
there. Each letter acts on it by a constant or hold. To move
both ways the two letters must set opposite values. Name those
values U and D according to the last input.

* Within the U slice, levels run from 1 through $h$. The words
  U and DDU act on that interval as saturated up and down.
  Both end in U and preserve the slice.
* Within D, levels run from 0 through $h-1$. UUD and D do the
  same there. Both end in D.

These are closed finite systems under the two new block actions,
which are still triangular. Induction bounds the counts in the
two disjoint slices at $q$ by $\binom{h-1}{q-1}$ and
$\binom{h-1}q$ from below. Add them, taking out-of-range
coefficients as zero. This also explains why simply assigning
one binary code per visible state fails for $h>1$.

The total bound extends to independent counters of capacities
$h_i$ with separately addressable up and down letters and a
projection commuting with all actions. It is $2^{\sum_i h_i}$.
At each recursion drop zero-capacity coordinates **and their
letters**, then take a bottom component for the remaining letters.
Otherwise movements of a redundant bit on a zero-capacity
coordinate could supply both forcing letters without shortening
any positive interval. Stop if all capacities are zero.
For each value of the first varying bit choose **one** letter
forcing that value. It restricts one of the counters to the
corresponding shortened interval. Simulate both moves for that
counter as above. After a move on any other counter append DU
in the upper interval or UD in the lower one. This restores the
shortened coordinate and forces the bit. Use the image of the
chosen letter in the component for the slice. It is closed
under these blocks, since every block ends with that letter.
Induct separately on the two disjoint images. They need not
shorten the same coordinate. This extension asserts a total
count, without a per-level product claim.

## Six cases replace an exponential traversal

Start with disjoint request streams $U=X\land\neg Y$,
$V=Y\land\neg X$. One cell computes

$$
 D=V-U,\qquad U'=U\land\neg D,\qquad V'=V\land D .
$$

Repeat for $h$ cells, omitting the unused last $V'$, and return
the last $U'$. This takes $4h+3$ word operations including $h$
subtractions. For one position, with incoming borrow $b$ and
outgoing borrow $b'$, the six possibilities satisfy

$$
 u'=ub,\qquad v'=v(1-b),\qquad
 b'-b=u-v-u'+v'.
$$

Thus requests stay disjoint. Sum the last equality across
cells. The sum of the $h$ borrows increases by one on up unless
all bits are one, and decreases by one on down unless all are
zero. The final up stream is exactly overflow. Every borrow
starts at zero. This proves correctness for *every capacity and
width*. Only $h$ bits are present, so all binomial bounds hold
with equality. Observing underflow as well works by retaining
the final down signal. Independent copies attain the product bound.

[Executable census](stream_count.py) · [six rows and exact counts
through 12](stream-count.json). At 12 the middle level alone
accounts for 924 of 4,096 vectors. Independent direct execution
tests include capacity 120 at width 662. The theorem limits
verification by **enumerating register vectors**. It gives no
exponential lower bound on symbolic or compositional checking.
The next question is whether a system can discover a check like
this, use it to certify a new routine and benefit from the new
routine after withdrawing its teacher.
