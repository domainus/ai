# 47B · Recover the rest of a stream program exactly

[47A](STREAM.md) rules out cheap enumeration of raw memory states
for even one simple service. Start the learning experiment with a
much stronger fixed algorithm. Minimize after each filter. Also let
the compiler **run composition backwards**. A proposed first stage
can cut a large synthesis problem down to a smaller one. Whether
it does is decidable without knowing the solution.

## Interface

Use one word per event kind. Inputs have at most one set bit at a
position. An all-zero position is a silent tick. Each stage is a finite
deterministic letter-to-letter stream processor which on a silent tick
keeps its state and returns silence. A real event can produce another
event or silence. The two-request interface in 47A uses disjoint words
after cancelling simultaneous requests. All filters start in state 0.
Let $P;R$ denote running $P$ and feeding the result to $R$ at the
same positions. Equivalence compares entire outputs, including silence.

Call $P$ complete if **from every state** each output event can be
obtained after zero or more silent outputs. Check this by propagating
sets of possible next events backwards over silent-output arcs. The
condition implies that any event sequence can be produced from each
state up to inserted silence. Cascade preserves completeness. The
two-sided overflow cell is complete. From any level, keep requesting
the desired direction until the next overflow.

**Division theorem.** For a complete $p$-state first stage $P$ and
a $t$-state target $T$, the equation $P;R=T$ has either no solution
or a unique residual behavior, realizable with at most $pt$ states.
The size bound is sharp. There is a decision procedure that reads
at most $kpt$ paired transitions for $k$ kinds of event. It needs
neither a guess for $R$ nor an exponential subset construction.

**Proof.** On each reachable state pair $(i,j)$ of $P,T$, the behavior
of any valid residual after the corresponding history is determined.
For any proposed continuation of the residual, force each desired
event from $i$ one at a time. $R$ cannot act between those events.
The outputs at those positions must be the corresponding outputs
from $j$. This proves history independence given the pair, as well
as uniqueness at the root.

Start with one unknown state per reachable pair. For every edge
$s\to u$ of this graph, with outputs $x,y$ of $P,T$ respectively,

* if $x=0$, require $y=0$ and identify $s$ with $u$,
* otherwise impose the transition $s\xrightarrow{x/y}u$.

When merging classes, unify the two partial transition rows.
Conflicting outputs on the same letter disprove existence.
Equal outputs require identifying the destinations recursively.
Every identification is necessary up to behavior by the first
paragraph. Conversely every resulting class has a complete
transition row. To obtain a required letter, first follow the silent
edges to where it is emitted. They stay in the same class. Reading
the resulting automaton from the root class therefore works by
induction. Minimize and renumber to obtain a canonical answer.

The [implementation](stream_factor.py) uses disjoint sets with
path compression and union by size. At most $pt-1$ successful unions
each scan $k$ slots. This work and final minimization are **in addition
to** the edge count. Overflow of an implementation size limit is
inconclusive. For incomplete divisors the implementation declines
the question. Even if every sequence can be generated from the root,
a later state might lose that ability and the argument about distinct
histories would then need a replacement.

**Sharpness.** On four events, $P$ counts event 1 up to $p-1$, then
interchanges event types 3 and 4. $T$ does the same on event 2 up to
$t-1$. Both always pass events 1 and 2. $P$ is its own inverse,
so $R=P;T$. All pairs of counts are reachable. For two distinct pairs,
saturate one coordinate and increment the other to separate its
thresholds, then send event 3. Choose the other coordinate to be
one on which the pairs differ. Thus all $pt$ states are distinct.
These stages are also word-realizable. Repeatedly clear the lowest
set bit of the control word to locate the threshold occurrence,
isolate that occurrence by XOR of adjacent such words, then use
unsigned negation to fill all higher positions. A threshold of zero
is active everywhere.

## What the fixed solver gets for free

For capacities $m,h$, dividing two-sided overflow of capacity $h$
by capacity $m$ leaves capacity $h-m$ if $m\le h$, and fails otherwise.
Sum conservation proves composition. For $m>h$, the first $h+1$
up requests give an immediate contradiction. With capacity 512,
minimizing after each of 512 single cells uses at most 1,024 states
in any *pre-minimization product* and 525,312 product edges summed
over stages. Raw state enumeration would require $2^{512}$ vectors.
This is a fixed algorithmic control, without a learned proof.

An [independent powerset procedure](stream_census.py) retains
every possible pair history for each visible output prefix, closes
under silence, and checks that target outputs always agree. Among
all 873 minimal binary filters of size at most two, 212 qualify as
first stages. Both procedures agreed on all 185,076 ordered cases.
Of these, 156,448 failed. Successful residual sizes 1 through 4
occurred 1,908, 9,008, 7,968 and 9,744 times. All successes replayed
by forward composition. [Census](stream-factor.json).

For complete $P,Q$, dividing by $P;Q$ is equivalent to dividing
by $P$ then $Q$. This follows from associativity and uniqueness,
including failure. **Packing an old sequence of these stages as one
new tool gives no new reachable solutions with unbounded search.**
Any claimed benefit must survive a static compiler free to search
and compose the old stages, with real work counted.

## Review limits

Of the 212 divisors, 26 permute both symbols in every row.
They invert step by step and account for 22,698 of 28,628
successes. Only 1,488 divisions strictly shrink the target
state count. Of these 420 have complete targets. In that case
a one-state residual must permute the two events. The census
checks code and provides no evidence of learning.

Even a **unique** residual may have no program in 47A. For disjoint
U,V use the borrow $b$ of $D=V-U$ to remember the prior real
event, U meaning 1, initially 0. On real ticks output input XOR
$b$. The U output word is $(U\land D)\lor(V\land\neg D)$
and V takes the complementary real ticks. The filter is complete
and invertible. Dividing identity by it produces a decoder that
alternates U,V on repeated U. Block stabilization rules out a
word implementation. The [regression test](../../../tests/test_rsi_phase3_stream_factor.py)
checks both output words as well as the alternation. A short
periodic witness can refute a proposal. Failure to find a short
cycle does not prove compilability.
