# 47F · What a second test can learn

An exact control for **one** stage of the [debugger](STREAM_TRIGGER.md).
There are k ≥ 2 command types. Each first reports one bit, always yes
or yes at a specified old latch value. It then holds, sets or clears,
even on no. At least one A (yes at 1, set) and B (yes at 0, clear)
exist. A tape starts at 0. Pay for every tape and every command.
A tester sees the reply only after committing the whole tape. Recover
all k instructions exactly. This is stricter than solving one request.

## 1. Exact price without feedback

**Theorem.** At k ≥ 4 the minimum number of fixed tapes is k−1
and the minimum total length is

    3 binom(k,2) + k−1.

One design attains both. At k = 2, 3 the two minima are (1,1)
and (2,9). With feedback the minimum number of tapes falls to
two for every k ≥ 3.

**First commands.** If i and j never go first, make them A and B.
All other ports always pass and set. Reverse all latch labels, gates
and writes, keeping the reset at zero. Each first event passes and
leaves the two latches complementary. They remain complementary and
give identical replies. This proves both the fixed reset lower bound
and the impossibility of one tape.

**Interior commands.** Fix distinct i,j and any third port b. Use A
at i, B at b and unconditional clears elsewhere. Compare with changing
j alone to an unconditional hold. To tell them apart, some tape must
contain i followed by one or more j's, then i or b. Only i can put
the latch at one. The first non-j after a differing run either reveals
the difference or erases it. Consequently every ordered change i→j is
needed. If it occurs just once, at k ≥ 4 at least two choices of b
force that run to return to i. Exactly one change in each direction
would force both i j⁺ i and j i⁺ j. The last change of that pair
cannot begin the required return. Thus each unordered pair needs at
least three changes. Add one command per nonempty tape.

At k = 3 the six ordered changes are needed, plus a seventh since the
last change in a nonconstant tape cannot be followed by the required
return or third letter. The tapes 0 and 10120210 distinguish all 48
possibilities by direct enumeration. At k = 2 test port 0 alone.

**Construction.** Take an Euler tour of the complete graph for odd k.
For even k add one dummy vertex, start the tour there and delete its
visits, leaving k/2 trails. Every real vertex has an outgoing edge
(at least k/2−1 in the even case) and all trail starts are distinct.
Split before outgoing edges on new vertices until k−1 distinct starts
are present. Expand each directed edge i→j to i j i j, sharing endpoints
of consecutive edges. This pays three changes per edge. Every x y x
with x ≠ y occurs. [Code](stream_identify.py) uses deterministic tours.

**Decoder.** On one occurrence of x y x, store the middle answer and
let M[x,y] indicate a final no. Put zeros on the diagonal. Rows with
a one are exactly the conditional commands since A and B can force
either input to a test. Among just the conditional ports find two
columns complementary on the conditional rows. The true A and B work,
including on their own rows. Conversely, on an A row a one requires
a clear, and on a B row it requires a set. Thus the two candidates
write opposite values. Each fails after the other, so each passes
after itself. They are opposite anchors. Filtering out unconditional
columns is essential. In IASB the S and A columns coincide.

Label the pair a,b provisionally as A,B. For each other y the two
middle answers on a y a and b y b give its gate. Final failures
identify a clear and a set respectively. Neither means hold. All
roles are now known up to reversing polarity. At least one tape
starts with a conditional port whose first answer fixes that polarity.
This takes quadratic work with hashed columns. For two adaptive tapes
simply concatenate the expanded **unsplit** trails, then test a alone
from reset. Its total length is 3 binom(k,2) + 1 + (1 if odd else k/2)
for k ≥ 4. No optimality claim for length with two adaptive tapes.

## 2. The trade between feedback, resets and randomness

**Two batches.** In parallel try x x from reset for every x. No then
yes identifies A exactly. Pick one a. In a second batch try x a from
reset for every other x. The second bit tells whether x sets. Also
run a x a y a … once for all others. The intervening answers give
their gates at one and each subsequent a detects a clear. The first
batch already gave the gates at zero. Cost 2k tapes, 6k−3 commands.
This is order-optimal in commands since there are
9^k − 2·8^k + 7^k possibilities and one bit per command.

**Deterministic reset lower bound.** Even adaptive designs using at
most r tapes, 1 ≤ r < k, require worst-case length at least

    sqrt(binom(k−r+1,3)).

Follow all-yes replies until the tester stops or that transcript first
becomes impossible. The last tape was committed while its history was
possible. Thus some legal code incurs at least this cost. The resulting
list of tapes is compatible with at most one code.

Project this list onto any n > r ports by erasing the rest. At least
n−r ports do not start a projected tape. Each pair of these must
belong to some set {x} ∪ {immediate successors of x}. Otherwise
they are nonadjacent with disjoint predecessor sets. Make them A and
B, all other surviving ports unconditional writers, and the erased
ports unconditional holds. Write one before A and zero before B.
Self transitions need no extra writer. This gives two codes with
all yes by reversing polarity. There is no conflict at reset since
neither anchor goes first in the projection.

Write L_n for the projected length and d for the largest multiplicity
of any port. Counting pairs in these sets, a port occurring t times
covers at most binom(t+1,2) ≤ td pairs. Thus L_n d ≥ binom(n−r,2).
Erase a most frequent port, so L_n² − L_{n−1}² ≥ L_n d. Telescope
to prove the bound. In particular a constant number of adaptive
tapes cannot achieve linear worst-case command cost.

**Private coins with zero errors.** Before seeing replies, draw
m = ceil(k log k) uniform ports with replacement and double each in
one tape. At each double at least one choice gives no then yes,
regardless of the current latch. Every such result identifies an A
or B. The probability of missing them all is at most (1−1/k)^m ≤ 1/k.
On a miss use the two-tape construction. Otherwise take a detected
anchor a. Orient it by testing a from reset, continuing on that tape
with x x a for every other x. At least one x gives no then yes and
must be an opposite anchor b. Since every write is idempotent, the
final a has the same meaning as in a x a. Finish on the third tape
with b and x b for all ports except a and b, including any further
anchors. Decode as before. At most three
tapes, O(k log k) expected commands on **every fixed code**. Worst
case is still quadratic. This separates worst-case deterministic
cost from worst-code expected cost, not from worst-coin cost.

Alternatively keep trying blocks of k doubles until detection.
Each block succeeds with probability at least 1−1/e, so at most
2 + 1/(1−1/e) expected tapes and (5 + 2/(1−1/e))k expected
commands suffice. This version has no hard reset cap.

## Check and limits

[Exhaustive check](stream_identify_check.py) · [totals](stream-identify-9282.json).
The census used the decoder at `e4827440`. After review, the decoder
also rejects an incomplete set of triples before interpreting it.
Each of the five decoders recovered all 135,942 legal codes over
k = 2…6 from independent packed subtraction replies. The two random
procedures have one public draw per code. At k = 6 the fixed design
uses 50 commands on five tapes, the adaptive design uses 49 on two
and the parallel design uses 33 on twelve. [Tests](../../../tests/test_rsi_phase3_stream_identify.py)
also check tours through k = 47 and recovery above 120 ports.

These are human algorithms. Cascading another stage changes what
can reach the next interface and how much its tests cost. A success
here gives no learning claim and no guarantee in the six short
tapes of [47E](STREAM_SCHOOL_RESULT.md).
