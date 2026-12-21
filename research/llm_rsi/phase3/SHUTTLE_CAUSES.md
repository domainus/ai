# 54L · What a failed proof says about the next edit

An unsuccessful search can tell us that a group of choices was
inconsistent. It rarely tells us which choice to change. Even if one
choice occurs in **every** explanation of a contradiction, a correct
solution can use it.

## What counts as an explanation

Instrument [the rank solver](SHUTTLE_COVER.md) without changing its
default decisions. At an unfilled rank, count the swaps compatible
with all earlier selections. Call a choice voluntary if there is more
than one option, including when backtracking tries a later alternative.
For a single active branch make a Boolean variable for each voluntary
choice. True means we insist that the solution include that swap.

* The proof of a voluntary choice is the variable itself.
* A singleton is forced if every rival is excluded. For each rival
  take the OR of the proofs of all earlier selections incompatible
  with it. Take the AND of these clauses. Empty AND is true.
* For a hole (a rank with no option), do this for **all** options.
  For a cycle take the AND of the proofs of its members. Use the
  particular cycle found. Both conclusions are contradictions.

The result is a monotone circuit. In any complete route containing
the true assumptions, every derived selection must occur. This
follows by induction because the route must fill the rank and cannot
use any incompatible pair. It cannot contain a cycle. So the final
gate must be false when the assumptions are restricted to any one
actual solution. Timeout alone gives no gate. Contradictions inside
a search that eventually succeeds count too.

Denote the assumptions on the prefix by Exposed. Obtain One by
retaining the first blocker at each OR. For Every, start with a
singleton at a variable, take intersections at OR and unions at AND.
These are exactly the assumptions whose individual deletion turns
the gate off when starting with all assumptions true. All inputs
to these active gates are then true. An AND fails if any input fails,
an OR only if all fail. This proves the recurrence even for shared
subproofs. Equivalently Every is the intersection of all explanations.
It need not be an explanation. This statement fixes the ranks,
earlier blockers and final cycle in the recorded derivation.

### A useful cheap control

On a feasible board each contradiction satisfies

    ∅ ≠ Last ⊆ Every ⊆ One ⊆ Exposed.

There must be a voluntary choice, or the contradiction would hold
without assumptions. Just before the last voluntary choice, every
unfilled rank had at least two options. Otherwise the minimum-domain
search would have stopped at a singleton or hole. Each subsequent
forced selection needs at least one rival that was live then, so
all its blockers date from that choice onward. Induction puts Last
in Every for each such selection. A hole needs a newly blocked
option too. A new cycle includes the latest assignment. This proves
the first inclusion. The others follow by definition. This argument
requires the specified branching policy.

## A 23-step example

Use the following destinations, standard Links, flat scores, tape 51
on the current Apple C++ runtime, and a 46-assignment cap.

     1  7  4 14
     9 10  3 13
    15 12  0  6
     5  2 11  8

The solver finds a hole at depth 13 on rank 38, then succeeds
after 24 assignments in total. The [literal checker](shuttle_causes_check.py)
pins the first 13 choices and rank priorities to avoid depending on a
library shuffle. It tries every subset of voluntary choices at the leaf and
checks two 23-swap solutions. Locally number the swaps as follows.

| Event | Sites | Occupants' destinations |
|---:|---|---|
| 36 | 6,10 | 14,6 |
| 46 | 10,14 | 13,11 |
| 102 | 10,11 | 11,6 |
| 110 | 13,14 | 2,13 |

One uses {36,46,110}. The only inclusion-minimal explanations are
{36,110} and {102,110}. Last and Every are both {110}. A legal
target A uses exactly {36,46,102} from these four. Another target B
uses exactly {46,110}. A veto of 110 destroys B, and only a veto of
110 among the four can spare A. No valid route can use both 36 and 110.

## Simultaneous edits with noisy feedback

This game concerns **retention of a specific target**. Put m copies
side by side. Name the local events by translated sites and
destinations. Each shortest path stays in its endpoint rectangle,
so a route cannot cross copies. Every tuple of local solutions
can occur. Allow one veto per copy, from the four events above.
The updater observes a vector Y of m noisy indications of whether
the corresponding target uses 110. No other information about the
targets is supplied. With fresh private randomness it may offer
up to K complete plans, 1 ≤ K ≤ 2^m. It wins if at least one plan
spares every target. No new observations or mixing parts of
different plans after submission.

Write X for the true bits. A guess of presence can veto 36 and
a guess of absence can veto 110. Guessing all bits correctly suffices.
Conversely restrict the adversary to A and B. Any plan can work
on at most one of these bit strings. This proves an exact reduction
in both directions. We can reason about lists of error positions
to reverse in Y. The best possible worst-case retention is different
under two interpretations of an error bound e in [0,1/2].

### A bound on each coordinate

For each fixed target tuple bound the probability of each wrong
flag by e. Dependence is otherwise unrestricted. Let

    μ = m e
    B_r = sum over j ≤ r of C(m,j)
    L_r = sum over j ≤ r of j C(m,j).

**The exact guarantee** is the lower convex envelope at μ of

    (L_r / B_r, min(1, K / B_r)),   r = 0,…,m.

For an upper bound take uniform independent A/B targets. Reverse a
random set of their flags, independent of the targets. Mix uniform
sets of size **at most** r over the two radii bracketing μ on the
envelope, matching mean μ. By symmetry each coordinate has error
e. Observing Y leaves the law of the reversed set unchanged. Even
given the radius, K guesses can hit at most K of its B_r possibilities.
An average under these targets is an upper bound on a worst-case
guarantee.

For a matching algorithm take a supporting line a − b x through the
envelope at μ, with b ≥ 0. Include each proposed error set of size j
with probability p_j = max(0, a − b j). We have a ≤ 1 from radius
zero. Summing over all positive entries up through the last positive
radius s gives a B_s − b L_s ≤ K by the supporting line inequality.
Realize the marginals by laying consecutive half-open intervals of
these lengths on the real line. Draw one U uniformly in [0,1) and
take the intervals containing U plus a nonnegative integer. At most
K are selected and none twice. The hit probability is at least
a − b E[number wrong] ≥ a − b μ. The [implementation](shuttle_repairs.py)
uses rational arithmetic, a uniform integer offset and combinatorial
indexing without visiting all subsets.

**Sharp transition.** For fixed nonnegative integer d and
K = Θ(m^d), the guarantee stays bounded away from zero as m grows
if and only if limsup m e < d+1. Uniformly subsample the radius-d
ball up to the budget. Markov's inequality gives success at least

    min(1, K/B_d) max(0, 1 − μ/(d+1)).

For necessity reverse exactly d+1 uniform positions with probability
min(1, μ/(d+1)), otherwise none. The conditional hit probability on
that shell is at most K/C(m,d+1), tending to zero. Take a subsequence
on which the shell probability approaches one.

### A bound after each history

Now also condition each coordinate's error bound on all previous
observations with positive probability, still for every target tuple.
Use the K smallest error sets, choosing uniformly within the partial
last shell. Its hit probability is nonincreasing in the number wrong.
Generate errors in order from independent uniforms by thresholding
at their conditional probabilities. Thresholding the same uniforms
at e produces independent errors and can only increase their count.
Thus the guarantee is at least the mass of these K patterns under
independent errors. Equality follows by using those independent
errors against uniform A/B targets. The K largest posterior masses
are precisely the K smallest sets, allowing ties.

For m ≥ 2, e = 1/m and K ≤ (m+2)/2 the first guarantee is exactly
K/(m+2). Include the empty set with probability 2K/(m+2), each
singleton with probability K/(m+2), and no others. The lower bound
follows from max(0,2−j) ≥ 2−j. Conversely put mass 1/(m+2) on
the empty set and each singleton, splitting the remaining 1/(m+2)
uniformly across pairs. No atom is larger and the mean is one.
For K=1 the history guarantee is (1−1/m)^m, tending to 1/exp(1).

| Copies | Plans | Per coordinate | After each history |
|---:|---:|---:|---:|
| 16 | 1 | 5.56% | 35.61% |
| 16 | 4 | 22.22% | 42.73% |
| 16 | 16 | 52.73% | 71.21% |
| 64 | 1 | 1.52% | 36.50% |
| 64 | 4 | 6.06% | 38.24% |
| 64 | 16 | 24.24% | 45.19% |

These are worst cases over channels, with one expected mistake
allowed in total. A global average error rate over targets does
not supply either premise. Sparing a designated solution does not
show we find it. Losing it does not rule out other solutions. K
plans here share one observation. They are not independent solver
draws for estimating pass@K.

## Evidence and limits

[Trace](shuttle_causes.cpp) · [wrapper](shuttle_causes.py) ·
[circuit tests](../../../tests/test_rsi_phase3_shuttle_causes.py) ·
[exact policy tests](../../../tests/test_rsi_phase3_shuttle_repairs.py).
The first independent GPT-6.3 Astra audit supplied the Last proof
and the 4×4 example. Its check of 2,910 leaves found 10 where a
verified route used all of Every. We reproduced the two minimal
proofs and found the opposing targets. Another independent Astra
review checked both physical words, all 438,097,126,890,539 legal
words by memoized counting and 604 small full games by linear
programming. The tests check rational lower and upper certificates,
including the actual sampler.

Public development 9382 tested the instrumented search. Penalizing
Every, One, direct blockers, recent choices or ranks did not give
a consistent retry advantage. Static rank ordering and a separate
numeric model sometimes helped as much. These checks motivate using
contradictions to **request further evidence** before penalizing a
choice. The exact game does not establish a neural prediction or a
better improvement loop. No sealed access.
