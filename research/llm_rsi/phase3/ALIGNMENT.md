# When a searcher benefits from testing one change at a time

Public side analysis for [Cycle 4A](RECURSE.md). Written during
generation of the first training cubes, before the shifted outcomes.
No changes to the running search, decision gate or sampler.

## A small model with an exact phase boundary

An optimizer edits d independent binary choices. Its budget is
the unchanged incumbent 0 and d more distinct trials. On those
trials it sees the same imperfect verifier, including any persistent
error, and it returns the highest score, first on ties.

Let S be a vector of independent uniform signs. Truth and verifier
take values

    V(x) = constant + sum_i S_i x_i
    F(x) = constant + sum_i S_i B_i x_i.

The constants do not depend on x. The vector B of ±1 trust signs
is independent of S, with the same marginal error probability
Pr(B_i = −1) = ε for every i. Errors can be arbitrarily dependent
across edits. This is a model of fixed score errors within a task.
Fresh errors each time a program is run are outside it. Neither
searcher sees S or B.

A sweep tests the current winner with the next untouched bit set.
It keeps the change exactly when S_i B_i is positive. By induction
it returns the unique verifier optimum Z with bits (1+S_i B_i)/2.
Each trial is new because its next coordinate was untouched. This
also maximizes any function with a context-independent direction
of strict improvement in each bit. In that case, flipping every
disagreeing bit one at a time strictly improves any other point.

Take any fixed set C of d+1 offers containing 0, with order and
randomness independent of the task. Its winner W is a closest
point to Z in Hamming distance since every wrong bit costs one
verifier unit. Conditional on any B the product signs are uniform.
Consequently Z is uniform and independent of B. Conditional on Z
and a fixed offer order, every disagreeing bit contributes B_i
to V(Z) − V(W). The expected advantage of the sweep is exactly

    (1 − 2ε) × 2⁻ᵈ sum_z min_{w in C} distance(z,w).                (1)

Average over C if randomized. For d ≥ 2 the distance is strictly
positive. Following the feedback helps below 50% error, ties at
equality and hurts above. The verifier always favors the sweep
in expectation. Correlation between B coordinates alone cannot
move this mean boundary under the independence assumption. Given
Z, maximizing expected truth also means choosing Z below 50%.
Above 50% the same information would favor the opposite point if
one could change the return rule. No claim covers biased targets,
arbitrary weights, nonadditive real payoffs, or general verifiers.

## Sharp constant at the deployed budget

At d = 6 exactly 57 of 64 points have positive distance from a fixed
list of seven. Seven radius-one balls contain at most 49 points, so
at least 15 have distance above one. Sum the tail counts to get a
lower bound 72 on the distance sum. Equality requires disjoint balls,
so every pair of centers is at distance at least three. If two centers
are at distance one they belong to both balls. At distance two either
single-bit intermediate point belongs to both.

The [integer checker](geometry.py) enumerates precisely this remaining
case. Anchor at zero. Choose the next larger integer center from
those at distance at least three to every prior center. Remove only
smaller indices and incompatible points, and stop branches when too
few points remain. Every feasible increasing list therefore occurs
exactly once. There are 210. All have distance sum 73, including
0, 7, 25, 30, 42, 45, 51. Together with the integer lower bound
for overlapping balls this proves the minimum **73/64**. It is the
smallest advantage coefficient in (1), irrespective of the sign of
1 − 2ε. At zero error even the best blind set loses this amount.

For a uniform set of six further offers without replacement, let
H_r = sum_{j=0}^r C(6,j). A uniform target has distance above r from
zero with probability (64−H_r)/64. Then its entire radius-r ball is
among the remaining 63 points, all of which must be avoided. Thus
the coefficient is exactly

    sum_{r=0}^5 (64−H_r)/64 × C(63−H_r,6)/C(63,6)
      = 7,282,805 / 5,355,312.

## A condition under which adaptive choice cannot help

If all pairs of observable and true scores at nonzero vertices
are jointly exchangeable conditional on the incumbent's pair, and
search randomness is independent, every non-anticipating procedure
testing d distinct further vertices induces the same score sequence
law. Reveal the pairs of previously tested vertices for the proof.
Conditional on them and past independent random choices, remaining
pairs are still symmetric, so the next pair has the same law at any
untried index. Induction gives the uniform-without-replacement law
for the entire sequence. Any common return rule based only on the
observed score sequence and order has the same expected truth.
Dependence on labels, repeated evaluations, access to candidate code
and choice of a different return rule would all matter. Structure
alone is insufficient to predict the sign of a gain, as (1) shows.

## Finite, assumption-free control and assignment of credit

On a recorded exercise table F, let U be any independent or dependent
application utility table. A random search starts with the incumbent
and probes m of the other n vertices in uniform order. Define L_v
and E_v as counts strictly below and equal to level v among those n.
The incumbent survives exactly when all m draws are at or below its
score, with probability C(L+E,m)/C(n,m) at that level. For each
v strictly higher the chance that v is the new maximum is

    [C(L_v + E_v,m) − C(L_v,m)] / C(n,m).

Every point at that level has the same chance to be first. Weight its
mean U by the last expression and add the incumbent contribution.
This is [random_mean](recursion.py), using exact rational arithmetic.
It includes ties and m=0. It needs no assumptions on verifier error.

After the histories froze we added an upper bound. The incumbent
is reachable as winner exactly when at least m other scores are
no higher. A challenger is reachable exactly when m > 0, it beats
the incumbent and at least m challengers including itself score
no higher. Necessity follows from having to test m challengers.
For sufficiency put the intended winning challenger first, then
fill the remaining slots with any eligible points. Best utility
over this set is a hindsight ceiling, even if the searcher knew
which students would generalize.

At any prefix of a real search let W be the expected final utility
if remaining trials are uniform without replacement. Start the same
calculation from the current first winner and the still untried
vertices, excluding all tried losers. The change in W after paying
for a trial is its incremental value over random continuation along
that path. Summing the changes gives exactly the returned utility
minus the original random expectation. This ordering assigns credit
to the prefix that was actually reached. Replacing one instruction
and leaving every later instruction active is a different intervention.

## Public falsification

Two additional diagnostics use only the paid teaching tables.
Compare the sweep against the explicit seven-point packing and
random expectation, on both exercise and new student utility.
Predict positive gains on both scales. Quantify nonadditivity by
counting coordinates with both positive and negative marginal
differences across contexts. Also record how much of the final
teacher's gain over random comes from each successive probe.
A miss concerns the transfer hypothesis. No real task is assumed
to satisfy the sign model. No additional inference or graph work.
