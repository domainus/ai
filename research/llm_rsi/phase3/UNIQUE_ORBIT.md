# 36E · How much can changing the mixture of existing solvers buy?

[Orbit labels and response tree](unique_orbit.cpp) · [Python interface](unique_orbit.py)
· [rational bound](unique_mix.py) · [small exhaustive tests](../../../tests/test_rsi_phase3_unique_orbit.py)
· [forecast and independent deployments](unique_forecast.py).

## A verifier that sees no target schemas

Use the [36A protocol](UNIQUE.md). Fix every random draw in one solver
by choosing its tape before the first test. It can branch only on the
response. Walk its decision tree, following **both** outcomes on each
test. At a leaf it submits a schema consistent with its transcript.
That schema, and only that one, will be recovered exactly there. Replaying
on it follows the same path by induction. No other leaf can recover the
same schema. Thus the multiset of outputs of size k in this tree is
the entire set of wins at k, with no replacement. This holds also at
early stops. A state with more than six confirmed keys or six and a
further unsatisfied clause has no wins here. Skip those branches.
Count this work as synthetic branch evaluations, separate from real
insert requests. It can cost up to 2^t−1 internal nodes per strategy.

An orbit C consists of all schemas obtainable by renaming columns.
For k=0 through 6, index each set with ordered zero-based edge numbers
e₁ < ... < e_k by Σ_i choose(e_i,i), plus an offset for smaller k.
There are choose(e_k,k) sets with smaller maximum. Removing this last
edge gives the remaining rank by induction. Explore each unlabeled
orbit by a one-step column rotation and transposing columns 0 and 1.
Conjugating by rotations gives every neighboring transposition. These
generate all column orders by successive neighbor swaps.

For tree i let h_iC count its winning leaves in orbit C of size m_C.
On every attempt choose a tree with probabilities x_i, draw a fresh
uniform permutation of columns and undo it on output. A given schema
becomes uniform on its orbit, since composing with a permutation
taking one member to another bijects the respective preimages.
For a fixed target in C this gives

    p_C = Σ_i x_i h_iC/m_C
    pass@r = Σ_C a_C [1−(1−p_C)^r],    a_C = m_C / [4 choose(E,k)].

Use zero weight outside k=3..6. Independence is across attempts on
the same target. The formula is also a simultaneous upper bound on
all retry scores for **any** within-orbit success allocation with the
same per-orbit means. The first derivative of 1−(1−p)^r decreases
for r>1, so averaging before applying it only helps. Equality for
r>1 needs constant success probability on each positive-weight orbit.
This argument requires an orbit-invariant population. Column names
with semantic roles could break it.

## A signal for the next change

Let F be the equal mean of the three pass rates. Put
g(p)=Σ_{r=1,4,16} [1−(1−p)^r]/3. Compute prices a_C g'(p_C) from
the current portfolio. The incremental value of assigning all the
weight to tree i, to first order, is

    d_i = Σ_C a_C g'(p_C) (h_iC/m_C − p_C).

The tangent bound on each orbit gives F(y) ≤ F(x)+Σ_i y_i d_i for
every mixture y. The weighted average Σ_i x_i d_i is zero. Thus
F(x) through F(x)+max_i d_i encloses the best possible F, including
all real mixtures. A strictly positive d_i implies some improvement
by taking a small enough step. By the second derivative bound
−g'' ≤ (12+240)/3=84, moving α toward i gains at least
αd_i − 42α² Σ_C a_C (h_iC/m_C−p_C)². Full steps may overshoot.

The routine transfers weight from the lowest priced active tree to
the highest, finding a step by bisection. Round to 2^28 tickets and
recompute the entire enclosure using rational arithmetic. Numerical
optimization only proposes. This bounds unconditioned tree mixtures
with fresh independent draws. It leaves open changing an actual
response subtree, sharing information between retries, or conditioning
on a target feature. In particular adapting x cannot make @1 exceed
the best constituent. A strong test of improvement must change what
an individual attempt does.

## Prospective public test

At 11 columns, 22 tests and one fixed tape from 9101, count the full
trees for Balance, Review, Stars, All Stars, Exhaustive from
[36D](UNIQUE_SPLIT.md) and optimize their mixture. Development used
tape 43 and small cases. Require the rational interval narrower than
10^−7, the gain over the best equal mean below .005, Stars above .50
on five-key @1 and Review ahead of Exhaustive on pooled @16. Record
all predictions including the blend before generating new public tasks.

Key 9102 uses 1,536 fresh schemas per k with 16 attempts each.
Grade by exact pair-set equality in the ordinary solvers. For each
of six strategies compare all three **pooled** estimates using the
[unbiased retry statistic](UNIQUE.md).

* Rotate columns independently per attempt with the same internal
  tape as the forecast. Require all errors within
  sqrt(log(36/.01)/(2·6144)). Each statistic averages 6,144 independent
  [0,1] values under ideal sampling. The bounded-mean tail bound and a
  union over the 18 two-sided checks give 99% simultaneous coverage.
* Return to fresh internal tapes with the original column order.
  **Extrapolation.** Require all errors below .015. These probabilities
  can differ and the earlier coverage statement does not apply.

Policies share cases and tapes. The blend uses an independent tree coin
per attempt and the corresponding realized solution. No shared state or
selection by truth. Fail the public forecast on any miss. A single pass,
public only. No learned mechanism or claim of a compute-matched win.
Run `python -m research.llm_rsi.phase3.unique_forecast forecast`, then
`check` in place of `forecast`.
