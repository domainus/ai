# 36C · When can extra tests preclude any offline win?

Public Tier 1 after [36B](UNIQUE_TRAIN_RESULT.md). Keep exactly the same
domain, ladder, metrics and default test policy. Can an improvement
algorithm ever beat spending its training allowance online?

## The joint frontier for unrestricted binary tests

Partition targets into J equally weighted rungs of sizes m_j. Each
target within a rung is uniform. Each attempt starts from scratch
with a fresh independent tape. Its fixed learned state is independent
of the target. No rung index, prior attempts, hidden scores, extra
features or side information about the target. Only t adaptive
yes/no responses. Submit one target or abstain.

Let p_j be pass@1 on rung j. The region of **simultaneous lower
guarantees** a_r for pooled pass@r is contained in

    0 ≤ p_j ≤ 1,     Σ m_j p_j ≤ 2^t,
    a_r ≤ (1/J) Σ [1 − (1−p_j)^r]     for every r.

This follows by the [response-word count](UNIQUE.md) and concavity
of f_r(p)=1−(1−p)^r within each rung. The same proof works for
every fixed transcript of independent training. These constraints
do not apply to pooling tests across retries or revealing k.

**Every point is attainable in the relaxation allowing arbitrary
binary questions.** Line up one interval of length p_j per possible
target in rung j. With a single fresh U uniform on [0,1), select a
target with interval [x,y) iff floor(y+U)−floor(x+U)=1. The expectation
of each floor(v+U) is v, so each target is selected with its required
probability. The sum telescopes to at most 2^t, an integer. Assign
distinct t-bit words to the selected targets. Map the rest to any
one of those words. Ask for its successive bits and submit the
selected target with that word. Abstain on the empty selection.
Thus exactly the selected targets succeed and all targets on a rung
have identical success probability. Independent repetition attains
all retry bounds for these p at once. SQL tests have a restricted
shape. Attainability for arbitrary questions only gives a ceiling.

For a nonnegative normalized mixture w of retry counts, maximize
Σ_j g(p_j)/J with g=Σ_r w_r f_r. With only r=1, fill cheapest
targets first. Otherwise g is strictly concave. At price λ≥0 use
the maximum of g(x)−λm_j x on [0,1], solving g'(x)=λm_j in
the interior and clipping at the endpoints. Raise λ to spend exactly
the available budget unless all fit. This works by continuity and
monotonicity of the individual maximizers. Adding back λ times the
common budget proves optimality.

[Executable bounds](unique_capacity.py) use bisection only to propose
a rational feasible p. For any other feasible q, concavity bounds
g(q_j) by g(p_j)+g'(p_j)(q_j−p_j). Maximize the sum of the tangent
lines exactly by allocating to the largest slopes per unit cost first.
Moving mass to a higher slope per cost until full cannot decrease
this objective. The feasible value and this rational upper bound
give the enclosure. [Tests](../../../tests/test_rsi_phase3_unique_capacity.py)
integrate over every rounding breakpoint at small sizes.

At n=11, k=3–6, t=22 the four m are 26,235, 341,055, 3,478,761,
28,989,675. Upper endpoints for @1, @4, @16, and their equal mean
are .75300326, .80110227, .95892132 and .79018998. Each is within
.00000001 of the relaxed optimum. Taking the three separate optima
together is impossible. If even one deployment control exceeds its
corresponding ceiling, no fixed 22-test learner can dominate it in
population on all three metrics. This is about the common population,
not the score on any finite roster.

## Prediction and falsifier

Take the [G0 curve](unique-strong-reset-9098.json) at 22 tests.
Hypothesize that each extra test acts approximately like a second
independent chance at each rung and retry count. For d extra tests
forecast 1−(1−score)^(2^d) **before** averaging across rungs.
This heuristic can fail even for genuinely independent retries if
difficulty varies within rungs. Adaptive continuations also share
a prefix and can waste information. No theorem asserts doubling.

[Public check](unique_budget.py) 9099 with 4,096 new schemas per
rung × 16 tapes. Use 22–26 tests, same instances and tapes across
costs. Predict first empirical crossings at **24, 23, 24, 23** in
the order above, and absolute error <.025 on all 20 values. Any miss
fails the forecast. Separately, each metric averages 16,384 independent
bounded per-schema values under the ideal sampling model, including
the mean of the three metrics. A bounded-mean inequality plus a union
over the 20 two-sided comparisons covers all population values at 99%
using radius sqrt(log(4000)/(2·16384)). Report the first lower endpoint
above each ceiling. Cross-budget independence is unnecessary.

A control may stop at the winning horizon and leave any surplus unused.
For M attempts in actual service and an offline allowance C, d extra
tests each are affordable iff M d ≤ C. The sweep estimates the population
curve separately from that accounting. C=637,440 and M=65,536 in 36B.
Increasing M can remove this particular obstruction. It cannot establish
a recursive win. No new training or sealed evaluation.
