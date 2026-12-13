# 36A · Can a better teacher identify the missing UNIQUE constraints?

Public Tier 1. One SQL table has n non-null integer columns. Recover
its schema from a clean pair of insertions per experiment. The unknown
constraints form k different unordered column pairs, uniform without
replacement. The teacher and the schema writer do not receive k.
An exact migration preserves acceptance on **all** inputs.

[Student and SQLite check](unique.py) · [bounded test engine](unique.cpp)
· [Qwen generator](unique_menu.py) · [raw programs](unique-menu-9091.json)
· [exact counts](unique_law.py) · [public comparison](unique_screen.py)
· [checks](unique_check.py).

## What a test teaches

Set the first row to zero, the second to zero on S and one elsewhere.
An insertion fails iff S contains both endpoints of at least one true
pair. This holds for arbitrary rows with S their set of equal columns.
All table violations have a two-row witness. Two distinct schemas
disagree when S is exactly a pair in their symmetric difference.
Thus canonical pair-set equality is a complete check, linear in the
length of the sorted schemas. The grader never passes a witness or
the edge set to a deployed solver.

A successful insertion eliminates every tested pair. A failure gives
one positive clause, the disjunction of the tested pairs still possible.
Delete satisfied clauses, remove eliminated pairs, drop supersets and
mark every singleton as a key. Each operation preserves exactly the
consistent schemas. With unknown k this infers every forced bit.
All remaining edges set to present satisfy every residual clause.
Removing any **one** still does, since each residual clause has size
at least two. These witnesses respectively allow presence and absence.

To submit a schema, take the forced keys. Until all clauses are hit,
add a key hitting the most remaining clauses, breaking ties with the
trial tape. This always fits the transcript. A practice checker
therefore accepts every answer. Its optimism on a single attempt is
exactly 1 − pass@1. Correctness on the canonical checker remains a
separate metric. Random insert checks can also miss rare constraints.

## Information and output limits

Let E=choose(n,2). Fix the tape of the entire algorithm, independent
of the unknown schema. At most 2^t response words fit in t binary
requests, padding stopped paths. At most one schema per word can be
recovered exactly. Thus for a common algorithm across all k,

    Σ_k choose(E,k) pass@1(k) ≤ 2^t.

Average over independent tapes to retain the bound. For a single
k it holds even when the solver knows k. For r independent trials
on the same schema, the hit probability conditional on it is
1−(1−p)^r. Its second derivative is nonpositive, so the pooled
pass@r is at most 1−(1−pass@1)^r. Pooling calls into one adaptive
search changes the budget.

Sharpen the first two levels for a fixed k and t≥2. Let F(a) be
choose(E−choose(a,2),k), taking zero when there are too few pairs.
Exactly F(a) schemas allow an insertion with a equal columns.
For a second query with c equal columns sharing j with the first,
the number allowing both is

    J = choose(E−choose(a,2)−choose(c,2)+choose(j,2), k).

The union of forbidden pairs gives this count. In the first success
branch the child sizes are J and F(a)−J. After first failure they are
F(c)−J and choose(E,k)−F(a)−F(c)+J. Clip each size to 2^(t−2),
add within each branch and maximize separately over c and attainable
j ∈ [max(0,a+c−n),min(a,c)], then add and maximize over a. This
relaxes all subsequent tests to arbitrary binary partitions, so is an
upper bound, sharp for the relaxation. At n=5, k=5, t=8 it leaves
240/252 candidates recoverable even though the raw bit count allows
all 252. At n=11, k=6, t=22 the plain limit is already
4,194,304/28,989,675 < .145.

Condition instead on a realized transcript and tape. Adaptivity is
ignorable here. A schema producing those outcomes follows the same
path by induction. The prior is uniform inside each k, so each of
the V consistent k-schemas is equally likely. To count V, remove
negatives and keep the positive clauses. With no clauses, choose k
of the available pairs. Otherwise partition completions by their
first selected edge in a shortest residual clause. Include it, drop
hit clauses, exclude earlier edges, decrement k and recurse. Empty
residual clauses have no possible first edge. These disjoint cases
exhaust the possibilities. The submitted consistent answer has
conditional success 1/V if it contains k edges, zero otherwise.
Any decoder told k **after** the tests can attain 1/V by choosing
a consistent k-set. This ceiling excludes changes to the tests and
assumes unlimited decoding work. Use it only as a diagnosis.

## Public design, fixed before 9092 and 9093

A query score sees the surviving edges, unresolved clauses, certified
keys and remaining budget. Each step offers 16 choices. First a random
open pair, then a random pair from a smallest clause when available.
The other 14 use randomized column sets of sizes three to n−1.
Reject known outcomes up to six times then fall back to an open pair.
Stop if no edges remain open. No scoring rule sees the secret, previous
teachers' scores, client cases or hidden labels. A new student sees
only actual insertions and binary responses. The policy may carry
information through which insertions it selects.

Balance estimates the probability P of a successful insert as

    (1−rate)^(tested open pairs outside all clauses)
          × product over residual clauses of (1−fraction tested).

This assumes independent, uniform single witnesses, a **heuristic**
when clauses overlap or have several true pairs. Maximize 4P(1−P)
with rate .1. Also tune the rate over .03, .05–.09, .11, .12, .14,
.16, .20. The default .1 competes separately. Qwen3-4B-Instruct-2507
4-bit wrote two panels of 32 programs at 448+17 logical tokens each.
Each program adds four signed measurement × context products to 10
times Balance. Same menu and cache policy once per role. Only source
programs compete here. Save the second panel for new learners.

Development key 9092 uses 32 schemas per k=3–6, n=10, t=20, 16
independent offer tapes each. Select the rate and the source program
with highest pooled @1 within each class, first on ties. Compare
both and Balance on key 9093, 1,024 new schemas per k, n=11, t=22.
Compute pass@1/4/16 with 1−choose(16−hits,r)/choose(16,r) per
schema, D* the largest k reaching .5 on pooled @1. Same test budgets
for deployed policies. Report development separately. No recursive
gain claim from this static comparison.

A smoke check on 9090 explored rates and budgets, including the chosen
ones. For example Balance at 11 columns and 20 tests solved 69.63%
of 2,048 four-key cases and 10.99% with five keys. At 22 queries with
five keys its @1 was 39.40% and the post-test decoder ceiling 47.48%.
The following are prospective interpolation checks, not a novel task
or measurement of OOD improvement.

* Balance @1 above .89 at four, in (.30,.48) at five, below .10 at six.
* On the **first** trajectory of each schema, average the two exact
  conditional predictions. At five keys expect a decoder gain above
  .03, with ceiling below .55 for Balance. For each deployed policy
  at each k require absolute predicted vs actual first-trajectory
  success error below .06. Given the sampled transcripts and tapes
  the hidden schemas are independent within one policy and k.
  The two-sided bounded-mean tail bound and a union over 12 cells
  give probability ≤24 exp(−2·1024·.06²)<.016 for any such miss,
  conditional on independent development, under ideal sampling.
* The fixed selected Qwen program fails to beat Balance by two
  points on both pooled @1 and @4 simultaneously.

Use `python -m research.llm_rsi.phase3.unique_screen` and
`python -m research.llm_rsi.phase3.unique_check`. No sealed access.
