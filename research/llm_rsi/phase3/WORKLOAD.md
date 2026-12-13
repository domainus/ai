# 34B · The current teacher can be essential even when the algorithm is fixed

[Calibration](workload.py) · [integer recursion](workload_exact.py) ·
[closed example](workload_roll.py) · [exact values and SQL checks](workload-public-9011.json).
Public headroom diagnostic. No model fit or private exam.

**Decision.** Even six strict improvements on all three retry metrics,
six increases in maximum solved difficulty and repeated successful
teacher interventions can come from a fixed search algorithm. Test
whether the procedure that *makes new revisions* transfers when the
solver and its current planning rule are both supplied from outside.

## What one more calibration request can buy

Before deployment, prepare a library of SQL input databases. Requests
to individual streams return one bit. A library then returns one
database per stream. Each advertised report requires all its streams
to pass. We score the fraction of reports that fire, counting repeated
templates with multiplicity. A request costs one unit regardless of
the number of rows. Calibration responses are reusable across reports.

For each stream in [34A](REPORTING.md) fix its greedy writer. Let m[t]
count latent source pairs for which the first good multiset has index
t, starting at zero. Let M[t] be the tail sum. On t consecutive misses,
the chance the next word works is p = m[t]/M[t]. On success store
the word permanently. At deployment each unresolved stream returns
its next candidate, including the case p = 1. Conditional independence
holds even on an adaptive history. With the planner's coins fixed, the
history restricts each independent latent condition separately and
places no further restrictions. We assume the simulator seed is
unavailable to the writer. This is a model-based bound.

A report's conditional success is the product of its p values, setting
certified values to one. On probing i the expected change in its p is

    p[i] + (1 − p[i]) p_next[i] − p[i] = m_i[t+1]/M_i[t].

For p = 1 set the gain to zero. Multiply by the sum, over incident
reports, of the products excluding i. This gives the exact immediate
expected gain in the number solved. Use this as G0.

### A sharp finite horizon for continued improvement

At history s with b requests, let V_g(s) be the expected final count
using planner G_g. A revision chooses the first request maximizing the
conditional expectation of V_g at the next state. It installs this
choice **everywhere**. The revised planner calls its own new decisions
later. For every state,

    V_{g+1}(s) ≥ max_i E[V_g(s' | i)] ≥ V_g(s).

For the first inequality use induction on b. At zero all versions have
the same terminal value, and applying the new action followed by the
new continuation can only help. For the second inequality the old
action is available. G0 is exact for b = 1. Thus G_g is optimal for
b ≤ g + 1 by substituting optimal child values. The comparison allows
all adaptive schedules with the fixed writer and deployment rule.

The [exact solver](workload_exact.py) multiplies values by the product
of M over unresolved streams. At a leaf sum a product per report,
using m for members and M for nonmembers, both set to one for a known
success. The weighted numerator after choosing i is m_i[t] times the
success-child numerator plus the miss-child numerator. The success
child drops i's factor, and the miss child already contains M_i[t+1].
The denominator is common across choices. Keep the earliest maximizing
stream. The direct Bellman optimum maximizes the same integer expression
using optimal child values. No floating decisions.

### Small workload results

Eight public installations per row from keys 9011–12, eight equally
weighted templates each, six requests, k + 3 streams, k per template.
These are exact expectations conditional on each sampled manifest.
The run extended a preliminary four-installation check. The panel
sizes alter random-number consumption. They are not independent repeats.

| k | No queries | Largest degree | Immediate G0 | G1 | G2 | G3 | G4 | G5 = optimum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | .18926 | .71764 | .73710 | .73947 | .74002 | .74013 | .74017 | .74017 |
| 3 | .08225 | .50500 | .52270 | .52561 | .52738 | .52756 | .52765 | .52765 |
| 4 | .03442 | .28979 | .31187 | .31700 | .31783 | .31792 | .31802 | .31802 |
| 5 | .01545 | .15608 | .17754 | .17848 | .17885 | .17900 | .17900 | .17900 |

At k = 5, installation 4 (zero-based), G5 beat G4 by
1859840761665468 / 139102877680472309760 in probability.
So b − 1 is attained for b = 6. Across 405,187 distinct states
in 32 installations the algorithm enforced monotonicity and exact
attainment. The full table includes a redundant G6 as a consistency
check. Most of the available gain comes from just one update.
The direct optimum shares the transition generator but requires only
one maximization per state. We did not time the recurrences separately.
A second [rational implementation](workload_witness.py) tracks whole
posterior vectors and reproduces the [sharp example](workload-witness.json).
Its G2, G3 and G4 values at the root are exactly equal. Improvements
away from the root can matter later. Requiring strict improvement at
the root before retaining a revision would prevent this trajectory.

## An arbitrarily long, causally convincing false positive

Use a different latent law for this construction. In each of 2d fresh
streams the documented count, distinct count and sum of non-NULL
readings come from a base without NULL. An independent fair bit in
the SQL validator requires either zero NULLs or one. Testing the base
once identifies the correct form. An untested stream guesses a fresh
fair bit with each restart. There are d requests. A joint report of
weight W needs d streams. The d other reports use one distinct stream
each, of weight two apiece. The job weights define a client distribution.
Use integer W ≥ 3 and 1 ≤ d < W.

With r missing joint streams, assigning j requests to the joint job
in place of j singletons changes the expected weighted reward by

    F(r,j) = W (2^j − 1) / 2^r − j.

Each singleton gains one in expectation. Unqueried joint bits are
still fair after any transcript, so no adaptive strategy beats the
best fixed split. With r requests left and at least r singles free,
the successive increments W 2^(j−r) − 1 for j = 0,…,r−1 strictly
increase. The maximum occurs at an endpoint. F(r,r)>0 since
2^r > r+1 for r ≥ 2 and W ≥ r+1, with r = 1 checked directly.
**Always testing the entire joint report is optimal** for pass@1.

G0 spends one request at a time on immediate gain. Each revision
compares prefixes of length L (capped at remaining budget), scoring
each by finishing with the previous planner. Install the winning
prefix, then invoke the new planner on the next block. Ties favor
fewer joint tests. All splits in a block are considered. No program
search or model learning occurs.

**Exact threshold.** Let h be the greatest integer with 2^h < W.
With lengths L_1,…,L_g, set H_g = h + sum L_i. At any start with
r requests and r missing streams the new planner completes the joint
job iff r ≤ H_g. Otherwise it spends every request on singletons.

1. Maintain the stronger negative statement for any b ≤ r requests
   with r > H_g. This holds at G0 by immediate gain, including ties.
   The positive statement holds there because every next joint
   marginal is larger than the first.
2. Above the new threshold even spending the whole prefix on the
   joint job cannot reach the previous threshold. Every old
   continuation spends all remaining requests on singletons by
   induction. Each possible joint marginal inside the prefix is
   negative or zero. The tie rule thus spends none. Repeat at the
   next block until budget runs out.
3. At or below the new threshold with b = r, a full joint prefix
   leaves equal budget and distance within the previous threshold.
   The previous planner completes it. No other prefix can attain
   that strict endpoint optimum. Each new block then faces the same
   argument at smaller r.

For unit lengths this gives one rung per revision. Replacing the
teacher by **any older version** on the newly reachable rung after
G1 prevents the gain, even retaining the incumbent. The older
planner cannot reach that rung with one forced action. Yet a fixed
schedule prescribing the same thresholds reproduces every decision
on the diagonal. Allowing a prefix as long as the currently mastered
distance doubles the threshold per revision. For W = 17, lengths
4 then 8 reach 4 → 8 → 16. This trades off larger comparisons and
does not establish an advantage over a fixed schedule.

This construction also permits arbitrarily many strict retry gains.
Let W = 2^h + 1 for h ≥ 4 and take d uniformly from h through W−1.
For any crossing at d > h the change in the weighted numerator at
a tries is W (1 − 2^(−d))^a − 2d/2^a. At a = 1 it is positive
by the strict optimum above. For a = 4 or 16, the power is at least
1 − a/2^d ≥ .5 by repeated multiplication, and the subtracted term
is at most d/8. The other sizes are unchanged at that revision.
Only the algebra is unbounded. The SQLite checks use small d.

### Exact retry curves and forgetting

Use W = 17 and average uniformly over d = 4,…,10. Each restart sees
the same hidden bits and gets d new requests. With j joint requests,
retry success at a tries on the joint job is 1 − (1 − 2^(j−d))^a.
For a singleton it is one if queried and 1 − 2^(−a) otherwise.
The joint frontier is the largest d with joint pass@1 ≥ .5. Pooled
metrics use the client weights within each d. Using a pooled threshold
in place of the joint frontier would define a different ladder.

| Planner | Joint frontier | Overall @1 | @4 | @16 |
|---|---:|---:|---:|---:|
| G0 | 4 | .52171 | .55669 | .61069 |
| G1 | 5 | .58239 | .63261 | .66481 |
| G2 | 6 | .63527 | .70754 | .72990 |
| G3 | 7 | .68074 | .77943 | .79900 |
| G4 | 8 | .71942 | .84755 | .86813 |
| G5 | 9 | .75193 | .91181 | .93538 |
| G6 or fixed complete | 10 | .77890 | .97236 | .99999 |

At each crossing singleton pass@1 drops from 1 to .5. Every report
already had positive support. Even the pooled gains conceal
forgetting. The analytic counts were checked using a separate
full-state recurrence for small d, threshold sweeps, and 224 executed
SQLite campaigns checking both endpoint splits. The SQL check
verifies semantics, not the exact success probabilities by sampling.

Run `python -m research.llm_rsi.phase3.workload_measure` in a copy
without the output file. The [fixed controls](workload_fixed.py)
also support larger vectorized screens. An independent reviewer of
34A reproduced the prior and found all 48 documents covered in at most
seven requests per stream by fixed greedy. A second independent gpt-6.3-astra review checked the threshold and
older-teacher proofs, the stored integer values, frontier and retry
fractions, and the single positive G5 difference. It did not execute
the simulator. Its request for reproducible inputs prompted the
separate posterior check. The count and the fixed
seed are public. No bound applies to reading hidden draws from the
generator instead of using just the specified information.
