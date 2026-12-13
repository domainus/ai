# 34A · A fixed writer suffices on isolated SQL contracts

[Raw model attempts](reporting-public-9001.json) · [SQLite service](reporting.py) ·
[prior](reporting_bound.py) · [recount](reporting_check.py).
One public headroom check, key 9001. All calculations and the fixed controls
are exploratory. No registration, deployment claim or private data.

Qwen3-4B-Instruct-2507 wrote 16 small databases for each of 48 SQL
aggregate contracts. Three conditions were stated in English. A fourth
was observable only through submission to the public simulator. Each
database is a multiset of one to six nullable readings in one stream.
The grammar also permits an empty submission, which fails. SQLite and a
separate integer implementation agreed on every submission and the tests
compare all 27,440 aggregate values on all 1,715 nonempty multisets.

| Writer | First success by request 1 | By 4 | By 16 |
|---|---:|---:|---:|
| Qwen alone | 2 | 2 | 2 |
| Nearest eligible multiset | 15 | 26 | 38 |
| Fixed maximum marginal coverage | 21 | 45 | 48 |

Only 13 of 768 raw outputs met the three stated requirements. Three
passed the service. Projecting each output to the nearest eligible
histogram under L1 distance, including padding, produced 311 distinct
within-contract examples with 250 passing submissions counting repeats.
The projection breaks ties by fewer rows then lexical order. The fixed
writer uses the known simulator law and zero model calls. The mean
first-request ceiling conditional on these documents was 43.72%.
A uniform eligible multiset would get 34.51% in expectation. These are
prefix success counts with the same request cap, not exchangeable
pass estimators or a total-compute match. The Qwen run took 157.86 s.

### Why the fixed writer is strong

Condition on an eligible document d. The generator draws a uniform
source multiset and an ordered list of four distinct aggregates. For
any non-null fourth condition h on an unused aggregate, write H(h)
for its set of satisfying multisets among the M eligible ones and
c(h) for its size. Keep only .15 M ≤ c(h) ≤ .60 M. Exactly 3! c(h)
source and aggregate-order pairs realize d and h. Hence the conditional
mass of h equals c(h) divided by the sum of these counts without the
common factorial. Earlier-document rejection depends only on d. It
preserves the conditional law. The same factorization across accepted
positions shows independence of the latent conditions given all documents.
Two distinct conditions can induce the same set. Keep both masses.

For input x sum the mass of every h with x in H(h). The best first
request takes the largest such sum p(d). Uniform submission averages
to sum c(h)^2 divided by M times sum c(h). For a report requiring all
of k independent groups, the exact optimum is the product of their
p(d), since its inputs can be chosen separately.

Until a first success on one report, the only possible transcript is
all failures. Fixing its coins turns any adaptive writer into a single
list on that path. Its probability of ever succeeding equals the mass
of the union of the success sets of this list. Taking the union bound
gives at most min(1, B times the first-request optimum) for B requests.
Averaging over coins changes neither bound. For greedy marginal coverage,
if the optimum list of length B ≥ 1 covers mass V and the greedy prefix
covers U, some member of that list adds at least (V − U)/B. Thus the
remaining gap contracts by at least a fraction 1/B at each step. Greedy
gets at least [1 − (1 − 1/B)^B] V. No independence between retries is
needed. The implementation uses exact counts for the one-group writer.

These statements concern first success on **one** report with terminal
binary feedback. A report that returns partial results, or the option
to learn from successes on related reports, changes the problem.
That is the next experiment. Transfer only the procedure for designing
such tests. Erase every per-service example, score and identifier.
Keep a strong fixed adaptive planner with the same reuse rights.

Recount with `python -m research.llm_rsi.phase3.reporting_check`.
Use [the MLX environment](CYCLE0.md) and module
`research.llm_rsi.phase3.reporting_probe` in a copy without the output
for the model run. The raw trace and weight digest are retained.
