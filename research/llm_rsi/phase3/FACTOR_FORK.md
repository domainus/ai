# 46D · Ask what remains after forcing a choice

Public diagnostic. No training on a hidden score. See the
[compiler problem](FACTORS.md). This establishes a stronger fixed
control and a way to assess the lessons it can produce.

## How to check advice

Write $R$ for the requested rows that remain, $\tau(R)$ for the
fewest new pair additions, and $R-p$ for deletion of every row
using pair $p$. Requiring $p$ first costs $1+\tau(R-p)$, even
if one output could use several of our additions. Write
$d_R(p)=\tau(R)-\tau(R-p)$. Deletion cannot increase cost and
we can add $p$ back for one, so this is a bit. Every row contains
at least one pair with bit one. A program's excess pair count
is the sum of $1-d_R(p)$ along its path, by telescoping. No
approximation by a union of two particular solutions is needed.

The [small checker](factor_exact.cpp) branches on a row and
discards singleton options if it can take another pair in that
row. Replace a singleton by that pair in any optimal cover.
If all three are singletons, any one works. Forced *first*
choices precede those reductions. A packing of rows with
pairwise disjoint option sets gives a lower bound in each
subtree. Every output witness goes through formal evaluation.
Check all 1,023 nonempty five-input jobs and every forced choice
against brute force. Also compare with 224 integer programs
on five to eleven inputs, including three forced choices per job.

For example, let the three teacher completions cost the true
forced costs plus nonnegative errors. On a row with at least one
bad option, let $a,b$ be the smallest errors on good and bad
options respectively. A teacher choosing the shortest completion
errs with probability zero if $a<b+1$, one if $a>b+1$, and
the fraction of minimizing bad options among **all** minimizers
at equality, assuming uniform ties. Common errors can cancel.
The [test](factor_fork.py) also checks the *set* of minimizers.
It counts a wrong tie as a set error even if making a random
choice from the tie would sometimes work.

### Two identities for a recursive teacher

For any pairs $p,q$, including inactive ones, double deletion gives

$$
 d_R(p)-d_R(q)=d_{R-q}(p)-d_{R-p}(q).
$$

Knowing smaller bits suffices. On **any** incident row, $p$ is
good iff every competitor $q$ has $d_{R-q}(p)\ge d_{R-p}(q)$.
One may instead test for a joint completion. Start at $R-p$.
For each deleted row, choose an alternative (never $p$) having
bit one in the current residual and remove what it covers.
Ignore rows already hit. A sequence that finishes exists iff
$d_R(p)=0$. Indeed the selected pairs extend to a minimum
cover of $R-p$ by telescoping and also cover $R$. Conversely
when $d_R(p)=0$ take an optimum of $R$. It cannot contain $p$,
and all prefixes of any reordering must cost zero extra on
$R-p$. Individually possible alternatives need not coexist.
Both recursions can cost far more than direct optimization.

## A fixed probabilistic control

Give each subset of all pairs weight $\exp(-\beta\,|S|)$ if
it covers the rows, zero otherwise. A pair's limiting negative
log inclusion probability divided by $\beta$ tends to its
forced excess $1-d_R(p)$ by taking the leading term of the
two finite sums. Exact inclusion probabilities also satisfy a
comparison identity. Writing $\mu_R(p)$ for inclusion, conditioning
a free pair to be in the cover removes all its rows, so

$$
 \mu_R(p)\mu_{R-p}(q)=\mu_R(q)\mu_{R-q}(p),\qquad p\ne q .
$$

On an acyclic row–pair incidence graph, remove one row. Its
three alternatives live in separate components. If the two
others have log odds $u,v$ without the row, the row multiplies
the odds for our pair by the inverse probability that at least
one of those two is present. Its log message is

$$
 h(u,v)=\log(1+1/(e^u+e^v+e^{u+v})).
$$

The outgoing log odds of a pair are its prior $-\beta$ plus
the incoming messages except the one from the queried row.
This is ordinary sum-product belief propagation (BP). On a forest
undamped synchronous updates need at most the number of rows to
give exact pair marginals by induction from the leaves. The
[test](../../../tests/test_rsi_phase3_factor_bp.py) enumerates
all covers on small trees. On our cyclic jobs the independence
step can fail. There is no general exactness or convergence claim.

[Implementation](factor_bp.cpp) uses $\beta=6$, messages
initialized at 1.5, keeping 60% of the old message on each
synchronous update. Run eight updates before the first free
decision, then one per free decision. Drop messages of served
rows, retain the rest. Choose by a softmax of five times the
sum of incoming messages, with the original free-choice
Gumbels and singleton rule. Also test three later updates,
no later updates, and one initial update. Changing this rule
was human algorithm design. It is **not** an autonomous gain.

## Public test plan

Development used key 9251 and the retired 9250 budgets.
We tried a kernel fit on exact labels, explored recursive bit
tests and compared 12 BP settings on the first five jobs per
width. The chosen BP reached 85.98% @1 on all 144 retired jobs.
That prompted a fresh public comparison. Forecast BP clears
the better of two deployments of each of the 46C Scarce and
Blend Early policies by at least 15 points at one attempt on 9253.
Expect mean forced excess on 9252 lower than both, even though
one need not improve the other.

* 9252. One random row per job on 1,024 independent public jobs
  at widths 8–10, density 1.2. Force each of three actions,
  then run four completions with the same random keys across
  choices. Compare first, shortest and average advice with
  exact forced costs. No choice is allowed to beat the optimum.
* 9253. 24 new jobs per width on the 46A ladder. Same verified
  96-attempt hand budgets, 16 tries and symbolic checks.
  Carry six previous policies unchanged. Add two extra-work
  controls giving Scarce and Blend Early two independent programs
  per attempt and taking the shorter, verifying all of them.
  Timing includes this verification and another replay of the
  retained program. This doubles their logical deployments.
  Separate message work and actual elapsed time, no FLOP equality.
* Reproduce with `python -m research.llm_rsi.phase3.factor_fork_trial`
  on an unused output path. Reuse only the public 9250 policy and
  budget file. No seal, no seed replication, no promotion.
