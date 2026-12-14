# 37D · How many guesses should one check certify?

A single public screen. Keep [the SQL task and frozen Qwen features](SCOPE.md).
The solver proposes **all** matches before the verifier acts. A learned
verifier gets a budget of transaction replies. It can choose the rows
and group them. Every selected row gets one singleton equality test
(two inserts with only that scope and code equal). The service returns
one bit saying whether **all** proposed constraints collide, flipped
independently with probability e. Only approved proposals become
examples. The learned verifier has no output channel at deployment.

The proposition is causal. Later verifiers should produce better future
solvers at the same parent state, then do so again on an outside
proposer and zero-initialized pupil. Growth of the original solver
alone does not answer the question.

## A sharp price for disjoint tests

Condition on a fixed panel and all proposals. Write p_i for the probability
that proposal i is correct, conditional on this information. A plan has
exactly B nonempty disjoint groups of at most M rows, no feedback between
groups and no edits. The utility of an approved row is +1 if correct and
−c if false, zero on rejection, c≥0. A flipped approval may contain a
mixture. For one group of m rows write J for the chance all are right.
A wrong row receives credit only through a flip. A right row receives
credit through a flip on failure or a retained success. Hence

    E[wrong rows approved] = e Σ(1−p_i)
    E[correct rows approved] = (1−2e)m J + e Σp_i
    V = (1−2e)m J + e [m − (1+c) Σ(1−p_i)].

Assume 0≤e<1/2 and flips independent of truth. First consider independent
correctness, giving J=Πp_i. Second allow **every** joint law with those
marginals, chosen with knowledge of the plan. The exact worst J is
[1−Σ(1−p_i)]₊. Place consecutive failure arcs of lengths 1−p_i
around a unit circle under one uniform draw. Their union has measure
min(1,Σ(1−p_i)), attaining the union bound. The groups are disjoint,
so one can attain all their bounds at once. With only marginal intervals
use the lower endpoints, since V is nondecreasing in each p_i.

**In either case an optimal deterministic plan uses a sorted prefix,
cut into consecutive blocks of variable widths.** Exchange any selected
row for a higher unused one without loss. For two groups of fixed sizes
a,b the linear term is constant under repartition. Under independence
take u_i=log p_i (first suppose p_i>0), s the sum on the first group,
L the sum on both. The remaining objective up to scale is

    a exp(s) + b exp(L−s).

Under arbitrary dependence take u_i=p_i. It becomes

    a [s−a+1]₊ + b [L−s−b+1]₊.

Both are convex in s. The extrema of feasible s give the first group
either the largest or the smallest a entries. If an optimal split is
interior, both endpoints are optimal. Among optimal partitions maximize
the sum of squared group totals of u. An interior split contradicts
that choice by strict convexity of s²+(L−s)². Thus every pair is
ordered, with ties interchangeable. Sort tied blocks by group means
and break equal-row ties in original order. Zero p follows by continuity
over a finite set of plans.

For i rows skipped and r groups still due, set D(0,i)=0 and take

    D(r,i) = max_m {V(i+1 through i+m) + D(r−1,i+m)}

over valid widths, with empty maximum −∞. Dropping rows below the first
BM and scanning consecutive products and sums costs O(B²M²) work
after sorting. [Code](harvest_plan.py) chooses the shortest local
maximizer. The optimum concerns expected row credit. Correlation with
the learner's errors and the training value of a correct example can
reverse its downstream ranking.

## Private randomization changes this boundary

Suppose all n marginals equal p. The adversary knows the rule but
cannot see its fresh coins. For a uniform permutation with predetermined
disjoint groups, conditional on K correct rows the probability of a
clean group is C(K,m)/C(n,m). The numerator is discretely convex in K
by Pascal's identity. Its minimum expectation at mean np is the linear
interpolation at the adjacent integers. The matching adversary draws
that two-point K then places its successes uniformly. Now **every**
deterministic or randomized grouping with those widths attains exactly
that value against it. This proves the minimax value, also for random
widths chosen before feedback by optimizing the interpolated expression
over feasible width lists. For n=6, p=.5 and m=2, public deterministic
pairing guarantees zero intact groups. Secret pairing guarantees .2
per group. Heterogeneous known confidences are outside this last claim.

On any fixed panel, score wholly correct rows per anonymous random
group, giving (1−e) m C(K,m)/C(n,m). It ignores correct rows in a false
acceptance. The ratio for width m+1 against m is
(m+1)(K−m)/(m(n−m)) where defined. Widen exactly when
K>m(n+1)/(m+1), stop at equality. Equivalently clip ceil(K/(n+1−K))
to [1,M], provided n≥BM for disjoint groups. In particular iid
selection at a known common p has threshold p>m/(m+1), from the
ratio of (m+1)p^(m+1) to m p^m. Neither fact assumes score calibration.

## Public predictions and procedure

Development reused key 9111 and fold 4. We explored 128 and 192 bits,
widths 1–4, pooled label regression, group likelihood, base vs current
features, extra layers and difficulty discounts. A fixed contrast of
current and original scores was competitive. Keep it as Hedge. On
a separate 8,192-vendor development panel the clean learned **fixed
pairs** gave the following single-row accuracies. Use these as point
forecasts for **variable width** Live on *both* modes before running
keys 9124–26.

| Pool | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | .417 | .480 | .523 | .574 | .619 | .656 | .690 |
| Top half | .522 | .573 | .625 | .681 | .736 | .780 | .818 |

Use 8,192 new public vendors from folds 5–6, key (9125,width). Take
the top half by solver softmax confidence at inverse temperature 24.
Require maximum absolute error ≤.045 over all cells within mode,
whole-panel optimal anonymous width 1 at G0, 2 at G3, larger than G0
at G6, and top-half optimum 3 at G4, 4 at G6 and rising from G0.
Integrate over permutations exactly. These are prospective predictions
about the evolving solver on other entity-action combinations. The
width rule itself is an identity. The planner that actually teaches
uses heterogeneous scores and is graded separately.

### Updates

* Key 9124 gives six panels of 1,024 vendors from folds 0–3. Every arm
  can use the same 128 binary replies and at most 512 insert-pair tests
  per panel. Keep common flip coins by transaction number for group
  methods. Fit Strong (e=0) then Blind (.04). Use the direct 37C metric
  K + X sym(W) Xᵀ and 4 normalized .5-step gradient updates per visit
  on replay of all approved examples. Ignore approval noise in this
  student. Keep W=0 with no data. All variants use the same cache,
  no further Qwen calls. See [37C controls](TRANSACTION.md).
* Initial confidence is softmax(24 scores) at the proposed column.
  Fit a separate logistic model on *all* queried groups. Each row
  has six cues at each of four views (current, original, difference,
  raw 128-PC dot product). Use selected score, mean, standard deviation,
  margin over best alternative, fraction exceeding it, and selected
  softmax at scale 24. Standardize within the full panel before asking,
  clip to ±3 and add an intercept. For logits z the reply probability
  is e+(1−2e)Πσ(z). Maximize the corresponding log likelihood on
  historical pre-query features minus 25/2 times squared slopes,
  restarting at zero with coefficients in [−8,8]. The log product
  derivative is 1−σ(z). Proposals adapt and features drift. This is
  a fitted conditional model with no calibration guarantee.
* Yield uses those estimates in the independent planner with M=4,
  c=2. Live first discounts them by (1−pupil probability)^.25 at
  scale 12 to favor instructive examples. The discounted input is a
  heuristic, so the price theorem supplies no guarantee about its
  actual utility. Robust uses the worst-joint planner on these same
  proxies. Learn2 fixes width two and keeps the top 256. These three
  alternatives are diagnostics, with no post hoc substitution for Live.
* Fixed always proposes and ranks at G0. Active uses the current solver
  with the same initial confidence and discount. Max omits the discount.
  First freezes the verifier after one visit. Hedge takes Active on
  W=0, then uses σ(.5+.8(2M+P−P0−M0)) before discount, with current
  and original standardized margin M and confidence P. Hedge2 fixes
  width two. Single, Pair, Triple are Active at those fixed widths.
  All buys 32 four-bit labels with the noise-aware bit likelihood.
  Extra buys 128 with 512 replies, matching the maximum insert-pair
  count while exceeding the reply cap. Include Extra as a veto.
  Report actual row counts, fit time and steps. Equality concerns
  reply and test ceilings and solver schedule, not machine FLOPs.
* At G3, G5 and G6 substitute only the G0, G1 or previous verifier for
  one step on the same guesses and replay (G1 and previous coincide at
  G3). Separately freeze the All solver at G2. It proposes on three
  new 1,024-vendor panels from folds 5–6 under 9125. For each saved
  verifier including G0, a **new** student starting at W=0 gets only
  approved examples, four updates per panel. It never influences those
  guesses. Include Active (= G0 verifier), Max, Hedge, Hedge2, Single,
  Pair, Triple, All and Extra. The last two buy labels instead.
* Freeze all systems before scoring. Use fold 7, key 9126 as in 37C,
  192 vendors per rung, 16 paired draws. Exact assignment, @1/4/16,
  D* at 50% @1, greedy and internal acceptance gap. Require both raw
  and G0-scale results, direct and reset, in each noise condition.
  Require four gains ≥.002, no drop >.005 and ≥.005 net over last two
  on @1. End above the starting rung and +.02 on each pass rate.
  Beat every named control by .01/.01/0 respectively and tie or beat
  their greedy rates. Wrong accepted deployments ≤.05. Direct must
  beat the best swap by .005 at least twice and never lose >.005.
  These point gates are exploratory. Even success requires public
  replication and matched physical compute before any sealed exam.

Run `harvest_trial` then `harvest_check` as modules in
`research.llm_rsi.phase3` with the 37C environment. Tests use exhaustive
disjoint assignments, finite LPs over joint error laws, actual SQLite
and numerical gradient checks. One training draw. No sealed data.

## What the 37C review changes

Gemini 4 Neon High reviewed 286bfda7. It confirmed the Boolean reduction
for **fixed** cuts. Searching both cuts jointly can recover pair gains
missed by locking the two singleton optima. The bipartition also omits
pairs. Neither the rare joins nor the controls establish a global limit.
Tie changes can move an ignored partner and thus the position of a
noise coin. Direct and indirect methods used different feature norms
and effective logit steps. All spent on a different mix of folds, Metric
discarded book replies, and constant writers were not direct controls.
The linear likelihood can cancel at extreme confidence. No such abort
occurred. Keep the empirical failures and narrow the interpretation to
the implemented learners. This test holds the solver representation
and practice panels fixed across arms and uses log-space group products.
