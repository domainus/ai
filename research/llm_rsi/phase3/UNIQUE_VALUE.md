# 36F · A fixed planner can dominate recursive teaching

[Planner](unique_value.cpp) · [interface](unique_value.py) ·
[checks](../../../tests/test_rsi_phase3_unique_value.py) · [public trial](unique_planner.py).

## Exact continuation values in a relaxed school

Consider [36A's schema writer](UNIQUE.md) with one extra restriction.
When an unresolved group of pairs is known to contain a key, every
test must cover a nonempty proper subset of its candidates and no
other open pair until it isolates a key. Never query a known key. Stop
after t tests or when no pair remains open. Submit all confirmed keys
and one candidate from the unresolved group, if present. With no
pending group, test any positive number of open pairs. Relax SQL by
allowing **arbitrary subsets** of pairs as tests. Every outcome of a
permitted test is possible for some set of keys of unrestricted size.

Let x=(t,j,a,m) give remaining tests, confirmed keys, open pairs and
size of the pending group (zero if none). A test covers s pairs from
the group if present, otherwise s from the open set. One branch leaves
a open pairs and creates a pending group of s. The other leaves a−s
open pairs and a pending group of m−s if m>0, zero otherwise.
An isolated group of one always increments j, decrements a and clears
m immediately. Write x⁺ and x⁻ for these children with t reduced by
one. Any untested open pair may still be a key, including untested
parts of a group after finding a key inside it.

Give a win at k weight w_k, zero outside 3–6. For a fixed truth-blind
policy the [leaf identity](UNIQUE_ORBIT.md) makes its reward the sum
of these weights over all leaves. With the relation above, the maximum
weight of a subtree depends only on x. At a leaf it is w_{j+1[m>0]}.
Otherwise it equals

    V(x) = max_s {V(x⁺) + V(x⁻)}.

Indeed the condition on remaining bits is just one nonempty-group
constraint or none, and a bijection of open pairs taking one group
to another preserves all tests in the relaxation. Alternatively,
induct on t. Each s admits both indicated subproblems, and their best
continuations can be chosen independently. A premature stop could
force an earlier submitted set and has not been permitted. For any
actual nested SQL tree the difference from the relaxation equals

    Σ_internal [V(x) − V(x⁺) − V(x⁻)].

Each non-root value cancels with its negative occurrence at the
parent except at the leaves. Thus each term gives the cost of a
particular split measured against optimal relaxed continuations.
Some of this loss can be unavoidable for SQL.

## Why a transfer test can give the wrong impression

Start from the rule that halves a group (round down), otherwise tests
the smaller of seven and half the open pairs (round up). Evaluate it
by the same recursion without maximizing. At each visit give a fresh
learner only its predecessor's continuation values. In every state
take the s maximizing their two-child sum and recompute the new
learner's values. Keep old choices on ties. This is simultaneous
policy improvement. Resetting the learner does not remove the gain.

Let V_g be the result of visit g and T the maximization operator.
Induct on remaining depth. Since each selected pair of children has
sum at least the old parent's value under V_g, improving the children
gives V_{g+1} ≥ T V_g ≥ V_g. Moreover V_g = V on all states of depth
at most g, by the same induction starting at the leaf values.
This concerns the **relaxed** problem. Counting each candidate child
sum as one operation, the fixed backward planner already gives V in
one sweep of the actions. Each improvement visit enumerates that
many actions again and also evaluates the new fixed policy.
The example can produce genuine downstream gains from swapping the
teacher even though one static algorithm suffices.

Development with 9103 examined positive prices, including ties,
and the relaxed trace. At 11 columns, choose prices (3315,255,25,3)
on k=3–6. Each rung then has mass 86,969,025. Dividing by four
times that gives pooled @1. The root ceiling for nested tests is
250950725/347876100 = .72138… . The six improvements are a known
example, not a prospective forecast. The executable fits int64
since every subtree has at most 2^24 leaves and each price ≤10^9.

## A simultaneous obstruction that need not assume nesting

Consider a common policy with an unbiased independent tape each attempt,
no k or side information and a hard cap of 22 binary responses. Let
p_j be its conditional success at rung j, averaged over that uniform
rung, and M_j the rung sizes. If pooled @1 is at least b, then
p₅ ≥ 4b−p₃−p₄−p₆. Insert this into the [counting bound](UNIQUE_CAPACITY.md).
Since M₃,M₄<M₅ and p₃,p₄≤1, this implies

    p₆ ≤ y = [2^22 − M₃ − M₄ − (4b−2)M₅]/(M₆−M₅).
    pooled @16 ≤ 1 − (1−y)^16 / 4           when 0 ≤ y ≤ 1.

The latter uses concavity on rung six and allows perfection elsewhere.
This applies to learned policies and non-nested probes too. For b=.695,
y<.04366 and the pooled @16 limit is below .87760.
If two legal fixed controls separately clear these thresholds, beating
the best control on every metric is impossible in this population.
The conclusion does not require one solver to reach both thresholds.
It says nothing about comparison to a single fixed competitor, about
variable response budgets, or about nonuniform structured priors.

**Public prediction, key 9104.** Apply the one-sweep values in real
SQL geometry. Enumerate subsets of endpoints of open pairs, restricted
to the pending group when present. Its endpoints cannot induce other
open pairs because each group came from a clique and the open set only
shrinks while it lasts. Choose the legal test maximizing the relaxed
continuation sum. Prefer the most balanced size split on a group,
otherwise closest to min(7,a/2). Break remaining ties by one fresh
fixed tape. Calculate the population under independent column renaming
by [36E census](UNIQUE_ORBIT.md). Require @1 above .695, within .02
of the nested ceiling and the universal tail cap at b=.695 below the
exact 36E Review result. Report all retry and rung values. This is
a fixed comparator. There is no claim of improving the system until
we can beat fixed comparators after charging for learning.
