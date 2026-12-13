# Cycle 7B · can switching inside a proof clear the whole-policy limit?

A public diagnostic on the frozen [6301 menu](BRANCH_RESULT.md). No new
model requests, training run, secret or claim of matched performance.
Record these predictions before evaluating any new prefix or mixed fit
on this panel.

Let B contain the two fixed policies G0 and Expert. Using the exact
normalization, key and action menu from 7A, define V₀(x) as the least
uncapped proof cost using one member of B from state x. At a closed
node all values are zero. At an open node take

    V_{j+1}(x) = 1 + min_m [ V_j(edge(x,m)) + V_j(merge(x,m)) ].

The choice at each child is independent. By induction this minimum
is attained among policies choosing a separate move at each occurrence
in the first j+1 levels and then a separate fixed solver for each
remaining subtree. A policy with one fewer flexible level is feasible
by following its chosen fixed solver one more step. Thus values can
only decrease. At a node of height h (maximum possible remaining
splits along a path), V_h is the optimum for the whole menu.

**Safe improvement if the costs are available.** A policy choosing
the minimizing move for V_{j+1} at *every* state has actual cost
at most V_{j+1}. By induction on height its child costs are bounded
by V_{j+1}, hence by V_j, yielding the claim. This upper bound alone
does not order the policies obtained by replanning at two consecutive
depths. It is also not a bound on the work spent finding the moves.

For a cap b, costs above b are interchangeable with b+1 in the
minimum of nonnegative sums clipped at b+1. [The search](prefix.cpp)
starts with incumbent b+1. To improve a current best L it may spend
at most L−2 on children together. It asks first for a left proof at
that cap and then a right proof with the exact remainder. It needs
no second copy of duplicate moves. The depth-zero case tries both
fixed completions. [The diagnostic](prefix.py) skips already solved
starts and replays every new success independently, once per distinct
graph and proof. It reports *additional* expansions and counts a prefix
menu construction once even when several choices are explored.

Measure exact reachability within 24 returned splits at depths 0, 1,
and 2. Separately spend 33 and 48 on the fixed heuristic, extracting
both from a single pass. As a teacher intervention, refit a fresh
student on the 56 archived reset tasks, replacing G0 labels by G6
only on rungs 2–4, or only on 5–8, then test on the same panel. Do
not change grading, proof checking or the original decision.

1. Depth 1 exceeds 1,173 successes and depth 2 exceeds 1,344.
2. At 48 splits the fixed heuristic beats depth 2 at pass@1.
3. In Strong, replacing just the hard labels recovers at least half
   of the 44-hit student gain. In Short, switching easy labels changes
   more hits in absolute value than switching hard labels.

The first forecast compares a hindsight policy class to observed hit
counts. None of these choices may be deployed for free. If the first
two levels are insufficient, test how to discover scalable rules for
decomposing a graph, before considering a more elaborate selector.
