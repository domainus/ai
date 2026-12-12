# Local arithmetic examiner

[Implementation](examiner.py) · [exhaustive small checks](../../../tests/test_rsi_phase2_examiner.py).
Only the local examiner handles the challenge key, solution counting
and grading. The training host receives the unlabeled task matrix
only after the freeze. A task is the target followed by up to eight
cards, with trailing zeros for unoccupied slots. All arithmetic
development and test fixtures in the repository use at most one
large card. Independent exam code has no import from the training
generator, public grader or policy.

## Density independent of the solver

With $n$ distinct cards a syntax-valid expression has $n$ leaves,
$n-1$ binary operators, and $2n-1$ postfix tokens. For a fixed
leaf order the sequence of push and reduce steps starts with a
push. Subsequent stack increments and decrements form a nonnegative
bridge of length $2(n-1)$ relative to height one. Put $m=n-1$.
There are $\binom{2m}{m}$ bridges without the nonnegativity
restriction. Reflect through the first visit to $-1$ to put the
bad paths in bijection with walks ending at 2 (invert at the first
visit to 1). The difference is
$\binom{2m}{m}-\binom{2m}{m+1}=\binom{2m}{m}/(m+1)$.
Multiply by $n!$ leaf orders and $4^m$ operator assignments.

For each nonempty card subset store a map from reachable positive
integer to (expression count, minimum depth). Singleton counts
are one with depth zero. Each expression on a larger set has a
unique root split. Visit each unordered bipartition once. For
child values $x,y$, multiply counts and add one to the greater
of their two minimum depths. The two operand orders contribute
twice each for addition and multiplication, once for a positive
difference if unequal, and once for an exact larger-to-smaller
quotient if unequal. For equal values both divisions are possible.
Even equal-valued subtrees use distinct cards. Sum multiplicities
of coincident values across operators and splits, keeping the
smallest depth. The two optimal subtrees can always be combined
because their card sets are disjoint. At the root only partners
$y$ making the target $T$ matter. For fixed $x$ these must be in

$$\{T-x,T/x,x-T,x+T,xT,x/T\}.$$

Candidate quotients may be floored in this filter because the
operator is checked exactly afterward. Thus the retained count
is exact by induction. Report the ratio to all syntax-valid
expressions and its negative base-10 logarithm. Uniform sampling
of syntax trees differs from both the generating process and
the language model. This is a problem descriptor, not a policy
success forecast.

## Two independent executions

The first implementation operates on a NumPy stack with a fixed
column for the top. It verifies multiplicities, legal reductions
and padding. For positive integer operands each legal operation
satisfies $1+v\le(1+x)(1+y)$. Hence any valid intermediate plus
one is bounded by the product of all leaf values plus one per
leaf, at most $101^8<2^{63}$ for eight cards. Invalid rows cannot
recover. The second implementation uses Python integers, a set of
used slots and a variable-length stack, checking references and
exact division as it reads. Both classify exact, below, above and
illegal separately. The two passes must match each individual label.
