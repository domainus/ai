# 52F · Which lessons can a better solver change?

[52E](ORDER_RESULT.md) · [enumeration](order_tree.cpp) ·
[law](order_tree.py) · [pupils](order_audit.py) ·
[evidence](order-audit-9354.json)

**Finding.** On the same assignments, fully solving every solvable
three-edit branch raises demonstrations from 1,006 to 1,317. Its pupil
scores 69.22% @1. The cheapest single-edit teacher gives 66.70%.
Averaging over random continuations gives 70.61%. Better completions
do not identify better lessons. This is a post-hoc public diagnostic.

## 1. Exact variation and the initial update

Fix the failed starts, the two assigned root edits, the tape of the
scheduler, the alarm and the three-edit cap. Enumerate both remaining
choices. A leaf costs 1, 2, 3 for a success at that edit and 4 for a
miss. For a missing second question skip the assignment. Let $C,D$
be the sets of possible leaf costs for one pair.

**Proposition.** The admissible signs $Y$ of a paired lesson are exactly

* $+1$ if $\min C<\max D$,
* $-1$ if $\min D<\max C$,
* $0$ if $C\cap D\ne\emptyset$.

Here +1 prefers the first edit and zero discards the comparison.
Necessity is immediate. A controller allowed to remember which job
and branch it is on can independently choose a path to either
extreme or a shared cost. This proves sufficiency, even jointly over
all assignments. It is an **outer bound** on a common summary policy.
In particular it permits a malicious controller to hide an available
shorter path. Always choosing the shortest path is only one point.

**Sharp directional bound.** For a logit difference $s_i$ between
assigned questions let $d_i=\nabla s_i$ at the fresh initialization.
All $s_i=0$ there. Twice the negative gradient of mean logistic loss
on a nonempty book is therefore
$\sum_i y_i d_i / \sum_i |y_i|$. For any fixed vector $v$, price an
assignment by its best allowable signed dot product with $v$.
Include all mandatory nonzero assignments. To get exactly $m$ lessons
add the largest remaining prices among assignments that allow either
abstention or comparison. Divide their sum, including the mandatory
prices, by $m$. No other set of the same size has a larger projection,
and the path construction attains each bound. Negate $v$ for the
opposite endpoint. This handles mandatory negative prices and the
changing denominator. It says nothing about the optimum after Adam.

For a fixed score table and ideal independent Gumbels the branch law
is a four-vector. Back up each internal node by a softmax-weighted
average. The outer product of the two branch laws gives the three
probabilities by summing above, below and on the diagonal. A singleton
contributes zero. For $\mu_i=P_i(+)-P_i(-)$ and $e_i=1-P_i(0)$
on paired rows, the mean **sum** of gradients up to the same factor
is $d^\top\mu$, with squared RMS fluctuation
$\sum_i(e_i-\mu_i^2)\|d_i\|^2$ under independent assignments.
The gradient of the expected retained measure divides by $\sum e_i$.
It differs in general from the mean of normalized finite books.

The calculation uses the actual Qwen initial features. For each
context the derivative at $B=0$ vanishes on the first LoRA factor.
On the second factor it is the outer product of the projected input
times the initial factor and the derivative of the normalized vocabulary
contrast. Take the product of the two Gram matrices entry by entry
and difference both axes by assigned question. This avoids allocating
one parameter vector per pair. The bound is exact given the inputs.
The reported values use floating point.

## 2. What the 1,024 assignments allow

The 1,870 root edits have 4,656 immediate children and 17,416 last
edits. Independent replay validated all 3,321 winning leaves including
their installed orders. All recorded costs for all 12 handoff teachers
occur in this tree. Each recorded ordered book reconstructed exactly.
The support field packs reachable costs 1–4 by job then branch,
most significant bit first.

| Possible outcomes | Assignments | Identical summaries |
|---|---:|---:|
| Missing second branch | 178 | 0 |
| Always tie | 355 | 24 |
| Always prefer the same side | 233 | 10 |
| Tie or prefer a particular side | 112 | 2 |
| Either side, no tie | 2 | 1 |
| Either side or tie | 144 | 7 |

Thus 258 assignments can change label, including 146 that can
completely reverse. Only 138 can reverse with distinct summaries.
The extremal book sizes are 235 and 491. Project the initial update
onto that of the uniform continuation, giving the latter unit value
using the expected retained measure. Arbitrary controllers can reach
−1.897 and +3.682 at 383 and 358 lessons. The observed plateau cannot
be deduced from the edit cap alone.

The expected initial gradient directions under G0 and G6 have cosine
.658. Comparing G6 against the solver trained with a fixed uniform
teacher instead gives .999907, and versus the early freeze .999981.
In units of the G0 expected gradient sum, the changes from these two
trained controls are .0239 and .0077. The random RMS fluctuation of
a single G6 book's sum is .342. This last number describes a marginal
draw. Pairing random tapes reduces contrast variance.

## 3. Fresh pupils and independent objections

Reuse 9353–54 with the same initialization and 16 Adam steps.
Advance and Prior here supply **fixed continuations themselves**.
The averaged rows weight each possible signed comparison by its exact
probability at every Adam step. Their columns count expected wins
and comparisons, rounded. The shortest row keeps the earlier of the
two optimal bounded completions. These are expensive diagnostics.
Enumeration took 3.30 s including root sampling. A single G6 book
used .33 s of native calls in 52E.

| Teacher | Wins | Comparisons | @1 | @4 | @16 |
|---|---:|---:|---:|---:|---:|
| First edit only | 538 | 187 | 66.70 | 77.34 | 84.06 |
| Shortest | 1,317 | 369 | 69.22 | 79.79 | 86.25 |
| Fixed Advance | 1,020 | 343 | 70.08 | 79.93 | 84.38 |
| Fixed Prior | 1,055 | 360 | 69.88 | 80.31 | 85.31 |
| Averaged G0 | 1,015 | 353 | 70.61 | 81.31 | 86.56 |
| Averaged G6 | 1,076 | 368 | 68.98 | 80.51 | 85.94 |
| Averaged uniform-trained | 1,078 | 369 | 68.98 | 80.45 | 85.63 |
| Averaged early freeze | 1,074 | 368 | 68.96 | 80.48 | 85.63 |

D* was 20/22/22 for one edit and 22/22/22 for every other row.
All 28,335 deployment wins passed replay. These comparisons add no
independent training seeds. Ideal Gumbel probabilities ignore the
finite resolution and shared deterministic implementation of the RNG.

**Astra's counterexample**, now a regression test. Take the open
5 by 5 top left of the board with stride eight, robot cell 16 and
one-push tracks (26,25), (2,1), (9,17), (24,16), (34,35), (18,26).
Tape zero gives a choice between $3<0$ and $4<0$. Both have summary
634. Exactly four of the 720 schedules are valid. All require
$4<0<3$. Only $4<0$ then $4<2$ wins in three edits. A score table
cannot prefer the correct root even after seeing a proof. The paired
gradient is zero.

**Gemini's objection** is broader. The teacher discards the later
edits that generated its evidence. Also, a fixed search can try
siblings without replacement and reject contradictions before
spending a replay. The 9349 check deliberately requires that every
candidate installed on that sample. This is no general guarantee.
The 52E search treats a contradictory install as a miss. Compare
with pruned breadth-first search in any extension. Neither review
found a counterexample to the two order-clause bounds. Their scope
is language description, not the cost of finding one witness.

No change to 52E, no claim about an unconstrained teacher, no promotion.
