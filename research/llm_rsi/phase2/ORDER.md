# How much correct program mass requires a change of token order?

**Supplementary diagnostic for Trial 1.** This was specified during
training, before the only held-out exam. It has no role in selection,
Holm tests or promotion. It uses only already graded programs and
their archived logits. [Algorithm](order.py) · [checks](../../../tests/test_rsi_phase2_order.py).

## Estimand

Fix a prompt. A positive temperature, even one chosen separately at
every prefix, cannot reverse a strict logit comparison. Allow the
larger class of all policies that satisfy

$$z^0_i(u)>z^0_j(u)\quad\Longrightarrow\quad r(i\mid u)\ge r(j\mid u)$$

for every pair of legal actions at prefix $u$. Equal base logits
are unconstrained. The policy can put zero on any lower tail.
It may even use the truth table when choosing the probabilities.
It must generate one raw program with the same syntax. Search with
selection lies outside this reference class.

Let $S$ be the **distinct correct** programs among the 128 raw draws
from a checkpoint. For each $y\in S$, let $q_y$ be its probability
under the ideal real softmax of the recorded checkpoint logits at
temperature one. Define

$$D_S(q)=\min_r\sum_{y\in S}(q_y-r_y)_+
       =\sum_{y\in S} q_y-\max_r\sum_{y\in S}\min(q_y,r_y).$$

Here $r_y$ is probability mass on a whole program. Equivalently
assign nonnegative flows to the prefix tree, add child flows to get
parent flows, impose the same order on outgoing **flows**, and give
the root mass one. Normalize at nodes with positive flow and use
uniform probabilities at zero-flow nodes. This proves equivalence,
compactness and attainment. Subtrees disjoint from $S$ can absorb
arbitrary flow with reward zero, so their logits need never be read.

$D_S$ lower bounds the deficit on all correct programs for **every**
compatible policy. It also lower bounds the total variation distance
from the checkpoint to that class. If $D_S>0$, no member can match
or exceed every recorded correct program's probability. An increase in
only one program's mass may suffice. The base can still give **more**
mass to other correct programs and can have higher total pass@k.
$D_S=0$ says nothing about unobserved programs. This is an exact
constraint on probability allocation, with no claim of support creation
in a softmax with the same finite logits and grammar.

## A sharp construction

At a leaf the largest match from incoming budget $x$ is $\min(x,q_y)$.
A missing child has value identically zero. By induction the child
value curves $V_i(x)$ are continuous, piecewise linear, nondecreasing,
concave and eventually constant. At a node, let $s_i(u)$ be the
right slope of child $i$ at mass $u$. Each is a decreasing step
function in the weak sense. For any legal vector of child masses $x_i$,

$$\sum_i V_i(x_i)=\int_0^\infty \sum_{i\in T(u)}s_i(u)\,du,\qquad
  \sum_i x_i=\int_0^\infty |T(u)|\,du,$$

where $T(u)=\{i:x_i>u\}$ is an upper set of the base order. In
particular it contains every action strictly preferred to any
included action. These sets shrink with height $u$.

On a height interval of length $l$ with fixed slopes, sort by
decreasing base logit and break ties by decreasing slope.
The best upper set of each size $j$ is a prefix. Form the points
$(j,\sum_{i\le j}s_i)$ including $(0,0)$. Take their upper concave
hull. Numerically this means pooling adjacent blocks whenever a
left average is at most a right average. Each pooling replaces two
edges by a chord above their common vertex. It keeps all previous
points weakly underneath and leaves only original points at the
vertices. At termination the chain is concave. Any concave majorant
must lie above its vertex chords, which proves minimality.

A block of $k$ slopes averaging $a$ contributes a price $a$ over
budget length $kl$. Combine blocks across intervals by decreasing
price. Add widths at equal prices and drop the final zero-price tail.
The resulting curve $V$ bounds achievable reward from above. Indeed
at height $u$ the reward at any set size is bounded by the hull, and
moving any available budget from a lower price to a higher one only
improves this relaxed bound.

**The relaxation is tight.** For price $\lambda>0$, at each height
maximize $\sum_{i\in T}(s_i(u)-\lambda)$ over upper sets. Unions
and intersections of upper sets remain upper. The objective is
additive, so maximizers are closed under both operations. The
largest and smallest maximizers are unique. They realize the two
endpoints of any supporting hull face at slope $\lambda$.

For $u<v$ take maximizers $A$ at $u$ and $B$ at $v$. Writing $f_u$
for the objective at $u$, we have

$$0\ge f_u(A\cup B)-f_u(A)
=\sum_{i\in B\setminus A}(s_i(u)-\lambda)
\ge f_v(B)-f_v(A\cap B)\ge0.$$

Thus $A\cup B$ and $A\cap B$ also maximize at the respective
heights. Choosing both largest maximizers forces $B\subseteq A$.
Choosing both smallest does too. Hence each endpoint of a global
price segment is feasible. Integrate these nested upper sets to
obtain the child masses. For intermediate budgets use a convex
combination of the endpoint flows. Feasibility is linear and
child rewards are concave, so this attains at least the interpolated
reward and the upper bound gives equality. At saturation excess
budget can be distributed equally among all children. This proves
the induction and the formula $D_S(q)=\sum_y q_y - V_{\rm root}(1)$.

An independent check needs only one scalar per node. Let $c_i$ be
the least incoming budget saturating child $i$. For each action $i$
the least compatible offer is

$$b_i=\max\bigl(\{c_i\}\cup\{c_j:z^0_i>z^0_j\}\bigr).$$

The inequalities force this lower bound and the vector itself
satisfies them by transitivity. Thus the node's saturation cost is
$\sum_i b_i$. At the root this cost exceeds one exactly when the
deficit is positive. Many programs can jointly exceed
the budget even if each alone is affordable. Take three actions
high, middle, low with requirements 0, .45, .20. Each alone is affordable, yet
the joint minimum is 1.10 and the best match is .60. The deficit
is .05.

## Integer certificate

Treat archived FP32 logits as exact dyadic numbers. At each prefix
subtract each legal logit from the maximum, giving $x\ge0$. Use
units $U=2^{80}$. For $x\ge80$, $0<e^{-x}\le 1/U$ since $e>2$.
For $0\le x<80$, the alternating Taylor series for $e^{-x/256}$
has decreasing terms. The partial sums through degrees 19 and
18 enclose the result. Round outward to the integer grid and
square eight times with outward rounding. For a chosen action divide
the lower weight by the sum of upper weights for a lower transition
probability, and conversely for an upper bound. Multiply prefix
masses and round outward after every step. A maximum weight is
exactly one, so lower denominators stay positive. Duplicate prefixes
must have consistent legal logits in each model. Do not count a
program twice.

The procedure gives integer leaf brackets $L_y\le U q_y\le H_y$.
Use $L$ directly as the mass demands with root budget $U$. All
interval lengths stay integral by construction. The prices are
exact rationals. Monotonicity and the unit Lipschitz property of
positive part, applied also to the optimizer at $L$, give

$$D_S(L)/U \le D_S(q) \le
     (D_S(L)+\sum_y(H_y-L_y))/U.$$

A strict positive lower bound is an executable witness. An interval
touching zero is inconclusive unless the upper-demand saturation
cost is at most $U$, which certifies zero. This argument concerns
the real softmax of the saved logits. It does not assume the finite
inverse-CDF sampler exactly implements that distribution. Selecting
$S$ with the same draws cannot invalidate the deterministic lower
bound. It can make the certificate weak.

## Forecast and limits

Record lower and upper bounds, distinct programs, total observed
mass and minimum compatible cost for each seed, prompt and checkpoint.
Use initial logits on the very same prefixes for the order.
The initial checkpoint must have zero certified positive deficits.
Require equal legal logits at repeated live prefixes across all
draws for the same prompt and policy, including incorrect, greedy
and cross-evaluated paths. Sort paths lexicographically. Each prefix
occupies one contiguous run, so it suffices to check adjacent pairs
through the decision at first disagreement. Disagreement for the
base makes the whole prompt unavailable for that seed. For any other
checkpoint mark its own diagnostic unavailable. The first early,
no-replay and frozen-proposer checkpoints have the same weights and must yield
byte-identical traces. Never replace the model, program, prompt or
gate. All primary decisions remain as registered.

Before opening, predict **limited evidence beyond token order**.
At update 5, fewer than one in ten prompt-seed cells of the early
arm will certify $D_S>10^{-5}$. Refute this if at least 154 of
1,536 cells clear the threshold. Call the forecast unresolved if
missing or straddling intervals can change that decision. Report
the same numbers for the other eight arms, with no significance
or causal claim for those descriptive comparisons. The test is
deliberately about a lower bound from the finite traces.
