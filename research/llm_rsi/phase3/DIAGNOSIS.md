# 24A · How many revisions before a useless test becomes useful?

[23B](RECODE_RESULT.md) learned to read more records, but one
static fit could use them better. Here we erase the old language.
Only the procedure for choosing **which tests to run** persists.
A new result can change which experiments the procedure recommends
in its next revision. This note gives an exact reference problem
and a demanding static competitor. No trained or sealed result.

## The game

A fresh fault x is uniform on the d-dimensional vector space over
the field of q elements. Write $N=q^d$. The grader has a fresh,
uniform, independent vector z, fixed throughout this investigation.
A known diagnostic i returns

$$y_i=a_i x+b_i z.$$

One check buys one such answer or a direct yes/no test of **one**
candidate x. Finish by naming a single fault. Score = probability
of being correct times N. Posterior ties can be broken arbitrarily
among survivors. Spend at most T checks. Repeating a diagnostic
returns the same symbol. The learner has the rows, never x or z.
In a binary example, the two ends of a link can each invert a
test's answer. Around a cycle their errors cancel. The point is to
learn when to start an experiment with delayed value.

For any set of diagnostics S write
$r(S)=\operatorname{rank}[A_S\ B_S]-\operatorname{rank}B_S$
and $b(S)=\operatorname{rank} B_S$. Let $g$ be the minimum size
with $r(S)>0$, infinite if impossible. Define

$$
 F_j(T)=\max_{|S|\le T,\ b(S)\le j}
 q^{r(S)}(T+1-|S|).
$$

### Result

* **Best adaptive score** is $\min(N,F_\infty(T))$. One fixed
  diagnostic set followed by direct tests conditional on its
  responses attains it. If even the direct tests must be chosen
  in advance, the best score is
  $\min(N,\max_{|S|\le T} [q^{r(S)}+T-|S|])$.
* **Recursive review.** Start $G_0$ with any immediately useful
  diagnostic, meaning one with answer determined by x and the
  history that separates at least two surviving candidates.
  Otherwise directly test a survivor. At each state with t checks
  left, $G_{j+1}$ tries each first action and estimates its final
  success **exactly** by following $G_j$ for t−1 more checks.
  Select the largest, ties direct first then fixed index. Do this
  at **all** states. At deployment use the resulting procedure
  again after every answer. Revision j has score at least
  $\min(N,F_j(T))$, including j=0.
* **Sharp onset.** At revision j, the score strictly beats
  direct testing alone **if and only if**

$$
 N>T+1,\qquad (q-1)(T+1)>qg,\qquad j\ge g-1 .
$$

For binary checks this requires at least $2g$ tests. With $g\ge3$,
revising only on states visited by the deployed policy leaves
the system stuck forever, even with unlimited perfect reviews.
A rollout also stays stuck if its continuation is always $G_0$.

### Counting answers

Fix any private policy randomness. Given a transcript with
diagnostic set S, all surviving x are equally likely. For each x,
the possible z form a translate of the kernel of $B_S$, of equal
size. Direct negatives delete particular x. Conditioning on actions
already determined by previous answers adds no constraints. A new
row outside the span of the old mask rows gives a fresh uniform
symbol independent of x. Otherwise subtract the corresponding
combination of old answers. This leaves a known linear function of
x, which may be constant on the support. Before direct exclusions,
S yields $r(S)$ independent constraints, by eliminating the mask
variables. Equivalently, the row combinations killing $B_S$ have
dimension $|S|-b(S)$, and among these the ones also killing $A_S$
have dimension $|S|-b(S)-r(S)$.

Use conditional success times the **current** support size. With
t checks left at S an upper bound is

$$
 \max_{D\text{ unused},\ |D|\le t}
 q^{r(S\cup D)-r(S)} (1+t-|D|).
$$

At zero checks it equals one. A fresh coin takes an average
of continuation scores. A deterministic answer partitions the
support, so add child scores. There are at most q children if
rank grows, one otherwise. Include that first diagnostic in D
to bound either case by induction. A direct question adds at most
one to the t−1 bound and the same maximizing D gains at least one
when t increases by one. Cap by the support size separately.
At the root a chosen S partitions the faults into $q^{r(S)}$
equal classes. Testing a different surviving candidate at every
later step gives the stated clipped optimum. For fixed lists,
each direct test adds at most one extra success globally. Leave
one untested point per class and test other points until budget
or population runs out. This attains that bound.

### A policy can learn to begin, one step at a time

At **every** state with M survivors, $G_0$ attains at least
$\min(M,t+1)$. For a diagnostic with positive child sizes $m_i$
and at least two children, $\sum_i\min(m_i,t)\ge\min(M,t+1)$.
Indeed if a child has at least t, one other gives a further unit,
and otherwise the sum is M. Direct testing also works. Induct on t.

Any exact greedy revision weakly improves its incumbent at every
state. Its chosen first action with the old continuation is at
least as good as the incumbent. Replacing that continuation by
the new one can only improve the value by induction on t. In
particular, when lower-bounding revision j one may **force**
any first move and then use revision j−1. Repeat for j steps.
The deployed choices may be quite different.

For any S with $b=b(S)\le j$, force a basis of its b mask rows.
These b checks reveal no x information. Every remaining row in S
is now deterministic given x. Continue with $G_0$ as a lower bound.
Before r = r(S) informative questions, fewer than r constraints
cannot determine all rows in S. So $G_0$ makes at least r informative
splits first, possibly using other tests. Each splits the affine
population into q equal classes. The remaining $T-b-r$ checks
achieve at least the direct score within each, proving the bound.
It can be strict. For two independent binary pairs
$(z_i,z_i+x_i)$, $N=16,T=6$, the bound for $G_1$ is 10.
It obtains 12 by starting both pairs. Thus the least mask rank of
an optimal set suffices for optimality but need not be necessary.

To prove necessity for onset, define the remaining distance as
the fewest extra diagnostic rows needed to increase r. Direct
observations do not change this algebraic quantity. A diagnostic
can reduce it by at most one. When the distance exceeds j+1,
$G_j$ chooses direct. This holds at j=0. In the induction step,
a diagnostic first followed by the previous policy would give
only $\min(M,t)$, since that policy stays direct. A direct first
gives $\min(M,t+1)$ and wins ties. For updates restricted to
deployed histories, if initially $g\ge3$ then one deviation
from an all-direct history still leads to an untouched state
where $G_0$ buys only direct tests. Induct over revisions.
This argument assumes that the learner neither explores nor
trains on the states inside counterfactual rollouts.

### Why several linked groups cannot beat the first threshold

For a set S with $r=r(S)>0$, choose r combinations of its rows
that remove the masks and yield independent target constraints.
The coefficient vectors span a code of dimension r on S.
Every nonzero word has at least g nonzero entries, else its
support alone would expose a target constraint earlier. At each
coordinate at most $(q-1)q^{r-1}$ words are nonzero, by counting
solutions of one linear equation. Summing the weights gives

$$
 (q^r-1)g\le(q-1)q^{r-1}|S|.
$$

If $(q-1)(T+1)\le qg$, this implies
$q^r(T+1-|S|)\le T+1$ for every S. Conversely take a shortest
informative set. Its mask rank is g−1. Indeed a basis of mask
rows plus **one** dependent row with nonzero target residual already
works and has size at most g. Thus its information rank is one.
Under the strict inequalities a single such set in the policy
bound suffices. This proves both threshold equalities as well.

### Searching for the best static set can be expensive

Put one independent binary target coordinate on each edge of a
simple graph, plus unused coordinates if needed. Its mask is the
sum of the endpoint coins. A forest has independent mask rows
(remove a leaf), and every other edge is the sum along a forest
path. Hence $b(S)$ is the number of edges in a spanning forest and
$r(S)=|S|-b(S)$.

For $k\ge5$, put $C=\binom{k}{2}, T=C+1, D=C-k+1$ and give at
least D+1 target bits. The optimum score reaches $2^{D+1}$ iff
the graph contains a k-clique. Its edges followed by a direct
test attain the threshold. Conversely with $b(S)\ge k$, write
$\delta=T-|S|$. The score before clipping is at most
$2^D(1+\delta)2^{-\delta}\le2^D$. At mask rank b, a simple graph
has at most $\binom{b+1}2$ edges. Sum the component bounds and
merge their ranks, strictly increasing the bound whenever two
ranks are positive. With $b=k-1$ one needs all C edges, since
$\delta\ge2$ gives $(1+\delta)2^{-\delta}<1$. Equality in the
edge bound requires a single complete component. For $b\le k-2$,
$r(S)\le\binom{k-2}2=D-(k-2)$. Even multiplying by $C+2$ cannot
suffice since $C+2<2^{k-1}$ at five and the right side doubles
while the left grows by k. This reduction gives a scalable test
of search under shared errors. Checking a proposed set takes
only a rank computation.

[Multiple gain steps and finite judging](DIAGNOSTIC_DEPTH.md)
· [raw simulator](diagnostic_game.py) · [certificate](diagnostic-certificate.json).
These are statements about a known noise model and a policy
table with exact continuation values. Computing every state is
expensive. No advantage in matched compute is claimed.
