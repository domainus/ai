# 53B · How much can the teacher change?

[Public data](parcel-price-9359.json) · [Training setup](PARCEL.md)

Two teachers can both solve **every recoverable practice job** and
still move the next score to opposite sides of the usual Live step.
Both can improve or both can regress from the pre-step score. In this trial
the separation on new jobs was about 0.2 percentage points after the
first round. The direction transferred better than the size. The
effect did not consistently extend to 16 attempts.

## A sharp bound for all lessons at once

Consider the complete finite forest of edits in [53A](PARCEL.md).
A teacher chooses one child at every internal node, including nodes it
does not visit from the roots. A lesson $v_i$ is the result of following
this policy from node $i$ to a leaf. It says whether that continuation
succeeds. A zero does **not** say the job is impossible. Let $C_i$
denote the children. Leaf values are prescribed binary outcomes.

**Claim.** With arbitrary decisions per node, the convex hull of all
lesson vectors is given by the fixed leaves, $0\le v_i\le 1$ and

$$1\le 1-v_i+\sum_{j\in C_i}v_j\le |C_i|$$

at every internal node. Indeed the deterministic constraints say just
that one child agrees with its parent. On a single star the polytope
is a cube in coordinates $(1-v_i,v_{C_i})$ cut by two integer sum
bounds. If a vertex had two fractional coordinates we could shift mass
between them. One fractional coordinate cannot give an integer sum,
so could also move. Hence there is a distribution on legal binary
stars realizing each point. Sample from the root down, drawing the
children conditioned on the parent's bit in that star's distribution.
The shared one-bit marginal agrees, so all star marginals survive.
Fixed leaf coordinates hold almost surely. This argument needs a
forest. A shared successor or a policy tied across identical contexts
can impose other constraints.

Mixtures here draw an entire policy at once. Independent local
randomization is more restrictive. Two children with values .5 each
cannot give parent value one by averaging. A correlated teacher can
randomly choose which child succeeds and then follow that child.

For node prices $c_i$, maximize $\sum c_i v_i$. Write $F_i(b)$ for
optimum subtree credit at $v_i=b$, with impossible entries $-\infty$.
At a leaf use $b c_i$ for its prescribed outcome. Else, set
$M_j=\max_b F_j(b)$ and compute

$$F_i(b)=b c_i+\sum_{j\in C_i} M_j -
\min_{j\in C_i}(M_j-F_j(b)).$$

Only one witness is needed. Force an agreeing child at the least
loss, then optimize all its siblings independently. This proves the
recursion and gives a backtrace. Start each reachable root at one.
At budget $B$ for lost reachable roots take the $B$ largest positive
advantages $F_i(0)-F_i(1)$. Unreachable roots stay at zero. This
piecewise linear concave curve interpolated between integers is also
exact under an expected loss budget. Mix the two adjacent optimizers
for attainability and apply concavity to any random policy for the
upper bound. Negate the prices for the opposite extreme.
[The implementation](parcel_price.py) works level by level at fixed
depth three and sorts the root gains. Its work is linear in forest
size plus $O(R\log R)$ for $R$ roots.

Requiring all possible successes at **every** node would leave exactly
one vector, the reachability control. At budget zero we require all
possible successes only at the roots. A teacher may deliberately fail
off its chosen paths. This is a generous upper bound on what a learned
policy could control.

## Price the actual update

Differentiate success on 384 other practice jobs (9358, 19 loads, 55
pushes) through one full-batch 53A AdamW step at the Live targets $v$.
Keep the current weights and moments fixed as inputs. Let $c$ be this
derivative with respect to the targets. Then $c^\top(y-v)$ is the
first-order gain from mixing toward lessons $y$. The bound is sharp
for **that derivative**. It does not bound the nonlinear endpoint.
Live itself can miss reachable roots. The zero-loss restriction applies
to $y$, not to the segment from Live. The first step is nearly a sign
update in this trial and gives almost zero sensitivity.

[The evaluator](parcel_step.py) enumerates all legal queues up to three
replays, including sibling fallback, and sums path probabilities. It
uses strict depth priority and ideal independent continuous Gumbel
noise, so the conditional selection law is softmax over deepest
candidates. A job with success probability $p$ contributes
$1-(1-p)^k$ at $k$ independent tries on that same job. Average **after**
this transformation. There is no finite-tape sampling noise in this
score. Finite job samples, floating point and the single fit remain.
This targets the idealized queue, not bitwise equivalence to the
finite pseudorandom draws and depth offset in 53A.

## One-step interventions

[The trial](parcel_price_trial.py) reuses 9356. Only **3,514 of 57,158**
edit outcomes admit both values before coupling. Every visit starts
from the ordinary Live trajectory after $8g$ updates. Take just one
step with the indicated targets. Restore the state and continue Live.
The pure optimizer and the mutable optimizer agreed within
$7.46\cdot10^{-9}$ per parameter at all six Live steps. All evaluations
below use the same 1,024 shifted jobs (9359, 21 loads, 60 pushes).
This is a public diagnostic at one width. No frontier test.

Changes from the Live step in **basis points** (100 = 1 percentage
point). The predicted and observed practice changes use 9358. High
and Low solve 1,349/1,536 jobs each, all reachable roots.

| Start | High predicted | High practice | High new @1 | Low new @1 | High new @4 | High new @16 |
|---|---:|---:|---:|---:|---:|---:|
| G0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| G1 | 16.44 | 14.01 | 8.31 | −10.72 | −1.90 | −5.76 |
| G2 | 9.44 | 8.59 | 7.18 | −11.92 | 0.42 | −3.30 |
| G3 | 9.59 | 9.04 | 10.14 | −9.73 | 1.01 | −1.66 |
| G4 | 8.99 | 8.48 | 10.07 | −10.34 | 5.74 | 1.91 |
| G5 | 9.06 | 8.44 | 9.71 | −10.73 | 0.88 | −0.87 |

Allowing arbitrary root losses at G1–G5 gave up 120–152 jobs and
added only 0.31–0.70 basis points @1 on new jobs. Uniform continuation
instead of Live changed @1 by at most 0.61 basis points. Full
reachability changed it by −2.98 to +1.10. Reusing a good solver as
the teacher barely moves these lessons in a useful direction.

The six groups of interventions took 4.05 s on M5 Max, excluding
forest and queue construction and the shared [Qwen cache](ORDER_RESULT.md).
All 7,865 winning paths across the two new panels passed the independent
warehouse check. No false approvals. Development on a small 9355
subset preceded this run. The ideal teacher uses the entire public
tree and extra practice feedback. This result gives a direction for
a longer test, not evidence for compounding. Never add these effects
across the six different starting states.
