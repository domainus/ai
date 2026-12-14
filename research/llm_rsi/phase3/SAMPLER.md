# 45B · Can learning to sample proofs improve the next learner?

Public strong screen. One trajectory of six batches, one fresh
teaching panel, one independent public ladder. No private access.
[Theory](TILT.md) · [sampler](sample_proof.py) · [driver](sample_trial.py).

## Keep the original sampler on half the problems

The target $p$ is a deliberately exploratory version of Demo,
the fixed score in [42B](RADIUS.md) at 1/5 temperature coefficient.
Solve a tight XOR problem by choosing an available drop with
softmax probabilities until stuck or done. Independent replay
determines the validity indicator $I$. No generation path or
extra proof checker enters training. We want $E_p I$ and examples
distributed like $p$ conditional on success. Let $q$ be a new
proposal. Use $m=(p+q)/2$, a single coin per entire trajectory.
Importance weights $Ip/m$ lie in $[0,2]$. All expectations include
the fixed task distribution.

The second moment is $C(m)=\sum I p^2/m$. For any replacement $q'$
with $m'=(p+q')/2$,

$$
 C(m')-C(m)\ \le\ \tfrac12\sum I(pq/m)^2(1/q'-1/q).
$$

Indeed $m'/m$ is the average of 1 and $q'/q$ with weights
$p/(2m),q/(2m)$. Apply convexity of the reciprocal. This proves
that in the exact table model a safe step of [45A](TILT.md) with
**the proposal's own new target** $a=I pq/m$ lowers or preserves
$C$. In a full table the method need not attain zero variance.
Any failure with positive base probability retains at least half
of it. The demo below estimates each row using shared features,
finite data and a half-step, so has no such descent guarantee.

The fit uses successful paths only. Conditional on their observed
actions, maximize the weighted choice log likelihood of the proposed
replacement. For $r=q/p,\ z=(1+r)/2$, the required action counts
under $a^2/q$ come from multiplying each success's entire path by

| Collector | Weight | Supremum |
|---|---:|---:|
| Mixed $m$ | $r/z^3$ | $32/27$ |
| Passive $p$ | $r/z^2$ | 1 |
| Active $q$ | $1/z^2$ | 4 |

Thus a fixed passive collector has the **same unnormalized
expected fit**. The constants follow by differentiation.
The normalized empirical fits need not have the same expectation.
At transfer every teacher uses $m$ and sends weight $1/z$
to a new pupil. It estimates the same first-moment objective
for every teacher. More successful trajectories can be useless
if only a few carry most of the weight.

## Public screen

On development key 9221, unprotected imitation gave 175/512 hits
on 10-wire 46-gate tasks versus 104 for the base. One hit carried
88% of total importance. The effective count was 1.28. The square
update without mixing got 113 hits and effective count 91.8.
These motivated the protection. No proposal has demonstrated
positive transfer. Key 9222 is for tests.

* 9223. Each generation gets 1,024 new 8-wire 32-gate problems.
  A shared conditional logit starts at the base score and adds a
  linear combination of 32 native cues and the tanh of half the
  outputs of 32 frozen Qwen3-4B programs (bank one from 9181).
  Center each feature within a menu and divide by its pooled RMS
  with .02 added in quadrature. Fit an increment with ridge .002
  on the resulting coordinates, average loss per weighted decision,
  at most 40 L-BFGS steps from zero. Keep half of the increment.
  Carry only the proposal. Use each batch once. Mixed is Live.
  Repeat with Passive, Active, Clone (Active without weighting)
  and Raw (Mixed without model terms). The first four have
  identical G1. Record variable menus, decisions and fit work.
* 9224. Freeze. On 4,096 new 10-wire 44-gate trajectories from $p$
  measure each sampler's $C(m)-C(p)$ by $I(1/z-1)$, bounded in
  $[-1,1]$. Report standard errors over problems and ratios to
  the observed $p$ hit fraction. On 1,536 separate such problems
  train each blank pupil by a full increment from the base,
  same 32 raw features and Qwen bank two. Use only one batch.
  Include teachers G0 through G6, final passive, active, clone
  and raw and fixed Hot ($1.25$ times the base score) and Demo
  ($5$ times). Share task draws, policy coins and Gumbel tapes.
  The fixed samplers save all six training rounds.
* 9225. Replay 16 attempts on 32 tasks per (wire, gate) rung
  (10,28), (10,36), (12,32), (12,40), (12,48), (16,64).
  Include the base and Demo directly. Use equal-rung mean
  pass@1/4/16 and 50% pass@1 frontier in gates by wire count.
  There must be zero validity gap. Require three half-point
  pass@1 records including a late one (G4 or later). Require G6
  to beat all controls including G0/G1 and the direct policies
  by 2/2/0 points and exceed their best frontier on some width.
  Also require a 5% reduction in second moment over the best
  control sampler. This is an exploratory elimination rule.
  Predict that bounded weights will keep the effective count
  above half of hits for Mixed at reset, but that the fixed
  collector will be within five percent on second moment and
  Demo will beat the new pupil directly. A miss stops scaling.
