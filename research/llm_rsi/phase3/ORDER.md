# 52E · Teach a replacement by testing orders

Public Tier 1. Freeze this readout before training at 9352. A repair
policy can improve its successor by distinguishing initial order
changes that the old policy could not finish. The competing prediction
is saturation. A fixed continuation already supplies most comparisons.
I expect Live to raise @1 over the uniform solver and miss against
the frozen teacher and the short linear rule.

[Clauses](GAP.md) · [order search](order.cpp) · [learning](order_teach.py) ·
[readout](order_trial.py)

## What each teacher can change

Use the first failed starts of the same Air10 scheduler as in 52D.
They include the random tape. No generator answer enters the lesson.
At every stall use the order clause from the first exact alarm in
Strong or the final stall alone in Blind. Select a literal, require
it, propagate all order implications and replay from the beginning on
the same tape. Retain the entire growing order for at most three edits.
Stop on a verified solution, contradictory order or exhausted budget.
A certificate of failure under extra assumptions applies only to that
branch. A timeout gets no such certificate.

At each lesson present two different initial literals drawn uniformly
without replacement. A singleton has no comparison. All teachers test
exactly the same assignments. Let each teacher steer both continuations
with fresh Gumbels per attempt, depth and proposed event pair. Score a
verified schedule by edits used and a miss at four. Hand off only the
winning and losing **first** questions when costs differ. Replay all
successes with the set-based simulator and check all installed orders.
The supervision is about the bounded algorithm. Failure to finish does
not imply that a literal is impossible.

A Qwen3-4B rank-8 LoRA update on the final down projection ranks changes.
The [questions](order_model.py) have 864 possible summaries. Cache
only frozen MLX activations. Read Yes minus No in FP32, subtract the
initial value, and train with logistic loss on the paired differences.
Adam at .002, four full-history steps per visit, deploy at scale three.
No adaptive stopping or direction flips. Full validation requires
the answer schedule. Strong grades exact successes and can also use
sound early refutations. No access to a shortest solution is implied.

## Schedule and controls

* 9350–51 were open development panels. Three edits put the half-solved
  point inside the density range. At four edits, preferring to advance
  a pending push over delaying a past one helped. A linear fit was
  stronger than the initial adapter. Keep both. Prior uses the rounded
  coefficients from 9351 at scale three.
* 9352 has one chain, six visits of 512 fresh failures at 18 loads,
  52 pushes and four walls. Live uses its current policy to generate
  the next lessons. Uniform, Advance and Prior use fixed continuations
  throughout and do the same adapter training. Early feeds back the
  G2 policy for all later lessons. Linear self-teaches with the same
  question summaries, categorical indicators and a regularized
  logistic fit from scratch each visit. Keep all Live snapshots.
* 9353 starts each new Qwen pupil at the same fresh initialization.
  A frozen teacher generates its entire book on 1,024 fresh failures
  at 19 loads, 55 pushes and four walls. Train the pupil for 16 steps
  on that book. G0 here is the pupil of the uniform teacher.
* 9354 evaluates teachers and pupils on 64 new failed starts per
  rung, 14/16/18/20/22 loads and 36/42/48/56/64 pushes, five walls
  and a 40% reverse prefix. Report pass@1/4/16 from 16 independent
  edit trajectories conditional on the common failed start, D* at
  50% and exact success minus verified success. Include raw Qwen,
  unchanged starters, fixed Advance and Prior, and three fresh
  Air10 attempts per try. Also show one full-length Wind and Full
  search per try with their different costs. Early success and
  contradiction save work. Report logical caps and elapsed time.
  This design cannot establish hardware-budget superiority.

In both direct and reset evaluations require at least three new @1
records of 0.5 points each, one in the last two visits. Beat Early
by over one point, and the best of G0, all trained controls, fixed
rules, raw Qwen and fresh attempts by two points @1, one @4 and
nonnegatively at @16. Require a strictly higher D* at @1 and no
invalid approvals. Wind and Full are additional engineering checks.
Run Blind on fresh public keys only after a Strong win. A positive
result still needs replication, time matching and independent review.
No sealed run.

Run the order_model module once for the ignored activation cache,
then order_trial. Each source or handoff book stores first-choice
costs offset by one (zero denotes a missing question), little-endian
int16 context pairs in winner-first order, and hashes of the questions
and proof traces. Policy values are little-endian float64. Deployment
bits are packed in job-major order with the first attempt in the high bit.
